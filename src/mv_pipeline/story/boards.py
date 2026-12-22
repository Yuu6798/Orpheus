"""Immutable shot lists, selective edits, retained takes, usage receipts."""

from pathlib import Path

from ..io import atomic_json
from ..runner import project_lock
from ..validate import require
from . import brief, clips, music, planner, staging
from .audit import SCHEMA, check
from .common import digest, fields, indexed, intact, load, new_directory, seal, text
from .world import Ledger


def summary(report):
    return {k: v for k, v in report.items() if k not in ("findings", "dependencies", "visual_review", "notes", "directions")}


def read_board(path):
    path = Path(path)
    return load(path / "board.json" if path.is_dir() else path)


def _store(ledger, board, report, out, thumbnails=None, *, patch=None, original=None):
    from .viewer import render

    with new_directory(out) as tmp:
        if "structure" in board["music"]:
            from .common import write_new

            # The surrounding directory is the transaction. The large immutable
            # arrays do not need per-scalar formatted writes to a second temp file.
            write_new(tmp / "board.json", board, compact=True)
        else:
            atomic_json(tmp / "board.json", board)
        atomic_json(tmp / "check.json", report)
        if original is not None:
            from .common import write_new

            write_new(tmp / "before.json", original, compact=True)
        if patch is not None:
            atomic_json(tmp / "changes.json", patch)
        render(ledger, board, report, tmp, thumbnails=thumbnails)
    return {**summary(report), "directory": str(out)}


def _save(ledger, board, out):
    board = seal(board)
    return _store(ledger, board, check(ledger, board), out)


def prepare(ledger, data, analysis, revision=None, keep=None, *, advice=None, profile=None):
    pin = ledger.pin(revision)
    music.validate(analysis)
    brief.validate(data, ledger.snapshot(pin), analysis)
    previous = None
    if keep:
        previous = read_board(keep)
        result = check(ledger, previous)
        require(
            not result["errors"]
            and previous["world"] == pin
            and previous["brief"]["id"] == data["id"]
            and previous["music"]["digest"] == analysis["digest"],
            "保持する絵コンテの楽曲解析、作品、台帳版、検査結果を確認してください",
        )
        require(any(x["status"] == "accepted" for x in previous["shots"]), "保持する採用ショットがありません")
        for shot in previous["shots"]:
            if shot["status"] == "accepted":

                def obligations(source, shot=shot):
                    return {
                        "ranges": brief.active(source, shot["start"], shot["end"]),
                        "anchors": [r for r in source.get("anchors", []) if r["frame"] == shot["start"]],
                        "lyrics": brief.lyrics_in(source, shot["start"], shot["end"], analysis["fps"]),
                        "notes": brief.notes_in(source, shot["start"], shot["end"]),
                        "size": source.get("size", [1280, 720]),
                        "director": source.get("director"),
                        "geometry": source.get("geometry", {}).get(shot["asset"]),
                        "clip": source.get("clips", {}).get(shot["asset"]),
                        "drawn": staging.drawn(source, shot),
                    }

                require(
                    digest(obligations(previous["brief"])) == digest(obligations(data)),
                    f"採用済みの演出指定・歌詞・画面サイズを変更できません: {shot['id']}",
                )
    layout, shots = planner.generate(data, analysis, previous, advice=advice, profile=profile)
    board = {
        "schema": SCHEMA,
        "world": pin,
        "brief": data,
        "music": analysis,
        "panels": layout,
        "shots": shots,
        "parent": previous["digest"] if previous else None,
        "operation": "replan" if previous else "plan",
        "change": {"kept": [s["id"] for s in shots if s["status"] == "accepted"]},
    }
    if previous:
        assets = indexed(ledger.snapshot(pin)["assets"], "assets")
        clips.require_kept(previous, board, assets, board["change"]["kept"])
    if advice is not None and advice.gain:
        board["timing_advice"] = advice.receipt()
    if profile is not None:
        board["profile"] = profile
    return seal(board)


def plan(ledger, data, analysis, out, revision=None, keep=None, *, advice=None, profile=None, thumbnails=None,
         refine=None, hints=None):
    require(refine is not None or hints is None, "--hints には --refine intent または both が必要です")
    board = prepare(ledger, data, analysis, revision, keep, advice=advice, profile=profile)
    if refine is not None:
        from .refine import refine as suggest

        return suggest(ledger, board, out, only=refine, hints=hints, thumbnails=thumbnails)
    return _store(ledger, board, check(ledger, board), out, thumbnails)


def revise(ledger, board, edits, out, note):
    """Do not carry a human acceptance over a change to asset, camera, FX or take."""
    fields(edits, "base changes", "edits")
    require(intact(board) and edits.get("base") == board["digest"], "変更元の版が異なります")
    check(ledger, board)
    by_key = indexed(board["shots"], "shots")
    changes = indexed(edits.get("changes"), "changes")
    require(changes, "変更がありません")
    note = text(note, "変更理由")
    diff = []
    for key, patch in changes.items():
        fields(patch, "id asset status take move fx clip", key)
        require(key in by_key and len(patch) > 1, f"ショットまたは変更内容を確認: {key}")
        before = by_key[key]
        new = {**before, **patch, "note": note}
        if "asset" in patch and patch["asset"] != before["asset"] and "take" not in patch:
            new["take"] = None
        # A frame range belongs to one clip. null returns to the setting in the brief.
        if new.get("clip") is None or ("asset" in patch and patch["asset"] != before["asset"] and "clip" not in patch):
            new.pop("clip", None)
        if new["take"] is not None:
            text(new["take"], "take")
        if "status" not in patch:
            new["status"] = "proposed" if new["asset"] else "unselected"
        if new["status"] == "accepted":
            text(new["take"], "採用時の take")
        if "move" in patch:
            new["direction_basis"] = "manual"
            new["camera_reason"] = "manual"
        if "fx" in patch:
            new["effect_reason"] = "manual"
        diff.append({"shot": key, "before": digest(before), "patch": patch})
        by_key[key] = new
    updated = {k: v for k, v in board.items() if k != "digest"}
    updated.update(
        shots=list(by_key.values()),
        operation="revise",
        parent=board["digest"],
        change={"note": note, "edits": diff},
    )
    # Evaluate each requested take against the revision. An unresolved shot must
    # not acquire an acceptance which --keep would later treat as immutable.
    requested = {k for k in changes if by_key[k]["status"] == "accepted"}
    deferred = {}
    if requested:
        for finding in check(ledger, seal(updated))["findings"]:
            if finding["status"] == "match":
                continue
            affected = requested & {finding["shot"]} if "shot" in finding else requested
            for key in sorted(affected):
                deferred.setdefault(key, []).append(finding["code"])
                by_key[key]["status"] = "proposed" if by_key[key]["asset"] else "unselected"
    # play: continue starts where the previous shot stopped. An acceptance covers those exact frames.
    others = [s["id"] for s in board["shots"] if s["status"] == "accepted" and s["id"] not in changes]
    assets = indexed(ledger.snapshot(board["world"])["assets"], "assets")
    for key in clips.moved(board, updated, assets, others):
        deferred[key] = ["clip_range_moved"]
        by_key[key] = {**by_key[key], "status": "proposed"}
        updated["shots"] = [by_key[s["id"]] for s in updated["shots"]]
    if deferred:
        updated["change"]["deferred"] = deferred
    for item in diff:
        item["after"] = digest(by_key[item["shot"]])
    return {**_save(ledger, updated, out), "deferred": deferred}


def record(ledger, board, note):
    with project_lock(ledger.root):
        ledger = Ledger(ledger.root)
        report = check(ledger, board)
        require(report["ready"], "矛盾・未確認がなく全ショットが採用済みの絵コンテだけを記録できます")
        require(not ledger.recorded(board["digest"]), "記録済みの絵コンテです")
        assets = indexed(ledger.snapshot(board["world"])["assets"], "assets")
        shots = []
        for shot in board["shots"]:
            refs = report["dependencies"][shot["id"]]
            shots.append(
                {
                    **{k: shot[k] for k in ("id", "panel", "start", "end", "asset", "take", "move", "fx")},
                    "dependencies": {k: assets[k]["sha256"] for k in refs},
                }
            )
        return ledger.append(
            "usage",
            note,
            work=board["brief"]["id"],
            title=board["brief"]["title"],
            board=board["digest"],
            pin=board["world"],
            audio=board["music"]["audio_sha256"],
            fps=board["music"]["fps"],
            shots=shots,
        )
