"""Make a local edit. The immutable parent supplies the clock, accepted takes and instructions."""

from ..validate import require
from . import boards, brief, changes, clips, planner
from .common import digest, indexed, integer, seal, text


def _intersects(s, lo, hi):
    return s["start"] < hi and lo < s["end"]


def _changes(before, after, start, end, frozen):
    keys = ("ranges", "anchors", "notes")

    def rest(data):
        return {k: v for k, v in data.items() if k not in keys}

    require(
        digest(rest(before)) == digest(rest(after)),
        "部分再計画では元の演出表・場面・原画候補・歌詞を維持してください",
    )
    added = []
    for key in keys:
        old = before.get(key, [])
        new = after.get(key, [])
        existing = {r["id"] for r in old}
        require(
            digest(old) == digest([r for r in new if r["id"] in existing]), f"{key}: 元の指定を変更・削除できません"
        )
        for r in new:
            if r["id"] in existing:
                continue
            a = r["frame"] if key == "anchors" else r["start"]
            b = r.get("end", a + 1)
            require(start <= a < b <= end, f"{r['id']}: 追加は指定範囲内に限定してください")
            require(
                not any(_intersects(s, a, b) for s in frozen),
                f"{r['id']}: 採用・手動修正済みカットと競合しています",
            )
            added.append({"kind": key, "id": r["id"]})
    return added


def prepare(ledger, board, data, start, end, note, *, profile=None, advice=None):
    note = text(note, "変更理由")
    require(not boards.check(ledger, board)["errors"], "元の絵コンテに矛盾か改変があります")
    music = board["music"]
    require(integer(start, "start") < integer(end, "end") <= music["frames"], "再計画の範囲を確認してください")
    before = board["shots"]
    brief.validate(data, ledger.snapshot(board["world"]), music)
    targets = [s for s in before if _intersects(s, start, end)]
    lo, hi = targets[0]["start"], targets[-1]["end"]
    locked, outside = [], []
    for s in before:
        if not _intersects(s, lo, hi):
            outside.append(s)
        elif (
            s["status"] == "accepted"
            or s.get("note")
            or s.get("take")
            or "manual" in (s.get("direction_basis"), s.get("camera_reason"), s.get("effect_reason"))
        ):
            locked.append(s)
    frozen = outside + locked
    added = _changes(board["brief"], data, start, end, locked)
    style = profile or board.get("profile")
    spans, shots = planner.generate(
        data, music, board, advice=advice, profile=style, window=(lo, hi), frozen=frozen
    )
    old = {s["id"]: s for s in before}
    new = {s["id"]: s for s in shots}
    actual_outside = [s for s in shots if not _intersects(s, lo, hi)]
    require(
        digest(actual_outside) == digest(outside) and all(s == new.get(s["id"]) for s in locked),
        "再計画が保護されたカットに及びました",
    )
    updated = [
        {
            "id": k,
            "before": digest(old[k]),
            "after": digest(new[k]),
            "fields": sorted(
                field for field in old[k].keys() | new[k].keys() if old[k].get(field) != new[k].get(field)
            ),
        }
        for k in sorted(old.keys() & new.keys())
        if old[k] != new[k]
    ]
    change = {
        "note": note,
        "requested": [start, end],
        "expanded": [lo, hi],
        "outside": len(outside),
        "outside_digest": digest(outside),
        "retained": [s["id"] for s in locked],
        "instructions": added,
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "updated": updated,
        "shifted_panels": [
            [p["id"], p["start"], v["start"]]
            for p, v in zip(board["panels"], spans, strict=True)
            if p["start"] != v["start"]
        ],
        "profile": style,
        "advice_in_window": bool(advice is not None and advice.gain),
    }
    result = {
        "schema": boards.SCHEMA,
        "world": board["world"],
        "music": music,
        "brief": data,
        "shots": shots,
        "panels": spans,
        "operation": "local_replan",
        "parent": board["digest"],
        "change": change,
    }
    if board.get("profile"):
        result["profile"] = board["profile"]
    if advice is not None and advice.gain:
        result["timing_advice"] = {**advice.receipt(), "window": [lo, hi]}
    assets = indexed(ledger.snapshot(board["world"])["assets"], "assets")
    clips.require_kept(board, result, assets, [s["id"] for s in frozen])
    updated_board = seal(result)
    report = boards.check(ledger, updated_board)
    errors = [f for f in report["findings"] if f["status"] == "error"]
    require(not errors, f"追加指示が元の意図・時代・素材または範囲と競合します: {errors[:1]}")
    return updated_board, report


def replan(ledger, board, data, out, start, end, note, *, profile=None, advice=None, thumbnails=None):
    child, report = prepare(ledger, board, data, start, end, note, profile=profile, advice=advice)
    change = child["change"]
    return {
        **boards._store(ledger, child, report, out, thumbnails, patch=changes.delta(board, child)),
        "expanded": change["expanded"],
        "outside": change["outside"],
        "locked": len(change["retained"]),
        **{k: len(change[k]) for k in ("added", "removed", "updated")},
    }
