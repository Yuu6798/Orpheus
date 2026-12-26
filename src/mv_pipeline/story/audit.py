"""Evidence-backed preflight for a board. Unknown is never inferred from silence."""

from collections import Counter
from fractions import Fraction

from ..format_id import format_name
from ..fx.draft_input import MOVES
from ..io import PipelineError
from ..validate import require
from . import brief, clips, depictions, direction, lyric_evidence, music, planner, staging
from .common import digest, ident, indexed, intact, integer, map_assets
from .world import blob_path, closure

SCHEMA = "story-board/0.1"
FX = direction.FX


def _rules(world, panel, ranges):
    for rule in world["rules"]:
        if rule["era"] in ("*", panel["era"]):
            yield rule
    for source in [panel, *ranges]:
        for who, attrs in source.get("expect", {}).items():
            for prop, value in attrs.items():
                yield {
                    "id": source["id"],
                    "subject": who,
                    "field": prop,
                    "op": "is",
                    "value": value,
                    "source": source["intent"],
                }


def character_checks(report, world, entities, panel, primary, selected, ranges):
    subjects = set(panel["subjects"])
    required = set(panel.get("required", []))
    for source in [panel, *ranges]:
        required.update(source.get("expect", {}))
    visible = set(primary["subjects"]) if primary else set()
    referenced = {who for asset in selected for who in asset["subjects"]}
    for subject in sorted(required - visible):
        report("unknown", "subject_unconfirmed", subject=subject, source=entities[subject]["source"])
    for subject in sorted(visible - subjects):
        report("unknown", "unlisted_subject", subject=subject, source=entities[subject]["source"])
    for subject in sorted(required | referenced):
        entity = entities[subject]
        if entity["status"] != "confirmed":
            report("unknown", "world_open", subject=subject, source=entity["source"])
        if entity.get("era", "*") not in ("*", panel["era"]):
            report(
                "error",
                "subject_era",
                subject=subject,
                expected=panel["era"],
                actual=entity["era"],
                source=entity["source"],
            )
    for item in selected:
        status = "match" if "*" in item["eras"] or panel["era"] in item["eras"] else "error"
        report(
            status, "asset_era", asset=item["id"], expected=panel["era"], actual=item["eras"], source=item["source"]
        )
        if not item["verified"]:
            report("unknown", "asset_unverified", asset=item["id"], source=item["source"])

    seen = {}
    for rule in _rules(world, panel, ranges):
        who, prop = rule["subject"], rule["field"]
        if who not in required | referenced:
            continue
        label = {
            "subject": who,
            "field": prop,
            "rule": rule["id"],
            "op": rule["op"],
            "expected": rule["value"],
            "source": rule["source"],
        }
        for prev in seen.setdefault((who, prop), []):
            same = digest(rule["value"]) == digest(prev["value"])
            if (same and rule["op"] != prev["op"]) or (not same and rule["op"] == prev["op"] == "is"):
                report("error", "intent_conflict", **label, other=prev["id"], other_source=prev["source"])
        seen[(who, prop)].append(rule)
        # A reference sheet never stands in for an unconfirmed trait of the selected image/model.
        checked = False
        for item in selected:
            if who not in item["subjects"]:
                continue
            facts = item.get("features", {}).get(who, {})
            if prop not in facts and item["kind"] not in ("image", "model", "clip"):
                continue
            checked = True
            if depictions.check(report, item, panel["era"], label):
                continue
            value = facts.get(prop)
            status = "unknown"
            if item["verified"] and prop in facts:
                equal = digest(value) == digest(rule["value"])
                status = "match" if equal == (rule["op"] == "is") else "error"
            report(status, "attribute", asset=item["id"], asset_source=item["source"], actual=value, **label)
        if not checked:
            report("unknown", "no_evidence", **label)


def _review_notes(data, shots, starts):
    """Index the source text without inventing a cut or an artistic verdict."""
    result = []
    for item in data.get("notes", []):
        t = item["start"]
        end = item.get("end", t + 1)
        result.append(
            {
                **item,
                "shots": [s["id"] for s in shots.values() if s["start"] < end and s["end"] > t],
                "starts_on_cut": t in starts,
                "anchors": [a["id"] for a in data.get("anchors", []) if a["frame"] == t],
                "ranges": [r["id"] for r in brief.active(data, t, end)],
                "status": "manual_review",
            }
        )
    return result


def _check_panel_spans(data, timing, panels, allocation, n, add):
    previous = 0
    linked = lyric_evidence.collect(data, timing["fps"], n)
    for index, (key, span) in enumerate(allocation.items()):
        p = panels[key]
        left, right = integer(span.get("start"), key), integer(span.get("end"), key)
        if linked:
            actual = lyric_evidence.verdict(linked[index], span)
            if actual != span.get("lyric_links"):
                add("error", "lyric_evidence", panel=key)
            for match in actual:
                status = match["status"]
                add(
                    "match" if status == "covered" else "unknown",
                    "lyric_" + status,
                    panel=key,
                    quote=match["quote"],
                    line_ids=match["line_ids"],
                )
        if left != previous or not left < right <= n or p.get("start", left) != left:
            add("error", "panel_span", panel=key, start=left, end=right, expected=p.get("start", previous))
        previous = right
    if previous != n:
        add("error", "panel_end", actual=previous, expected=n)


def _check_shot_timing_and_directives(key, shot, lo, hi, previous, n, panel, span, data, timing, directions, ordinals, note):
    if lo != previous or not lo < hi <= n:
        note("error", "coverage", expected_start=previous)
    if not span["start"] <= lo < hi <= span["end"] or digest(panel) != shot.get("panel_digest"):
        note("error", "panel_binding")
    for field, f in (("start_sample", lo), ("end_sample", hi)):
        sample = timing["samples"] if f == n else round(Fraction(f * timing["rate"], timing["fps"]))
        if type(shot.get(field)) is not int or shot[field] != sample:
            note("error", "sample_position", field=field, expected=sample, actual=shot.get(field))
    ranges = brief.active(data, lo, hi)
    if shot.get("ranges") != [r["id"] for r in ranges]:
        note("error", "range_binding")
    markers = [a for a in data.get("anchors", []) if a["frame"] == lo]
    if shot.get("anchors") != [a["id"] for a in markers]:
        note("error", "anchor_binding")
    ranges += markers
    pid = panel["id"]
    for rule in ranges:
        if "panel" in rule:
            note(
                "match" if rule["panel"] == pid else "error",
                "cue_panel",
                rule=rule["id"],
                expected=rule["panel"],
                actual=pid,
                source=rule["intent"],
            )
    fixed_asset, move, fx = brief.constraints(panel, ranges)
    if "director" in data or "cast" in panel:
        directions[key] = direction.inspect(note, data, timing, panel, shot, ordinals[pid], fixed_asset)
        ordinals[pid] += 1
    if shot.get("move") not in MOVES or (hi - lo < 2 and shot.get("move") != "hold"):
        note("error", "invalid_move")
    if shot.get("fx") not in (*FX, *staging.names(data)):
        note("error", "invalid_fx")
    for field, value in (("asset", fixed_asset), ("move", move), ("fx", fx)):
        if value is not None:
            note(
                "match" if value == shot.get(field) else "error",
                "directive",
                field=field,
                expected=value,
                actual=shot.get(field),
                source=panel["intent"],
                constraints=[r["id"] for r in ranges],
            )
    for hint in brief.tags(panel):
        if hint not in brief.TAGS and hint not in brief.EFFECTS:
            note("unknown", "unsupported_tag", tag=hint)
    return ranges


def _check_shot_assets(key, shot, panel, data, world, entities, assets, ranges, statuses, files, present, used, note):
    status = shot.get("status")
    require(status in ("accepted", "proposed", "unselected"), f"{key}: 採用状態が不正です")
    statuses[status] += 1
    aid = shot.get("asset")
    if status == "accepted" and not (
        isinstance(shot.get("take"), str)
        and shot["take"].strip()
        and isinstance(shot.get("note"), str)
        and shot["note"].strip()
    ):
        note("error", "acceptance_record")
    if (aid is None) != (status == "unselected"):
        note("error", "selection_status")
    roots = direction.references(panel, aid) if isinstance(aid, str) else list(panel.get("refs", []))
    primary = None
    if aid is None:
        note("unknown", "missing_image")
    elif ident(aid) not in assets or not clips.usable(assets[aid]):
        note("error", "unknown_image", asset=aid)
    else:
        primary = assets[aid]
        roots.insert(0, aid)
        roots.extend(k for k in staging.dependencies(data, panel, aid, assets) if k not in roots)
    if "clip" in shot:
        clips.validate_shot(shot["clip"], primary, key, data)
    refs = closure(assets, roots)
    used[key] = closure(assets, roots, proofs=True) if any(assets[ref].get("depictions") for ref in refs) else refs
    for asset_id in used[key]:
        if asset_id not in files:
            files[asset_id] = present(asset_id)
        if not files[asset_id]:
            note("error", "asset_digest", asset=asset_id)
    selected = ([primary] if primary else []) + [assets[i] for i in refs if i != aid or not primary]
    character_checks(note, world, entities, panel, primary, selected, ranges)


def _check_boundaries_and_clips(board, data, assets, shots, starts, n, add):
    for key, row in clips.plan(board, assets).items():
        shot = shots[key]

        def clip_note(status, code, shot=shot, **kwargs):
            position = {"shot": shot["id"], **{k: shot[k] for k in ("panel", "start", "end")}}
            add(status, code, **position, **kwargs)

        clips.inspect(clip_note, row, assets[row["asset"]])
    for frame in sorted(planner.mandatory(data) - (starts | {n})):
        add("error", "missing_boundary", frame=frame)
    for row in data.get("ranges", []):
        if row["kind"] in ("still", "lock"):
            inside = sorted(f for f in starts if row["start"] < f < row["end"])
            add(
                "error" if inside else "match",
                "protected_span",
                id=row["id"],
                start=row["start"],
                end=row["end"],
                internal=inside,
                source=row["intent"],
            )


def check(ledger, board):
    require(format_name(board) == SCHEMA, "絵コンテの形式を確認してください")
    world = ledger.snapshot(board.get("world"))
    timing = board.get("music")
    require(isinstance(timing, dict), "音楽の解析記録がありません")
    music.validate(timing)
    data = board.get("brief")
    brief.validate(data, world, timing)
    entities = indexed(world["entities"], "entities")
    assets = indexed(world["assets"], "assets")
    panels = indexed(data["panels"], "panels")
    allocation = indexed(board.get("panels"), "panels")
    shots = indexed(board.get("shots"), "shots")
    n = timing["frames"]
    require(list(allocation) == list(panels), "パネル順や件数が元の指定と異なります")
    findings, used = [], {}

    def present(key):
        try:
            blob_path(ledger.root, assets[key])
            return True
        except (PipelineError, OSError):
            return False

    # Batch the selected images, never all assets in the ledger. Keep these
    # checks local to this invocation and emit any errors in shot order below.
    selected_ids = dict.fromkeys(
        key
        for shot in shots.values()
        if isinstance(key := shot.get("asset"), str) and key in assets and clips.usable(assets[key])
    )
    files = dict(zip(selected_ids, map_assets(present, selected_ids), strict=True))

    def add(status, code, **details):
        findings.append({"status": status, "code": code, **details})

    if not intact(board):
        add("error", "board_digest")
    if "shot_count" in data and len(shots) != data["shot_count"]:
        add("error", "shot_count", expected=data["shot_count"], actual=len(shots))
    if data.get("pacing") and board.get("profile") not in planner.pacing.PROFILES:
        add("error", "pacing_profile")
    _check_panel_spans(data, timing, panels, allocation, n, add)

    previous, starts, statuses, directions, ordinals = 0, set(), Counter(), {}, Counter()
    for key, shot in shots.items():
        lo = integer(shot.get("start"), key + ".start")
        hi = integer(shot.get("end"), key + ".end")
        pid = ident(shot.get("panel"))
        require(pid in panels, f"{key}: 未知のパネル {pid}")
        position = {"shot": key, "panel": pid, "start": lo, "end": hi}

        def note(status, code, position=position, **kwargs):
            add(status, code, **position, **kwargs)

        ranges = _check_shot_timing_and_directives(
            key, shot, lo, hi, previous, n, panels[pid], allocation[pid], data, timing, directions, ordinals, note
        )
        previous = hi
        starts.add(lo)
        _check_shot_assets(
            key, shot, panels[pid], data, world, entities, assets, ranges, statuses, files, present, used, note
        )
    if previous != n:
        add("error", "song_end", expected=n, actual=previous)
    _check_boundaries_and_clips(board, data, assets, shots, starts, n, add)
    counts = Counter(item["status"] for item in findings)
    ready = bool(shots) and not counts["error"] and not counts["unknown"] and statuses["accepted"] == len(shots)
    return {
        "schema": "story-check/0.1",
        "board": board.get("digest"),
        "world": board["world"],
        "frames": n,
        "shots": len(shots),
        "statuses": dict(statuses),
        "matches": counts["match"],
        "errors": counts["error"],
        "unknown": counts["unknown"],
        "ready": ready,
        "findings": findings,
        "dependencies": used,
        **({"directions": directions} if directions else {}),
        **({"notes": _review_notes(data, shots, starts)} if data.get("notes") else {}),
        "visual_review": [
            {"panel": p["id"], "intent": p["intent"], "status": "unmeasured"} for p in panels.values()
        ],
    }
