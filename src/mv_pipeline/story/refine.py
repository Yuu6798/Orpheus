"""Create a reversible suggestion pass without changing the original cut clock."""

from collections import defaultdict
from itertools import groupby

from ..validate import require
from . import audit, brief, changes, continuity, intent
from .common import digest, indexed, integer, seal
from .world import closure

MODES = ("intent", "continuity", "both")


def _eligible(panel, assets, world, entities):
    """Reuse preflight, including dependencies, era, feature and world rules."""
    allowed = {}
    for key in panel.get("assets", []):
        primary = assets[key]
        if not primary["verified"]:
            continue
        refs = closure(assets, [key, *panel.get("refs", [])])
        seen = []

        def mark(status, code, seen=seen, **_):
            seen.append(status)

        audit.character_checks(mark, world, entities, panel, primary, [assets[k] for k in refs], [])
        if set(seen) <= {"match"}:
            allowed[key] = primary
    return allowed


def _target(proposal, rows, window, fixed_move):
    """Validate the entire request before editing even one of its shots."""
    if "defer" in proposal:
        return [], {}
    frame = proposal["frame"]
    i = next(n for n, s in enumerate(rows) if s["start"] <= frame < s["end"])
    move = proposal.get("move")
    row = rows[i]
    keys = proposal["assets"]
    proposal["shot"] = row["id"]
    proposal["span"] = [row["start"], row["end"]]
    if move == "hold":
        proposal["scope"] = "カット全体を静止。拍数の指定は still 範囲で調整"
    if len(keys) == 2 and (not i or row["start"] != frame):
        return [], {"defer": "前後を分けるカットがない"}
    if keys and proposal.get("at") == "head" and row["start"] != frame:
        return [], {"defer": "歌詞の頭と既存カットが一致しない"}
    if move and move != row["move"] and (fixed_move or (move != "hold" and row["end"] - row["start"] < 2)):
        return [], {"defer": "カメラ指定または尺と競合"}
    demands = [(i, "move", move)] if move else []
    demands.extend((i - len(keys) + j + 1, "asset", key) for j, key in enumerate(keys))
    for pos, field, value in demands:
        shot = rows[pos]
        if shot[field] != value and (continuity.protected(shot, window) or shot.get("intent_lock")):
            return [], {"defer": "指定・確定・手動修正・範囲外を保持"}
    return demands, {}


def _collect_scene_goals(panel, rows, proposals, window, camera, limits):
    requested = defaultdict(set)
    groups = []
    for row in proposals:
        demands, notes = _target(row, rows, window, camera)
        if any(
            (field == "asset" and "cast" in panel and rows[i][field] != value)
            or (field == "move" and rows[i]["id"] in limits and value not in limits[rows[i]["id"]])
            for i, field, value in demands
        ):
            row["defer"] = "配役または演出の許可範囲と競合"
            continue
        row.update(notes)
        if demands:
            groups.append((row, demands))
            for i, field, val in demands:
                requested[i, field].add(val)
    goals, locked = {}, set()
    for row, demands in groups:
        if any(len(requested[i, field]) > 1 for i, field, _ in demands):
            row["defer"] = "同じカットへの指示が競合"
            locked.update(i for i, _, _ in demands)
            continue
        for i, field, val in demands:
            if field == "asset":
                goals[i] = val
    return groups, goals, locked


def _scene(panel, rows, assets, available, proposals, window, smooth, limits=None):
    limits = limits or {}
    camera, _ = brief.direction(panel)
    keep_still = camera == "hold" or intent.fixed_camera(panel["intent"])
    if keep_still:
        camera = "hold"
    groups, goals, locked = _collect_scene_goals(panel, rows, proposals, window, camera, limits)

    def can_use(i, key):
        shot = rows[i]
        return (
            not keep_still
            and "cast" not in panel
            and i not in locked
            and not continuity.protected(shot, window)
            and not shot.get("intent_lock")
            and key in available
        )

    order = panel.get("assets", [])
    before = [s["asset"] for s in rows]
    result = None
    if "cast" not in panel and (smooth or any(before[i] != key for i, key in goals.items())):
        result = continuity.align(rows, order, assets, goals, can_use, continuity=smooth)
    for row, demands in groups:
        if "defer" in row:
            continue
        if result is None and any(field == "asset" and before[i] != val for i, field, val in demands):
            row["defer"] = "候補の順序・確認状態と競合"
            continue
        row["status"] = "matched" if all(rows[i][f] == val for i, f, val in demands) else "suggested"
        for i, field, value in demands:
            shot = rows[i]
            locked.add(i)
            if field == "move" and shot[field] != value:
                shot.update(move=value, direction_basis="intent", camera_reason="lyric_or_edge", intent_lock=True)
    if result is not None:
        for i, (old, value) in enumerate(zip(before, result, strict=True)):
            if old != value:
                rows[i]["asset"] = value
                if i in goals:
                    rows[i]["intent_lock"] = True
    if smooth and camera is None and not intent.fixed_camera(panel["intent"]):
        return {
            s["id"]
            for i, s in enumerate(rows)
            if i not in locked and not continuity.protected(s, window) and not s.get("intent_lock")
        }
    return set()


def _changes(before, rows):
    for x, y in zip(before, rows, strict=True):
        fields = {key: [x[key], y[key]] for key in ("asset", "move") if x[key] != y[key]}
        if fields:
            reason = (
                "演出の指示"
                if y.get("intent_lock")
                else "原画順の調整"
                if "asset" in fields
                else "連続する絵の倍率を接続"
            )
            yield {"shot": x["id"], "panel": x["panel"], "frame": x["start"], "edits": fields, "reason": reason}


def prepare(ledger, board, *, only="both", start=0, end=None, hints=None):
    source = audit.check(ledger, board)
    require(not source["errors"], "修正元の矛盾を解決してください")
    require(only in MODES, "intent / continuity / both を指定してください")
    require(only != "continuity" or hints is None, "画像ラベルと歌詞行の補足には演出の提案が必要です")
    data, music = board["brief"], board["music"]
    n = music["frames"]
    end = n if end is None else end
    require(integer(start, "start") < integer(end, "end") <= n, "変更範囲が不正です")
    window = (start, end)
    world = ledger.snapshot(board["world"])
    assets = indexed(world["assets"], "assets")
    entities = indexed(world["entities"], "entities")
    links = intent.evidence(data, music, {} if hints is None else hints)
    labels = hints.get("labels", {}) if hints else {}
    rows = [dict(s) for s in board["shots"]]
    scenes = indexed(data["panels"], "panels")
    spans = indexed(board["panels"], "panels")
    smooth = only != "intent"
    review, adjustable = [], set()
    limits = {k: set(v["allowed"]["moves"]) for k, v in source.get("directions", {}).items() if "allowed" in v}
    for i, (key, group) in enumerate(groupby(rows, lambda s: s["panel"])):
        panel, span, shots = scenes[key], spans[key], list(group)
        if span["start"] >= end or span["end"] <= start:
            continue
        allowed = _eligible(panel, assets, world, entities)
        proposals = []
        directions = list(intent.requests(panel, span, entities, labels, allowed, links[i], n))
        if only == "continuity":
            # Recognized holds must not be turned into zooms even in the isolated pass.
            for request in directions:
                if request.get("move") == "hold":
                    proposals.append({**request, "assets": [], "move": "hold"})
            proposals = [
                p
                for p in proposals
                if any(s["start"] <= p["frame"] < s["end"] and s["move"] == "hold" for s in shots)
            ]
        else:
            proposals = directions
        adjustable.update(_scene(panel, shots, assets, allowed, proposals, window, smooth, limits))
        review.extend({"panel": key, **p} for p in proposals)
    if smooth:
        adjustable.difference_update(k for k, moves in limits.items() if not {"push_in", "pull_out"} <= moves)
        continuity.join(rows, assets, lambda r: r["id"] in adjustable, music["fps"])
    edits = list(_changes(board["shots"], rows))
    pending = defaultdict(list)
    for item in source["findings"]:
        if item["code"] == "asset_unverified":
            pending[item["asset"]].append(item["shot"])
    change = {
        "mode": only,
        "window": list(window),
        "hints": digest(hints) if hints is not None else None,
        "edits": edits,
        "cues": review,
        "unverified": dict(pending),
        "before": continuity.counts(board["shots"], assets),
        "after": continuity.counts(rows, assets),
        "remaining": [r for r in continuity.pairs(rows, assets) if r["static"] or r["zoom_jump"]],
    }
    payload = {k: v for k, v in board.items() if k != "digest"}
    child = seal({**payload, "shots": rows, "operation": "refine", "change": change, "parent": board["digest"]})
    report = audit.check(ledger, child)
    require(not report["errors"] and report["unknown"] <= source["unknown"], "変更後の台帳・演出検査に失敗しました")
    return child, report


def refine(ledger, board, out, *, thumbnails=None, **options):
    from .boards import _store

    child, report = prepare(ledger, board, **options)
    result = _store(ledger, child, report, out, thumbnails, patch=changes.delta(board, child), original=board)
    log = child["change"]
    return {
        **result,
        "changed": len(log["edits"]),
        "deferred": sum("defer" in r for r in log["cues"]),
        "before": log["before"],
        "after": log["after"],
    }
