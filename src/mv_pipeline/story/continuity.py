"""Local, ordered retakes. Preserve time, identity, state, and user instructions."""

from itertools import groupby, pairwise


def protected(shot, window):
    return (
        shot["status"] != "proposed"
        or not shot["asset"]
        or shot.get("note")
        or shot.get("take")
        or shot["anchors"]
        or shot["ranges"]
        or "manual" in (shot.get("camera_reason"), shot.get("direction_basis"), shot.get("effect_reason"))
        or shot["start"] < window[0]
        or shot["end"] > window[1]
    )


def _same_state(a, b):
    return (
        a["verified"]
        and b["verified"]
        and set(a["subjects"]) == set(b["subjects"])
        and a.get("features", {}) == b.get("features", {})
        and a.get("depictions", []) == b.get("depictions", [])
    )


def _boundary(a, b):
    return (a["move"] == b["move"] == "hold", (a["move"] == "push_in") != (b["move"] == "pull_out"))


def _repeat(left, right):
    # Two shots of one clip show different frames. Only a still picture is seen twice.
    return left["sha256"] == right["sha256"] and left.get("kind") != "clip"


def pairs(rows, assets):
    """A different filename for the same image does not solve a repeat."""
    for a, b in pairwise(rows):
        if a["asset"] and b["asset"] and _repeat(assets[a["asset"]], assets[b["asset"]]):
            static, jump = _boundary(a, b)
            yield {"left": a["id"], "right": b["id"], "frame": b["start"], "static": static, "zoom_jump": jump}


def counts(rows, assets):
    same = list(pairs(rows, assets))
    return {
        "repeats": len(same),
        "static": sum(r["static"] for r in same),
        "zoom_jumps": sum(r["zoom_jump"] for r in same),
    }


def align(rows, order, assets, targets, available, *, continuity):
    """Minimize repeats, then edits and displacement. Only move near a collision.

    An explicit reveal can displace its old lead-in. Within that transition use
    the new state only for displaced shots of the same subject. Never jump back
    over a pin. An infeasible panel returns no plan.
    """
    rank = {key: i for i, key in enumerate(order)}
    original = [r["asset"] for r in rows]
    if not all(k in rank for k in original):
        return None
    pinned = {i: rank[key] for i, key in targets.items()}
    lo, hi = [0] * len(rows), [len(order) - 1] * len(rows)
    for i in range(len(rows)):
        lo[i] = pinned.get(i, lo[i - 1] if i else 0)
    for i in reversed(range(len(rows))):
        hi[i] = pinned.get(i, hi[i + 1] if i + 1 < len(rows) else len(order) - 1)
    collisions = set()
    for i, (left, right) in enumerate(pairwise(original)):
        if _repeat(assets[left], assets[right]):
            collisions.update((i, i + 1))
    near = {j for i in collisions for j in (i - 1, i, i + 1)}
    moved = {i for i in pinned if rank[original[i]] != pinned[i]}
    # Keep only the cheapest ordered path ending at each candidate.
    table = {-1: ((0, 0, 0), None)}
    links = []
    for i, source in enumerate(original):
        old = rank[source]
        centre = min(max(old, lo[i]), hi[i])
        if i in pinned:
            choices = [pinned[i]]
        elif not available(i, source):
            choices = [old]
        elif centre != old or (i in near and continuity) or any(abs(i - n) <= 3 for n in moved):
            ref = assets[order[centre]]
            if centre != old and set(assets[source]["subjects"]) != set(ref["subjects"]):
                return None
            choices = [
                j
                for j in range(max(lo[i], centre - 3), min(hi[i], centre + 3) + 1)
                if j == old or (_same_state(ref, assets[order[j]]) and available(i, order[j]))
            ]
        else:
            choices = [old]
        new = {}
        for j in choices:
            values = []
            for prev, (cost, _) in table.items():
                if prev > j:
                    continue
                same = prev >= 0 and _repeat(assets[order[prev]], assets[order[j]])
                values.append(((cost[0] + same, cost[1] + (old != j), cost[2] + abs(j - old)), prev))
            if values:
                new[j] = min(values)
        if not new:
            return None
        links.append(new)
        table = new
    last = min(table, key=lambda key: table[key][0])
    result = []
    for step in reversed(links):
        result.append(order[last])
        last = step[last][1]
    return result[::-1]


def _motion(group, mutable, fps):
    """A single pull at the head or push at the tail can join a held centre.

    A long middle hold stays visible for review. No ping-pong or scale resets.
    """
    if any(r["move"] not in ("push_in", "pull_out", "hold") for r in group):
        return
    old = [r["move"] for r in group]
    n = len(group)

    def options():
        yield old
        yield ["pull_out"] + ["hold"] * (n - 1)
        yield ["hold"] * (n - 1) + ["push_in"]
        if n >= 3:
            yield ["pull_out"] + ["hold"] * (n - 2) + ["push_in"]

    def score(moves):
        gaps = list(pairwise(moves))
        jumps = sum((a == "push_in") != (b == "pull_out") for a, b in gaps)
        static = sum(a == b == "hold" for a, b in gaps)
        edits = sum(a != b for a, b in zip(moves, old))
        # Tie-break with the existing energy slope instead of oscillating by shot number.
        support = sum(
            r.get("level_change", 0) * (1 if m == "push_in" else -1 if m == "pull_out" else 0)
            for r, m in zip(group, moves)
        )
        return static, jumps, edits, -support

    before = score(old)
    candidates = []
    for moves in options():
        value = score(moves)
        if value[0] > before[0] or value[1] > before[1]:
            continue
        if all(
            m == r["move"] or (mutable(r) and r["end"] - r["start"] >= max(2, fps)) for r, m in zip(group, moves)
        ):
            candidates.append(moves)
    for row, move in zip(group, min(candidates, key=score)):
        if row["move"] != move:
            row.update(move=move, direction_basis="continuity", camera_reason="join_scale")


def join(rows, assets, mutable, fps):
    for _, items in groupby(rows, lambda s: assets[s["asset"]]["sha256"] if s["asset"] else None):
        group = list(items)
        if len(group) > 1 and group[0]["asset"]:
            _motion(group, mutable, fps)
