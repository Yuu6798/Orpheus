"""Redistribute a fixed number of shots without crossing hard anchors or accepted takes."""

import heapq

import numpy as np

from ..validate import require

DURATION = 0.65
DISTANCE = 0.22
MIN_FRACTION = 0.42
DENSITY = 0.08
ATTACK = 0.50
PICKUP = 0.75
LINE = 2.5
BAR = 0.90
PAIR = 0.40


def _allocate(intervals, total, explicit):
    """Proportional allocation with a lower bound of one and a per-gap cap."""
    minimum = len(intervals)
    maximum = sum(gap["cap"] for gap in intervals)
    if explicit:
        require(
            minimum <= total <= maximum,
            f"必須の場面境界・採用カット・保護範囲と両立する shot_count は {minimum}〜{maximum} です",
        )
    total = min(maximum, max(minimum, total))
    slots = [1] * minimum
    heap = [(-gap["weight"] / 1.5, i) for i, gap in enumerate(intervals) if gap["cap"] > 1]
    heapq.heapify(heap)
    for _ in range(total - minimum):
        _, i = heapq.heappop(heap)
        slots[i] += 1
        if slots[i] < intervals[i]["cap"]:
            heapq.heappush(heap, (-intervals[i]["weight"] / (slots[i] + 0.5), i))
    return slots


def _score(rhythm, lyric_cuts=True):
    x = rhythm.metre
    result = (
        0.38 * x.pulse
        + 0.26 * x.harmony
        + 0.28 * x.tone
        + 0.12 * x.phrase
        + 0.20 * x.beat
        + BAR * x.bar
        + PAIR * x.pair
        + ATTACK * x.high
        + PICKUP * x.pickup
    )
    for f, v in rhythm.local.items():
        result[f] += 0.18 * v
    result *= rhythm.style["music"]
    if lyric_cuts:
        result[sorted(rhythm.lines)] += LINE
    return result


def _place(a, b, count, score, spacing):
    """Jointly choose ordered positions in the open interval (a,b)."""
    avg = (b - a) / count
    prev = np.array([a])
    best = np.zeros(1)
    paths = []
    for i in range(1, count + 1):
        goal = a + i * avg
        if i == count:
            now, cost = np.array([b]), 0.0
        else:
            start = max(a + i * spacing, round(goal - 0.94 * avg))
            end = min(b - (count - i) * spacing, round(goal + 0.94 * avg))
            options = np.arange(start, end + 1)
            value = score[options] - DISTANCE * ((options - goal) / avg) ** 2
            peaks = np.flatnonzero((value >= np.roll(value, 1)) & (value > np.roll(value, -1)))
            best_peaks = peaks[np.argsort(-value[peaks], kind="stable")[:18]]
            # Neither pruning nor tied scores can remove the uniform feasible path.
            ids = np.unique(np.r_[best_peaks, np.argmin(abs(options - goal)), 0, len(options) - 1])
            now, cost = options[ids], -value[ids]
        duration = now[:, None] - prev
        loss = best[None, :] + DURATION * ((duration - avg) / avg) ** 2
        loss[duration < spacing] = np.inf
        paths.append((now, loss.argmin(axis=1)))
        best = loss.min(axis=1) + cost
        prev = now
    index = 0
    result = []
    for times, back in reversed(paths):
        result.append(int(times[index]))
        index = back[index]
    return [a, *reversed(result)]


def _rank(rhythm, panel, positions, spacing, score, advice):
    """Use disjoint windows so any set of accepted offers preserves every minimum gap."""
    a, b = positions[0], positions[-1]
    avg = (b - a) / (len(positions) - 1)
    radius = rhythm.fps // 4
    for i, native in enumerate(positions[1:-1], 1):
        left, right = positions[i - 1], positions[i + 1]
        goal = a + i * avg
        target = round(goal)
        lo = native - min(radius, (native - left - spacing) // 2)
        hi = native + min(radius, (right - native - spacing) // 2)
        window = range(lo, hi + 1)

        def value(f, left=left, right=right, goal=goal):
            pair = ((f - left - avg) / avg) ** 2 + ((right - f - avg) / avg) ** 2
            displacement = ((f - goal) / avg) ** 2
            return float(score[f]) - DURATION * pair - DISTANCE * displacement, -abs(f - goal), -f

        winner = max(window, key=value)
        # The bound is measured from the actual solo decision, including the
        # final local refinement. The adapter can only re-rank inside this window.
        yield rhythm.assist(panel, target, winner, window, value, advice), target


def subdivide(data, rhythm, spans, points, fixed, keep, total, advice):
    intervals = []
    i = 0
    for left, right in zip(points[:-1], points[1:], strict=True):
        if left == spans[i]["end"]:
            i += 1
        size = right - left
        protected = (left, right) in fixed or left in keep
        factor = 1.0
        panel = data["panels"][i]
        if data.get("importance_mode") == "accent" and "weight" not in panel:
            factor += DENSITY * (panel.get("importance", 3) - 3)
        intervals.append(
            {
                "a": left,
                "b": right,
                "panel": panel["id"],
                "cap": 1 if protected else max(1, size // 2),
                "weight": size * factor,
            }
        )
    slots = _allocate(intervals, total, "shot_count" in data)
    score = _score(rhythm, data.get("lyric_cuts", True))
    targets = {}
    for row, count in zip(intervals, slots, strict=True):
        if count <= 1:
            continue
        a, b = row["a"], row["b"]
        spacing = max(2, int((b - a) / count * MIN_FRACTION))
        times = _place(a, b, count, score, spacing)
        targets.update(_rank(rhythm, row["panel"], times, spacing, score, advice))
    require(len(targets) + len(intervals) == sum(slots), "カット数の割当を検証できませんでした")
    return targets
