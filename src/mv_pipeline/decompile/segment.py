"""CFR cut and anchor selection. Frame indices and ranges are zero-based and inclusive."""

import math

import cv2
import numpy as np

from ..inspection import cut_context
from ..validate import require
from .stage_recipe import border


def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _hist(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])


def metrics(frames):
    hist = _hist(frames[0])
    gray = _gray(frames[0])
    scores = np.zeros(len(frames))
    energy = np.zeros(len(frames))
    translations = np.zeros((len(frames), 2))
    for i in range(1, len(frames)):
        h, y = _hist(frames[i]), _gray(frames[i])
        diff = 1.0 - cv2.compareHist(hist, h, cv2.HISTCMP_CORREL)
        scores[i] = 0.6 * min(1.0, max(0.0, diff)) + 0.4 * float(cv2.absdiff(gray, y).mean()) / 255
        # Motion is used to locate holds, not as a per-frame joint trajectory.
        if not np.array_equal(gray, y):
            flow = cv2.calcOpticalFlowFarneback(gray, y, None, 0.5, 3, 13, 3, 5, 1.2, 0)
            centre = flow[len(y) // 6 : len(y) - len(y) // 6, y.shape[1] // 5 : y.shape[1] - y.shape[1] // 5]
            translations[i] = np.median(centre.reshape(-1, 2), axis=0)
            energy[i] = np.mean(np.hypot(centre[..., 0], centre[..., 1]), dtype=np.float64)
        hist, gray = h, y
    return scores, energy, translations


def _flashes(thumbs, scores, steps):
    """Pair the entry and exit of a one- or two-frame pulse before spacing cuts."""
    frames = []
    blocked = set()
    for i in range(1, len(scores) - 1):
        if i in blocked or max(scores[i], steps[i]) < 0.20:
            continue
        for j in range(i + 1, min(i + 3, len(scores))):
            impact = min(max(scores[i], steps[i]), max(scores[j], steps[j]))
            if impact < 0.20:
                continue
            # Use colour as well as structure: two perfectly flat but different
            # backgrounds are not the same image on either side of a flash.
            a, b = i - 1, j
            gap = float(thumbs.distance(a, b)[0])
            color = float(np.abs(thumbs.mean[a] - thumbs.mean[b]).mean())
            wider = float(thumbs.distance(max(0, i - 2), min(len(scores) - 1, i + 2))[0])
            if gap > min(0.32, impact * 0.45) or color > 0.115 or (wider > 0.42 and gap > 0.055):
                continue
            peak = i + int(np.argmax(thumbs.mean[i:j].mean(axis=1)))
            frames.append({"kind": "impact_flash", "frame": peak, "frame_range": [i, j - 1]})
            blocked.update(range(i, j + 1))
            break
    return frames, blocked


def _sweeps(frames, scores, steps, candidates):
    """Find a graphic wipe that spreads over several frames; ignore isolated actor motion."""
    if len(frames) < 8:
        return set()
    mask = border(frames[0].shape[:2])
    colors = []
    for rgb in frames:
        r, g, b = (rgb[mask].astype(np.int32) // 56).T
        colors.append(np.bincount(25 * r + 5 * g + b, minlength=125))
    h = np.asarray(colors) / mask.sum()
    edge = np.r_[0.0, np.abs(np.diff(h, axis=0)).sum(axis=1) / 2]
    slope = np.abs(h[7:] - h[:-7]).sum(axis=1) / 2
    found = set()
    for k in np.argsort(-slope, kind="stable"):
        if slope[k] < 0.38:
            break
        mid = int(k) + 4
        if any(i in candidates or i in found for i in range(mid - 4, mid + 5)):
            continue
        weights = edge[mid - 3 : mid + 4]
        p = int(np.argmax(weights)) + mid - 3
        if edge[p] >= 0.19 and steps[p] > 0.33 and scores[p] > 0.08:
            found.add(p)
        elif edge[p] < 0.19 and steps[mid] > 0.05 and np.count_nonzero(weights > 0.04) >= 4:
            found.add(mid)
    return found


def cuts(frames, fps, scores):
    thumbs = cut_context.Thumbs([cut_context.thumbnail(x) for x in frames])
    transitions, steps = cut_context.hard_cuts(thumbs, fps)
    candidates = {i for i, _, _, _ in transitions if scores[i] >= 0.075 or steps[i] > 0.40}
    events, blocked = _flashes(thumbs, scores, steps)
    for i in np.flatnonzero(scores >= 0.20):
        i = int(i)
        if steps[i] >= 0.23 and scores[i] >= max(scores[i - 1], scores[min(i + 1, len(scores) - 1)]):
            candidates.add(i)
    candidates.update(_sweeps(frames, scores, steps, candidates | blocked))
    result = []
    for i in sorted(candidates - blocked):
        # A fade reaching a black or white end frame isn't a new scene.
        if i < 3 and np.all(thumbs.spread[:i] < 0.02) and scores[i] < 0.20:
            continue
        if np.all(thumbs.spread[i:] < 0.02) and scores[i] < 0.20:
            continue
        if 1 < i < len(scores) - 2 and min(thumbs.spread[i - 1], thumbs.spread[i]) > 0.02:
            gap = thumbs.distance(i - 2, i + 2)[0]
            if (
                gap < 0.10
                and steps[i] > 0.35
                and float(np.abs(thumbs.mean[i - 2] - thumbs.mean[i + 2]).mean()) < 0.08
            ):
                continue
        result.append(i)
    return [0, *result], events


def ranges(starts, count):
    require(
        isinstance(starts, list)
        and starts
        and all(type(f) is int for f in starts)
        and starts[0] == 0
        and starts == sorted(set(starts))
        and starts[-1] < count,
        "ショット始点には 0 から始まる昇順のコマ番号を指定してください",
    )
    return [(a, b - 1) for a, b in zip(starts, [*starts[1:], count], strict=True)]


def keys(start, end, energy, beats, fps, events):
    """1–3 appointments, excluding flash frames where possible. Never cross a shot."""
    excluded = {k for e in events for k in range(e["frame_range"][0], e["frame_range"][1] + 1)}
    if end - start < 3:
        options = [k for k in range(start, end + 1) if k not in excluded]
        return [min(options, key=lambda k: abs(2 * k - start - end)) if options else start]
    choices = [k for k in range(start + 1, end) if k not in excluded]
    if not choices:
        return [start]
    first, last = choices[0], choices[-1]
    stops = [
        k for k in choices if first + 1 < k < last - 1 and energy[k] <= energy[k - 1] and energy[k] <= energy[k + 1]
    ]
    wanted = [first, last]
    if stops:

        def rank(i):
            separation = min((abs(t - i / fps) for t in beats), default=math.inf)
            return separation > 1.5 / fps, energy[i], separation, abs(2 * i - start - end), i

        wanted.append(min(stops, key=rank))
    return sorted(set(wanted))
