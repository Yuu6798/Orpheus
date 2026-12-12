"""Choose one displacement per phrase, in output pixels. Rectangles are half-open."""
import math
from collections import defaultdict

from .gate.overlay_text import ROLES, _pixel_rect, frame_boxes


def protected_boxes(faces, size, frames, fps):
    """Share gate's frame boundaries, roles and pixel rounding."""
    if not isinstance(faces, list):
        raise ValueError("--avoid-faces expects the faces.json array from mv gate faces")
    for i, face in enumerate(faces):
        if not isinstance(face, dict) or face.get("role", "main") not in ROLES:
            raise ValueError(f"faces[{i}]: invalid face or role")
        start, end = face.get("start"), face.get("end")
        box = face.get("box")
        if not (isinstance(box, list) and len(box) == 4
                and all(type(v) in (float, int) for v in [start, end, *box])
                and 0 <= start < end <= 1e12 and math.isfinite(end * fps)
                and 0 <= box[0] <= box[2] <= 1 and 0 <= box[1] <= box[3] <= 1):
            raise ValueError(f"faces[{i}]: expected increasing seconds and a normalized box")
    protected = defaultdict(list)
    for frame, entries in frame_boxes(faces, 0, frames, fps, ROLES).items():
        for face in entries:
            x0, y0, x1, y1 = face["box"]
            if x0 < x1 and y0 < y1:
                protected[frame].append(_pixel_rect(face["box"], *size))
    return protected


def _order(dx, dy):
    return dx * dx + dy * dy, abs(dx), dy, dx


def _nearest(bounds, forbidden, parity):
    """Nearest integer point outside the forbidden rectangles, or None.

    Sweep vertical event boundaries. Between any two, the permitted x values
    are constant, so only the y nearest zero can improve the answer.
    """
    import numpy as np

    left, top, right, bottom = bounds
    px, py = parity
    if right <= left or bottom <= top:
        return None
    events = defaultdict(list)
    events[top] = []
    events[bottom] = []
    for x0, y0, x1, y1 in forbidden:
        a, b = max(left, x0) - left, min(right, x1) - left
        begin, end = max(top, y0), min(bottom, y1)
        if a < b and begin < end:
            events[begin].append((a, b, 1))
            events[end].append((a, b, -1))
    change = np.zeros(right - left + 1, dtype=np.int64)
    best = None
    edges = sorted(events)
    for start, end in zip(edges, edges[1:]):
        for a, b, sign in events[start]:
            change[a] += sign
            change[b] -= sign
        if py is not None:
            start += (py - start) % 2
            end -= (end - 1 - py) % 2
            if start >= end:
                continue
        # For an odd y, prefer -1 over +1 at equal distance.
        dy = min(max(start, -1 if py == 1 else 0), end - 1)
        if best and dy * dy > best[0]:
            continue
        xs = np.flatnonzero(change[:-1].cumsum() == 0)
        if px is not None:
            xs = xs[xs % 2 == (px - left) % 2]
        if xs.size:
            # left can be outside the frame. Use Python integers for squared distances.
            pos = xs.searchsorted(-left)
            for i in (pos - 1, pos):
                if 0 <= i < len(xs):
                    dx = left + int(xs[i])
                    key = _order(dx, dy)
                    if best is None or key < best:
                        best = key
    return None if best is None else (best[3], best[2])


def displacement(ink, protected, size, padding, *, parity=(None, None)):
    """A fixed shift must fit the canvas and avoid every active box throughout the phrase."""
    if not ink:
        return 0, 0
    w, h = size
    left = padding - min(box[0] for box in ink.values())
    top = padding - min(box[1] for box in ink.values())
    right = w - padding - max(box[2] for box in ink.values()) + 1
    bottom = h - padding - max(box[3] for box in ink.values()) + 1
    forbidden = set()
    for frame, (x0, y0, x1, y1) in ink.items():
        for a, b, c, d in protected.get(frame, ()):
            # Touching edges are fine at padding 0. One pixel inside is not.
            forbidden.add((a - x1 - padding + 1, b - y1 - padding + 1,
                           c - x0 + padding, d - y0 + padding))
    return _nearest((left, top, right, bottom), forbidden, parity)


def rounded_displacement(even, odd, protected, size, padding):
    """Half-pixel ties depend on the parity of the shift, independently on each axis."""
    if even == odd:
        return displacement(even, protected, size, padding)
    candidates = []
    for px, py in ((0, 0), (0, 1), (1, 0), (1, 1)):
        xs, ys = (odd if px else even), (odd if py else even)
        ink = {t: (xs[t][0], ys[t][1], xs[t][2], ys[t][3]) for t in even}
        shift = displacement(ink, protected, size, padding, parity=(px, py))
        if shift == (0, 0):
            return shift
        if shift is not None:
            candidates.append(shift)
    return min(candidates, key=lambda p: _order(*p), default=None)
