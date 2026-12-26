"""Eyes, ear and mouth: where the drawings have them, in the frame of the table."""

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
    maximum_filter,
    median_filter,
)

from .heads import DOWN, UP, find
from .lines import F, disc, lab, look, pixels, shrink


class EyeKit:
    """Cut-outs of white, iris, lashes and brows on one canvas. `to(points)` brings its pixels to the table."""

    def __init__(self, white, iris, lash, brow, head):
        self.white, self.iris, self.lash, self.brow = (pixels(p) for p in (white, iris, lash, brow))
        h, w = self.white[1].shape
        # The ink of the cut-outs laid over skin, searched for on the bald head
        c = np.broadcast_to(head.skin, (h, w, 3)).astype(F)
        for rgb, a in (self.white, self.iris, self.lash, self.brow):
            c = c * (1 - a[..., None]) + rgb * a[..., None]
        ink = np.clip((lab(head.skin)[0] - lab(shrink(c, 4))[..., 0]) / 60, 0, 1).astype(F)
        k = 4
        big = shrink(head.ink, k).astype(F)
        m = shrink(head.a, k) > 0.99
        big = big * (distance_transform_edt(m) > 0.02 * m.sum() ** 0.5)
        span = np.ptp(np.nonzero(self.lash[1] > 0.5)[1]) / 4  # the eyes are 0.4 to 0.9 heads apart
        size = np.ptp(np.nonzero(m)[1])
        first = find(ink, big, np.geomspace(0.35, 0.95, 34) * size / span)
        fine = find(ink, big, first[1] * np.linspace(0.97, 1.03, 13))
        self.score, s, x, y = max(first, fine)
        self.k, self.at = s, np.array([x, y]) * k  # head pixel = kit pixel * s + at
        self.eyes, self.shift = [], []
        for side in (-1, 1):  # every eye settles by itself
            c = self.centre(side)
            r = 0.22 * span * 4
            box = [
                max(0, int(c[0] - r)),
                max(0, int(c[1] - 0.8 * r)),
                min(w, int(c[0] + r)),
                min(h, int(c[1] + 0.6 * r)),
            ]
            part = ink[box[1] // 4 : box[3] // 4, box[0] // 4 : box[2] // 4]
            q = self.onto(np.array([box[0], box[1]])) / k
            pad = 10
            a, b = int(max(q[0] - pad, 0)), int(max(q[1] - pad, 0))
            win = big[b : b + int(part.shape[0] * s) + 2 * pad, a : a + int(part.shape[1] * s) + 2 * pad]
            _, _, dx, dy = find(part, win, [s])
            self.shift.append((np.array([a + dx, b + dy]) - q) * k)
        self.eyes = [self.onto(self.centre(s)) + d for s, d in zip((-1, 1), self.shift, strict=True)]

    def onto(self, p):
        return np.asarray(p, float) * self.k + self.at

    def centre(self, side):
        """The middle of one iris in pixels of the kit."""
        m = self.iris[1] > 0.5
        half = m.shape[1] // 2
        ys, xs = np.nonzero(m[:, :half] if side < 0 else m[:, half:])
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        return np.array([0.5 * (x0 + x1) + (half if side > 0 else 0), 0.5 * (y0 + y1)])


def profile_eye(side, iris):
    """(front, back, top, bottom) of the opening of the eye in the pixels of the side drawing, or None.

    side: heads.SideHead. iris: the table of the iris from the front view, whose colours tell it from the lashes.
    The white is less yellow and less red than the skin, whatever the colour of that is.
    """
    x0, y0, x1, y1 = (int(v) for v in side.eye[1])
    wide = x1 - x0
    x0, x1, y0, y1 = max(x0 - wide // 8, 0), x1 + wide // 8, max(y0 - wide // 8, 0), y1 + wide // 4
    c = np.stack([gaussian_filter(side.rgb[y0:y1, x0:x1, i], 1.0) for i in range(3)], -1)
    v, skin = lab(c), lab(side.skin)
    white = (v[..., 2] < skin[2] - 4) & (v[..., 1] < skin[1] + 2.5) & (v[..., 0] > 62)
    known = lab(np.array(iris["ground"], float).reshape(-1, 3) / 255)
    known = known[known[:, 0] > 22]
    near = np.min(np.linalg.norm(v[:, :, None] - known[None, None], axis=-1), axis=2)
    painted = (near < 9) & (np.linalg.norm(v - skin, axis=-1) > 24)
    m = binary_opening(white, disc(max(1, wide // 60)))
    if m.sum() < 0.004 * wide * wide:
        return None
    # The iris lies beside the white, with no more than its dark ring between them
    m = binary_opening(
        binary_fill_holes(m | binary_opening(painted, disc(max(1, wide // 50)))), disc(max(1, wide // 40))
    )
    name, k = label(binary_dilation(m, iterations=max(2, wide // 24)))
    if not k:
        return None
    m &= name == 1 + int(np.argmax(np.bincount(name[m], minlength=k + 1)[1:]))
    high = m.sum(0)
    on = np.flatnonzero(high > 0.22 * high.max())
    rows = np.flatnonzero(m[:, on].any(1))
    return float(x0 + on[0]), float(x0 + on[-1] + 1), float(y0 + rows[0]), float(y0 + rows[-1] + 1)


def ear(side, rows=None, tall=None):
    """The outline of the ear in pixels of the side view: (n,2) points, or None when no ear is drawn.

    The hollow of the ear is the thickest thicket of marks between eye and nape. Rays from its middle to the back
    end at the last dark line they meet; towards the face the ear has no edge of its own. rows: where the front view
    has the ear leave the head and come back to it, in pixels of the side view.
    """
    p = side.loop
    x0, x1 = p[:, 0].min(), p[:, 0].max()
    top, chin = p[0, 1], p[side.chin, 1]
    if rows is None:
        rows = top + 0.57 * (chin - top), top + 0.78 * (chin - top)
    tall = 1.25 * (rows[1] - rows[0]) if tall is None else tall
    box = [
        int(side.eye[1][2] + 0.10 * (x1 - x0)),
        int(rows[0] - 0.45 * tall),
        int(x0 + 0.88 * (x1 - x0)),
        int(rows[1] + 0.25 * tall),
    ]
    k = 2
    cut = shrink(np.dstack([side.rgb, side.a])[box[1] : box[3], box[0] : box[2]], k)
    deep = distance_transform_edt(shrink(side.a, 4) > 0.5) * 4
    yy, xx = np.mgrid[: cut.shape[0], : cut.shape[1]]
    deep = look(deep, (xx * k + box[0]) / 4, (yy * k + box[1]) / 4)
    L = lab(cut[..., :3])[..., 0]
    dark = gaussian_filter(L, 6) - gaussian_filter(L, 0.8)
    on = (dark > 4.0) & (deep > 0.03 * (x1 - x0)) & (yy * k + box[1] < rows[1] + 0.2 * tall)
    thick = gaussian_filter(on.astype(F), 0.09 * tall / k)
    c = np.array(np.unravel_index(np.argmax(thick), thick.shape)[::-1], float)
    ys, xs = np.nonzero(on)
    a, r = np.degrees(np.arctan2(ys - c[1], xs - c[0])), np.hypot(xs - c[0], ys - c[1])
    ang, far = np.arange(-115, 101, 7.5), []
    for q in ang:
        near = (np.abs(a - q) < 5) & (r < (0.80 if abs(q) > 50 else 0.62) * tall / k)
        far.append(np.percentile(r[near], 97) if near.sum() > 2 else np.nan)
    ok = np.isfinite(far)
    if ok.sum() < 8:
        return None
    far = np.interp(ang, ang[ok], np.array(far)[ok])
    # Through a gap in the line a ray runs on to whatever is drawn behind the ear, or it ends at a mark inside it
    usual = median_filter(far, 7, mode="reflect")
    ok = (far < 1.4 * usual) & (far > 0.5 * usual)
    far = gaussian_filter1d(np.interp(ang, ang[ok], far[ok]), 1.0, mode="nearest")
    q = c + np.column_stack([np.cos(np.radians(ang)), np.sin(np.radians(ang))]) * far[:, None]
    f = np.linspace(0, 1, 9)[1:-1, None]  # towards the face: a shallow bow
    bow = q[-1] * (1 - f) + q[0] * f - np.array([0.10 * tall / k, 0]) * np.sin(np.pi * f)
    return np.vstack([q, bow]) * k + box[:2]


def strokes(rgb, k, cut):
    """Where a cut-out of skin, k samples per unit, is darker than what is around it: by how much, and its lines as
    numbers from 1 to n."""
    v = lab(rgb)
    base = gaussian_filter(v, (8 * k, 12 * k, 0))
    d = np.linalg.norm((v - base) * [1.0, 0.6, 0.3], axis=-1) * (v[..., 0] < base[..., 0] + 1)
    return d, *label(maximum_filter(d > cut, 3))


def mouth(front):
    """The row of the line between the lips on the front view, and half its width."""
    pose = front.pose
    k = 2.0  # samples per unit of the table
    x, y = np.meshgrid(np.arange(-48, 48, 1 / k), np.arange(340, 428, 1 / k))
    at = pose.back(np.column_stack([x.ravel(), y.ravel()]))
    c = np.stack([look(front.rgb[..., i], at[:, 0], at[:, 1]).reshape(x.shape) for i in range(3)], -1)
    d, name, n = strokes(c, k, 5.0)
    best = None
    for i in range(1, n + 1):
        ys, xs = np.nonzero((name == i) & (d > 5.0))
        if len(xs) < 20:
            continue
        wide, tall = np.ptp(xs) / k, np.ptp(ys) / k
        middle = abs(x[0, xs].mean())
        score = wide - 2.0 * tall - 0.6 * middle
        if best is None or score > best[0]:
            best = (score, name == i)
    if best is None:
        raise ValueError("no line of a mouth between the rows 340 and 428 of the layer front.head")
    w = d * best[1]
    all_ = w.sum(0)
    row = (w * y).sum(0)[all_ > 0] / all_[all_ > 0]
    row = float(np.median(gaussian_filter1d(row, 2.0, mode="nearest")))
    # A gap may split the line
    on = (d > 5.0) & np.isin(name, [i for i in range(1, n + 1) if abs(np.median(y[name == i]) - row) < 4])
    return row, 0.5 * float(np.ptp(x[on]))


def mouth_corner(side):
    """How far behind the place where the lips meet the line of the mouth ends on the side view, in units of the table.
    None when no line runs there."""
    if not side.lips:
        return None
    k = 2.0
    unit = (side.loop[side.chin, 1] - side.loop[0, 1]) / (DOWN - UP)
    at = side.loop[side.lips[-2 if len(side.lips) > 2 else -1]]
    x, y = np.meshgrid(np.arange(-4, 60, 1 / k), np.arange(-14, 14, 1 / k))
    q = at[0] + x.ravel() * unit, at[1] + y.ravel() * unit
    c = np.stack([look(side.rgb[..., i], *q).reshape(x.shape) for i in range(3)], -1)
    d = strokes(c, k, 12.0)[0] * (look(side.a, *q).reshape(x.shape) > 0.5)
    # Follow it column by column. The outline, which it often touches, turns away from it
    row, out = 0.0, 0.0
    for j in np.flatnonzero(x[0] >= 4):
        near = np.where(np.abs(y[:, j] - row) < (2.5 if out else 6.0), d[:, j], 0)
        i = int(np.argmax(near))
        if near[i] > 12.0:
            row, out = y[i, j], x[0, j]
        elif x[0, j] - max(out, 8.0) > 2:
            break
    return float(out) if 6 < out < 45 else None
