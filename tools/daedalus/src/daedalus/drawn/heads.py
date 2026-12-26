"""A head without hair as it is drawn: outline, jaw, chin, ears and neck from the front, the profile from the side."""

import numpy as np
from PIL import Image
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import binary_opening, distance_transform_edt, gaussian_filter, gaussian_filter1d, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .combing import Hair
from .lines import F, bends, contours, disc, even, lab, peaks, pixels, smooth

UP, DOWN = 40.0, 440.0  # the rows of the crown of the bald head and of the chin on the table


def find(small, big, scales):
    """Where a drawing lies inside another one: (score, scale, x, y) of its upper left corner. Both are ink maps."""
    H, W = big.shape
    best = (-1.0, 1.0, 0.0, 0.0)
    size = [next_fast_len(2 * n) for n in (H, W)]
    fb, f2 = rfft2(big, size), rfft2(big**2, size)
    for s in scales:
        h, w = max(3, round(small.shape[0] * s)), max(3, round(small.shape[1] * s))
        if h > 1.5 * H or w > 1.5 * W:
            continue
        t = np.asarray(
            Image.fromarray(small.astype(F), "F").resize(
                (w, h), Image.Resampling.BOX if s < 1 else Image.Resampling.BILINEAR
            )
        )
        on = (gaussian_filter(t, 2.0) > 0.02).astype(F)
        ft, fo = np.conj(rfft2(t, size)), np.conj(rfft2(on, size))
        top = irfft2(fb * ft, size)
        under = np.sqrt(np.maximum(irfft2(f2 * fo, size), 1e-6) * float((t**2).sum()))
        score = top / np.maximum(under, 0.15 * float((t**2).sum()))
        i, j = np.unravel_index(np.argmax(score), score.shape)
        if score[i, j] > best[0]:
            best = (
                float(score[i, j]),
                float(s),
                float(j if j < W else j - size[1]),
                float(i if i < H else i - size[0]),
            )
    return best


def thread(hair, *points, thrift=0.04, k=2):
    """The drawn line that joins two or more points: the way between them that stays on ink the longest."""
    on = np.clip(hair.line / hair.strong, 0, 1)
    on = np.where(hair.cover > 0.5, on, 0)
    h, w = (n // k for n in on.shape)
    on = on[: h * k, : w * k].reshape(h, k, w, k).max((1, 3))
    cost = 1 / (thrift + on)
    n = np.arange(h * w).reshape(h, w)
    i, j, c = [], [], []
    for dy, dx, d in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 2**0.5), (1, -1, 2**0.5)):
        p = n[: h - dy, max(-dx, 0) : w - max(dx, 0)]
        q = n[dy:, max(dx, 0) : w + min(dx, 0)]
        i.append(p.ravel()), j.append(q.ravel()), c.append(0.5 * d * (cost.ravel()[p] + cost.ravel()[q]).ravel())
    g = csr_matrix((np.concatenate(c), (np.concatenate(i), np.concatenate(j))), shape=(h * w, h * w))
    out = []
    for a, b in zip(points[:-1], points[1:], strict=True):
        s, e = (int(np.clip(v[1] / k, 0, h - 1)) * w + int(np.clip(v[0] / k, 0, w - 1)) for v in (a, b))
        _, came = dijkstra(g, directed=False, indices=s, return_predecessors=True)
        way = [e]
        while way[-1] != s:
            way.append(int(came[way[-1]]))
        way = np.array(way[::-1])
        out.append(np.column_stack([way % w, way // w]) * float(k) + 0.5 * k)
    return smooth(np.vstack(out), 2.5)


class Pose:
    """A picture's own upright frame: pixel -> (across, row) of the table. Turned, scaled and moved, never bent."""

    def __init__(self, origin, scale, roll=0.0):
        self.origin, self.scale = np.asarray(origin, float), float(scale)
        c, s = np.cos(roll), np.sin(roll)
        self.roll, self.m = float(roll), np.array([[c, s], [-s, c]])

    def __call__(self, p):
        return (np.asarray(p, float) - self.origin) @ self.m.T * self.scale + [0, UP]

    def back(self, q):
        return (np.asarray(q, float) - [0, UP]) / self.scale @ self.m + self.origin


class FrontHead:
    """The bald head from the front. eyes: the ink map of the eye drawing, which sets the head upright."""

    def __init__(self, picture):
        self.rgb, self.a = pixels(picture)
        m = self.a > 0.5
        loops = contours(gaussian_filter(self.a, 1.5))
        p = self.loop = even(loops[0], 3.0, closed=True)
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
            p = self.loop = p[::-1]
        ang, sg, _ = bends(p, spans=(8, 14, 22, 32))
        at = [int(i) for i in peaks(ang, (sg < 0) & (ang < 150), 16)]
        ys, xs = np.nonzero(m[: int(np.nonzero(m)[0].min() + 0.25 * np.ptp(np.nonzero(m)[0]))])
        middle = 0.5 * (xs.min() + xs.max())
        left, right = (
            sorted((i for i in at if (p[i, 0] < middle) == b), key=lambda i: p[i, 1]) for b in (True, False)
        )
        n = min(len(left), len(right))
        if not n:
            raise ValueError("the outline of the head shows no neck: nothing tells where the jaw ends")
        wide = [p[r, 0] - p[q, 0] for q, r in zip(left[:n], right[:n], strict=True)]
        jaw = next(i for i, w in enumerate(wide) if w < 1.12 * min(wide))
        self.pairs = [(left[i], right[i]) for i in range(n)]
        self.jaw, self.ear = self.pairs[jaw], self.pairs[max(jaw - 2, 0) : jaw]
        self.skin = np.median(self.rgb[m & (distance_transform_edt(m) > 0.03 * np.ptp(xs))], 0)
        self.ink = np.clip((lab(self.skin)[0] - lab(gaussian_filter(self.rgb, (1, 1, 0)))[..., 0]) / 60, 0, 1) * m
        self._chin()

    def _chin(self):
        """Follow the line of the jaw from both sides of the neck until the two meet."""
        p = self.loop
        a, b = (p[i] for i in self.jaw)
        w = b[0] - a[0]
        box = [
            int(v)
            for v in (a[0] - 0.35 * w, min(a[1], b[1]) - 0.5 * w, b[0] + 0.35 * w, max(a[1], b[1]) + 0.95 * w)
        ]
        box = [max(box[0], 0), max(box[1], 0), min(box[2], self.a.shape[1]), min(box[3], self.a.shape[0])]
        cut = np.dstack([self.rgb, self.a])[box[1] : box[3], box[0] : box[2]]
        h = Hair(Image.fromarray((cut * 255).astype(np.uint8), "RGBA"), wide=700)
        self.under = h.out(thread(h, *(h.into(q - box[:2]) for q in (a, b)))) + box[:2]
        s = gaussian_filter1d(self.under, 3.0, axis=0, mode="nearest")
        self.chin = s[np.argmax(s[:, 1])]

    def upright(self, eyes=None):
        """Set the frame: crown and chin on their rows, the features level."""
        p = self.loop
        tilt = [np.arctan2(p[b, 1] - p[a, 1], p[b, 0] - p[a, 0]) for a, b in [*self.ear, self.jaw]]
        self.tilts = [float(np.degrees(t)) for t in tilt]
        roll = float(np.median(tilt)) if eyes is None else float(np.arctan2(*(np.subtract(eyes[1], eyes[0])[::-1])))
        q = Pose((0, 0), 1.0, roll)(p)
        top = q[:, 1].min()
        chin = Pose((0, 0), 1.0, roll)(self.chin)[1]
        sides = []
        for y in np.linspace(top + 0.3 * (chin - top), top + 0.62 * (chin - top), 12):  # the middle of the skull
            x = q[np.abs(q[:, 1] - y) < 3, 0]
            sides.append(0.5 * (x.min() + x.max()))
        self.axis = float(np.median(sides))
        pose = Pose((0, 0), 1.0, roll)
        self.pose = Pose(pose.back([self.axis, top]), (DOWN - UP) / (chin - top), roll)
        return self.pose

    def half(self, side):
        """The edge of the face on one side of the picture (-1 left, 1 right) from crown to chin, without the ear."""
        p, k = self.pose(self.loop), 0 if side < 0 else 1
        top = int(np.argmin(p[:, 1]))
        jaw = self.jaw[k]
        n = len(p)
        step = 1 if side > 0 else -1

        def run(i, j):
            m = (j - i) * step % n
            return p[(i + step * np.arange(m + 1)) % n]

        parts = []
        if len(self.ear) == 2:  # behind the ear the edge goes on without a bend
            t, b = self.ear[0][k], self.ear[1][k]
            up, dn = run(top, t), run(b, jaw)
            va, vb = up[-3] - up[-22], dn[min(20, len(dn) - 1)] - dn[2]
            y = np.linspace(up[-3, 1], dn[2, 1], 40)
            f = CubicHermiteSpline(
                [y[0], y[-1]], [up[-3, 0], dn[2, 0]], [va[0] / max(va[1], 1e-6), vb[0] / max(vb[1], 1e-6)]
            )
            parts += [up[:-3], np.column_stack([f(y), y]), dn[2:]]
        else:
            parts.append(run(top, jaw))
        u = self.pose(self.under)
        c = int(np.argmax(gaussian_filter1d(u[:, 1], 3.0, mode="nearest")))
        parts.append(u[: c + 1] if side < 0 else u[c:][::-1])
        e = np.vstack(parts)
        e = e[np.r_[True, np.linalg.norm(np.diff(e, axis=0), axis=1) > 1e-6]]
        return smooth(even(e, 1.5), 2.0)

    def table(self):
        """(row, half width) of the face and how far its middle strays."""
        rows, out = (
            np.r_[
                UP + 0.4,
                UP + 3,
                np.arange(UP + 8, DOWN - 14, 8),
                DOWN - 14,
                DOWN - 9,
                DOWN - 5,
                DOWN - 2,
                DOWN - 0.5,
            ],
            [],
        )
        for s in (-1, 1):
            e = self.half(s)
            y = np.maximum.accumulate(e[:, 1]) + np.arange(len(e)) * 1e-6
            out.append(np.interp(rows, y, e[:, 0]))
        return np.column_stack([rows, 0.5 * (out[1] - out[0]), 0.5 * (out[1] + out[0])])


def marks(ink, inside, level=0.55, away=0.02):
    """Dark drawn parts within a face that do not belong to its outline, the largest first: (area, box, centre)."""
    size = float(inside.sum()) ** 0.5
    on = (gaussian_filter(ink, 0.002 * size) > level) & (distance_transform_edt(inside) > away * size)
    name, k = label(on)
    out = []
    for i in range(1, k + 1):
        ys, xs = np.nonzero(name == i)
        out.append(
            (
                len(xs),
                (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                (float(xs.mean()), float(ys.mean())),
            )
        )
    return sorted(out, reverse=True)


class SideHead:
    """The bald head from its left side: it looks to the left of the picture."""

    def __init__(self, picture):
        self.rgb, a = pixels(picture)
        size = float((a > 0.5).sum()) ** 0.5
        self.a = binary_opening(a > 0.5, disc(max(2, round(0.0075 * size)))).astype(F)  # without the lashes
        m = self.a > 0.5
        self.skin = np.median(self.rgb[m & (distance_transform_edt(m) > 0.05 * size)], 0)
        self.ink = np.clip((lab(self.skin)[0] - lab(gaussian_filter(self.rgb, (1, 1, 0)))[..., 0]) / 60, 0, 1) * m
        p = self.loop = even(contours(gaussian_filter(self.a, 1.5))[0], 3.0, closed=True)
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) > 0:
            p = self.loop = p[::-1]  # from the crown over the face down to the neck
        self.loop = p = np.roll(p, -int(np.argmin(p[:, 1])), axis=0)
        ang, sg, _ = bends(p, spans=(8, 14, 22, 32))
        drawn = marks(self.ink, m)
        if not drawn:
            raise ValueError("the head from the side shows no eye")
        self.eye = drawn[0]
        if self.eye[2][0] > 0.5 * (p[:, 0].min() + p[:, 0].max()):
            raise ValueError("the head from the side must look to the left of the picture")
        i = np.arange(len(p))
        low = (p[:, 1] > self.eye[2][1]) & (i < len(p) // 2)
        self.nose = int(np.flatnonzero(low)[np.argmin(p[low, 0])])
        # This loop runs the other way round, so a notch has the other sign
        cuts = [int(k) for k in peaks(ang, (sg > 0) & (ang < 168), 7) if k < len(p) // 2]
        wide = p[:, 0].max() - p[:, 0].min()
        # The throat, where the line under the chin meets the neck, is the first notch far behind the nose
        behind = p[:, 0] > p[self.nose, 0] + 0.22 * wide
        throat = [k for k in cuts if k > self.nose and ang[k] < 155 and behind[k]]
        if not throat:
            raise ValueError("the head from the side shows no neck: nothing tells where the chin ends")
        self.throat = throat[0]
        self.lips = [k for k in cuts if self.nose < k < self.throat]
        self.bridge = next((k for k in reversed(cuts) if k < self.nose), None)
        k = np.arange(self.lips[-1] if self.lips else self.nose, self.throat + 1)
        self.chin = int(k[np.argmax(p[k, 1])])

    def profile(self):
        """The line of the face from the crown to the chin, in pixels of the picture."""
        return self.loop[: self.chin + 1]
