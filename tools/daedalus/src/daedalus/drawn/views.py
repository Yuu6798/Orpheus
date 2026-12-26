"""Where the pixels of every view lie on the table: (across, row) in front and behind, (back, row) from the side."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .heads import Pose
from .lines import look

A = np.array


class Front:
    axes, sign = (0, 2), 1

    def __init__(self, r):
        f = r["front"]
        self.pose = Pose(A(f["origin"]), f["scale"], f["roll"])
        self.scale = f["scale"]

    def table(self, p):
        return self.pose(p)

    def picture(self, q):
        return self.pose.back(q)


class Side:
    """The left side of the head: it looks to the left of the picture."""

    axes, sign = (1, 2), 1

    def __init__(self, r):
        s = r["side"]
        self.zero, self.scale = s["zero"], s["k"]
        m = A(s["marks"], float)
        self.row_of = (
            PchipInterpolator(m[:, 0], m[:, 1], extrapolate=True)
            if len(m) > 2
            else (lambda y: m[0, 1] + (np.asarray(y, float) - m[0, 0]) * s["k"])
        )
        ys = np.arange(m[0, 0] - 600, m[-1, 0] + 1800, 2.0)
        self.ys, self.rows = ys, self._rows(ys, m, s["k"])

    def _rows(self, y, m, k):
        # Outside the marks the drawing goes on at its own scale
        r = self.row_of(np.clip(y, m[0, 0], m[-1, 0]))
        return r + np.minimum(y - m[0, 0], 0) * k + np.maximum(y - m[-1, 0], 0) * k

    def table(self, p):
        p = np.asarray(p, float)
        return np.column_stack([(p[:, 0] - self.zero) * self.scale, np.interp(p[:, 1], self.ys, self.rows)])

    def picture(self, q):
        q = np.asarray(q, float)
        return np.column_stack([q[:, 0] / self.scale + self.zero, np.interp(q[:, 1], self.rows, self.ys)])


class Rear:
    """The back view. Nothing of the face shows there: its hair is laid over the outline of the front view."""

    axes, sign = (0, 2), -1

    def __init__(self, origin, scale):
        self.origin, self.scale = A(origin, float), scale

    def table(self, p):
        return (np.asarray(p, float) - self.origin) * self.scale * [-1, 1]

    def picture(self, q):
        return np.asarray(q, float) * [-1, 1] / self.scale + self.origin

    @classmethod
    def fit(cls, a, rows, half):
        """a: alpha of the back view. rows, half: half the width of the hair on the table, from the front."""
        y = np.flatnonzero((a > 0.5).any(1))
        lo, hi = np.array([[np.flatnonzero(a[i] > 0.5)[[0, -1]]] for i in y]).reshape(-1, 2).T
        mid, wide = 0.5 * (lo + hi), opened(0.5 * (hi - lo).astype(float), max(3, len(y) // 40))
        best = None
        for s in np.geomspace(0.12, 0.8, 90):
            for top in np.arange(rows[0] - 6, rows[0] + 7, 2.0):
                r = top + (y - y[0]) * s
                m = (r > rows[0] + 8) & (r < min(rows[-1], 330))
                if m.sum() < 20:
                    continue
                e = np.abs(wide[m] * s - np.interp(r[m], rows, half)).mean() + 0.02 * abs(top - rows[0])
                if best is None or e < best[0]:
                    best = (e, s, top, np.median(mid[m]))
        if best is None:
            raise ValueError("the layer rear.hair does not fit the outline of the hair in the front view")
        _, s, top, c = best
        return cls((c, y[0] - top / s), s)


def opened(v, w):
    """Without the narrow tips that stick out: the smallest value nearby, then the largest of those."""
    return maximum_filter1d(minimum_filter1d(v, 2 * w + 1, mode="nearest"), 2 * w + 1, mode="nearest")


def spans(view, a, rows, lo=-330, hi=330, step=1.0):
    """The first and last place of a mask along every table row, nan where there is nothing."""
    x = np.arange(lo, hi, step)
    X, Y = np.meshgrid(x, rows)
    p = view.picture(np.column_stack([X.ravel(), Y.ravel()]))
    v = look(np.pad(a, 1), p[:, 0] + 1, p[:, 1] + 1).reshape(X.shape) > 0.5
    some = v.any(1)
    first = np.where(some, x[np.argmax(v, 1)], np.nan)
    last = np.where(some, x[len(x) - 1 - np.argmax(v[:, ::-1], 1)], np.nan)
    return first, last, v
