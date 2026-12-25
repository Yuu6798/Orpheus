"""Section curves. Back is a signed forward coordinate, not a radius."""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


class Sections:
    def __init__(self, rows):
        a = np.asarray(rows, float)
        if a.ndim != 2 or len(a) < 2 or not 4 <= a.shape[1] <= 6 or not np.isfinite(a).all():
            raise ValueError("sections require >=2 rows of (row,half,front,back[,cheek[,center_x]])")
        if (np.diff(a[:, 0]) <= 0).any() or (a[:, 1] <= 0).any() or (a[:, 2] <= a[:, 3]).any():
            raise ValueError("sections require increasing row, positive half-width and front > back")
        if a.shape[1] == 4:
            a = np.column_stack((a, a[:, 2]))
        if a.shape[1] == 5:
            a = np.column_stack((a, np.zeros(len(a))))
        self.data = a
        self.start, self.end = a[0, 0], a[-1, 0]
        self._pchip = PchipInterpolator(a[:, 0], a[:, 1:], extrapolate=False)

    @classmethod
    def csv(cls, path: Path):
        return cls(np.loadtxt(path, delimiter=",", ndmin=2))

    def __call__(self, row):
        values = self._pchip(np.clip(row, self.start, self.end))
        half, front, back, cheek, cx = np.moveaxis(values, -1, 0)
        if (front <= back).any() or (cheek <= back).any():
            raise ValueError("interpolated section crosses its back")
        return half, front, back, cheek, cx

    def surface(self, across, row):
        half, front, back, cheek, cx = self(row)
        u = (np.asarray(across) - cx) / half
        depth = np.sqrt(np.maximum(0, 1 - u * u))
        return (cheek + back + (cheek - back) * depth) / 2 + (front - cheek) * depth**20


def measured_rows(reading, start, end, span=0):
    """Rows measured outside: body.views.front holds row and spans, body.views.left holds row, left and right."""
    views = reading["body"]["views"]
    left = views["left"]
    table = []
    for r, spans in zip(views["front"]["row"], views["front"]["spans"], strict=True):
        if start <= r <= end and -len(spans) <= span < len(spans):
            lo, hi = spans[span]
            front, back = [-np.interp(r, left["row"], left[s]) for s in ("left", "right")]
            if hi > lo and front > back:
                table.append([r, (hi - lo) / 2, front, back, front, (hi + lo) / 2])
    return Sections(table)
