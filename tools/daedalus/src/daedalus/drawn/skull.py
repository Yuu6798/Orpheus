"""A bald head from two outlines: the front view gives the widths, the side view the depths, and formulas the rest."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from ..craft.curves import smoothstep
from ..craft.relief import Relief
from .heads import DOWN, UP
from .lines import even, smooth

GRID = np.r_[
    UP + 0.4,
    UP + 2,
    UP + 5,
    np.arange(UP + 10, DOWN - 14, 5.0),
    DOWN - 14,
    DOWN - 10,
    DOWN - 6.5,
    DOWN - 3.5,
    DOWN - 1.5,
    DOWN - 0.4,
]

MUZZLE = 0.4  # of the depth at which the side view draws the corners of the mouth. A profile makes that line long


def by_row(p, rows):
    """The first number of (value, row) points at the rows asked for, along a line that runs down."""
    y = np.maximum.accumulate(p[:, 1]) + np.arange(len(p)) * 1e-6
    return np.interp(rows, y, p[:, 0])


class Skull:
    """The skin of a head as rings. All numbers are on the table: across, back, row (see heads.UP and heads.DOWN).

    front: heads.FrontHead after upright(). side: heads.SideHead. ear: (front edge, back edge, top, bottom) of the
    ear on the side view, in table units, or None. corner: (away, back, row) of the outer corner of the eye, which
    both views show: it tells how fast the face turns to the side. inner: the same for its inner end: the outline of
    a profile runs over the bridge of the nose and does not show how far back the eyes are set. rows: where that
    begins below the brow, where it is reached, and where the eye ends. lips: half the width of the mouth on the front
    view, and how far behind its middle the side view has its corners.
    """

    def __init__(self, front, side, *, mouth=None, ear=None, corner=None, inner=None, rows=None, lips=None):
        self.front, self.side = front, side
        t = front.table()
        self.rows = GRID
        # Rows of the side view follow landmarks that both drawings show
        p = side.loop
        marks = [(p[0, 1], UP), (p[side.chin, 1], DOWN)]
        if mouth is not None and len(side.lips) >= 2:
            marks.insert(1, (p[side.lips[-2 if len(side.lips) > 2 else -1], 1], mouth))
        self.marks = marks
        self.k = (DOWN - UP) / (p[side.chin, 1] - p[0, 1])
        self.row_of = (
            PchipInterpolator(*np.array(marks, float).T, extrapolate=True)
            if len(marks) > 2
            else (lambda y: UP + (np.asarray(y, float) - p[0, 1]) * self.k)
        )
        line = p[: side.chin + 1]
        forehead = line[(self.row_of(line[:, 1]) > 90) & (self.row_of(line[:, 1]) < 260), 0].min()
        self.zero = 0.5 * (forehead + p[:, 0][p[:, 1] < p[side.nose, 1]].max())  # half way from brow to nape
        self.line = self.to_table(line)
        f = by_row(self.line, GRID)
        back = self.to_table(p[p.shape[0] // 3 :][::-1])
        i = int(np.argmin(back[:, 1]))
        low = np.flatnonzero(back[i:, 1] > 505)
        back = back[: i + (int(low[0]) if len(low) else len(back))]
        self.back_line = smooth(even(back[i:], 2.0), 1.5)
        b = by_row(self.back_line, GRID)
        self.w = np.interp(GRID, t[:, 0], t[:, 1])
        # The nose and the small steps of lips and chin stand out from a smooth line that runs below them
        self.nose = self.to_table(p[side.nose : side.nose + 1])[0]
        top = self.to_table(p[side.bridge : side.bridge + 1])[0] if side.bridge else self.nose - [0, 34]
        low = self.to_table(p[side.lips[0] : side.lips[0] + 1])[0] if side.lips else self.nose + [0, 24]
        self.bridge, self.lip = top, low
        keep = (GRID < top[1] - 2) | (GRID > low[1] + 1)
        base = np.interp(GRID, GRID[keep], f[keep])
        m = (GRID > 200) & (GRID < DOWN - 4)
        soft = gaussian_filter1d(np.interp(np.arange(0, 520), GRID, base), 12.0)
        self.f = np.where(m, np.interp(GRID, np.arange(0, 520), soft), base)
        self.f = np.where(GRID > DOWN - 18, np.maximum(base, self.f), self.f)
        self.out = f - self.f
        self.reach = np.interp(
            GRID,
            [top[1] - 12, top[1], self.nose[1] - 6, self.nose[1] + 6, low[1], low[1] + 14, DOWN - 20, DOWN],
            [6, 4.5, 8.5, 9.5, 13, 20, 24, 30],
        )
        # The place farthest to the side, from the crown down to the ear, then along the line of the jaw to the chin
        crown = 0.5 * (f[0] + b[0])
        if ear is None:
            ear = (30.0, 84.0, 262.0, 352.0)
        self.ear = ear
        lobe = min(ear[3], 372.0)
        s = np.clip((DOWN - GRID) / (DOWN - lobe), 0, 1)
        jaw = self.f[-1] + 9 + (ear[0] + 6 - self.f[-1] - 9) * s**0.62
        self.m = np.where(
            GRID > lobe,
            jaw,
            np.interp(
                GRID, [UP, 0.5 * (UP + ear[2]), ear[2], lobe], [crown, 0.5 * (crown + ear[0]), ear[0], ear[0] + 6]
            ),
        )
        self.m = gaussian_filter1d(np.interp(np.arange(0, 520), GRID, self.m), 9.0)[
            np.clip(np.rint(GRID).astype(int), 0, 519)
        ]
        self.m[-6:] = np.minimum(self.m[-6:], jaw[-6:])
        # The back runs down to the nape as drawn. Below it the ring closes inside the neck.
        q = self.back_line
        i = int(np.argmax(q[:, 0]))
        j = i + int(np.argmin(np.where(q[i:, 1] < DOWN + 60, q[i:, 0], 1e9)))
        self.nape = (float(q[j, 0]), float(q[j, 1]))
        shut = max(lobe + 6, min(self.nape[1] - 26, DOWN - 44))
        under = np.interp(
            GRID, [shut, DOWN - 22, DOWN], [np.interp(shut, GRID, b), self.f[-1] + 74, self.f[-1] + 16]
        )
        self.b = np.where(GRID > shut, np.minimum(b, under), b)
        throat = self.to_table(p[side.throat : side.throat + 1])[0]
        self.throat = (float(throat[0]), float(throat[1]))
        self.b = np.maximum(self.b, self.m + 2)
        # How square the front of a ring is
        self.p = np.full(len(GRID), 2.0)
        if corner is not None:
            self.p = self.p * 0 + self._power(corner)
        q = np.interp(
            GRID, [UP, 200, 300, 350, 400, DOWN], [2.0, np.median(self.p), np.median(self.p), 2.0, 1.85, 1.75]
        )
        self.marks_of = dict(mouth=mouth, corner=corner, inner=inner, rows=rows, lips=lips)
        self.rounded(q)

    def rounded(self, power):
        """Give every ring its power: how square its front is. What lies in the surface keeps its depth."""
        mouth, corner, inner, rows, lips = self.marks_of.values()
        self.p = power
        self.set = self.corners = None
        self._table()
        if lips is not None and mouth is not None:
            back = MUZZLE * lips[1] - float(self.depth(lips[0], mouth) - self.depth(0, mouth))
            if back > 0:
                self.corners = (float(lips[0]), back, float(mouth))
        if inner is not None and corner is not None and rows is not None:
            deep = float(np.clip(inner[1] - self.depth(inner[0], inner[2]), 0, 36))
            self.set = (deep, float(inner[0]), float(corner[0]), *(float(v) for v in rows))

    def to_table(self, p):
        p = np.asarray(p, float)
        return np.column_stack([(p[:, 0] - self.zero) * self.k, self.row_of(p[:, 1])])

    def from_table(self, q):
        q = np.asarray(q, float)
        ys = np.arange(self.side.loop[:, 1].min() - 60, self.side.loop[:, 1].max() + 60, 1.0)
        return np.column_stack([q[:, 0] / self.k + self.zero, np.interp(q[:, 1], self.row_of(ys), ys)])

    def _power(self, corner):
        away, back, row = corner
        w, f, m = (np.interp(row, GRID, v) for v in (self.w, self.f, self.m))
        lo, hi = 1.5, 3.2
        for _ in range(40):
            p = 0.5 * (lo + hi)
            d = m + (f - m) * max(1 - (away / w) ** p, 0) ** (1 / p)
            lo, hi = (p, hi) if d > back else (lo, p)
        return float(np.clip(p, 1.8, 2.5))

    def _table(self):
        self.at = np.column_stack([self.w, self.f, self.m, self.b, self.p, self.out, self.reach])
        y = np.arange(0, 520.0)
        self.fine = np.column_stack([np.interp(y, GRID, c) for c in self.at.T])
        self.fine[:, :5] = gaussian_filter1d(self.fine[:, :5], 1.5, axis=0, mode="nearest")

    def ring(self, row):
        """Half the width, the front, the depth of the widest place, the back, the power, the nose and its reach."""
        r = np.clip(np.asarray(row, float), 0, 518.999)
        i = r.astype(int)
        t = (r - i)[..., None]
        return np.moveaxis(self.fine[i] * (1 - t) + self.fine[i + 1] * t, -1, 0)

    def depth(self, across, row):
        """The front of the skin. Beyond the side of the face it runs on, steeply."""
        x = np.abs(np.asarray(across, float))
        w, f, m, _, p, out, reach = self.ring(row)
        q = np.clip(x / np.maximum(w, 1e-6), 0, 1)
        d = m + (f - m) * np.maximum(1 - q**p, 0) ** (1 / p)
        d = d + out * np.exp(-((x / reach) ** 1.7)) + 4.0 * np.maximum(x - w, 0)
        return d + self.sunken(x, row) + self.drawn_in(x, row)

    def sunken(self, x, row):
        """How far the surface lies behind the smooth oval around the eyes."""
        if not self.set:
            return 0.0
        deep, a, b, brow, top, low = self.set
        u = np.arange(0, 200.0)
        g = gaussian_filter1d(smoothstep(5, a, u) * np.clip((b - u) / max(b - a, 1), 0, 1), 3.0, mode="nearest")
        return deep * np.interp(x, u, g) * smoothstep(brow, top, row) * smoothstep(low + 50, low, row)

    def drawn_in(self, x, row):
        """How far the corners of the mouth lie behind the ring. The line of the profile stays as it is drawn."""
        if not self.corners:
            return 0.0
        half, back, mouth = self.corners
        middle = [(0, mouth + d) for d in (-22, 0, 22)]
        return Relief([(half, mouth)], back, (0.9 * half, 22), hold=middle, mirror=True)(x, row)

    def grid(self, columns=128):
        """(rows, columns, 3) points, columns from the back over the right side, the face and the left to the back."""
        rows = self.rows
        if self.set:  # closer rows where the surface goes in and comes out again
            more = 0.5 * (rows[1:] + rows[:-1])
            rows = np.sort(np.r_[rows, more[(more > self.set[3] - 10) & (more < self.set[5] + 55)]])
        a = np.linspace(-180, 180, columns, endpoint=False)
        # More columns where the nose and the eyes are
        a = a - 16 * np.sin(np.radians(a))
        s, c = np.sin(np.radians(a))[None], np.cos(np.radians(a))[None]
        w, f, m, b, p, out, reach = (v[:, None] for v in self.ring(rows))
        n = np.where(c > 0, p, 2.0)
        x = w * np.sign(s) * np.abs(s) ** (2 / n)
        t = np.where(c > 0, f - m, b - m) * np.abs(c) ** (2 / n) + m
        t = t + np.where(
            c > 0,
            out * np.exp(-((np.abs(x) / reach) ** 1.7))
            + self.sunken(np.abs(x), rows[:, None])
            + self.drawn_in(np.abs(x), rows[:, None]),
            0,
        )
        g = np.stack(np.broadcast_arrays(x, t, np.broadcast_to(rows[:, None], x.shape)), -1)
        for i in (0, -1):
            g[i] = g[i].mean(axis=0, keepdims=True)
        return g
