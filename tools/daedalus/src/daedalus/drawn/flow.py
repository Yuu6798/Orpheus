"""Hair that was read from drawings, hung on chains of bones, and what is worn on it.

No drawing says how hair moves. What one does say is where hair is: how far down it reaches in every direction around
the head, and how thick it is there. A chain goes down through its middle in every direction in which enough of it
hangs. A point takes its shares by its place alone, and not by its lock: what lies on each other moves together, the
locks, the layer under them, and the ornaments on them.

At rest no chain is turned, so the standing head keeps every point.
"""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..craft import weights
from ..craft.curves import smoothstep
from ..craft.sway import FRINGE, LONG_HAIR, PENDANT, Feel, Field
from .heads import DOWN, UP

TALL = DOWN - UP
STEP = 20.0  # degrees between two chains
LINK = 0.155 * TALL  # a bone is 3.4 cm long
LEAST = 0.12 * TALL  # hair that hangs down less than this does not swing
ROOT = UP + 0.28 * TALL, UP + 0.42 * TALL  # where hair leaves the head: over the forehead, beside and behind it
ENOUGH = 500_000  # points tell where hair is
SHORT, LONG = 0.06, 0.18  # metres: up to here hair hangs like a fringe, and from here on like long hair
TASSEL = replace(PENDANT, bend=24)  # threads do not curl up when the head turns fast


def feel(metres):
    """How a chain of this length hangs."""
    k = float(smoothstep(SHORT, LONG, metres))

    def between(name):
        a, b = getattr(FRINGE, name), getattr(LONG_HAIR, name)
        return (lambda way: a(way) + (b(way) - a(way)) * k) if callable(a) else a + (b - a) * k

    return Feel(*(between(name) for name in ("stiff", "hz", "damping", "carry")), bend=LONG_HAIR.bend)


class Bald:
    """The head and the neck without hair, as something that hair keeps off. skull: a `bust.Head`, neck: the rings of
    `bust.neck`."""

    def __init__(self, skull, neck):
        self.skull, self.rows = skull, neck[:, 0, 2]
        front, back = neck[..., 1].min(1), neck[..., 1].max(1)
        self.half, self.middle, self.deep = neck[..., 0].max(1), 0.5 * (front + back), 0.5 * (back - front)

    def axis(self, rows):
        """How far back the middle lies: of the head, and from its lower half on of the neck."""
        head = np.interp(np.minimum(rows, DOWN - 0.25 * TALL), self.skull.rows, self.skull.m)
        k = smoothstep(DOWN - 0.4 * TALL, DOWN - 0.1 * TALL, rows)
        return head + (np.interp(rows, self.rows, self.middle) - head) * k

    def solid(self, p):
        """Below 0 inside."""
        x, y, row = np.abs(p[..., 0]), p[..., 1], p[..., 2]
        s = self.skull
        w, f, m, b, e = (np.interp(row, s.rows, q) for q in (s.w, s.f, s.m, s.b, s.p))
        deep = np.maximum(np.where(y < m, m - f, b - m), 1)
        head = (x / np.maximum(w, 1)) ** e + (np.abs(y - m) / deep) ** e - 1
        w, m, d = (np.interp(row, self.rows, q) for q in (self.half, self.middle, self.deep))
        neck = (x / w) ** 2 + ((y - m) / d) ** 2 - 1
        return np.minimum(
            np.where((row > UP) & (row < DOWN), head, 1.0),
            np.where((row > self.rows[0]) & (row < self.rows[-1] + 0.1 * TALL), neck, 1.0),
        )

    def skin(self, degrees, rows):
        """How far the skin lies from the axis in one direction, row by row."""
        a, far = np.radians(degrees), np.arange(0.0, 0.65 * TALL)
        p = [far * np.sin(a), self.axis(rows)[:, None] - far * np.cos(a), rows[:, None]]
        inside = self.solid(np.stack(np.broadcast_arrays(*p), axis=-1)) < 0
        return np.where(inside.any(1), far[len(far) - 1 - inside[:, ::-1].argmax(1)], 0.0)


class Flow:
    """The chains of one head, and what every point follows.

    points  all hair, so close to each other that a gap between them is a gap in the hair (across, back, row)
    """

    def __init__(self, sheet, sway, points, bald, *, bone="Head"):
        self.sheet, self.sway, self.bald, self.bone = sheet, sway, bald, bone
        room = (-0.75 * TALL, -0.75 * TALL, UP - 0.1 * TALL), (0.75 * TALL, 0.85 * TALL, UP + 1.9 * TALL)
        sway.face("head", Field(sheet, bald.solid, *room, step=5.0), [(bone, None, None)])
        points = points[:: max(len(points) // ENOUGH, 1)]
        points = points[bald.solid(points) > 0]  # hair that ends inside the neck does not hang there
        turn, far, row = self.polar(points)
        self.columns, self.chains = [], []
        for middle in np.arange(-180.0, 180.0, STEP):
            off = (turn - middle + 180) % 360 - 180
            here = np.abs(off) < 0.5 * STEP
            found = self._nodes(middle, off[here], far[here], row[here])
            if found is not None:
                self.columns.append(middle)
                self.chains.append(self._chain(f"hair.{len(self.chains):02}", *found, None))
        self.columns = np.array(self.columns)
        self._sheets()

    def _chain(self, name, nodes, gap, how):
        long = np.linalg.norm(np.diff(self.sheet.metres(nodes), axis=0), axis=1).sum()
        return self.sway.chain(
            name, nodes, self.bone, how or feel(long), hang=self.bone, gap=gap, avoid="head", frame=self.sheet
        )

    def polar(self, points):
        """Directions in degrees, 0 to the front and 90 to the character's left, distances from the axis, and rows."""
        p = np.asarray(points, float)
        ahead = self.bald.axis(p[..., 2]) - p[..., 1]
        return np.degrees(np.arctan2(p[..., 0], ahead)), np.hypot(p[..., 0], ahead), p[..., 2]

    def _nodes(self, middle, off, far, row):
        """The joints of the chain in a direction, and how far every bone keeps off the skin. None when too little hair
        hangs there. off: how far beside this direction the points lie."""
        top = ROOT[0] + (ROOT[1] - ROOT[0]) * smoothstep(30, 100, abs(middle))
        tall, cells = 0.02 * TALL, 10
        rows = np.arange(top, max(row.max(initial=top), top) + tall, tall)
        k = np.rint((row - top) / tall).astype(int)
        k, off, far = k[k >= 0], off[k >= 0], far[k >= 0]
        full = np.zeros((len(rows), cells), bool)
        full[k, np.clip((off / STEP + 0.5) * cells, 0, cells - 1).astype(int)] = True
        some = np.flatnonzero(full.mean(1) > 0.35)
        if not len(some) or rows[some[-1]] - top < LEAST:
            return None
        end = rows[some[-1]]
        have = np.flatnonzero(full.any(1) & (rows <= end))
        inner, outer = np.array([np.percentile(far[k == i], (10, 90)) for i in have]).T
        line = np.polynomial.Polynomial.fit(rows[have], 0.5 * (inner + outer), min(3, len(have) - 1))
        # Every joint is as high as the one beside it, but for the last
        at = np.r_[top + LINK * np.arange(max(round((end - top) / LINK), 1)), end]
        r = np.maximum(line(at), self.bald.skin(middle, at) + 3.0)
        half = 0.5 * (at[1:] + at[:-1])
        side = np.interp(half, rows[have], gaussian_filter1d(inner, 2.0, mode="nearest"))
        a = np.radians(middle)
        nodes = np.column_stack([r * np.sin(a), self.bald.axis(at) - r * np.cos(a), at])
        return nodes, np.maximum(np.interp(half, at, r) - side, 0) + 2.0

    def _sheets(self):
        """Neighbours keep together, as far down as both reach."""
        c = self.columns
        runs = np.split(np.arange(len(c)), np.flatnonzero(np.diff(c) > 1.5 * STEP) + 1)
        around = len(c) > 2 and c[0] + 360 - c[-1] < 1.5 * STEP
        if around and len(runs) > 1:  # the back of the head lies at both ends of the list
            runs, around = [np.r_[runs[-1], runs[0]], *runs[1:-1]], False
        for run in runs:
            if len(run) > 1:
                chains = [self.chains[i] for i in run]
                closed = min(len(chains[0]), len(chains[-1])) if around else None
                self.sway.sheet(chains, stretch=1.3, even=0.1, closed=closed)

    def shares(self, points):
        """What every point follows, by its place."""
        head = weights.Table.one(len(points), self.bone)
        if not self.chains:
            return head
        turn, _, row = self.polar(points)
        c = self.columns
        left = (np.searchsorted(c, turn, side="right") - 1) % len(c)
        right = (left + 1) % len(c)
        wide = np.r_[np.diff(c), c[0] + 360 - c[-1]]
        u = ((turn - c[left]) % 360) / wide[left]
        # A chain that ends higher up knows nothing of what hangs below its end
        last = np.array([chain.rows[-1] for chain in self.chains])
        a, b = (
            k * (1e-3 + smoothstep(last[j] + 0.09 * TALL, last[j] - 0.02 * TALL, row))
            for k, j in ((1 - u, left), (u, right))
        )
        out = weights.Table(len(points))
        for j, chain in enumerate(self.chains):
            k = (np.where(left == j, a, 0.0) + np.where(right == j, b, 0.0)) / (a + b)
            if k.any():
                weights.hang([(chain.bones, 1.0)], weights.rung(chain.rows, row), head, part=k, into=out)
        return out

    def worn(self, name, points, lobes=()):
        """What an ornament follows. One that lies on the hair goes with it. One that sits on the head or hangs from an
        ear stays there, and what hangs down from it swings by itself.

        points  of the ornament (across, back, row)
        lobes   where the ears end
        """
        still = weights.Table.one(len(points), self.bone)
        first, last = points[:, 2].min(), points[:, 2].max()
        start = points[points[:, 2] < first + 0.02 * TALL].mean(0)
        if any(np.abs(start - lobe).max() < 0.1 * TALL for lobe in lobes):
            return self._pendant(name, points, first, still) if last - first > 0.1 * TALL else still
        top = hanging(points)
        above = points if top is None else points[points[:, 2] <= max(top, first + 0.02 * TALL)]
        middle = self.shares(0.5 * (above.min(0) + above.max(0))[None])
        if np.sum(middle.w.get(self.bone, 0.0)) < 0.9:
            return self.shares(points)
        return still if top is None else self._pendant(name, points, top, still)

    def _pendant(self, name, points, top, body):
        """A chain down the middle of what hangs."""
        low, tall = points[:, 2].max(), 0.03 * TALL
        rows = np.linspace(top, low, int(np.clip(round((low - top) / LINK), 1, 3)) + 1)
        off = [np.abs(points[:, 2] - np.clip(r, top + tall, low - tall)) for r in rows]
        near = [points[q <= max(tall, q.min())] for q in off]  # between two beads the nearest one
        nodes = np.array([[*(0.5 * (q.min(0) + q.max(0)))[:2], r] for q, r in zip(near, rows, strict=True)])
        gap = [0.5 * np.ptp(q[:, :2], axis=0).min() + 2.0 for q in near[1:]]
        chain = self._chain(name, nodes, gap, TASSEL)
        # It bends from its first joint on, so that what it hangs from keeps its shape
        return weights.hang([(chain.bones, 1.0)], weights.rung(chain.rows, points[:, 2]) - 0.5, body)


def hanging(points, slim=0.5, long=2.2):
    """The row from which a thing hangs down: where it becomes much narrower than above, or its first row when it is
    long and narrow as a whole. None when nothing of it hangs."""
    p, tall = np.asarray(points, float), 0.03 * TALL
    flat = p[:, :2] - p[:, :2].mean(0)
    along = flat @ np.linalg.eigh(flat.T @ flat)[1][:, 1]
    first = p[:, 2].min()
    k = ((p[:, 2] - first) / tall).astype(int)
    wide = np.array([np.ptp(along[k == i]) if (k == i).any() else 0.0 for i in range(k.max() + 1)])
    most = wide.max()
    start = int(np.flatnonzero(wide >= slim * most)[-1]) + 1
    left = (len(wide) - start) * tall
    if left > max(0.15 * TALL, wide[start:].max(initial=0)):
        return first + start * tall
    return first if len(wide) * tall > long * most else None
