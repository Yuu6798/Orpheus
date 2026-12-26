"""Things that are worn, fitted to what lies under them as it is: a band pulled tight around the hair, pendants that hang
from it, a stiff ornament that stands clear, and layers that keep their order.

Measure the finished surface, not the formula it was made with: a single lock that stands out comes through whatever was
fitted to the formula. Coordinates are (across, back, row) and the axis stands upright. Angle 0 faces the viewer and +90
the character's left, as in `shell`. Distances are in the units of the points, widths of smoothing in degrees: "five
samples" would mean something else on every grid.
"""

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter1d,
    map_coordinates,
    maximum_filter,
    maximum_filter1d,
)
from scipy.spatial import ConvexHull

from .pieces import square


def dense(points, faces, step=1.5):
    """The points of a surface and as many more on its faces that none is farther than `step` from its neighbours."""
    p, q = np.asarray(points, float), square(faces)
    tri = p[np.vstack([q[:, :3], q[:, [0, 2, 3]]])]
    count = np.ceil(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1) / step).astype(int)
    out = [p[np.unique(q)]]
    for n in np.unique(count[count > 1]):
        i, j = np.nonzero(np.add.outer(np.arange(n + 1), np.arange(n + 1)) <= n)
        share = np.stack([i, j, n - i - j], axis=1) / n
        out.append(np.einsum("ab,tbc->tac", share, tri[count == n]).reshape(-1, 3))
    return np.vstack(out)


def highest(parts, place):
    """The highest point of a surface over every cell of a grid. parts: its points, in one array or in several.
    place(points) gives their cells, (n, 2) whole numbers, and their heights. Returns the first cell and the grid,
    -inf where nothing is."""
    got = []
    for p in [parts] if isinstance(parts, np.ndarray) else parts:
        cell, high = place(p)
        first = cell.min(0)
        grid = np.full(cell.max(0) - first + 1, -np.inf)
        np.maximum.at(grid, tuple((cell - first).T), high)
        got.append((first, grid))
    first = np.min([q for q, _ in got], axis=0)
    out = np.full(np.max([q + g.shape for q, g in got], axis=0) - first, -np.inf)
    for q, g in got:
        at = tuple(slice(i, i + n) for i, n in zip(q - first, g.shape, strict=True))
        out[at] = np.maximum(out[at], g)
    return first, out


class Reach:
    """How far a surface stands out from an upright axis, for every direction and row.

    parts: its points, see `dense`, in one array or in several. centre: where the axis stands, (across, back). No point
    that it was made of lies further out than what it says at that place. Where nothing was, it says what is next to it.
    """

    def __init__(self, parts, centre=(0.0, 0.0), *, step=2.0, turn=2.0):
        self.centre, self.step = np.asarray(centre, float), float(step)
        self.count = round(360 / turn)

        def place(p):
            angle, out = self.polar(p)
            turned = (angle * self.count / 360).astype(int) % self.count
            return np.stack([np.floor(p[:, 2] / step).astype(int), turned], axis=1), out

        (row, turned), far = highest(parts, place)
        self.top = row * self.step
        far = np.pad(far, ((0, 0), (turned, self.count - turned - far.shape[1])), constant_values=-np.inf)
        self.seen = np.isfinite(far)
        wide = np.tile(far, (1, 3))
        size = step, np.radians(360 / self.count) * max(float(np.median(far[self.seen])), 1e-6)
        near = distance_transform_edt(np.isinf(wide), sampling=size, return_distances=False, return_indices=True)
        far = wide[tuple(near)][:, self.count - 1 : 2 * self.count + 1]
        # The highest neighbour as well, so that looking between cells never says too little
        self.far = maximum_filter(far, size=3, mode="nearest")
        self.far[:, 0], self.far[:, -1] = self.far[:, -2], self.far[:, 1]

    def polar(self, points):
        """The angle, 0 to 360, and the distance of points from the axis."""
        p = np.asarray(points, float)[..., :2] - self.centre
        return np.degrees(np.arctan2(p[..., 0], -p[..., 1])) % 360, np.hypot(p[..., 0], p[..., 1])

    def __call__(self, angle, row):
        a, r = np.broadcast_arrays(np.asarray(angle, float) % 360, np.asarray(row, float))
        at = [(r - self.top) / self.step - 0.5, a * self.count / 360 + 0.5]
        return map_coordinates(self.far, [v.ravel() for v in at], order=1, mode="nearest").reshape(a.shape)

    def covers(self, angle, row):
        """Whether the surface was there at all."""
        a, r = np.broadcast_arrays(np.asarray(angle, float) % 360, np.asarray(row, float))
        i = np.floor((r - self.top) / self.step).astype(int)
        on = self.seen[np.clip(i, 0, len(self.seen) - 1), (a * self.count / 360).astype(int) % self.count]
        return on & (i >= 0) & (i < len(self.seen))

    def at(self, angle, out, row):
        """Points at a distance from the axis."""
        a = np.radians(angle)
        x, y = self.centre[0] + out * np.sin(a), self.centre[1] - out * np.cos(a)
        return np.stack(np.broadcast_arrays(x, y, np.asarray(row, float)), axis=-1)

    def above(self, points):
        """How far outside of the surface points lie."""
        angle, out = self.polar(points)
        return out - self(angle, np.asarray(points, float)[..., 2])

    def outward(self, points):
        """The way straight out, for every point."""
        a = np.radians(self.polar(points)[0])
        return np.stack([np.sin(a), -np.cos(a), 0 * a], axis=-1)


class Sight:
    """How near a surface comes to somebody who looks at it from one side, as a drawing does.

    way: (across, back) towards the viewer: (0, -1) for the view from the front, (1, 0) for the one from the left.
    """

    def __init__(self, parts, way, *, step=2.0):
        self.way, self.step = np.append(np.asarray(way, float) / np.linalg.norm(way), 0.0), float(step)
        self.side = np.array([-self.way[1], self.way[0], 0.0])

        def place(p):
            return np.floor(np.stack([p[:, 2], p @ self.side], axis=1) / step).astype(int), p @ self.way

        self.first, near = highest(parts, place)
        self.near = maximum_filter(np.pad(near, 2, constant_values=-np.inf), size=3)

    def above(self, points):
        """How far in front of the surface points lie, inf where there is nothing behind them."""
        p = np.asarray(points, float)
        cell = np.floor(np.stack([p[..., 2], p @ self.side], axis=-1) / self.step).astype(int) - self.first + 2
        i, j = (np.clip(cell[..., k], 0, n - 1) for k, n in enumerate(self.near.shape))
        return p @ self.way - self.near[i, j]

    def outward(self, points):
        """The way towards the viewer, for every point."""
        return np.broadcast_to(self.way, np.shape(points))


def taut(out):
    """A string pulled tight around a closed line, both as distances in evenly spaced directions. It bridges hollows."""
    a = np.arange(len(out)) * 2 * np.pi / len(out)
    way = np.column_stack([np.sin(a), -np.cos(a)])
    side = ConvexHull(way * np.asarray(out, float)[:, None]).equations
    along = way @ side[:, :2].T
    far = np.divide(-side[:, 2], along, out=np.full_like(along, np.inf), where=along > 1e-9)
    return far.min(axis=1)


def above(values, half, axis, mode):
    """Smoothed over `half` samples to both sides, and nowhere below what was given there or one sample further."""
    high = maximum_filter1d(values, 2 * half + 3, axis=axis, mode=mode)
    return gaussian_filter1d(high, half / 2, axis=axis, mode=mode, truncate=2.0)


class Band:
    """A closed band pulled tight around something, and the places where things hang from it.

    reach: a `Reach`. row: the row of the band in evenly spaced directions from angle 0 round to 360, at least 90 of them.
    gap: how far outside of everything it runs. deep: how far things hang down from it. smooth: degrees.
    A thing hangs plumb, and is pushed out by whatever stands further out on its way down. Neither the band nor what
    hangs from it comes nearer to a measured point than `gap`.
    """

    def __init__(self, reach, row, *, gap=1.5, deep=0.0, smooth=4.0, step=2.0):
        self.reach, self.row, self.step = reach, np.asarray(row, float), step
        n = len(self.row)
        if n < 90:
            raise ValueError("a band needs its row in 90 directions or more")
        angle, half = np.arange(n) * 360 / n, max(1, round(smooth * n / 360))
        drop = np.arange(0, deep + 2 * step, step)[:, None]
        out = reach(angle, self.row + drop) + gap
        out[0] = taut(out[0])
        out = above(np.maximum.accumulate(out, axis=0), half, 1, "wrap")
        out = above(out, max(1, round(4 / step)), 0, "nearest")
        self.out = np.hstack([out[:, -1:], out, out[:, :1]])
        line = reach.at(np.r_[angle, 360.0], self.out[0, 1:], np.r_[self.row, self.row[0]])
        self.way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]

    @property
    def length(self):
        return float(self.way[-1])

    def angle(self, way):
        """The direction, in degrees, of places along the band. It starts in front and runs to the character's left."""
        turns, rest = np.divmod(np.asarray(way, float), self.length)
        return np.interp(rest, self.way, np.linspace(0, 360, len(self.way))) + 360 * turns

    def place(self, angle):
        """How far along the band a direction lies, the other way round."""
        turns, rest = np.divmod(np.asarray(angle, float), 360)
        return np.interp(rest, np.linspace(0, 360, len(self.way)), self.way) + self.length * turns

    def at(self, angle, drop=0.0, lift=0.0):
        """Points that hang `drop` below the band, `lift` further out."""
        a, d = np.broadcast_arrays(np.asarray(angle, float) % 360, np.asarray(drop, float))
        n = len(self.row)
        at = [np.maximum(d, 0).ravel() / self.step, a.ravel() * n / 360 + 1]
        out = map_coordinates(self.out, at, order=1, mode="nearest").reshape(a.shape)
        row = np.interp(a, np.linspace(0, 360, n + 1), np.r_[self.row, self.row[0]])
        return self.reach.at(a, out + lift, row + d)


def clear(points, surface, gap=1.5, soft=4.0, *, sections=False):
    """Layers that lie too deep move out and keep their order. surface: a `Reach` or a `Sight`, which also says where
    out is.

    A point that lies s above the surface goes to gap + soft * log(1 + exp((s - gap) / soft)). Far out it stays where it
    is, deep inside it ends a little over the gap, and of two points the deeper one stays the deeper one: a hard limit
    would lay all of them on one surface, where they flicker.
    sections: points are (rows, across, 3), and every row moves as a whole, as far as its deepest point has to.
    """
    p = np.asarray(points, float)
    move = soft * np.logaddexp(0, (gap - surface.above(p)) / soft)
    if sections:
        move = move.max(axis=1, keepdims=True)
    return p + surface.outward(p) * move[..., None]


def stand_off(points, sight, gap=0.0, share=0.02, most=np.inf):
    """How far a stiff thing has to come forward until no more than `share` of these points lie nearer to a surface than
    `gap`. In a drawing from there it stays where it was. sight: a `Sight`. Give the points of the side that is seen:
    the back of an ornament may well lie in the hair. What passes further in front of a point than `most` is a thing of
    its own, a strand that hangs over an earring, and does not count."""
    need = gap - sight.above(points)
    need = need[need <= most]
    return max(0.0, float(np.quantile(need, 1 - share, method="higher"))) if len(need) else 0.0
