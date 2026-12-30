"""The surface that hair is laid on: one distance for every direction from a point inside the head.

angle 0 faces the viewer and +90 the character's left. lift is the angle above the horizon. Both are degrees.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
from scipy.spatial import KDTree

from .. import crew
from .curves import table, unit


def ray(angle, lift):
    a, b = np.radians(angle), np.radians(lift)
    return np.stack([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), -np.sin(b)], axis=-1)


def _extra(shell):
    base = {"centre", "low", "high", "radius", "knots", "cubic", "rounds"}
    if type(shell) is Shell:
        base |= {"start", "limit"}
    slots = {s for cls in type(shell).__mro__ for s in getattr(cls, "__slots__", ()) if isinstance(s, str)}
    names = set(getattr(shell, "__dict__", ())) | slots
    return {k: getattr(shell, k) for k in sorted(names - base) if hasattr(shell, k)}


class Outline:
    """Head and hair as stacked cross-sections: rows of (row, half width, front, back, front power, back power).

    Read half widths on the front and back views and the two depths on the side view, without stray hairs.
    A power of 2 is an ellipse. Larger is squarer.
    """

    def __init__(self, rows):
        self.at, self.top = table(rows), float(np.asarray(rows, float)[0, 0])

    def outside(self, x, t, y):
        """Roughly the distance to the surface, negative inside."""
        w, tf, tb, nf, nb = np.moveaxis(self.at(y), -1, 0)
        b, n = np.where(t < 0, -tf, tb), np.where(t < 0, nf, nb)
        q = np.sqrt(x * x + t * t) + 1e-6
        r = ((np.abs(x) / w) ** n + (np.abs(t) / b) ** n) ** (1 / n)
        return np.maximum(q - q / np.maximum(r, 1e-6), self.top - y)


class Shell:
    """radius is a (lift, angle) grid in whole degrees, angles from -180 to 180, lifts from `low` to 90.

    start is how far outside the search from a front, side or top view begins. limit(row) is the largest
    |across| that a point of the front view may have.
    """

    def __init__(self, centre, radius, low, *, smooth=1.3, cubic=True, start=120.0, rounds=60, limit=None):
        self.centre, self.low, self.high = np.asarray(centre, float), float(low), float(low) + len(radius) - 1
        self.radius, self.cubic, self.start, self.rounds, self.limit = radius, cubic, start, rounds, limit
        if cubic:
            wrapped = np.concatenate([radius[:, -11:-1], radius, radius[:, 1:11]], axis=1)
            self.radius = gaussian_filter(wrapped, smooth, mode="nearest")
            self.knots = spline_filter(np.pad(self.radius, 6, mode="edge"), order=3)

    @classmethod
    def from_outline(cls, centre, outline, low=-70, reach=(20.0, 420.0), **options):
        """Search along every direction for the surface of an `Outline`, between the two distances of `reach`.

        Widen `reach` for a head that is larger than 840 or smaller than 40 pixels on its sheet.
        """
        g = np.stack(np.meshgrid(np.arange(-180.0, 181.0), np.arange(float(low), 91.0), indexing="xy"), axis=-1)
        d = ray(g[..., 0], g[..., 1])
        lo, hi = np.full(d.shape[:-1], reach[0]), np.full(d.shape[:-1], reach[1])
        for _ in range(26):
            m = 0.5 * (lo + hi)
            p = np.asarray(centre, float) + d * m[..., None]
            inside = outline.outside(p[..., 0], p[..., 1], p[..., 2]) < 0
            lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
        options.setdefault("limit", lambda y: outline.at(y)[..., 0] * 0.985)
        return cls(centre, lo, low, **options)

    @classmethod
    def from_points(cls, centre, points, low=-80, *, count=60000, cone=1.6, share=88, width=4.2, **options):
        """Wrap an existing head: the outer points in a small cone around every direction, evened out."""
        p = np.asarray(points, float) - centre
        r = np.linalg.norm(p, axis=1)
        i = np.arange(count) + 0.5
        z, a = 1 - 2 * i / count, np.pi * (1 + 5**0.5) * i
        q = np.stack([np.cos(a) * np.sqrt(1 - z**2), np.sin(a) * np.sqrt(1 - z**2), z], axis=1)
        near = KDTree(p / r[:, None], leafsize=16).query_ball_point(q, np.radians(cone), workers=-1)
        value = np.array([np.percentile(r[k], share) if len(k) > 3 else np.nan for k in near])
        ok = np.isfinite(value)
        angle, lift = np.arange(-180.0, 181.0), np.arange(float(low), 91.0)
        g = np.stack(np.meshgrid(angle, lift, indexing="xy"), axis=-1)
        dist, idx = KDTree(q[ok], leafsize=16).query(
            ray(g[..., 0], g[..., 1]).reshape(-1, 3), k=min(260, ok.sum()), workers=-1
        )
        w = np.exp(-0.5 * (dist / np.maximum(np.radians(width), dist[:, :1] * 0.8)) ** 2)
        radius = ((w * value[ok][idx]).sum(axis=1) / w.sum(axis=1)).reshape(len(lift), len(angle))
        return cls(centre, radius, low, **{"cubic": False, **options})

    def angles(self, p):
        """(angle, lift, distance) of points."""
        d = p - self.centre
        r = np.linalg.norm(d, axis=-1)
        lift = np.degrees(np.arcsin(np.clip(-d[..., 2] / np.maximum(r, 1e-9), -1, 1)))
        return np.degrees(np.arctan2(d[..., 0], -d[..., 1])), lift, r

    def reach(self, angle, lift):
        turn = (np.asarray(angle, float) + 180.0) % 360.0
        a, b = np.broadcast_arrays(turn, np.clip(np.asarray(lift, float), self.low, self.high) - self.low)
        if self.cubic:
            at = [b.reshape(-1) + 6, (a + 10.0).reshape(-1) + 6]
            return map_coordinates(self.knots, at, order=3, mode="nearest", prefilter=False).reshape(a.shape)
        return map_coordinates(self.radius, [b.reshape(-1), a.reshape(-1)], order=1, mode="nearest").reshape(
            a.shape
        )

    def at(self, angle, lift):
        return self.centre + ray(angle, lift) * self.reach(angle, lift)[..., None]

    def snap(self, p):
        """Move points onto the surface, straight away from or towards the centre."""
        angle, lift, _ = self.angles(p)
        return self.at(angle, lift)

    def normal(self, p, step=2.0):
        angle, lift, _ = self.angles(p)
        d = ray(angle, lift)
        up = np.where(np.abs(d[..., 2:3]) > 0.9, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))
        a = unit(np.cross(up, d))
        b = np.cross(d, a)
        k = np.radians(step)

        def s(v):
            return self.snap(self.centre + v * 100.0)

        u, v = s(d + a * k) - s(d - a * k), s(d + b * k) - s(d - b * k)
        n = np.cross(u, v)
        return unit(n * np.sign((n * d).sum(axis=-1, keepdims=True)))

    def _solve(self, p, free):
        def found(p):
            for _ in range(self.rounds):
                q = self.snap(p)
                p = p.copy()
                p[..., free] = 0.5 * p[..., free] + 0.5 * q[..., free]
            return self.snap(p)

        # Every lock of hair asks for the same places again whenever it is bent
        grid = self.knots if self.cubic else self.radius
        more = _extra(self)
        form = [
            type(self),
            self.centre,
            self.low,
            self.high,
            self.rounds,
            self.cubic,
            grid,
            *([more] if more else []),
        ]
        return crew.pieces("places", [p], lambda p: [form, free, p], found)[0].copy()

    def front(self, x, y, side=-1.0):
        """Lift points of the front view onto the surface. side=1 reads the back view instead."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if self.limit is not None:
            lim = self.limit(y)
            x = np.clip(x, -lim, lim)
        return self._solve(np.stack([x, np.full(x.shape, self.centre[1] + side * self.start), y], axis=-1), 1)

    def side(self, t, y, side):
        """The same for the side view. side=1 is the character's left."""
        t, y = np.broadcast_arrays(np.asarray(t, float), np.asarray(y, float))
        return self._solve(np.stack([np.full(t.shape, side * self.start), t, y], axis=-1), 0)

    def top(self, x, t, row=None):
        """The same from above. row is where the search starts, over the crown."""
        x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
        row = self.centre[2] - self.reach(0.0, 90.0) * 1.2 if row is None else row
        return self._solve(np.stack([x, t, np.full(x.shape, float(row))], axis=-1), 2)

    def around(self, angle, y):
        """The surface point at an angle and a sheet row."""
        angle, y = np.broadcast_arrays(np.asarray(angle, float), np.asarray(y, float))
        lo, hi = np.full(angle.shape, self.low + 1.0), np.full(angle.shape, 89.9)
        for _ in range(30):
            m = 0.5 * (lo + hi)
            below = self.centre[2] - np.sin(np.radians(m)) * self.reach(angle, m) > y
            lo, hi = np.where(below, m, lo), np.where(below, hi, m)
        return self.at(angle, 0.5 * (lo + hi))


class Curtain:
    """Long hair below the shoulders: rows of (row, half width, depth at the sides, depth at the back)."""

    def __init__(self, rows, power=0.88, wrap=60.0):
        self.at, self.power, self.wrap = table(rows), power, wrap

    def point(self, angle, y, k=1.0):
        """Points and outward directions. angle runs 90 (side), 180 (back), 270. k below 1 is an inner layer."""
        angle, y = np.broadcast_arrays(np.asarray(angle, float), np.asarray(y, float))
        w, f, b = np.moveaxis(self.at(y), -1, 0)
        a = np.radians(angle)
        s, c = np.sin(a), -np.cos(a)
        sx = np.sign(s) * np.abs(s) ** self.power
        x = k * w * sx
        t = f + (b - f) * np.abs(np.clip(c, 0, 1)) ** self.power * k - (1 - k) * 0.15 * (b - f)
        t = t + np.minimum(c, 0) * self.wrap
        out = unit(np.stack([sx * (b - f) / w, np.maximum(c, -0.4) * 1.0, 0 * x], axis=-1))
        return np.stack([x, t, y], axis=-1), out
