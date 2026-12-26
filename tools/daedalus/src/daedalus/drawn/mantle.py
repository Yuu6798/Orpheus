"""The volume of the hair: what the outlines of the front view and the side view fix together."""

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, PchipInterpolator
from scipy.ndimage import binary_opening, gaussian_filter, gaussian_filter1d, map_coordinates

from ..craft.curves import smoothstep, unit

A = np.array


def oval(th, w, f, m, b, p):
    """Distance from the axis at depth m to an oval, per direction: 0 is the front, half a turn is the back."""
    d = np.where(th <= np.pi / 2, m - f, b - m)
    return (np.abs(np.sin(th) / np.maximum(w, 1)) ** p + np.abs(np.cos(th) / np.maximum(d, 1)) ** p) ** (-1 / p)


class Mantle:
    """The outside of the hair: rings around an upright axis inside the head, one radius per direction and row."""

    def __init__(self, top, end, axis, radius, n=280, m=181):
        """axis(rows) is the depth of the axis; radius(rows, directions) the distances, for all rows at once."""
        self.top, self.end = float(top), float(end)
        self.g = np.linspace(0.0, np.sqrt(end - top), n)
        self.rows = top + self.g**2
        self.th = np.linspace(0, np.pi, m)
        self.mid = axis(self.rows)
        self.R = gaussian_filter1d(radius(self.rows, self.th), 1.2, axis=0, mode="nearest")
        self.x, self.y = self.R * np.sin(self.th), self.mid[:, None] - self.R * np.cos(self.th)
        self.x[:, [0, -1]] = 0
        p = np.stack([self.x, self.y, np.broadcast_to(self.rows[:, None], self.x.shape)], -1)
        e, d = np.gradient(p, axis=1), np.gradient(p, axis=0)
        nn = np.cross(e, d)
        out = np.stack([np.sin(self.th), -np.cos(self.th), 0 * self.th], -1)
        nn = nn * np.where((nn * out).sum(-1, keepdims=True) < 0, -1, 1)
        nn[:, [0, -1], 0] = 0
        self.N = unit(
            np.stack(
                [
                    gaussian_filter1d(
                        gaussian_filter1d(nn[..., i], 2, axis=0, mode="nearest"), 2, axis=1, mode="nearest"
                    )
                    for i in range(3)
                ],
                -1,
            )
        )
        # The same surface as seen from the front, from behind and from the side
        self.W = self.x.max(1)
        self.F, self.B = self.y[:, 0], self.y[:, -1]
        a = np.linspace(0, np.pi / 2, 91)
        s = np.linspace(0, np.pi, 181)
        self.YF, self.YB, self.XS = np.empty((n, 91)), np.empty((n, 91)), np.empty((n, 181))
        for i in range(n):
            k = int(np.argmax(self.x[i]))
            q = np.sin(a) * self.W[i]
            u = np.maximum.accumulate(self.x[i, : k + 1])
            self.YF[i] = np.interp(q, u + 1e-9 * np.arange(k + 1), self.y[i, : k + 1])
            u = np.maximum.accumulate(self.x[i, k:][::-1])
            self.YB[i] = np.interp(q, u + 1e-9 * np.arange(len(u)), self.y[i, k:][::-1])
            v = np.maximum.accumulate(self.y[i])
            self.XS[i] = np.interp(
                self.F[i] + (self.B[i] - self.F[i]) * (0.5 - 0.5 * np.cos(s)), v + 1e-9 * np.arange(m), self.x[i]
            )

        # Over the crown rings lie flat, so that nothing can be pushed sideways onto them: there the surface is kept as
        # distances from a point in the middle of the head, by the angle from the upright and by the direction
        self.low = 150.0
        self.heart = np.array([0.0, np.interp(self.low, self.rows, self.mid), self.low])
        d = p[self.rows <= self.low + 30][::3, ::4] - self.heart
        d = np.concatenate([d, d * [-1, 1, 1]]).reshape(-1, 3)
        tip = np.arctan2(np.hypot(d[:, 0], d[:, 1]), -d[:, 2])
        flat = np.arctan2(d[:, 0], -d[:, 1])
        at = np.stack([tip * np.cos(flat), tip * np.sin(flat)], 1) + 1e-7 * np.random.default_rng(0).normal(
            size=(len(d), 2)
        )
        far = np.linalg.norm(d, axis=1)
        self.tips = np.linspace(0, np.pi / 2, 61)
        q = np.stack([self.tips[:, None] * np.cos(self.th), self.tips[:, None] * np.sin(self.th)], -1)
        D = LinearNDInterpolator(at, far)(q)
        D = np.where(np.isfinite(D), D, NearestNDInterpolator(at, far)(q))
        D[0] = D[1].mean()
        self.D = gaussian_filter(D, (1.0, 2.0), mode=("nearest", "reflect"))

    def dome(self, points):
        """Points over the crown moved onto the surface along the ray from the middle of the head."""
        d = np.asarray(points, float) - self.heart
        far = np.linalg.norm(d, axis=-1)
        tip = np.arctan2(np.hypot(d[..., 0], d[..., 1]), -d[..., 2])
        a = np.arctan2(np.abs(d[..., 0]), -d[..., 1])
        r = self._at(self.D, np.clip(tip, 0, np.pi / 2) / self.tips[1], a / self.th[1])
        return self.heart + d * (r / np.maximum(far, 1e-6))[..., None]

    def level(self, row):
        return np.sqrt(np.clip(np.asarray(row, float) - self.top, 0, self.end - self.top)) / self.g[1]

    def _at(self, table, i, j):
        return map_coordinates(table, [np.ravel(i), np.ravel(j)], order=1, mode="nearest").reshape(np.shape(i))

    def front(self, x, row):
        i = self.level(row)
        w = np.interp(i, np.arange(len(self.W)), self.W)
        return self._at(self.YF, i, np.degrees(np.arcsin(np.clip(np.abs(x) / np.maximum(w, 1e-6), 0, 1))))

    def back(self, x, row):
        i = self.level(row)
        w = np.interp(i, np.arange(len(self.W)), self.W)
        return self._at(self.YB, i, np.degrees(np.arcsin(np.clip(np.abs(x) / np.maximum(w, 1e-6), 0, 1))))

    def side(self, y, row):
        i = self.level(row)
        f, b = (np.interp(i, np.arange(len(self.W)), q) for q in (self.F, self.B))
        return self._at(self.XS, i, np.degrees(np.arccos(1 - 2 * np.clip((y - f) / np.maximum(b - f, 1e-6), 0, 1))))

    def turn(self, p):
        """(row index, direction index) of points."""
        i = self.level(p[..., 2])
        mid = np.interp(i, np.arange(len(self.mid)), self.mid)
        return i, np.arctan2(np.abs(p[..., 0]), mid - p[..., 1]) / self.th[1], mid

    def normal(self, points):
        p = np.asarray(points, float)
        i, j, _ = self.turn(p)
        n = np.stack([self._at(self.N[..., k], i, j) for k in range(3)], -1)
        n[..., 0] *= np.where(p[..., 0] < 0, -1, 1)
        return unit(n)

    def snap(self, points):
        p = np.asarray(points, float)
        i, j, mid = self.turn(p)
        r, a = self._at(self.R, i, j), j * self.th[1]
        return np.stack([np.where(p[..., 0] < 0, -1, 1) * r * np.sin(a), mid - r * np.cos(a), p[..., 2]], -1)


class Bare:
    """Plain rings of the skull, widened to the axis of the hair."""

    def __init__(self, head):
        self.rows, self.w, self.f, self.m, self.b, self.p = head.rows, head.w, head.f, head.m, head.b, head.p

    def __call__(self, row, name):
        return np.interp(row, self.rows, getattr(self, name))


def temple(h):
    """Rows and depths of the back edge of the fringe as the side view shows it: the edge of the lock that hangs before
    the ear, followed upwards along the locks that run into it."""
    b = h["body"]
    rows = A(b["rows"], float)
    if not b["strand"]:
        return None
    s = b["strand"][0]
    at = np.arange(s + 15, min(s + 75, b["strand"][1]), 6.0)
    lo, hi = (np.interp(at, rows, A(b[k], float)) for k in ("strand0", "strand1"))
    best = np.full(len(rows), -np.inf)
    for q in h["left"]:
        a, b1 = A(q["left"], float), A(q["right"], float)
        c = 0.5 * (a + b1)
        o = np.argsort(c[:, 1])
        if c[:, 1].min() > s - 60 or c[:, 1].max() < at[-1]:
            continue
        y = np.interp(at, c[o, 1], c[o, 0])
        if ((y > lo - 4) & (y < hi + 4)).mean() < 0.7:
            continue
        edge = np.maximum(a[:, 0], b1[:, 0])
        on = (rows >= c[:, 1].min() + 6) & (rows <= s + 20)
        best[on] = np.maximum(best[on], np.interp(rows[on], c[o, 1], edge[o]))
    low = rows > s + 20
    best[low] = np.interp(rows[low], rows, A(b["strand1"], float))
    on = np.isfinite(best) & (rows < b["strand"][1])
    return (rows[on], gaussian_filter1d(best[on], 2.0, mode="nearest")) if on.sum() > 5 else None


def mantles(b, head, eye, fold=None):
    """near: the fringe and the locks before the ear. far: everything else. b is what the outlines gave.

    Over the crown the hair is an oval through both outlines. Further down it keeps its distance from the skull:
    as thick over the brow as drawn from the side, close to the temple where the side view shows the edge of the
    hanging lock, and as wide as the front view beside the head. Below the face the skull no longer helps, and each
    of the two hangs between its own edges of the side view. fold is the back edge of the fringe (see `temple`): the
    front view shows how wide the fringe is there, and behind it the hair stands out further.
    """
    rows = A(b["rows"])
    bare = Bare(head)
    top, end = b["top"], b["end"]
    strand = b["strand"]
    split = strand[0] if strand else eye - 10

    def of(key, r):
        v = A(b[key])
        if key.startswith("half"):  # rounder towards the crown than a straight line between two rows
            return np.sqrt(np.interp(r, rows, v**2)) * np.sqrt(np.clip((r - top) / 10, 0, 1))
        return np.interp(r, rows, v)

    held = min(split + 40, eye + 10)  # below this row the skull tapers and the hair does not

    def axis(r):
        c = 0.5 * (of("front", np.minimum(r, 100)) + of("back", np.minimum(r, 100)))
        s = bare(np.clip(r, 100, held), "m")
        return c + (s - c) * smoothstep(70, 140, r)

    def skulled(r, th, front, half, back):
        """The skull and a thickness that changes with the direction."""
        q = np.clip(r, 60, held)
        m = axis(r)
        w, f, k, p = (bare(q, n) for n in "wfbp")
        core = np.stack([oval(th, w[i], f[i], m[i], k[i], p[i]) for i in range(len(r))])
        tf, ts, tb = np.maximum(f - front, 9), np.maximum(half - w, 6), np.maximum(back - k, 9)
        tf = np.where(tf > 24, 24 + 0.75 * (tf - 24), tf)  # drawings make a fringe stand out more than it can
        out = np.empty_like(core)
        s0 = of("strand0", r) if strand else np.full(len(r), -40.0)
        low = smoothstep(split - 45, split + 15, r)
        for i in range(len(r)):
            # Where the side view shows the front edge of the hanging lock, hair lies against the temple
            x = np.interp(s0[i], m[i] - core[i] * np.cos(th), core[i] * np.sin(th))
            a = float(np.clip(np.arctan2(x, m[i] - s0[i]), np.radians(38), np.radians(72)))
            plain = np.interp(a, [0, np.pi / 2], [tf[i], ts[i]])
            tt = plain + (7.0 - plain) * low[i]
            knots = [0, 0.5 * a, a, np.pi / 2, 0.75 * np.pi, np.pi]
            vals = [tf[i], tf[i] + (tt - tf[i]) * 0.45, tt, ts[i], 0.5 * (ts[i] + tb[i]), tb[i]]
            out[i] = core[i] + PchipInterpolator(knots, vals)(th)
        return out

    def corner(r):
        """The direction of the front edge of the lock that hangs before the ear."""
        q = np.clip(r, 60, held)
        s = of("strand0", r) if strand else np.full(len(r), -40.0)
        w, f, k = (bare(q, n) for n in "wfm")
        x = w * np.sqrt(np.clip(1 - (np.clip(k - s, 0, None) / np.maximum(k - f, 1)) ** 2, 0.05, 1))
        return np.clip(np.arctan2(x, axis(r) - s), np.radians(38), np.radians(75))

    def whole(r, th):
        """All hair of the head, before anything hangs free."""
        m = axis(r)
        front, half, back = of("front", r), of("half_all", r), of("back", r)
        up = np.stack([oval(th, half[i], front[i], m[i], back[i], 2.1) for i in range(len(r))])
        mid = skulled(r, th, np.interp(np.minimum(r, split + 10), rows, A(b["front"])), half, back)
        q = up + (mid - up) * smoothstep(60, 130, r)[:, None]
        if fold is None:
            return q
        y = np.interp(r, *fold)
        x = of("half_bangs", r)
        a = np.arctan2(x, m - y)
        at = np.array([np.interp(v, th, u) for v, u in zip(a, q, strict=True)])
        dent = np.clip(np.hypot(x, m - y) / at, 0.70, 1.0) - 1
        dent = gaussian_filter1d(dent * smoothstep(fold[0][0] + 10, fold[0][0] + 60, r), 3.0, mode="nearest")
        a = a[:, None]
        k = smoothstep(a - np.radians(50), a - np.radians(5), th[None]) * smoothstep(
            a + np.radians(30), a + np.radians(3), th[None]
        )
        return outside(q * (1 + dent[:, None] * k), r, th, 9)

    def behind(q, r, th):
        """The front view shows the widest place of the hair. Where the fringe is narrower, that lies behind it: there
        the hair stands out until it is as wide as drawn."""
        half, sine = of("half_all", r), np.maximum(np.sin(th), 1e-3)
        want = half + 7 * smoothstep(0, 14, half - of("half_bangs", r)) * smoothstep(60, 130, r) - 7
        a = np.arctan2(of("half_bangs", r), axis_far(r) - np.interp(r, *fold))[:, None] if fold else np.pi / 2
        a = np.clip(a, np.radians(70), np.radians(110))
        b = np.clip(a + np.radians(28), np.radians(100), np.radians(130))
        k = smoothstep(a, b, th[None]) * smoothstep(b + np.radians(45), b + np.radians(5), th[None])
        lift = np.where(k > 0.05, (want[:, None] / (q * sine) - 1) / np.maximum(k, 0.05), np.inf).min(1)
        new = q * (1 + gaussian_filter1d(np.clip(lift, 0, 0.6), 3.0, mode="nearest")[:, None] * k)
        return np.maximum(q, np.minimum(new, q[:, -1:] / np.maximum(-np.cos(th), 1e-3)))  # no deeper than the back

    def outside(q, r, th, gap):
        """Not below the skin. Over the crown the rings of the skull say nothing about the distance to it."""
        return q + np.maximum(skin(r, th) + gap - q, 0) * smoothstep(90, 130, r)[:, None]

    def skin(r, th):
        p = np.clip(r, 60, held)
        return np.stack(
            [
                oval(th, w, f, c, k, e)
                for w, f, c, k, e in zip(
                    bare(p, "w"), bare(p, "f"), axis(r), bare(p, "b"), bare(p, "p"), strict=True
                )
            ]
        )

    def near(r, th):
        m = axis(r)
        s0 = of("strand0", r) if strand else of("front", r)
        w3 = of("half_bangs", r)
        lock = np.stack(
            [oval(th, w3[i], min(s0[i], m[i] - 30), m[i], of("back", r)[i], 2.8) for i in range(len(r))]
        )
        q = whole(r, th)
        if strand:
            # From the front edge of the hanging lock on it is as wide as that lock and not as wide as all hair
            a = corner(r)[:, None]
            k = smoothstep(a - np.radians(14), a, th[None]) * smoothstep(split - 30, split + 30, r)[:, None]
            q = q + (np.maximum(lock, skin(r, th) + 7) - q) * k
        k = smoothstep(eye + 25, eye + 85, r)[:, None]
        return q + (lock - q) * k

    def axis_far(r):
        m = axis(r)
        c = of("mass", r) + 0.45 * (of("back", r) - of("mass", r))
        return m + (c - m) * smoothstep(split + 40, split + 130, r)

    def far(r, th):
        m = axis_far(r)
        half, back, mass = of("half_all", r), of("back", r), of("mass", r)
        q = outside(whole(r, th) - 7, r, th, 3)
        hang = np.stack([oval(th, half[i], min(mass[i], m[i] - 25), m[i], back[i], 2.4) for i in range(len(r))])
        k = smoothstep(split + 40, split + 100, r)[:, None]
        return np.maximum(behind(q + (hang - q) * k, r, th), 1.0)

    return Mantle(top, end, axis, near), Mantle(top, end, axis_far, far), split


class Hull:
    """Where hair is drawn in the front view and in the side view. A lock read from one of them has to agree with the
    other one too: along its unseen axis it is moved to where that drawing shows hair. fringe: the layer of the front
    view that holds what hangs before the ears."""

    def __init__(self, masks):
        self.x0, self.y0, self.step, self.rows, self.soft = masks["x0"], masks["y0"], masks["step"], {}, {}
        for key in ("front", "side", "fringe"):
            v = np.array([[c == "1" for c in row] for row in masks.get(key, masks["front"])])
            self.soft[key] = gaussian_filter(v.astype(float), 0.7)
            v = binary_opening(v, np.ones((1, 3), bool))  # single flying hairs do not count
            self.rows[key] = []
            for row in v:
                d = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
                self.rows[key].append(
                    [(masks["x0"] + a * self.step, masks["x0"] + (b - 1) * self.step) for a, b in d.reshape(-1, 2)]
                )

    def drawn(self, key, a, row):
        """How much a place of a drawing is hair, 0 to 1."""
        at = [(np.ravel(row) - self.y0) / self.step, (np.ravel(a) - self.x0) / self.step]
        return map_coordinates(self.soft[key], at, order=1, mode="constant").reshape(np.shape(a))

    def runs(self, key, row):
        i = int(round((row - self.y0) / self.step))
        return self.rows[key][i] if 0 <= i < len(self.rows[key]) else []

    def loose(self, deep=90.0):
        """The row from which the side view shows the fringe apart from the rest of the hair: below everything when
        both hang together."""
        for i, q in enumerate(self.rows["side"]):
            if len(q) > 1 and q[0][1] - q[0][0] < deep and i * self.step + self.y0 > 100:
                return i * self.step + self.y0
        return self.y0 + 2 * len(self.rows["side"]) * self.step

    def rest(self, y, row, s, deep=90.0):
        """How far back a fringe settles towards its tips: from the front edge of the hair before the face, as the side
        view shows it, to the middle of it. s runs from 0 at the root to 1 at the tip."""
        d = np.zeros(len(row))
        for i, (v, r) in enumerate(zip(y, row, strict=True)):
            q = self.runs("side", r)
            if q and q[0][1] - q[0][0] < deep and v < q[0][1]:
                d[i] = max(0.5 * (q[0][0] + q[0][1]) - v, 0)
        return gaussian_filter1d(d * smoothstep(0.45, 0.95, s), 3.0, mode="nearest")

    def nearest(self, key, v, row):
        """The run of hair next to each of these places, as its two ends. (nan, nan) in a row without hair."""
        found = []
        for a, r in zip(v, row, strict=True):
            q = self.runs(key, r)
            found.append(min(q, key=lambda t, a=a: max(t[0] - a, a - t[1])) if q else (np.nan, np.nan))
        return A(found, float).T

    def layer(self, v, row, before, most=40.0):
        """The mask that counts for every sample of a line that the side view shows. Hair before the ear (before, true
        or false) is drawn on the layer of the fringe: where nothing but the layer behind it shows, there is none.
        Unless the fringe is further away than `most`, then that hair was drawn on another layer."""
        s, e = self.nearest("fringe", v, row)
        return np.where(before & (np.maximum(s - v, v - e) < most), "fringe", "front")

    def path(self, key, v, row, stay=60.0, margin=8.0, stiff=1.5, least=-1e9, out=0):
        """v: the unseen coordinate of a line, sample by sample. Returns how far each sample moves, and how far from
        drawn hair it still is. The way along the line costs as well, so that it does not jump between two runs;
        where the drawings disagree by more than `stay` it rests where it is. Hair that ends before `least` is not
        for this line. out, 1 or -1, is the way out of the volume: a lock may lie deeper in the hair, but hardly
        float before it, so that this way costs three times as much. Not so for what is seen on the fringe: there the
        drawing says where it is. key: a mask, or one for every sample, see `layer`."""
        n, to, cost, key = len(v), [], [], np.broadcast_to(key, len(v))
        for a, r, k in zip(v, row, key, strict=True):
            q = [
                np.clip(a, s + min(margin, (e - s) / 2), e - min(margin, (e - s) / 2)) - a
                for s, e in self.runs(k, r)
                if e > least
            ]
            dear = 3.0 if k != "fringe" else 1.0
            to.append(A([*q, 0.0]))
            cost.append(np.r_[np.abs(q) * np.where(np.multiply(q, out) > 0, dear, 1.0), stay if q else 0.0])
        best, back = cost[0], []
        for i in range(1, n):
            w = best[None] + stiff * np.abs(to[i][:, None] - to[i - 1][None])
            k = w.argmin(1)
            back.append(k)
            best = w[np.arange(len(k)), k] + cost[i]
        k = int(best.argmin())
        move = np.empty(n)
        for i in range(n - 1, -1, -1):
            move[i] = to[i][k]
            if i:
                k = int(back[i - 1][k])
        move = gaussian_filter1d(move, 3.5, mode="nearest")
        off = np.array(
            [
                min((max(s - q, q - e, 0) for s, e in self.runs(k, r)), default=0.0)
                for q, r, k in zip(v + move, row, key, strict=True)
            ]
        )
        return move, off
