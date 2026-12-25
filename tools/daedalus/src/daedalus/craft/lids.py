"""Expressions, first part: lids, lashes and brows that are built again from moved lines.

An expression is written as the few lines of the face that move. Read them off a drawing of that expression, laid
over the standing face, into tables like those of `eyes`: (away, row) points from the inner corner to the outer one.
The functions here build the same parts from the moved lines and never change the order of the points. The standing
face stays as it is, and a part takes only what the lines change:

    moved = standing.points + lids.lashes(lines).points - lids.lashes(None).points

`Lids` suits a skin without holes, where the parts of `eyes` lie in front of it. `Rim` suits a triangle mesh with a
real hole for every eye. All heights are sheet pixels at an eye 83 pixels wide and grow with `scale`.
"""

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components

from .curves import along, smoothstep, steps, table, unit
from .eyes import LASH, SHUT, ribbon
from .patch import Relax, edges, inside, loops
from .pieces import Piece, quads


def inner_edge(line, width, *, lap=0.5, steep=0.45):
    """How far the upper edge of a drawn line lies above its middle, as (away, height) pairs.

    A drawing of the lower lid shows this edge against the white. `lap` lets the white reach under the line.
    """
    p = np.asarray(line, float)
    t = np.gradient(p, axis=0)
    level = np.abs(t[:, 0]) / np.linalg.norm(t, axis=1)
    return sorted(
        (a, max(0.5 * w / max(c, steep) - lap, 0.0)) for (a, _), w, c in zip(p, width, level, strict=True)
    )


def border(points, *, rings=13):
    """The upper and the lower edge of a standing `Eye.plate` as (away, row) tables, read from its first ring."""
    ring = np.asarray(points, float).reshape(rings, -1, 3)[0]
    a, y, n = np.abs(ring[:, 0]), ring[:, 2], len(ring)
    i, j = int(a.argmin()), int(a.argmax())
    ways = np.arange(i, i + (j - i) % n + 1) % n, np.arange(i, i - (i - j) % n - 1, -1) % n
    return sorted((np.c_[np.maximum.accumulate(a[k]), y[k]] for k in ways), key=lambda t: t[:, 1].mean())


def ordered(line):
    """The points of a line from the nose outwards, also for one that was read into an array."""
    return sorted(map(tuple, line))


def _thinning(n, widths):
    # The widths of a single lash at its root, middle and tip, for n points
    return np.interp(np.linspace(0, 1, n), [0, 0.5, 1], widths)


class Lids:
    """The parts of one `eyes.Eye` with its lines moved. crease and lower are its other standing lines.

    `lines` is a dict that names only what moves. None is the standing eye.

    under, over    lower and upper edge of the upper lash band (see `pointed`)
    crease         the line above the lashes. Left out, it follows them
    lower          the middle of the line along the lower lid
    white          the upper edge of that line, where the white ends (see `inner_edge`)
    inner, outer   how far from the middle of the face the tips of the white lie
    shut           True folds the white and the lower lid away behind the lashes
    width          factors for the lines: dict(crease=, lower=, spikes=, hairs=). 0 removes a line
    """

    def __init__(self, eye, *, crease, lower):
        self.eye, self.k, self.side = eye, eye.k, eye.side
        self._crease, self._lower = table(ordered(crease)), table(ordered(lower))
        self.span = min(a for a, _ in lower), max(a for a, _ in lower)

    # ---- Lines
    def pointed(self, under, over, tip, *, inner=((0, 0.8), (6, 2.1), (11, 3.8)), clear=14.0, thin=0.5):
        """Lash lines read off a drawing, finished so that the band ends in a point at both corners.

        tip is the row of the outer point. inner gives the height of the band at a few distances from the inner
        corner. Points of `over` nearer than `clear` to that corner are left out, and so is what reaches the outer one.
        """
        u, a, b = self.k, self.eye.first, self.eye.last
        low = [(a, y) for p, y in under if p <= a][-1:] + [(p, y) for p, y in under if a < p < b]
        low = low + [(b, tip + thin * u)]
        start = [(a + d * u, float(steps(low, a + d * u)) - h * u) for d, h in inner]
        return dict(under=low, over=start + [q for q in over if a + clear * u < q[0] < b] + [(b, tip)])

    def closed(self, under=None, *, thin=0.60, least=0.7, most=4.2, spikes=1.0, n=48):
        """The lines of a closed eye: a blink down to the line `Eye.shut`, or the arc of a broad smile.

        under is the lower edge of the lashes as drawn in that expression. The line of the lower lid fades and goes to
        where `white` folds the white away, behind the lashes. If it went anywhere else, skin would open between the
        two on the way there. spikes=0 lets the single lashes at the outer corner go too, for a drawing whose closed
        eyes have none.
        """
        eye, u, a = self.eye, self.k, np.linspace(self.eye.first, self.eye.last, n)
        if under is None and eye.shut is None:
            raise ValueError("a closed eye needs its line: Eye(shut=...), or under")
        line = table(ordered(eye.shut)) if under is None else table(under)
        end = line(a) + (1.1 * u if under is None else 0.0)
        high = np.clip(thin * (steps(eye.under, a) - steps(eye.over, a)), least * u, most * u)
        low = np.linspace(*self.span, n)
        lower = np.interp(low, a, end) - 1.4 * u
        lines = dict(under=np.c_[a, end], over=np.c_[a, end - high], lower=np.c_[low, lower])
        return dict(lines, shut=True, width=dict(lower=0, hairs=0, spikes=spikes))

    def shift(self, lines, away):
        """How far down the lines go at these places: under, over, crease, lower."""
        z = np.zeros_like(np.asarray(away, float))
        if not lines:
            return z, z, z, z
        under = table(lines["under"])(away) - steps(self.eye.under, away) if "under" in lines else z
        over = table(lines["over"])(away) - steps(self.eye.over, away) if "over" in lines else under
        if "crease" in lines:
            crease = table(lines["crease"])(away) - self._crease(away)
        else:
            crease = np.where(over < 0, 0.9 * over, 0.35 * over)
        return under, over, crease, table(lines["lower"])(away) - self._lower(away) if "lower" in lines else z

    def rims(self, lines, away, lower):
        """The rows of both edges of the opening, for `gaze.Gaze`. lower is the lower edge of the standing white,
        see `border`."""
        top = steps(self.eye.under, away) + self.shift(lines, away)[0]
        return top, table(lines["white"])(away) if lines and "white" in lines else steps(lower, away)

    def _clear(self, lines, away):
        # Moved lashes keep more distance. Their thin tips would sink into the coarser skin elsewhere
        if not lines:
            return 0.0
        under, over = self.shift(lines, away)[:2]
        return 0.6 * self.k * smoothstep(0.5 * self.k, 3.0 * self.k, np.abs(under) + np.abs(over))

    def _root(self, lines, away):
        # The lid starts above the lashes. It goes up with them and stays when they go down
        return steps(self.eye.over, away) + 0.4 * self.k + np.minimum(self.shift(lines, away)[1], 0)

    def front(self, lines, away, row):
        """Depth of the face around the eye. A lowered lid is a little round between its root and its edge."""
        eye, u = self.eye, self.k
        away, row = np.broadcast_arrays(np.asarray(away, float), np.asarray(row, float))
        x = self.side * away
        skin = eye.depth(x, row)
        if not lines or "under" not in lines:
            return skin
        down = self.shift(lines, away)[0]
        s = smoothstep(0.4 * u, 4.0 * u, down)
        top, end = self._root(lines, away), steps(eye.under, away) + down
        e, high = eye.arch(away), np.maximum(end - top, 0.8 * u)
        v = (row - top) / high
        q = np.clip(v, 0, 1)
        rest = self._lower(away) if eye.shut is None else steps(eye.shut, away)
        whole = np.maximum(rest - steps(eye.over, away) - 0.4 * u, 1.0 * u)
        t = (1 - q) * (eye.depth(x, top) - 0.2 * u * e) + q * (eye.depth(x, end) - 1.2 * u * e)
        t = t - 1.5 * u * np.clip(high / whole, 0, 1) * e * np.sin(np.pi * q)
        t = np.where(v > 1, skin - 1.2 * u * e * np.exp(-np.maximum(row - end, 0) / (3.0 * u)), t)
        t = np.minimum(t, skin - 0.12 * u - 0.7 * u * e * smoothstep(0.0, 0.25, v))
        return skin * (1 - s) + t * s

    # ---- Surfaces
    def lashes(self, lines=None, *, profile=LASH, lowered=SHUT, n=110, ease=1.2):
        """The band of the upper lashes, as `Eye.lashes`. It stands out less when it is lowered."""
        eye, u, a = self.eye, self.k, np.linspace(self.eye.first, self.eye.last, n)
        down, lift = self.shift(lines, a)[:2]
        both = steps(eye.under, a) + down, steps(eye.over, a) + lift
        low, up = (gaussian_filter1d(q, ease, mode="nearest") for q in both)
        k, s, more = eye.arch(a), smoothstep(0.4 * u, 4.0 * u, down), self._clear(lines, a)
        rows = [(None, 0.2, 0.2), *((v, o, c) for (v, o), (_, c) in zip(profile, lowered, strict=True))]
        out = []
        for v, o, c in rows:
            y = low - 0.4 * u if v is None else low + (up - low) * v
            t = self.front(lines, a, y) - more - (0.15 * (1 - s) + 0.12 * s) * u - (o * (1 - s) + c * s) * u * k
            out.append(np.stack([self.side * a, t, y], axis=-1))
        return Piece(np.stack(out[::-1]).reshape(-1, 3), quads(len(rows), n, flip=self.side < 0))

    def _sheet(self, away, depth, row, uv_at, painted):
        f = quads(*row.shape, flip=self.side < 0)
        uv = None if uv_at is None else uv_at(self.side * away.ravel(), painted.ravel())[f]
        return Piece(np.stack([self.side * away, depth, row], axis=-1).reshape(-1, 3), f, uv)

    def cover(self, lines=None, *, span, uv_at=None, n=72, m=11):
        """The upper lid between span = (first, last) away. It is folded behind the lashes of the standing eye.

        uv_at(across, row) finds a place on the skin picture. The lid shows what is painted where it lies when the
        eye is closed.
        """
        eye, u, a = self.eye, self.k, np.linspace(*span, n)
        down, top = self.shift(lines, a)[0], self._root(lines, a)
        end = steps(eye.under, a) + down - 0.5 * u
        v = np.linspace(0, 1, m)[:, None]
        y = top + np.maximum(end - top, 0.05 * u) * v
        first = self._root(None, a)
        painted = first + (steps(eye.shut, a) + 0.2 * u - first) * v if eye.shut is not None else y
        a = np.broadcast_to(a, y.shape)
        t = self.front(lines, a, y) - 0.14 * u * eye.arch(a) * (1 - smoothstep(0.4 * u, 4.0 * u, down))
        return self._sheet(a, t, y, uv_at, painted)

    def pouch(self, lines=None, *, span, uv_at=None, deep=3.0, n=64, m=7):
        """The lower lid. It hides behind the skin, and covers the white where a smile pushes it up."""
        u, a = self.k, np.linspace(*span, n)
        lift, base, v = self.shift(lines, a)[3], self._lower(a), np.linspace(0, 1, m)[:, None]
        y = base + np.minimum(lift, 0) * (1 - v) + np.maximum(lift, 0) + deep * u * v
        a = np.broadcast_to(a, y.shape)
        out = (0.25 + (0.62 + 0.55 * np.sin(np.pi * v)) * self.eye.arch(a)) * u
        t = self.eye.depth(self.side * a, y) + 0.25 * u - out * smoothstep(0.2 * u, 2.0 * u, -lift)
        return self._sheet(a, t, y, uv_at, base + deep * u * v + 0.6 * u)

    def white(self, lines, points, edges=None, *, corners=None, outer_from=None, middle=None, opening=None, lap=0.2,
              rings=13):  # fmt: skip
        """The points of `Eye.plate` between moved lids. Every point keeps its share of the height.

        edges   tables of the upper and the lower edge of the standing white, if not `border` of the points
        corners   (inner, outer) tips of the white, where the standing lines meet. `lines` may move them
        outer_from   where the stretch towards the outer tip begins
        middle, opening   the place where the eye is measured and how far it is open there at rest: a wider eye gets
                a rounder inner corner, or it looks cut out with scissors
        lap     how far the lower half reaches over the upper one on the middle line, which would open when it bends

        The picture must be read from the moved place, not from the old one, or the iris would be stretched.
        """
        p = np.asarray(points, float)
        if not lines:
            return p.copy()
        u, a, y = self.k, np.abs(p[:, 0]), p[:, 2]
        a0, a1 = a.min(), a.max()
        tips = (a0, a1) if corners is None else corners
        inner, outer = lines.get("inner", tips[0]), lines.get("outer", tips[1])
        far = a1 - 0.27 * (a1 - a0) if outer_from is None else outer_from
        mid = 0.5 * (a0 + a1) if middle is None else middle
        own = edges is None
        edges = border(p, rings=rings) if own else edges
        top, low = steps(edges[0], a), steps(edges[1], a)
        rest = float(steps(edges[1], mid) - steps(edges[0], mid)) if opening is None else opening
        f = np.where(low - top > 0.4 * u, (y - top) / np.maximum(low - top, 0.4 * u), 0.5)
        f = np.clip(f, 0, 1) if own else f
        up = table(lines["under"]) if "under" in lines else (lambda x: steps(self.eye.under, x))
        down = table(lines["white"]) if "white" in lines else (lambda x: steps(edges[1], x))
        r = 3.0 * u + 3.0 * u * np.clip(f, 0, 1) + 0.35 * max(float(down(mid) - up(mid)) - rest, 0.0)
        k = np.clip((a - a0) / r, 0, 1)
        slid = a + (inner - a0) * (1 - smoothstep(a0 + r, a0 + r + 12 * u, a))
        x = np.where(k < 1, inner + r * (1 - np.sqrt(1 - k * k)), slid)
        x = x + (outer - a1) * smoothstep(far, a1, a)
        y0, y1 = up(x) - 1.0 * u, np.maximum(down(x) + 0.4 * u, up(x) - 0.9 * u)
        start = 0.5 * (up(inner + 3.0 * u) + down(inner + 6.0 * u))
        row, back = start + (y0 + f * (y1 - y0) - start) * k, 0.0
        if lines.get("shut"):
            row, back = up(x) - 1.6 * u + 0.2 * u * f, 0.3 * u
        x = np.sign(p[:, 0]) * x
        out = np.stack([x, p[:, 1] + self.eye.depth(x, row) - self.eye.depth(p[:, 0], y) + back, row], axis=-1)
        if lap and len(p) % rings == 0:
            first, last = p.reshape(rings, -1, 3)[[0, -1]]
            within = np.abs(last[:, 0] - 0.5 * (last[:, 0].min() + last[:, 0].max())) < 0.499 * np.ptp(last[:, 0])
            out.reshape(rings, -1, 3)[-1, (first[:, 2] > last[:, 2]) & within, 2] -= lap * u
        return out

    # ---- Lines around the eye. The middle of a line moves before it becomes a band, so its width stays true
    def _moved(self, lines, points, which, at=None):
        return [
            (a, y + float(self.shift(lines, np.array(a if at is None else at, float))[which])) for a, y in points
        ]

    def _wide(self, lines, name):
        return (lines or {}).get("width", {}).get(name, 1)

    def _low(self, lines):
        # Lines of the lower lid come forward with it, and hide behind the skin of a closed eye
        def depth(x, y):
            a = np.abs(np.asarray(x, float))
            t = self.front(lines, a, y)
            if lines:
                t = t - 1.25 * self.k * self.eye.arch(a) * smoothstep(
                    0.2 * self.k, 2.0 * self.k, -self.shift(lines, a)[3]
                )
            return t + (2.0 * self.k if (lines or {}).get("shut") else 0.0)

        return depth

    def crease(self, lines, points, width, *, rise=0.4, base=0.12, n=70):
        """The line above the lashes, or a second one."""

        def depth(x, y):
            return self.front(lines, np.abs(x), y)

        wide = np.asarray(width, float) * self._wide(lines, "crease")
        return ribbon(
            depth, self.side, self._moved(lines, points, 2), wide, rise=rise * self.k, base=base * self.k, n=n
        )

    def lower(self, lines, points, width, *, rise=0.5, base=0.42, n=90):
        """The line along the lower lid. Its outer end is tucked in behind the moved lashes."""
        q, wide = self._moved(lines, points, 3), np.array(width, float) * self._wide(lines, "lower")
        if lines and "under" in lines:
            i = 0 if points[0][0] > points[-1][0] else -1
            a = points[i][0] + 2.4 * self.k
            over = lines.get("over", self.eye.over)
            q[i] = (a, float(steps(lines["under"], a) * 0.6 + steps(over, a) * 0.4))
            wide[i] = 3.0 * self.k * self._wide(lines, "lower")
        return ribbon(self._low(lines), self.side, q, wide, rise=rise * self.k, base=base * self.k, n=n)

    def spike(self, lines, points, width, *, rise=(2.4, 0.5), base=0.3, n=22, stiff=True):
        """A single lash that starts within the band. It keeps its place there, and gets thinner with the band.

        stiff moves it as one with its root. Without that, each of its points goes with the band right there, which
        pulls it long wherever the band moves unevenly, as at the outer corner of a blink. A lash that a shape does
        not show (its factor in `width` is 0) draws back into the band.
        """
        eye, u, wide = self.eye, self.k, self._wide(lines, "spikes")
        q = self._moved(lines, points, 1, points[0][0] if stiff else None)
        if lines:
            a = np.array([float(points[0][0])])
            down, lift = (float(v[0]) for v in self.shift(lines, a)[:2])
            low, up = float(steps(eye.under, a)[0]), float(steps(eye.over, a)[0])
            before, after = max(low - up, 0.3 * u), max(low + down - up - lift, 0.05 * u)
            f = np.clip((points[0][1] - up) / before, 0, 1)
            q = [(x, y + up + f * after - points[0][1]) for x, y in q]
            wide *= float(np.clip(after / before, 0.3, 1))
            if not wide:
                q = [(q[0][0] + 0.01 * (x - q[0][0]), q[0][1] + 0.01 * (y - q[0][1])) for x, y in q]

        def depth(x, y):
            return self.front(lines, np.abs(x), y) - self._clear(lines, np.abs(x))

        thick = _thinning(len(q), [width * wide, 0.62 * width * wide, 0.04])
        return ribbon(depth, self.side, q, thick, rise=np.linspace(*rise, n) * u, base=base * u, n=n)

    def hair(self, lines, points, width, *, rise=0.4, base=0.35, n=14):
        """A single lash of the lower lid. It moves as one with its root, and shrinks towards it."""
        k, q = self._wide(lines, "hairs"), self._moved(lines, points, 3, points[0][0])
        if k < 1:
            (x, y), s = q[0], max(k, 0.05)
            q = [(x + (a - x) * s, y + (b - y) * s) for a, b in q]
        thick = _thinning(len(q), [width * k, 0.7 * width * k, 0.04])
        return ribbon(self._low(lines), self.side, q, thick, rise=rise * self.k, base=base * self.k, n=n)


# ---- Brows
def brow(depth, side, middle, half, *, lift=0.45, rise=0.35, columns=7):
    """A brow as a band in front of the skin, from the points along its middle and half its width at each of them."""
    c, w = np.asarray(middle, float), np.asarray(half, float)
    t = unit(np.gradient(c, axis=0))
    e = np.stack([-t[:, 1], t[:, 0]], axis=1)
    u = np.linspace(-1, 1, columns)
    q = c[:, None] + e[:, None] * (w[:, None] * u[None])[..., None]
    x, y = side * q[..., 0], q[..., 1]
    v = np.stack([x, depth(x, y) - lift - rise * (1 - u[None] ** 2), y], axis=-1).reshape(-1, 3)
    f = quads(len(c), columns, flip=side < 0)
    uv = np.stack([np.repeat(np.linspace(0, 1, len(c)), columns), 0.5 - 0.5 * np.tile(u, len(c))], axis=-1)
    return Piece(v, f, uv[f])


def carry(standing, line=None, *, wide=1.0, n=80, sub=60):
    """A standing brow, (away, row, half width), laid along another line. Returns what `brow` needs."""
    t = np.array(standing, float)
    if line is None:
        t[:, 2] *= wide
    else:
        s = np.linspace(0, 1, sub)
        at = along(t[:, :2], s)[:, 0]
        t = np.c_[along(line, s), np.interp(at, t[:, 0], t[:, 2]) * wide]
    c = along(t[:, :2], np.linspace(0, 1, n))
    return c, np.interp(c[:, 0], t[:, 0], t[:, 2])


def brush(line, width, *, share=None, n=72):
    """A brow in one stroke of a brush: full at once, even to its middle, then thinner to the tip.

    Use it when a fringe hides the standing brow, so that its own widths tell nothing.
    """
    s = np.linspace(0, 1, n) if share is None else np.asarray(share, float)
    half = 0.5 * width * (0.10 + 0.90 * smoothstep(-0.03, 0.045, s))
    return along(line, s), half * (1 - 0.63 * smoothstep(0.5, 0.86, s)) * (1 - 0.8 * smoothstep(0.86, 1, s))


# ---- Skins with holes
class Lines:
    """The standing lines around a hole, and how far an expression moves them.

    under, over, crease as in `Lids`. white is the edge of the lower lid towards the eye (`inner_edge`, lap=0).
    tip      (away, row) where the upper lashes end outside
    ends     (first, last) away, beyond both corners: at least 5 pixels outside the tip. Movements end there
    corner   the inner corner of the eye. crease_in and lower_in are the stretches on which these two lines are read:
             the corners of the eye lie between the movements of both lids
    """

    def __init__(self, *, under, over, crease, white, tip, ends, corner, crease_in, lower_in, scale=1.0):
        self._under, self._over = ordered(under), ordered(over)
        if not (ends[0] < self._under[0][0] and tip[0] + 5 * scale < ends[1]):
            raise ValueError("ends lie beyond both corners of the eye, 5 pixels or more outside its tip")
        self._crease, self._white = table(ordered(crease)), table(ordered(white))
        self.tip, self.ends, self.corner, self.k = tip, ends, corner, scale
        self.crease_in, self.lower_in = crease_in, lower_in

    def under(self, away):
        return steps(self._under, away)

    def over(self, away):
        return steps(self._over, away)

    def crease(self, away):
        return self._crease(away)

    def white(self, away):
        return self._white(away)

    def moves(self, lines):
        """Four functions of away: how far down under, over, crease and white go.

        lines are read like those of `Lids`, with `tip`, the row of the outer end of the lashes. Movements are what
        counts, not places. The two eyes of a drawing differ by a pixel, so lines["read_on"] gives the `Lines` of the
        eye that was read, when it is the other one.
        """
        u, s, (first, last), end = self.k, lines.get("read_on") or self, self.ends, self.tip[0]
        tail = lines["tip"] - self.tip[1]
        low = [(a, y - float(s.under(a))) for a, y in lines["under"] if a < end]
        a1 = low[-1][0]
        if a1 < end - 14 * u:
            low += [(a1 + 9 * u, tail)]
        under = table([(first, low[0][1]), *low, (end, tail), (last, tail)])
        above = [q for q in lines["over"] if q[0] < end]
        a0, a1 = above[0][0], above[-1][0]
        start = min(first + 10 * u, a0 - 4 * u)
        up = [(first, float(under(first))), (start, float(under(start)))]
        up += [(a, y - float(s.over(a))) for a, y in above]
        over = table([*up, (max(end - 7 * u, a1 + 5 * u), tail), (last, tail)])
        q = [(a, y - float(s.crease(a))) for a, y in lines["crease"] if self.crease_in[0] <= a <= self.crease_in[1]]
        crease = table([(first, q[0][1]), *q, (last, q[-1][1])])
        if lines.get("shut"):

            def white(a):
                return self.under(a) + under(a) - 1.2 * u - self.white(a)

            return under, over, crease, white
        q = [(a, y - float(s.white(a))) for a, y in lines["white"] if self.lower_in[0] <= a <= self.lower_in[1]]
        return (
            under,
            over,
            crease,
            table([(first, 0.5 * q[0][1]), (self.corner, 0.5 * q[0][1]), *q, (last, q[-1][1])]),
        )

    def rims(self, lines, away):
        """The rows of both edges of the opening, for `gaze.Gaze`."""
        if not lines:
            return self.under(away), self.white(away)
        moves = self.moves(lines)
        return self.under(away) + moves[0](away), self.white(away) + moves[3](away)

    def follow(self, moves, away, row, shut=False):
        """How far places on the rim move: with the upper lid, the lower lid, or shares of both between them.

        A closed eye gathers both on one line behind the lashes.
        """
        low, down = self.under(away), self.white(away)
        f = np.clip((row - low) / np.maximum(down - low, 1.0 * self.k), 0, 1)
        if shut:
            return low + moves[0](away) - 0.2 * self.k - 1.2 * self.k * f - row
        return moves[0](away) * (1 - f) + moves[3](away) * f


class Rim:
    """The lids of a skin that is a triangle mesh with a real hole for the eye.

    The rim follows the lines, the skin around it follows the rim as heat spreads, and moved skin swells a little, as
    a lid does over an eyeball. Everything else around the eye is laid on the moved skin again.

    lines   standing `Lines` of this eye
    depth   front of the skin, depth(across, row). table is a smooth `patch.Depth` of it without the holes
    at      (away, row) of a place inside the hole
    box     (left, top, right, bottom): the skin that may move, in (away, row)
    """

    def __init__(
        self, lines, depth, side, points, triangles, *, at, box, table=None, near=2.0, swell=0.55, scale=1.0
    ):
        self.lines, self.depth, self.side, self.k, self.swell = lines, depth, side, scale, swell
        self.table = depth if table is None else table
        self.points = p = np.asarray(points, float)
        a, row = p[:, 0] * side, p[:, 2]
        rings = [q for q in loops(triangles) if inside(np.stack([a[q], row[q]], axis=1), [at])[0]]
        if not rings:
            raise ValueError("no hole of the skin lies around this place")
        self.rim = min(rings, key=lambda q: np.ptp(a[q]) * np.ptp(row[q]))
        loose = np.abs(p[:, 1] - self.table(p[:, 0], row)) < near * scale
        loose &= (a > box[0]) & (a < box[2]) & (row > box[1]) & (row < box[3])
        loose[self.rim] = False
        e, held = edges(triangles), np.zeros(len(p), bool)
        for i, j in ((0, 1), (1, 0)):
            held[e[loose[e[:, i]], j]] = True
        held &= ~loose
        held[self.rim] = False
        self.held = np.flatnonzero(held)
        keep = loose | held
        keep[self.rim] = True
        q = e[keep[e].all(axis=1)]
        net = sp.coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(p),) * 2)
        label = connected_components(net, directed=False)[1]
        self.free = np.flatnonzero(loose & np.isin(label, np.unique(label[self.rim])))
        fixed = np.r_[self.rim, self.held]
        self.zone, self._known = np.r_[self.free, fixed], {}
        self.relax = Relax(p[:, [0, 2]], e, self.free, fixed)

    def state(self, lines):
        """What an expression does here: the four movements, the way down of every skin point, and how far the moved
        skin swells at a place."""
        if id(lines) not in self._known:
            moves, r, n = self.lines.moves(lines), self.points[self.rim], self.zone
            edge = self.lines.follow(moves, np.abs(r[:, 0]), r[:, 2], bool(lines.get("shut")))
            down = self.relax(np.r_[edge, np.zeros(len(self.held))])
            swell = self.swell * self.k * smoothstep(0.3 * self.k, 5.0 * self.k, np.abs(down))
            q = np.stack([self.points[n, 0], self.points[n, 2] + down[n]], axis=1)
            linear, nearest = LinearNDInterpolator(q, swell[n]), NearestNDInterpolator(q, swell[n])

            def high(x, y):
                v = linear(x, y)
                return np.where(np.isfinite(v), v, nearest(x, y))

            self._known[id(lines)] = lines, moves, down, swell, high
        return self._known[id(lines)][1:]

    def skin(self, lines):
        """How every point of the skin moves."""
        _, down, swell, _ = self.state(lines)
        p, n, out = self.points, self.zone, np.zeros_like(self.points)
        out[n, 2] = down[n]
        out[n, 1] = self.table(p[n, 0], p[n, 2] + down[n]) - self.table(p[n, 0], p[n, 2]) - swell[n]
        return out

    def place(self, lines, points, down, *, lift=0.18):
        """How points near the eye move when they go `down` and are laid on the moved skin again."""
        p, y = np.asarray(points, float), points[:, 2] + down
        t = self.table(p[:, 0], y) - self.table(p[:, 0], p[:, 2]) - self.state(lines)[3](p[:, 0], y)
        t = t - lift * self.k * smoothstep(0.3 * self.k, 3.0 * self.k, np.abs(down))
        return np.stack([np.zeros(len(p)), t, down], axis=1)

    def with_rim(self, lines, away, row):
        """The way down of places on the rim, in the corners and on the lower lid."""
        return self.lines.follow(self.state(lines)[0], away, row, bool(lines.get("shut")))

    def with_lashes(self, lines, away, row):
        """The way down of places in the lash band. Outside, where it turns down, it goes with the lower lid."""
        under, over = self.state(lines)[0][:2]
        low, up = self.lines.under(away), self.lines.over(away)
        f = np.clip((row - up) / np.maximum(low - up, 0.8 * self.k), 0, 1)
        w = smoothstep(0.2 * self.k, 1.6 * self.k, row - low)
        return (over(away) * (1 - f) + under(away) * f) * (1 - w) + self.with_rim(lines, away, row) * w

    def with_crease(self, lines, away, row):
        return self.state(lines)[0][2](away)

    def stroke(self, lines, points, width, goes=None, *, rise=0.45, n=60, whole=False, hides=False):
        """A ribbon near the eye. goes is one of the `with_` functions, `with_rim` if left out. whole moves it as one
        piece with its root.

        hides takes the line behind the skin of a closed eye.
        """
        q, goes = points, goes or self.with_rim
        if lines and whole:
            d = float(goes(lines, *map(np.array, map(float, points[0]))))
            q = [(a, y + d) for a, y in points]
        elif lines:
            q = [(a, y + float(goes(lines, np.array(float(a)), np.array(float(y))))) for a, y in points]
        out = ribbon(self.depth, self.side, q, width, rise=rise * self.k, base=0.12 * self.k, n=n)
        if lines:
            p = out.points
            p[:, 1] -= self.state(lines)[3](p[:, 0], p[:, 2]) + 0.14 * self.k
            if hides and lines.get("shut"):
                p[:, 1] += 3.0 * self.k
        return out
