"""A lock as it was drawn on one view, in the round: its shape, its place and its paint.

A drawing gives two of the three coordinates of a lock. The third one comes from the volume of the hair, see `mantle`.
"""

from collections.abc import Callable

import numpy as np
from scipy.ndimage import (
    gaussian_filter1d,
    map_coordinates,
)

from ..craft.curves import F, noise, smoothstep, unit
from ..craft.locks import AROUND, OUT, Lock
from .mantle import Mantle

A = np.array
# For every view: the coordinate that it does not show (0 across, 1 back), and the way to the viewer
VIEWS = {"front": (1, (0, -1, 0)), "rear": (1, (0, 1, 0)), "left": (0, (1, 0, 0)), "right": (0, (-1, 0, 0))}


def rimmed(lock, least=0.30):
    """The width of the outline around a lock: full beside an edge with a drawn line, narrow beside one without."""
    r = lock.options.get("rim")
    if r is None:
        return 1.0
    a, b = (
        np.interp(np.linspace(0, 1, len(lock.s)), np.linspace(0, 1, len(r)), q)[:, None] for q in np.transpose(r)
    )
    return least + (1 - least) * (a * (0.5 - 0.5 * AROUND) + b * (0.5 + 0.5 * AROUND))


def pointed(b, least=12.0):
    """How much of its width every row of a lock keeps, so that it runs out to a tip where it is still broad in the round
    when it ends: a drawing that shows it edge-on has its tip, and does not see how broad it is there."""
    outer = b[:, : len(OUT)]
    wide = np.linalg.norm(np.diff(outer, axis=1), axis=-1).sum(1)
    centre = outer[:, len(OUT) // 2]
    step = np.linalg.norm(np.diff(centre, axis=0), axis=1)
    left = np.r_[np.cumsum(step[::-1])[::-1], 0.0]
    most = wide[left < 30].max()
    if most < least:
        return np.ones(len(b))
    want = most * np.sqrt(np.clip(left / (0.9 * most), 0, 1))
    return np.where(left < 0.9 * most, np.clip(want / np.maximum(wide, 1e-3), 0.015, 1), 1.0)


class Hung(Lock):
    """A lock that knows the volume it lies on. push(points, lock) keeps it in bounds, good is the share of it that no
    other drawing shows better."""

    shell: Mantle | None = None
    push: Callable | None = None
    good = 1.0


class ViewLock(Hung):
    """A lock drawn on one view. Its section is filled in on the drawing first and only then given a depth.

    axis is the coordinate that the drawing does not show, place(points, move) gives it, and view points to the
    viewer: where the surface turns away from the drawing the painted side is kept towards it, or the edges turn
    inside out. under is the length of its beginning that belongs under the others, see `rooted`. Above the row `solid`
    it reaches down to the layer underneath: where it is the outline of the head, and a neighbour lies deeper, the paper
    would show between the two.
    """

    under = 0.0
    solid = -np.inf

    def __init__(
        self, name, left, right, *, axis, place, view, move=0.0, ebb=0.0, free=0.0, source=None, **options
    ):
        """Per row: move, how far the lock goes along the unseen axis. ebb, 1 where another drawing shows no hair: the
        lock narrows to a tip there. free, 1 where it is a tip that leaves the outline: it keeps lying in the plane of
        its drawing. source: the point that all hair starts from, in the round, and the same point as this drawing
        shows it (across or back, row)."""
        super().__init__(name, left, right, **options)
        n = len(self.lift)
        self.axis, self.place, self.view = axis, place, A(view, float)
        self.move, self.ebb, self.free = (
            np.broadcast_to(np.asarray(v, float), n).copy() for v in (move, ebb, free)
        )
        self.level, self.source = self.lift.copy(), source
        self.turned = np.ones((n, len(OUT) - 1))

    def gather(self, b, wide=36.0):
        """Near the point where the hair starts the locks lie deeper than the outside of the hair: they come together
        there, along the axis that the drawing does not show."""
        if self.source is None:
            return b
        to, at = (A(v, float) for v in self.source)
        k = 1 - self.axis
        first = np.hypot(b[0, len(OUT) // 2, k] - at[0], b[0, len(OUT) // 2, 2] - at[1])
        g = smoothstep(0, wide, np.hypot(b[..., k] - at[0], b[..., 2] - at[1]))
        g = 1 - (1 - g) * smoothstep(50, 25, first)
        b = b.copy()
        b[..., self.axis] = to[self.axis] + (b[..., self.axis] - to[self.axis]) * g
        b[..., k] += (to[k] - at[0]) * (1 - g)
        b[..., 2] += (to[2] - at[1]) * (1 - g)
        return b

    def deep(self, b):
        d = self.place(b, self.move[:, None])
        # Where the lock ends anyway the place of the last piece of it holds, and the tip narrows this way as well
        on = np.flatnonzero(self.ebb < 0.6)
        if len(on):
            to = on[np.argmin(np.abs(np.arange(len(d))[:, None] - on[None]), axis=1)]
            c = d[to, len(OUT) // 2][:, None]
            d = c + (d[to] - c) * (self.size / self.size[to])[:, None]
        c = d[:, len(OUT) // 2][:, None]
        d = d + (c - d) * self.free[:, None]
        if self.view[1] < 0 and self.free.max() > 0:  # a flick at the side of the head goes back as well as out
            m = b[:, len(OUT) // 2]
            step = np.diff(np.abs(m[:, 0]), prepend=abs(m[0, 0]))
            steep = step / np.maximum(
                np.diff(self.s, prepend=-1e-6), 1e-6
            )  # a lock that only hangs wider does not turn back
            d = d + 0.8 * np.cumsum(np.maximum(step, 0) * self.free * smoothstep(0.45, 0.75, steep))[:, None]
        # Beside the head a small step outwards on the front view is a long way back: such a line must not waver
        return gaussian_filter1d(d, 4.0 if self.view[1] < 0 else 2.0, axis=0, mode="nearest")

    def mesh(self, shell, push=None):
        b = self.across()
        t = self.ebb
        self.size = 1 - 0.985 * t
        c = 0.5 * (self.L + self.R)[:, None]
        k = [i for i in range(3) if i != self.axis]
        b[..., k] = c[..., k] + (b[..., k] - c[..., k]) * self.size[:, None, None]
        b[..., self.axis] = self.deep(b)
        over = smoothstep(shell.low + 10, shell.low - 50, b[:, len(OUT) // 2, 2])[:, None, None]
        if over.any():  # there the section is filled between its two edges in the round
            f = (0.5 + 0.5 * AROUND)[None, :, None]
            b = b + (shell.dome(b[:, :1] * (1 - f) + b[:, len(OUT) - 1 : len(OUT)] * f) - b) * over
        b = self.gather(b)
        tip, c = pointed(b), b[:, len(OUT) // 2][:, None]
        b, self.size = c + (b - c) * tip[:, None, None], self.size * tip
        # No root end is ever seen: a lock comes out from under the others, or from the start of all hair
        first = np.inf if self.source is None else np.linalg.norm(b[0, len(OUT) // 2] - self.source[0])
        self.lift = (
            self.level
            - 4.0 * t
            - (self.level + 9.0) * smoothstep(45, 70, first) * smoothstep(24, 4, self.s - self.under)
        )
        n = shell.normal(b.reshape(-1, 3)).reshape(b.shape)
        # Where the surface turns away from its drawing a drawn line would be stretched to a broad stripe: how wide a
        # piece of the drawing is for the surface that it covers, between every two neighbouring points of the outer side
        e = np.diff(b[:, : len(OUT)], axis=1)
        flat = np.linalg.norm(e[..., k], axis=-1) / np.maximum(np.linalg.norm(e, axis=-1), 1e-6)
        flat = gaussian_filter1d(flat, 1.5, axis=0, mode="nearest")
        flat = flat + (1 - flat) * self.free[:, None]
        self.turned = smoothstep(0.12, 0.35, flat) * flat**0.8
        side = np.sqrt(np.maximum(1 - (n @ self.view) ** 2, 0))[..., None]
        n = unit(n + self.view * (0.8 * smoothstep(0.60, 0.95, side)))
        n = unit(n + (self.view - n) * self.free[:, None, None])
        keep = self.bulge, self.thick
        deep = (self.lift + 6.0) * (1 - self.free) * smoothstep(35, -35, b[:, len(OUT) // 2, 2] - self.solid)
        self.bulge, self.thick = self.bulge * self.size, np.maximum(self.thick, deep) * self.size
        p = self.thicken(b, n)
        self.bulge, self.thick = keep
        self.P, self.N = (p if push is None else push(p, self)), n
        return self.P

    def weight(self):
        return super().weight() * np.clip(self.size * 2.5, 0, 1)[:, None] * rimmed(self)


class Read:
    """Paints a lock from colours that were read along and across it, its own inner lines and its outline."""

    SETTINGS = ("tones", "strokes", "edge", "shadow", "rim", "pen")

    def __init__(self, ink, levels=(), grain=0.0, crisp=0.6):
        """levels: the steps of lightness of the drawing. grain: how much a single hair differs from its place."""
        self.ink, self.levels, self.grain, self.crisp = A(ink, F), A(levels, F), float(grain), crisp

    def stepped(self, v):
        """Lightness pulled towards the steps of the drawing, with narrow passages between them."""
        c = self.levels
        i = np.clip(np.searchsorted(c, v) - 1, 0, len(c) - 2)
        t = (v - c[i]) / np.maximum(c[i + 1] - c[i], 1e-3)
        s = np.clip((np.clip(t, 0, 1) - 0.5) * 3.2 + 0.5, 0, 1)
        s = s * s * (3 - 2 * s)
        return np.where((t >= 0) & (t <= 1), c[i] + (c[i + 1] - c[i]) * s, v)

    @staticmethod
    def weights(at, n):
        """Catmull-Rom weights that take n even places to the places `at` (0..n-1)."""
        i = np.clip(np.floor(at).astype(int), 0, n - 2)
        t = np.clip(at - i, 0, 1)
        w = np.stack(
            [
                -0.5 * t + t**2 - 0.5 * t**3,
                1 - 2.5 * t**2 + 1.5 * t**3,
                0.5 * t + 2 * t**2 - 1.5 * t**3,
                -0.5 * t**2 + 0.5 * t**3,
            ],
            1,
        )
        m = np.zeros((len(at), n), F)
        for k in range(4):
            np.add.at(m, (np.arange(len(at)), np.clip(i + k - 1, 0, n - 1)), w[:, k])
        return m

    def __call__(self, canvas, cover=None):
        lock, o = canvas.lock, canvas.lock.options
        t = A(o["tones"], F)
        v = np.clip(canvas.s / canvas.length, 0, 1)
        bv, bu = (
            self.weights(v * (t.shape[0] - 1), t.shape[0]),
            self.weights((canvas.u * 0.5 + 0.5) * (t.shape[1] - 1), t.shape[1]),
        )
        im = np.einsum("hn,nmc,wm->hwc", bv, t, bu, optimize=True).astype(F)
        if (
            getattr(lock, "turned", None) is not None
        ):  # nor is a streak along an edge that turns away from its drawing
            away = 1 - np.stack([np.interp(v, np.linspace(0, 1, len(q)), q) for q in lock.turned[:, [0, -1]].T], 1)
            away = (
                np.where(canvas.u[None] < 0, away[:, :1], away[:, 1:])
                * smoothstep(0.35, 0.95, np.abs(canvas.u))[None]
            )
            im += (np.median(im[:, np.abs(canvas.u) < 0.6], axis=1)[:, None] - im) * away[..., None].astype(F)
        half, k = canvas.half, lock.k
        x = canvas.u[None] * half[:, None]
        if len(self.levels) > 1:
            q = np.broadcast_to((canvas.u * 0.5 * canvas.widest)[None], (canvas.h, canvas.wide)).astype(F)
            along = np.broadcast_to(canvas.s[:, None], q.shape).astype(F)
            hair = 1.1 * (noise(q, along, 1.1, 70, lock.seed + 5) - 0.5) + 0.9 * (
                noise(q, along, 2.6, 110, lock.seed + 9) - 0.5
            )
            lum = im @ A([0.299, 0.587, 0.114], F)
            want = lum + hair * 1.7 * self.grain
            want = want + (self.stepped(want) - want) * self.crisp
            im = im * (want / np.maximum(lum, 1))[..., None]
        for q in o.get("strokes", ()):
            q = np.asarray(q)
            rows = np.flatnonzero((v >= q[0, 0]) & (v <= q[-1, 0]))
            if len(rows) < 4:
                continue
            c = (np.interp(v[rows], q[:, 0], q[:, 1]) * 2 - 1) * half[rows]
            e = np.clip(np.minimum(v[rows] - q[0, 0], q[-1, 0] - v[rows]) * canvas.length / 14, 0, 1)
            w = 0.62 * o.get("pen", 1.0) * e * np.clip(np.interp(v[rows], q[:, 0], q[:, 2]), 0.2, 1.2)
            if getattr(lock, "turned", None) is not None:
                at = np.interp(
                    np.interp(v[rows], q[:, 0], q[:, 1]) * 2 - 1,
                    0.5 * (OUT[1:] + OUT[:-1]),
                    np.arange(len(OUT) - 1),
                )
                w = w * map_coordinates(
                    lock.turned, [v[rows] * (len(lock.turned) - 1), at], order=1, mode="nearest"
                )
            on = np.clip((w[:, None] - np.abs(x[rows] - c[:, None])) * k + 0.5, 0, 1) * np.clip(
                w[:, None] * k, 0, 1
            )
            im[rows] += (self.ink - im[rows]) * (0.85 * on)[..., None]
        if cover is not None and o.get("shadow", 0.0):
            im = im * (1 - o["shadow"] * canvas.spread(cover)[..., None])
        d = (1 - np.abs(canvas.u))[None] * half[:, None]
        w = (o.get("edge", 0.5) * np.clip(half / 5, 0.25, 1) * smoothstep(0, lock.fade, canvas.s))[:, None]
        if o.get("rim") is not None:  # a line runs along an edge only where one was drawn
            r = np.stack([np.interp(v, np.linspace(0, 1, len(o["rim"])), q) for q in np.transpose(o["rim"])], 1)
            if getattr(lock, "turned", None) is not None:
                r = r * np.stack([np.interp(v, np.linspace(0, 1, len(q)), q) for q in lock.turned[:, [0, -1]].T], 1)
            w = w * np.where(canvas.u[None] < 0, r[:, :1], r[:, 1:])
        on = np.clip((w - d) * k + 0.5, 0, 1) * np.clip(w * k, 0, 1)
        im += (self.ink - im) * (0.9 * on)[..., None]
        return np.clip(im, 0, 255)


def tuck(v, view, shell, low):
    """Edges read from a drawing pulled into the outline of the shell over the crown, where a point beside it would
    stand up as a fin. v is (across or back, row); rows below `low` are left alone."""
    v = A(v, float)
    c = np.array([np.interp(150, shell.rows, shell.mid) if VIEWS[view][0] == 0 else 0.0, 150.0])
    k = np.linspace(1.0, 0.80, 41)
    p = c + (v - c)[None] * k[:, None, None]
    a, r = p[..., 0], p[..., 1]
    if VIEWS[view][0] == 1:
        inside = np.abs(a) <= np.interp(r, shell.rows, shell.W) - 0.5
    else:
        inside = (a >= np.interp(r, shell.rows, shell.F) + 0.5) & (a <= np.interp(r, shell.rows, shell.B) - 0.5)
    inside &= r >= shell.top + 1
    i = np.where(inside.any(0), inside.argmax(0), 0)
    s = 1 + (k[i] - 1) * smoothstep(low, low - 40, v[:, 1])
    v = c + (v - c) * gaussian_filter1d(s, 1.0, mode="nearest")[:, None]
    if VIEWS[view][0] == 0:
        # The hair of both sides meets in the middle of the crown: an edge close to the outline runs along it
        t = np.interp(v[:, 0], np.r_[shell.F[::-1], shell.B], np.r_[shell.rows[::-1], shell.rows])
        d = np.maximum(v[:, 1] - t, 0)
        v[:, 1] = np.where(v[:, 1] < low, np.minimum(t, v[:, 1]) + d * smoothstep(1, 12, d), v[:, 1])
    return v


def lock_from(name, q, view, place, *, lift, paint, group, mirror=False, seed=0, shell=None, low=150.0, **options):
    """A `ViewLock` from one entry of the reading."""
    axis, look = VIEWS[view]
    left, right = (tuck(A(q[k], float), view, shell, low) for k in ("left", "right"))
    tones, strokes = A(q["tones"], F), [A(v, float) for v in q["lines"]]
    rim = A(q["edge"], float) if "edge" in q else None
    if mirror:
        left, right, tones, rim = right, left, tones[:, ::-1], None if rim is None else rim[:, ::-1]
        strokes = [np.column_stack([v[:, 0], 1 - v[:, 1], v[:, 2:]]) for v in strokes]
    p = [np.zeros((len(left), 3)) for _ in range(2)]
    for a, v in zip(p, (left, right), strict=True):
        a[:, 1 - axis], a[:, 2] = v[:, 0], v[:, 1]
    out = ViewLock(
        name,
        *p,
        axis=axis,
        place=place,
        view=look,
        lift=lift,
        paint=paint,
        group=group,
        seed=seed,
        tones=tones,
        strokes=strokes,
        rim=rim,
        **options,
    )
    out.shell = shell
    return out


def middle(q, view, place, move=0.0):
    """The centre line of a lock in the round and its width."""
    axis, _ = VIEWS[view]
    c = 0.5 * (A(q["left"]) + A(q["right"]))
    p = np.zeros((len(c), 3))
    p[:, 1 - axis], p[:, 2] = c[:, 0], c[:, 1]
    p[:, axis] = place(p, move)
    return p, np.linalg.norm(A(q["left"]) - A(q["right"]), axis=1)


def piece_of(q, a, b, tl=None, tr=None):
    """The stretch a..b of a reading entry, sample by sample, with its edges pulled in to the parts tl and tr of the
    way from the middle. Its colours and inner lines keep their places."""
    n = len(q["left"])
    at = np.linspace(a, b, n)
    k = np.arange(n)

    def take(v):
        return np.stack([np.interp(at, k, A(v, float)[:, j]) for j in range(np.shape(v)[1])], 1)

    left, right = take(q["left"]), take(q["right"])
    tl, tr = (np.ones(n) if v is None else np.interp(at, k, v) for v in (tl, tr))
    c = 0.5 * (left + right)
    u0, u1 = 0.5 - 0.5 * tl, 0.5 + 0.5 * tr
    tone = A(q["tones"], float)
    m, w = tone.shape[:2]
    rows = at / (n - 1) * (m - 1)
    u = (u0[:, None] + (u1 - u0)[:, None] * np.linspace(0, 1, w)) * (w - 1)
    tones = np.stack(
        [
            map_coordinates(tone[..., j], [np.broadcast_to(rows[:, None], u.shape), u], order=1, mode="nearest")
            for j in range(3)
        ],
        -1,
    )
    lines = []
    for v in q["lines"]:
        v = A(v, float)
        i = v[:, 0] * (n - 1)
        s = (i - a) / max(b - a, 1e-6)
        x0, x1 = np.interp(i, at, u0), np.interp(i, at, u1)
        x = (v[:, 1] - x0) / np.maximum(x1 - x0, 1e-3)
        ok = (s >= 0) & (s <= 1) & (x > 0.03) & (x < 0.97)
        d = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        lines += [np.column_stack([s[i0:i1], x[i0:i1], v[i0:i1, 2:]]) for i0, i1 in d.reshape(-1, 2) if i1 - i0 > 1]
    out = dict(q, left=c + (left - c) * tl[:, None], right=c + (right - c) * tr[:, None], tones=tones, lines=lines)
    if "edge" in q:  # where an edge was pulled in it is a new one
        e = A(q["edge"], float)
        e = np.stack([np.interp(rows, np.arange(len(e)), v) for v in e.T], 1)
        out["edge"] = e + (0.6 - e) * smoothstep(0.95, 0.75, np.stack([tl, tr], 1))
    return out, at


def rooted(q, at, hair=None, reach=1.1, most=45.0):
    """A lock that begins in the middle of the hair, continued backwards to a tip: there it comes out from under the
    others, and where none of them covers it no straight cut shows. q and at as `piece_of` returns them. hair(across,
    row) tells how much a place of its drawing is hair: it goes no further than that, or it would lie on the face.
    Returns both anew, and the length of what was added."""
    left, right = A(q["left"], float), A(q["right"], float)
    c, half, n = 0.5 * (left + right), 0.5 * (right - left), len(left)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    more = float(min(reach * 2 * np.linalg.norm(half[0]), most, 0.5 * s[-1]))
    way = unit(c[0] - np.array([np.interp(14.0, s, v) for v in c.T]))
    if hair is not None:
        p = c[0] + way * np.linspace(0, more, 12)[:, None]
        more *= float(np.cumprod(hair(p[:, 0], p[:, 1]) > 0.5).mean())
    if more < 5:
        return q, at, 0.0
    t = np.linspace(-more, s[-1], n)
    k = np.interp(t, s, np.arange(n))  # the old sample at every new one

    def take(v, k):
        v = A(v, float)
        at = np.broadcast_arrays(k[:, None], np.arange(v.shape[1])[None])
        return map_coordinates(v, at, order=1, mode="nearest")

    def rows(v):
        """The same for a table with a number of rows of its own."""
        return np.interp(np.linspace(0, n - 1, len(v)), np.arange(n), k) / (n - 1) * (len(v) - 1)

    def line(v):
        v = A(v, float)
        along = np.interp(v[:, 0] * (n - 1), np.arange(n), s)
        return np.column_stack([(along + more) / (s[-1] + more), v[:, 1:]])

    before = np.maximum(-t, 0)[:, None]
    middle = take(c, k) + way * before
    side = take(half, k) * np.sqrt(np.clip(1 - before / more, 0, 1))
    tones = A(q["tones"], float)
    out = dict(
        q,
        left=middle - side,
        right=middle + side,
        tones=take(tones.reshape(len(tones), -1), rows(tones)).reshape(tones.shape),
        lines=[line(v) for v in q["lines"]],
    )
    if "edge" in q:
        out["edge"] = take(q["edge"], rows(q["edge"]))
    return out, np.interp(k, np.arange(n), at), more
