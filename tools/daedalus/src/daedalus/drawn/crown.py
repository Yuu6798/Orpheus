"""Hair that no single lock of a drawing shows: the layer under the locks, the crown, the back of the head."""

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    gaussian_filter,
    gaussian_filter1d,
    grey_opening,
    map_coordinates,
    median_filter,
)

from ..craft.curves import F, noise, smoothstep, unit
from ..craft.fitting import Sight
from ..craft.locks import AROUND
from ..craft.pieces import Piece
from .strands import Hung

A = np.array


def cut(p, v, level=0.5):
    """The part of a ring of points (rows, columns, 3) where v is above a level, with its border cut smoothly."""
    n, m = v.shape
    ident, pts, tri = {}, [], []

    def node(k):
        if k not in ident:
            ident[k] = len(pts)
            if len(k) == 2:
                pts.append(p[k])
            else:
                (i, j), (g, h) = k[:2], k[2:]
                t = np.clip((level - v[i, j]) / (v[g, h] - v[i, j]), 0.02, 0.98)
                pts.append(p[i, j] + (p[g, h] - p[i, j]) * t)
        return ident[k]

    on = v >= level
    some = on[:-1] | on[1:] | np.roll(on, -1, 1)[:-1] | np.roll(on, -1, 1)[1:]
    for i, j in zip(*(q.tolist() for q in np.nonzero(some)), strict=True):
        ring = [(i, j), (i + 1, j), (i + 1, (j + 1) % m), (i, (j + 1) % m)]
        poly = []
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            if on[a]:
                poly.append(node(a))
            if on[a] != on[b]:
                poly.append(node(min(a, b) + max(a, b)))
        tri += [(poly[0], poly[k], poly[k + 1]) for k in range(1, len(poly) - 1)]
    tri = A(tri)
    return Piece(A(pts), np.column_stack([tri, np.full(len(tri), -1)]), None, 0.0)


def cap(shell, lift, masks, clear, open_from, loose, start, beside=None, n=130, m=121):
    """The layer under the locks, open where neither drawing shows hair. It ends at the row open_from, beside the head
    at the row `beside`, where an ear shows and the hair begins behind it."""
    g = np.linspace(0, shell.g[-1], n)
    y = shell.top + g**2
    th = np.linspace(-np.pi, np.pi, m)
    i = shell.level(np.broadcast_to(y[:, None], (n, m)))
    end = (
        np.broadcast_to(float(open_from), m)
        if beside is None
        else beside + (open_from - beside) * smoothstep(np.radians(95), np.radians(130), np.abs(th))
    )
    sink = lift - 8.0 * smoothstep(end - 70, end, y[:, None])  # towards its end it goes under the locks
    r = np.maximum(shell._at(shell.R, i, np.broadcast_to(np.abs(th) / shell.th[1], (n, m))) + sink, 0.5)
    mid = np.interp(y, shell.rows, shell.mid)
    # Around the start of the hair the locks lie deeper. Behind it nothing but this layer closes the outline
    dent = -1.6 * lift * np.exp(-(((y[:, None] - shell.top) / 40) ** 2)) * smoothstep(-0.5, 0.2, np.cos(th))
    p = np.stack([r * np.sin(th), mid[:, None] - r * np.cos(th), y[:, None] + dent], -1)
    nn = shell.normal(p.reshape(-1, 3)).reshape(p.shape)
    x0, y0, s = masks["x0"], masks["y0"], masks["step"]

    def inner(key):
        """The inside of the drawn hair. Above it there is nothing, so that its upper edge counts as inside."""
        t = np.array([[ch == "1" for ch in row] for row in masks[key]])
        t |= t.any(0) & ~np.logical_or.accumulate(t, 0)
        return gaussian_filter(binary_erosion(t, iterations=3, border_value=1).astype(float), 1.0)

    inside = {key: inner(key) for key in ("front", "side")}

    def drawn(key, a, b):
        return map_coordinates(inside[key], [(b - y0) / s, (a - x0) / s], order=1, mode="constant")

    def bare(p):
        """Where the drawings show no hair at these points."""
        at = th if p.shape[1] == m else 0.5 * (th[1:] + th[:-1])
        front = smoothstep(0.05, 0.35, np.cos(at))[None] * (1 - drawn("front", p[..., 0], p[..., 2]))
        side = smoothstep(0.10, 0.45, np.abs(np.sin(at)))[None] * (1 - drawn("side", p[..., 1], p[..., 2]))
        return np.maximum(front, side)

    # Where it ends up: in front of the skin, where it looks forward, and deeper where the hair starts
    q = p.copy()
    q[..., 1] += (clear(p[..., 1], p[..., 0], p[..., 2], 2.5) - p[..., 1]) * smoothstep(0.3, 0.7, -nn[..., 1])
    d = start + [0, 3, 6] - q
    q = q + d * (0.8 * (1 - smoothstep(10, 70, np.linalg.norm(d, axis=-1))))[..., None]
    gone = np.maximum(bare(p), bare(q))
    between = bare(0.5 * (q[:, 1:] + q[:, :-1]))  # beside the head two neighbours can lie far apart
    gone[:, 1:], gone[:, :-1] = np.maximum(gone[:, 1:], between), np.maximum(gone[:, :-1], between)
    v = 1 - gone
    # Under the ears the locks themselves are all there is
    v = np.minimum(v, 1 - smoothstep(end, end + 30, y[:, None]))
    # and where the fringe hangs free before the face there is skin behind it
    v = np.minimum(
        v, 1 - (smoothstep(loose - 34, loose - 10, y)[:, None] * smoothstep(0.55, 0.80, np.cos(th))[None])
    )
    v[y < shell.top + 24] = 1.0
    v = grey_opening(v, (3, 3), mode="nearest")  # no thorns: what is left is wider than a cell
    uv = np.stack(np.broadcast_arrays((th / np.pi * 0.5 + 0.5)[None], (g / g[-1])[:, None]), -1)
    out = cut(np.concatenate([q, uv], -1), v)
    corners = out.points[:, 3:][np.maximum(out.faces, 0)]
    return Piece(out.points[:, :3], out.faces, corners, 0.0)


def beneath(layer, locks, skin, gap=3.0, most=14.0):
    """The layer under the locks, drawn back wherever somebody who walks around the head would see it before a lock
    close behind it: one that was read badly lies deep. Where no lock is, it stays. locks, skin: points, see `dense`.
    """
    p = layer.points.copy()
    out = p[:, :2] - 0.5 * (p[:, :2].min(0) + p[:, :2].max(0))
    out = unit(np.column_stack([out, 0 * out[:, 0]]))
    for turn in np.radians(range(0, 360, 40)):
        over, body = (Sight(q, (np.sin(turn), -np.cos(turn))) for q in (locks, skin))
        need = over.above(p) + gap
        need = np.where(need < most + gap, np.minimum(need, body.above(p) - 1.6), 0)
        # Through a gap in front one also sees the inside of the far side. That is as it should be
        p -= np.maximum(need * (out @ over.way > 0.2), 0)[:, None] * over.way
    return Piece(p, layer.faces, layer.uv, layer.line)


def coloured(h, p, nn):
    """The colours that the drawings show at points of the hair, each as far as it looks at them squarely."""
    s = h["soft"]

    def at(key, a, b):
        t = A(s[key], F)
        return np.stack(
            [
                map_coordinates(
                    t[..., j], [(b - s["y0"]) / s["step"], (a - s["x0"]) / s["step"]], order=1, mode="nearest"
                )
                for j in range(3)
            ],
            -1,
        )

    rear = at("rear", p[..., 0], p[..., 2]) if "rear" in s else at("side", p[..., 1], p[..., 2])
    w = [
        np.maximum(-nn[..., 1], 0) ** 3 + 1e-4,
        np.abs(nn[..., 0]) ** 3 + 1e-4,
        np.maximum(nn[..., 1], 0) ** 3 + 1e-4,
    ]
    return (
        sum(
            a[..., None] * b
            for a, b in zip(
                w, (at("front", p[..., 0], p[..., 2]), at("side", p[..., 1], p[..., 2]), rear), strict=True
            )
        )
        / sum(w)[..., None]
    )


def under_picture(h, shell, shade=0.93, size=(640, 1024)):
    """What the layer under the locks looks like: the colours of the drawings at that place, darker, with fine hair."""
    n, m = size
    y = shell.top + (np.linspace(0, shell.g[-1], n)) ** 2
    th = np.linspace(-np.pi, np.pi, m)
    i = shell.level(np.broadcast_to(y[:, None], size))
    r = shell._at(shell.R, i, np.broadcast_to(np.abs(th) / shell.th[1], size))
    mid = np.interp(y, shell.rows, shell.mid)[:, None]
    p = np.stack([r * np.sin(th), mid - r * np.cos(th), np.broadcast_to(y[:, None], size)], -1)
    nn = shell.normal(p.reshape(-1, 3)).reshape(p.shape)
    q = (r * np.broadcast_to(np.abs(th), size)).astype(F)
    along = np.broadcast_to(y[:, None], size).astype(F)
    hair = np.clip(h["grain"] / 5, 0, 1.2) * (
        0.10 * (noise(q, along, 1.6, 90, 3) - 0.5) + 0.14 * (noise(q, along, 6.0, 130, 7) - 0.5)
    )
    return np.clip(coloured(h, p, nn) * (shade + hair[..., None]), 0, 255)


class Ray(Hung):
    """A lock that runs from the point where the hair starts over the crown, along the shortest way."""

    def mesh(self, shell, push=None):
        u = (0.5 + 0.5 * AROUND)[None, :, None]
        b = shell.dome(self.L[:, None] * (1 - u) + self.R[:, None] * u)
        n = shell.normal(b.reshape(-1, 3)).reshape(b.shape)
        self.P, self.N = self.thicken(b, n), n
        return self.P


def some_rims(rg, h, n):
    """Lines along the edges of a lock that no drawing shows: there are as many of them as in the drawings."""
    q = [v for s in h["left"] if "edge" in s for v in np.mean(s["edge"], 0)]
    share = float(np.mean(q)) if q else 1.0
    t = np.linspace(0, 1, n)[:, None]
    a = rg.uniform(0.05, 0.45, 2)  # each runs along a part of the lock, thin at both ends
    return (
        0.7 * np.where(rg.random(2) < share, 1.0, 0.0)[None] * smoothstep(0, 0.2, t - a) * smoothstep(1.0, 0.7, t)
    )


def rays(h, shell, start, end, *, count=30, wide=78.0, n=30, lift=-2.5, **options):
    """Locks under the read ones, from the start of the hair in all directions over the crown. Where the drawings leave
    a gap, hair shows there and not a bare layer."""
    rg = np.random.default_rng(11)
    a = unit(start - shell.heart)
    e = unit(np.cross(a, [1.0, 0, 0]))
    g = np.cross(a, e)
    out = []
    for k in range(count):
        c0 = 2 * np.pi * (k + rg.uniform(-0.25, 0.25)) / count
        t = np.radians(wide * rg.uniform(0.85, 1.1)) * np.linspace(0.02, 1, n)
        p = shell.dome(
            shell.heart + 120 * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * (np.cos(c0) * e + np.sin(c0) * g))
        )
        low = (p[:, 2] > end) & (p[:, 1] < shell.heart[1])  # towards the face they end over the brow
        t = t * (max(t[np.argmax(low)] / t[-1], 0.15) if low.any() else 1.0)
        half = np.pi / count * rg.uniform(1.25, 1.7) * smoothstep(1.02, 0.72, np.linspace(0, 1, n)) ** 0.7
        bend = 0.10 * np.sin(np.linspace(0, 3, n) + rg.uniform(0, 6))
        side = []
        for s in (-1, 1):
            c = c0 + bend + s * half
            d = np.cos(t)[:, None] * a + np.sin(t)[:, None] * (np.cos(c)[:, None] * e + np.sin(c)[:, None] * g)
            side.append(shell.dome(shell.heart + 120 * d))
        a0, b0 = side
        u = np.linspace(0, 1, 9)[None, :, None]
        p = shell.dome(a0[:, None] * (1 - u) + b0[:, None] * u)
        nn = shell.normal(p.reshape(-1, 3)).reshape(p.shape)
        # Left lies on the left, seen from outside
        if np.einsum("ij,ij->i", np.cross(np.gradient(0.5 * (a0 + b0), axis=0), b0 - a0), nn[:, 4]).mean() > 0:
            a0, b0, p, nn = b0, a0, p[:, ::-1], nn[:, ::-1]
        tones = coloured(h, p, nn) * (0.90 + 0.10 * np.cos(np.linspace(-1.2, 1.2, 9)))[None, :, None]
        dark = 0.22 * (1 - h.get("calm", 0.3)) / 0.7  # in a drawing with few lines hardly any
        tones = tones * (1 - dark * (1 - smoothstep(0.05, 0.55, t)))[:, None, None]
        dent = 14 * np.exp(-((t / np.radians(11)) ** 2))
        lock = Ray(
            f"crown.{k}",
            a0,
            b0,
            lift=lift - dent,
            bulge=0.10,
            thick=0.08,
            seed=500 + k,
            group="hair.crown",
            tones=tones,
            strokes=[],
            rim=some_rims(rg, h, n),
            **options,
        )
        lock.shell = shell
        out.append(lock)
    return out


def combed(h, shell):
    """The back of the head when no drawing shows it: locks combed down from the crown, as if they had been read.

    Their width is that of the widest locks of the side view, their colours those of its locks towards the back.
    """
    src = []
    for q in h["left"]:
        c = 0.5 * (A(q["left"]) + A(q["right"]))
        w = np.linalg.norm(A(q["left"]) - A(q["right"]), axis=1)
        mid = np.interp(c[:, 1], shell.rows, shell.mid)
        if np.ptp(c[:, 1]) > 0.45 * (shell.end - shell.top) and q["seen"] > 0.25 and (c[:, 0] > mid).mean() > 0.5:
            src.append((c[:, 1], A(q["tones"], float), w.max()))
    if not src:
        return []
    wide = float(np.clip(np.median([s[2] for s in src]), 22, 60))
    n = max(int(round(np.interp(260, shell.rows, shell.W) * np.pi / (0.62 * wide))), 7)
    rg = np.random.default_rng(3)
    rows = shell.top + np.linspace(0.8, shell.g[-1], 44) ** 2

    # What the side view shows of single locks there would turn into spots: mostly the colours of a row count
    def along(row, tone):
        o = np.argsort(row)
        at = np.interp(
            np.linspace(rows[0], rows[-1], tone.shape[0]), row[o], np.arange(len(row))[o] / (len(row) - 1)
        ) * (tone.shape[0] - 1)
        return np.stack(
            [
                np.stack([np.interp(at, np.arange(tone.shape[0]), tone[:, j, c]) for j in range(tone.shape[1])], 1)
                for c in range(3)
            ],
            -1,
        )

    src = [median_filter(along(row, tone), (5, 1, 1), mode="nearest") for row, tone, _ in src]
    usual = gaussian_filter1d(np.mean([s.mean(1) for s in src], 0), 1.5, axis=0, mode="nearest")
    own = 0.7 * (1 - h.get("calm", 0.3))
    out = []
    open_ = smoothstep(-20, 30, rows - shell.top)  # side by side from the crown on, or paper shows between them
    for k in range(n):
        c0 = (k / (n - 1) - 0.5) * np.pi
        wobble = 0.030 * np.sin(rows / rg.uniform(70, 120) + rg.uniform(0, 6)) + 0.012 * np.sin(
            rows / 37 + rg.uniform(0, 6)
        )
        half = 0.5 * np.pi / n * rg.uniform(1.8, 2.5) * (0.8 + 0.2 * np.sin(rows / 95 + rg.uniform(0, 6)))
        t = (rows - rows[0]) / (rows[-1] - rows[0])
        half = half * (1 - smoothstep(rg.uniform(0.70, 0.84), 1.0, t)) ** 0.7  # every one ends in a tip
        w = np.interp(rows, shell.rows, shell.W)
        side = [
            np.stack(
                [
                    w * np.sin(np.clip(c0 + (wobble + s * half) * open_, -1.55, 1.55)),
                    rows,
                ],
                -1,
            )
            for s in (1, -1)
        ]
        tone = src[rg.integers(len(src))]
        tones = usual[:, None] + (tone - usual[:, None]) * own
        tones = (
            tones
            * (rg.uniform(0.97, 1.03) + 0.04 * (np.cos(np.linspace(-1.3, 1.3, tone.shape[1])) - 0.7))[None, :, None]
        )
        out.append(
            dict(
                left=side[0],
                right=side[1],
                over=k % 3,
                fill=False,
                seen=1.0,
                tones=tones,
                lines=[],
                edge=some_rims(rg, h, len(rows)),
            )
        )
    return out
