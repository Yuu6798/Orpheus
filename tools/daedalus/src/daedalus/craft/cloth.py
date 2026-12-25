"""Cloth: surfaces unrolled into one picture at their true proportions, painted by formula, then given thickness.

A painter is a function of texels, a dict of arrays shaped like its picture:
    p (h,w,3) sheet position    n (h,w,3) outward direction    s, t length along and down the cloth
    u, v 0..1 across and down
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import Delaunay

from . import raster
from .curves import F, hashed, noise, smoothstep
from .pen import Pen, blend, cover, ramp
from .pieces import Piece, grid_normals, quads, upright


class Board:
    """Rectangles of one picture, one for each (rows, columns, 3) surface."""

    def __init__(self, width=4096, density=4.0, pad=4):
        self.width, self.density, self.pad = width, density, pad
        self.x = self.y = self.row = 0
        self.slots = []

    def reserve(self, grid, ring=False, density=None):
        """Take a place that fits the longest row and column. ring closes the last column to the first."""
        q = np.concatenate([grid, grid[:, :1]], axis=1) if ring else grid
        k = density or self.density
        wide = np.linalg.norm(np.diff(q, axis=1), axis=2).sum(axis=1).max()
        tall = np.linalg.norm(np.diff(q, axis=0), axis=2).sum(axis=0).max()
        w, h = max(int(np.ceil(wide * k)), 8), max(int(np.ceil(tall * k)), 8)
        w = min(w, self.width - 2 * self.pad)
        if self.x + w + 2 * self.pad > self.width:
            self.x, self.y, self.row = 0, self.y + self.row, 0
        slot = dict(grid=q, x=self.x + self.pad, y=self.y + self.pad, w=w, h=h, ring=ring)
        self.x += w + 2 * self.pad
        self.row = max(self.row, h + 2 * self.pad)
        self.slots.append(slot)
        return slot

    @property
    def height(self):
        return int(np.ceil((self.y + self.row) / 256) * 256)

    def _axes(self, slot):
        rows, columns = slot["grid"].shape[:2]
        u = (slot["x"] + 0.5 + np.linspace(0, 1, columns) * (slot["w"] - 1)) / self.width
        return u, 1.0 - (slot["y"] + 0.5 + np.linspace(0, 1, rows) * (slot["h"] - 1)) / self.height

    def uv(self, slot):
        """Corner UVs in the order of `pieces.quads`. Ask once everything is reserved."""
        u, v = self._axes(slot)
        i, j = (a.ravel() for a in np.meshgrid(np.arange(len(v) - 1), np.arange(len(u) - 1), indexing="ij"))

        def at(a, b):
            return np.stack([u[b], v[a]], axis=-1)

        return np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], axis=1)

    def edge_uv(self, slot, which):
        """The colour of an edge, for the narrow faces that give it a thickness."""
        u, v = self._axes(slot)
        if which in ("top", "bottom"):
            return np.stack([u, np.full(len(u), v[0] if which == "top" else v[-1])], axis=-1)
        return np.stack([np.full(len(v), u[0] if which == "left" else u[-1]), v], axis=-1)

    def texels(self, slot):
        p, w, h = slot["grid"].astype(np.float64), slot["w"], slot["h"]
        rows, columns = p.shape[:2]
        mu, mv = np.meshgrid(np.linspace(0, columns - 1, w).astype(F), np.linspace(0, rows - 1, h).astype(F))

        def fine(a):
            return raster.sample(a.astype(F), mu, mv)

        s, t = np.zeros((rows, columns)), np.zeros((rows, columns))
        s[:, 1:] = np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=1)
        t[1:] = np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2), axis=0)
        s = s - s[:, columns // 2 : columns // 2 + 1]  # measured from the middle column
        if slot["ring"]:
            s = np.broadcast_to(s.mean(axis=0, keepdims=True), s.shape)  # rows of different length would twist it
        du, dv = np.gradient(p, axis=1), np.gradient(p, axis=0)
        if slot["ring"]:
            du[:, 0] = du[:, -1] = 0.5 * (p[:, 1] - p[:, -2])
        n = np.cross(upright(dv), upright(du))
        n = upright(n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12))
        return dict(
            p=np.dstack([fine(p[..., i]) for i in range(3)]),
            n=np.dstack([fine(n[..., i]) for i in range(3)]),
            s=fine(s),
            t=fine(t),
            u=mu / (columns - 1),
            v=mv / (rows - 1),
        )

    def compose(self, images, fill):
        """Put the painted places together in the order they were reserved. Borders are repeated outwards."""
        out = np.empty((self.height, self.width, 3), F)
        out[:] = fill
        p = self.pad
        for slot, image in zip(self.slots, images, strict=True):
            big = raster.pad(image.astype(F), p)
            out[slot["y"] - p : slot["y"] - p + big.shape[0], slot["x"] - p : slot["x"] - p + big.shape[1]] = big
        return out


class Cloth:
    """Pieces of cloth that share a picture and a material.

    A grid holds the outside: rows from top to bottom, columns from left to right as seen from outside.
    """

    def __init__(self, width=4096, density=5.0, fill=(128, 128, 128)):
        self.board, self.fill, self.jobs = Board(width, density), fill, []

    def add(
        self, name, grid, paint, *, ring=False, thick=1.0, rims=(), line=1.0, density=None, lining=False, keep=None
    ):  # fmt: skip
        """rims names the edges (top, bottom, left, right) that are closed to the inside, thick pixels deep.

        lining=True returns the inside too, or takes its corner UVs in the order of the outside faces. keep is a
        (rows-1, columns or columns-1) mask of the faces that stay.
        """
        slot = self.board.reserve(grid, ring, density)
        self.jobs.append(
            dict(
                name=name,
                grid=grid,
                paint=paint,
                ring=ring,
                thick=thick,
                rims=rims,
                line=line,
                slot=slot,
                lining=lining,
                keep=keep,
            )  # fmt: skip
        )

    def finish(self, workers=8):
        """Returns the picture, the outsides and the insides as {name: Piece}."""

        def run(job):
            return np.clip(job["paint"](self.board.texels(job["slot"])), 0, 255)

        with ThreadPoolExecutor(workers) as pool:
            images = list(pool.map(run, self.jobs))
        outside, inside = {}, {}
        for job in self.jobs:
            p, slot, ring, keep, lining = (job[k] for k in ("grid", "slot", "ring", "keep", "lining"))
            rows, columns = p.shape[:2]
            uv, f, v = self.board.uv(slot), quads(rows, columns, ring=ring), p.reshape(-1, 3)
            keep = np.ones(len(f), bool) if keep is None else np.asarray(keep, bool)
            kept, keep = keep.ravel(), keep.reshape(rows - 1, -1)
            f, uv = f[kept], uv[kept]
            back = p - grid_normals(p, ring) * job["thick"]
            line = np.broadcast_to(job["line"], (rows, columns)).ravel()
            points, faces, uvs, lines = [v], [f], [uv], [line]
            if job["rims"]:
                points.append(back.reshape(-1, 3))
                lines.append(line)
                ends = dict(top=keep[0], bottom=keep[-1], left=keep[:, 0], right=keep[:, -1])
                for which in job["rims"]:  # none where the cloth itself was taken away
                    q, at = self.rim(rows, columns, ring, which, slot)
                    faces.append(q[ends[which]])
                    uvs.append(at[ends[which]])
            outside[job["name"]] = Piece(np.vstack(points), np.vstack(faces), np.vstack(uvs), np.concatenate(lines))
            if lining is not False:
                at = None if lining is True else np.asarray(lining)[:, ::-1][kept]
                inside[job["name"]] = Piece(back.reshape(-1, 3), f[:, ::-1], at)
        return self.board.compose(images, self.fill), outside, inside

    def rim(self, rows, columns, ring, which, slot):
        o, e = rows * columns, self.board.edge_uv(slot, which)
        if which in ("top", "bottom"):
            i = np.arange(columns if ring else columns - 1)
            start = 0 if which == "top" else (rows - 1) * columns
            a, b = start + i, start + (i + 1) % columns
        else:
            i = np.arange(rows - 1)
            start = 0 if which == "left" else columns - 1
            a, b = i * columns + start, (i + 1) * columns + start
        q = np.stack([a, a + o, b + o, b], axis=1)
        at = np.stack([e[i], e[i], e[i + 1], e[i + 1]], axis=1)
        return (q[:, ::-1], at[:, ::-1]) if which in ("top", "right") else (q, at)


class Ramps:
    """A small picture of colour ramps, one per name. Parts look a colour up by name and a value from 0 to 1."""

    def __init__(self, table, n=256):
        self.names = list(table)
        rows = [np.repeat(ramp(np.linspace(0, 1, n), table[k])[None], 8, axis=0) for k in self.names]
        self.picture = np.concatenate(rows)

    def uv(self, name, value, faces):
        """Corner UVs from one value per point."""
        f = np.where(faces < 0, faces[:, 2:3], faces)
        v = 1.0 - (self.names.index(name) * 8 + 4) / (8 * len(self.names))
        return np.stack([np.clip(np.asarray(value).ravel()[f], 0.002, 0.998), np.full(f.shape, v)], axis=-1)

    def lining(self, name, value, ring=False):
        """The same for a (rows, columns) grid of values, ready for `Cloth.add(lining=...)`."""
        return self.uv(name, value, quads(*np.shape(value), ring=ring))


# Shade and folds


def form(texels, dark, lo=-0.35, hi=0.75, light=(-0.30, -0.72, -0.62)):
    """A soft factor for sides that turn away from a painted light. dark is the factor on the far side."""
    d = np.array(light) / np.linalg.norm(light)
    k = smoothstep(lo, hi, (texels["n"] * d).sum(-1)).astype(F)
    return np.asarray(dark, F) + (1 - np.asarray(dark, F)) * k[..., None]


class Folds:
    """Drawn folds. Each has one crisp side, a shadow that fades in steps on the other, and a thin light beside it.

    Lines are given as seen from a view, with widths in sheet pixels. side=-1 puts the shadow on the other side.
    """

    def __init__(self, texels, density, wrap=False):
        shape = texels["s"].shape
        self.shade, self.light, self.k = np.zeros(shape, F), np.zeros(shape, F), density
        self.dark, self.pale = Pen(self.shade, wrap=wrap), Pen(self.light, wrap=wrap)

    def line(self, to, points, width, amount=1.0, side=1):
        p = to(points)
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) < 2:
            return
        p, w, g = p[::-1] if side < 0 else p, 1.65 * width * self.k, self.k
        for shape, alpha in (
            ((0.05, 0.55, 1.0, 0.75, 0.05), 0.36),
            ((0.05, 0.32, 0.58, 0.40, 0.05), 0.70),
            ((0.02, 0.10, 0.17, 0.12, 0.02), 1.0),
        ):
            self.dark.stroke(p, np.array(shape) * w, 1, alpha * amount, one=True)
        t = np.gradient(p, axis=0)
        e = np.stack([-t[:, 1], t[:, 0]], axis=1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
        self.pale.stroke(
            p - e * (0.45 * g), -np.array([0.02, 0.6, 1.0, 0.7, 0.02]) * 0.30 * w, 1, 0.26 * amount, one=True
        )
        self.pale.stroke(p - e * (0.55 * g), np.array([0.02, 0.22, 0.34, 0.2, 0.02]) * g, 1, 0.60 * amount)

    def on(self, colour, shadow, broad=None):
        """Multiply by the colour factor `shadow` inside folds. broad is an extra soft shade, 1 where none."""
        k = 1 - self.shade if broad is None else (1 - self.shade) * np.clip(broad, 0, 1)
        dark = np.asarray(shadow, F)
        c = colour * (dark + (1 - dark) * k[..., None])
        return blend(c, np.minimum(c * 1.35 + 26, 255), 0.75 * self.light)


# Woven patterns. Each returns distances to the outlines of its motifs, positive inside, for `pen.cover`


def lengths(texels, middle=0.5):
    """True (across, down) lengths of every row. Patterns keep their shape where a tube changes its girth."""
    p = texels["p"]
    h, w = p.shape[:2]
    i = np.linspace(0, h - 1, min(h, 240)).round().astype(int)
    j = np.linspace(0, w - 1, min(w, 240)).round().astype(int)
    q = p[i][:, j].astype(np.float64)
    wide = np.interp(np.arange(h), i, np.linalg.norm(np.diff(q, axis=1), axis=2).sum(axis=1))
    down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=2).mean(axis=1))]
    down = np.interp(np.arange(h), i, down)
    across = ((texels["u"] - middle) * wide[:, None]).astype(F)
    return across, np.broadcast_to(down[:, None], (h, w)).astype(F)


def _cells(s, t, cell):
    s, t = np.asarray(s, F), np.asarray(t, F)
    i0, j0 = np.floor(s / cell), np.floor(t / cell)
    return s, t, [(i0 + di, j0 + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]


def florets(s, t, cell, radius, seed, petals=5, share=1.0, sharp=0.6, root=0.5):
    """Scattered flowers, one per cell at most.

    Returns the distance inside a flower, the share of its radius, the distance to the gaps between petals, and a
    random number for every flower.
    """
    s, t, cells = _cells(s, t, cell)
    best = np.full(s.shape, -99.0, F)
    rad, vein, z = np.ones(s.shape, F), np.full(s.shape, 9.0, F), np.zeros(s.shape, F)
    for i, j in cells:
        h = [hashed(i, j, seed + 7 * q).astype(F) for q in range(5)]
        dx, dy = s - (i + 0.5 + 0.8 * (h[0] - 0.5)) * cell, t - (j + 0.5 + 0.8 * (h[1] - 0.5)) * cell
        d = np.hypot(dx, dy)
        a = (np.arctan2(dy, dx) + h[2] * 6.2832) * petals / 2
        k = np.abs(np.cos(a))
        r = radius * (0.72 + 0.56 * h[3])
        e = np.where(h[4] < share, r * (root + (1 - root) * k**sharp) - d, -99.0)
        up = e > best
        best, rad = np.where(up, e, best), np.where(up, d / r, rad)
        vein, z = np.where(up, d * k * 2 / petals, vein), np.where(up, h[3], z)
    return best, rad, vein, z


def blooms(s, t, cell, radius, seed, petals=8, share=1.0, fat=1.0):
    """Scattered flowers with separate round petals of different lengths.

    Returns the distance inside a petal, the share of the radius, the distance to the petal's middle line, and a
    random number for every flower.
    """
    s, t, cells = _cells(s, t, cell)
    best = np.full(s.shape, -99.0, F)
    rad, rib, z = np.ones(s.shape, F), np.full(s.shape, 9.0, F), np.zeros(s.shape, F)
    k = 2 * np.pi / petals
    for i, j in cells:
        h = [hashed(i, j, seed + 7 * q).astype(F) for q in range(5)]
        dx, dy = s - (i + 0.5 + 0.7 * (h[0] - 0.5)) * cell, t - (j + 0.5 + 0.7 * (h[1] - 0.5)) * cell
        d, a = np.hypot(dx, dy), np.arctan2(dy, dx) + h[2] * 6.2832 + 12.5664
        n = np.floor(a / k + 0.5)
        b = a - n * k
        long = 0.80 + 0.34 * hashed(i * 7 + np.mod(n, petals), j * 5 + 3, seed + 91).astype(F)
        r = radius * (0.80 + 0.40 * h[3]) * long
        y, half = d * np.sin(b), fat * 0.50 * r * np.sin(k / 2)
        e = (1 - np.hypot((d * np.cos(b) - 0.57 * r) / (0.45 * r), y / half)) * fat * 0.50 * r * np.sin(k / 2)
        e = np.where(h[4] < share, e, -99.0)
        up = e > best
        best, rad = np.where(up, e, best), np.where(up, d / r, rad)
        rib, z = np.where(up, np.abs(y), rib), np.where(up, h[3], z)
    return best, rad, rib, z


def lilies(s, t, cell, radius, seed, petals=9, share=1.0, slim=1.0, curl=0.5, bare=0.30):
    """Scattered flowers with thin petals that bend away at the tips, and long threads that end in small dots.

    Returns the distance inside a petal, inside a thread, the share of the radius, and a random number for every
    flower. bare is the share of threads left out.
    """
    s, t, cells = _cells(s, t, cell)
    leaf, thread = np.full(s.shape, -99.0, F), np.full(s.shape, -99.0, F)
    rad, z = np.full(s.shape, 9.0, F), np.zeros(s.shape, F)
    step = 2 * np.pi / petals
    for i, j in cells:
        h = [hashed(i, j, seed + 7 * q).astype(F) for q in range(6)]
        dx, dy = s - (i + 0.5 + 0.76 * (h[0] - 0.5)) * cell, t - (j + 0.5 + 0.76 * (h[1] - 0.5)) * cell
        d, a = np.hypot(dx, dy), np.arctan2(dy, dx)
        r = radius * (0.74 + 0.52 * h[3])
        side = np.where(np.cos(a - 6.2832 * h[2]) > 0, 1.0, -1.0)  # petals bend apart from the flower's axis
        for ring, (k, far, wide, bend) in enumerate(
            ((step, 1.0, 0.085 * slim, curl), (step * 0.93, 1.75, 0.0, curl * 1.5))
        ):
            q = np.clip(d / (r * far), 0, 1.4)
            b = a + 6.2832 * h[2] - side * bend * q**1.6 + 12.5664
            n = np.floor(b / k + 0.5)
            one = hashed(i * 7 + np.mod(n, petals + ring), j * 5 + 3, seed + 91 + 40 * ring).astype(F)
            length = r * far * (0.62 + 0.45 * one)
            y, u = np.abs(d * np.sin(b - n * k)), np.clip(d / length, 0, 1)
            if ring == 0:
                e = r * wide * 2.9 * u**0.9 * (1 - u) ** 0.42 - y
                e = np.where((h[4] < share) & (d < length), e, -99.0)
                up = e > leaf
                leaf, z = np.where(up, e, leaf), np.where(up, h[3], z)
                rad = np.where(h[4] < share, np.minimum(rad, d / r), rad)
            else:
                on = (h[4] < share) & (one > bare)
                e = np.where(
                    (h[4] < share) & (d < length) & (d > 0.2 * r) & (one > bare), 0.24 * (1 - 0.40 * u) - y, -99.0
                )
                e = np.maximum(e, np.where(on, 0.50 - np.hypot(d - length, y), -99.0))
                thread = np.maximum(thread, e)
    return leaf, thread, rad, z


def shards(s, t, wide, tall, seed):
    """Diamonds. Returns a random number for each, the distance to its edges, and the height inside it (-1..1)."""
    p, r = s / wide + t / tall, s / wide - t / tall
    ip, ir = np.floor(p), np.floor(r)
    fp, fr = p - ip, r - ir
    d = np.minimum(np.minimum(fp, 1 - fp), np.minimum(fr, 1 - fr)) * (wide * tall / np.hypot(wide, tall))
    return hashed(ip, ir, seed).astype(F), d.astype(F), (fp - fr).astype(F)


def crumple(s, t, seed, amount=1.3, grain=5.0):
    """Shift a pattern by a smooth noise. Woven motifs that are perfectly regular look printed."""
    return s + amount * (noise(s, t, grain, grain, seed) - 0.5), t + amount * (
        noise(s, t, grain, grain, seed + 1) - 0.5
    )


def lace_edge(colour, texels, width, inside, ground, line, edge, ring, hole, step=3.2):
    """A row of small eyelets along the lower edge (v=1). The five colours name what they paint."""
    d = (1 - texels["v"]) * width
    c = blend(colour, ground, 0.55 * smoothstep(inside + 0.6, inside - 0.6, d))
    c = blend(c, line, 0.75 * cover(0.17 - np.abs(d - inside), 0.2))
    c = blend(c, edge, 0.65 * cover(0.20 - np.abs(d - 0.55), 0.2))
    q = (texels["s"] / step) % 1 - 0.5
    e = np.hypot(q * step, d - 2.7)
    c = blend(c, ring, 0.7 * cover(0.16 - np.abs(e - 0.95), 0.2))
    return blend(c, hole, 0.9 * cover(0.62 - e, 0.2))


def lace_web(
    s,
    t,
    cell,
    seed,
    *,
    bands=None,
    band_floor=(0.35, 0.55),
    core_radius=0.22,
    petals=6,
    web_width=0.9,
    dense=0.65,
):
    """Core-first floral lace on (s, t) arc-length grids: dense rosettes linked by a Delaunay web.

    Concentrating ink in the flower cores instead of scattering uniform meshes keeps lace fabrics and trims
    from reading as a stone wall. bands is an optional zone weight in [0, 1] modulating (core, web) density
    between band_floor and 1.0. Returns (core_mask, web_mask, combined) in [0, 1].
    """
    bf_c, bf_w = (float(v) for v in band_floor)
    if cell <= 0 or core_radius <= 0 or web_width <= 0 or not (0.0 <= bf_c <= 1.0 and 0.0 <= bf_w <= 1.0):
        raise ValueError("lace_web requires positive cell/radii/width and band_floor in [0, 1]")
    s, t = np.asarray(s, F), np.asarray(t, F)
    s0, s1 = float(s.min()) - cell, float(s.max()) + cell
    t0, t1 = float(t.min()) - cell, float(t.max()) + cell
    nx = max(2, int(np.ceil((s1 - s0) / cell)))
    ny = max(2, int(np.ceil((t1 - t0) / cell)))
    rg = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    pts = np.column_stack(
        [
            s0 + (gx.ravel() + 0.5 + rg.uniform(-0.34, 0.34, nx * ny)) * cell,
            t0 + (gy.ravel() + 0.5 + rg.uniform(-0.34, 0.34, nx * ny)) * cell,
        ]
    )
    angles = rg.uniform(0.0, 2.0 * np.pi, len(pts)).astype(F)
    scales = rg.uniform(0.76, 1.24, len(pts)).astype(F)
    keep = rg.random(len(pts)) < np.clip(dense, 0.05, 1.0)

    # Precompute per-row / per-col bounds so any warped (s, t) grid slices only local pixels
    r_smin, r_smax = s.min(axis=1), s.max(axis=1)
    r_tmin, r_tmax = t.min(axis=1), t.max(axis=1)
    c_smin, c_smax = s.min(axis=0), s.max(axis=0)
    c_tmin, c_tmax = t.min(axis=0), t.max(axis=0)

    def _slice_box(bx0, bx1, by0, by1):
        ri = np.flatnonzero((r_smax >= bx0) & (r_smin <= bx1) & (r_tmax >= by0) & (r_tmin <= by1))
        if len(ri) == 0:
            return None
        ci = np.flatnonzero((c_smax >= bx0) & (c_smin <= bx1) & (c_tmax >= by0) & (c_tmin <= by1))
        if len(ci) == 0:
            return None
        return slice(int(ri[0]), int(ri[-1]) + 1), slice(int(ci[0]), int(ci[-1]) + 1)

    # 1. Core floral rosettes concentrated at kept cell centres
    core = np.zeros(s.shape, F)
    rad = float(core_radius * cell)
    margin = rad * 1.45
    h, w = s.shape
    for idx in np.flatnonzero(keep):
        cx, cy = float(pts[idx, 0]), float(pts[idx, 1])
        r_loc = rad * float(scales[idx])
        box = _slice_box(cx - margin, cx + margin, cy - margin, cy + margin)
        if box is None:
            continue
        rs, cs = box
        ss, tt = s[rs, cs], t[rs, cs]
        near = (np.abs(ss - cx) <= margin) & (np.abs(tt - cy) <= margin)
        if not near.any():
            continue
        dx, dy = ss[near] - cx, tt[near] - cy
        d = np.hypot(dx, dy)
        a = np.arctan2(dy, dx) + angles[idx]
        rosette = r_loc * (0.48 + 0.52 * np.abs(np.cos(0.5 * petals * a)) ** 0.72)
        petal_m = cover(rosette - d, max(0.35, 0.08 * r_loc))
        eyelet = 1.0 - 0.55 * cover(0.20 * r_loc - d, max(0.25, 0.06 * r_loc))
        sub = core[rs, cs]
        sub[near] = np.maximum(sub[near], petal_m * eyelet)

    # 2. Irregular Delaunay web filaments connecting neighbouring lace nodes
    web = np.zeros((h, w), F)
    if len(pts) >= 3:
        tri = Delaunay(pts)
        edges = np.vstack([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [2, 0]]])
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        hw = float(web_width) * 0.5
        pad_e = hw + 2.0
        for i, j in edges:
            p0, p1 = pts[i], pts[j]
            ab = p1 - p0
            L2 = float(ab @ ab)
            if L2 < 1e-6 or L2 > (2.15 * cell) ** 2:
                continue
            bx0, bx1 = min(p0[0], p1[0]) - pad_e, max(p0[0], p1[0]) + pad_e
            by0, by1 = min(p0[1], p1[1]) - pad_e, max(p0[1], p1[1]) + pad_e
            box = _slice_box(bx0, bx1, by0, by1)
            if box is None:
                continue
            rs, cs = box
            ss, tt = s[rs, cs], t[rs, cs]
            near = (ss >= bx0) & (ss <= bx1) & (tt >= by0) & (tt <= by1)
            if not near.any():
                continue
            qx, qy = ss[near] - p0[0], tt[near] - p0[1]
            u = np.clip((qx * ab[0] + qy * ab[1]) / L2, 0.0, 1.0)
            dist = np.hypot(qx - u * ab[0], qy - u * ab[1])
            sub = web[rs, cs]
            sub[near] = np.maximum(sub[near], cover(hw - dist, max(0.35, 0.35 * web_width)))

    if bands is not None:
        zone = np.clip(np.asarray(bands, F), 0.0, 1.0)
        core = core * (bf_c + (1.0 - bf_c) * zone)
        web = web * (bf_w + (1.0 - bf_w) * zone)
    combined = np.clip(np.maximum(core, 0.62 * web), 0.0, 1.0).astype(F)
    return core, web, combined
