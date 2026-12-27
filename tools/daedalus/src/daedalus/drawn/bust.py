"""The bald head built from what was read: skin, eyes, lashes, brows, ears and neck."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from ..craft import curves as V
from ..craft import eyes, forms, pen
from ..craft.moods import BLINK, Cast
from ..craft.patch import fill
from ..craft.pieces import Frame, Piece, quad_uv, quads
from . import blink, maps, traced
from .skull import Skull

A = np.array


class Head(Skull):
    def __init__(self, r):
        self.rows, self.at = A(r["rows"]), A(r["at"])
        self.w, self.f, self.m, self.b, self.p, self.out, self.reach = self.at.T
        self.set, self.corners = r.get("set"), r.get("corners")
        self._table()


def colour(v):
    return tuple(float(q) for q in v)


def chart(m):
    """A small map of colours as a function of (across, row)."""
    f = RegularGridInterpolator((A(m["rows"]), A(m["x"])), A(m["rgb"]), bounds_error=False, fill_value=None)
    x, y = m["x"], m["rows"]
    return lambda u, v: f(np.stack([np.clip(v, y[0], y[-1]), np.clip(u, x[0], x[-1])], -1))


def skin_picture(grid, r, wide, deep, front="face", cell=10):
    """The skin from two views: what faces the viewer takes its colours from the front, the rest from the side.

    wide(row) is half the width of the ring, deep(row) the depth of its widest place. The drawn rim along an outline
    belongs to the drawing, not to the skin: colours are read well inside it.
    """
    s = r["skins"]
    f = pen.Field.on(grid, cell, colour(s["skin"]))
    w, m = wide(f.y), deep(f.y)
    near = np.clip(np.abs(f.x) / np.maximum(w, 1), 0, 1)
    face = (1 - V.smoothstep(0.74, 0.97, near)) * V.smoothstep(4, -6, f.back - m)
    a = chart(s[front])(np.clip(f.x, -0.84 * w, 0.84 * w), f.y)
    b = chart(s["side"])(f.back, f.y)
    f.c = (b + (a - b) * face[..., None]).astype(np.float32)
    return f, face


def under_lids(f, face, r):
    """Clean skin where the eyes are, from the skin around them. It shows when the lids come down.

    A drawing without eyes may still keep a trace of them, and nobody sees it while they are open.
    """
    e, q = r["eyes"][r["use"]], r["skins"]["face"]
    shut = blink.Shut(A(e["opening"]))
    x, y = np.meshgrid(q["x"], q["rows"])
    clean = dict(q, rgb=fill(A(q["rgb"]), shut.covers(np.abs(x), y, 4.0) > 0.5, soft=0, grain=0))
    k = shut.covers(np.abs(f.x), f.y, 1.0) * face
    on = k > 0
    at = f.x[on], f.y[on]
    f.c[on] += (k[on][:, None] * (chart(clean)(*at) - chart(q)(*at))).astype(np.float32)


def marks(f, face, r):
    """Nose, mouth and the shadow below the lip, drawn anew from the lines at every step of lightness."""
    q, k = r["middle"], 5.0
    c, a = maps.painted(q, k), maps.cover(q["edge"], q["box"], k)
    a = gaussian_filter(a, 3.0 * k, mode="constant")  # it melts into the skin around it
    rows, cols = ((np.arange(n) + 0.5) / k + q["box"][i] for n, i in ((c.shape[0], 1), (c.shape[1], 0)))
    at = np.stack([np.clip(f.y, rows[0], rows[-1]), np.clip(f.x, cols[0], cols[-1])], -1)

    def put(v):
        return RegularGridInterpolator((rows, cols), v, bounds_error=False, fill_value=None)(at)

    on = (f.x > q["box"][0]) & (f.x < q["box"][2]) & (f.y > q["box"][1]) & (f.y < q["box"][3]) & (face > 0)
    f.mix(on * face * V.smoothstep(0.45, 0.95, put(a)), put(c).astype(np.float32))


def mask(f, *loops):
    """1 inside the outlines, for every pixel of a Field, with soft edges. Loops that run the other way are holes."""
    step = 0.25
    lo, hi = np.min([p.min(0) for p in loops], 0) - 2, np.max([p.max(0) for p in loops], 0) + 2
    a = traced.field(list(loops), (*lo, *hi), step)
    at = RegularGridInterpolator(
        (lo[1] + np.arange(a.shape[0]) * step, lo[0] + np.arange(a.shape[1]) * step),
        a,
        bounds_error=False,
        fill_value=0.0,
    )
    return at(np.stack([f.y, f.x], -1))


def iris_layer(f, i):
    """The iris painted by formula from its table: ground, rays, ring, pupil, lights."""
    c, rad = A(i["centre"]), A(i["radii"])
    u, v = (f.x - c[0]) / rad[0], (f.y - c[1]) / rad[1]
    r, a = np.hypot(u, v), np.arctan2(v, u)
    ground = RegularGridInterpolator(
        (A(i["rows"]), A(i["columns"])), A(i["ground"]), method="cubic", bounds_error=False, fill_value=None
    )
    k = np.minimum(1, 0.9 / np.maximum(r, 1e-6))
    # Fibres: every direction reads the ground a little nearer to or farther from the middle
    tremble = 0.05 * (2 * V.noise1(a * 26 + 90, 3) - 1) + 0.03 * (2 * V.noise1(a * 61 + 40, 5) - 1)
    q = 1 + tremble * V.smoothstep(0.25, 0.8, r)
    p = np.stack([np.clip(v * k * q, -0.92, 0.92), np.clip(u * k * q, -0.8, 0.8)], -1)
    col = np.clip(ground(p), 0, 255)
    fibre = 0.5 + 0.5 * np.sin(a * 44 + 5 * V.noise1(a * 9 + 30, 8))
    lum = col @ A([0.3, 0.59, 0.11])
    col = col * (
        1
        + 0.10
        * (fibre[..., None] - 0.5)
        * V.smoothstep(0.35, 0.75, r)[..., None]
        * np.clip(lum / 160, 0.3, 1)[..., None]
    )
    ring = i["ring"]
    known = [j for j, q in enumerate(ring) if q is not None]
    ang = A([j * 22.5 for j in known])
    edge = np.stack(
        [np.interp(np.degrees(a) % 360, ang, [ring[j][m] for j in known], period=360) for m in range(3)], -1
    )
    w = V.smoothstep(0.80, 0.95, r) * 0.9
    col = col + (np.minimum(edge, col) - col) * w[..., None]
    if i["pupil"]:
        q = i["pupil"]
        e, h = A(q["at"]), np.maximum(A(q["radii"]), 0.06)
        dx, dy = u - e[0], v - e[1]
        lo, sh = max(h), min(max(min(h), 0.10), 0.22)
        # Drawn pupils stand upright. The measured blob may have run into the shade above it.
        d = np.hypot(dx / sh, dy / min(lo, 0.40))
        s = np.clip((1 - d) * min(rad) * sh * 1.6 + 0.5, 0, 1)
        col = col + (A(q["colour"]) - col) * s[..., None]
        halo = np.exp(-((np.maximum(d - 1, 0) / 0.6) ** 2)) * (1 - s) * 0.35
        col = col + (A(q["colour"]) - col) * halo[..., None]
    for q in i["lights"]:
        e, h, t = A(q["at"]), np.maximum(A(q["radii"]), 0.035), q["turn"]
        dx, dy = u - e[0], (v - e[1]) * rad[1] / rad[0]
        d = np.hypot((dx * np.cos(t) + dy * np.sin(t)) / h[0], (-dx * np.sin(t) + dy * np.cos(t)) / h[1])
        s = np.clip((1 - d) * rad[0] * min(h) * 1.8 + 0.5, 0, 1)
        col = col + (A(q["colour"]) - col) * s[..., None]
    k = np.clip((1 - r) * min(rad) * 5 + 0.5, 0, 1)
    f.c = f.c + (col - f.c) * k[..., None]


def affine(m, f):
    """A map read in a turned frame (at, across, down) at the places of a Field."""
    c = A(m["rgb"])
    j = np.linalg.solve(
        np.column_stack([A(m["across"]), A(m["down"])]),
        np.stack([f.x.ravel() - m["at"][0], f.y.ravel() - m["at"][1]]),
    )
    at = RegularGridInterpolator(
        (np.arange(c.shape[0]), np.arange(c.shape[1])), c, bounds_error=False, fill_value=None
    )
    return at(np.column_stack([np.clip(j[1], 0, c.shape[0] - 1), np.clip(j[0], 0, c.shape[1] - 1)])).reshape(
        *f.x.shape, 3
    )


def band(points, half, ends=2.5):
    """A closed outline around an open line, thinner towards its ends."""
    p = A(points)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    h = np.broadcast_to(half, len(p)) * V.smoothstep(0, ends, d) * V.smoothstep(0, ends, d[-1] - d) + 0.05
    t = np.gradient(p, axis=0)
    n = np.column_stack([-t[:, 1], t[:, 0]]) / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    return np.vstack([p + n * h[:, None], (p - n * h[:, None])[::-1]])


def boxed(loops, pad):
    return (*(np.min([q.min(0) for q in loops], 0) - pad), *(np.max([q.max(0) for q in loops], 0) + pad))


def eye_parts(ctx, sheet, depth, r, uv_at):
    e = r["eyes"][r["use"]]
    opening = A(e["opening"])
    top = traced.lash_line(opening)
    lo, hi = opening.min(0) - 6, opening.max(0) + 6
    box = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
    f = pen.Field.over(box, 14, colour(e["white"][-1][1:]))
    below = f.y - np.interp(f.x, top[:, 0], top[:, 1])
    stops = [(q[0], q[1:]) for q in e["white"]]
    f.c = pen.ramp(np.clip(below, stops[0][0], stops[-1][0]), stops)
    iris_layer(f, e["iris"])
    s = A(e["shade"])
    f.c = f.c * np.stack([np.interp(below, s[:, 0], s[:, i]) for i in (1, 2, 3)], -1)
    ctx.picture("eye", f.c)
    away = opening[:, 0]
    core = [
        (away.min() + 0.28 * np.ptp(away), opening[:, 1].mean()),
        (away.min() + 0.72 * np.ptp(away), opening[:, 1].mean()),
    ]
    lash = [A(q) for q in e["lash"]]
    lbox = boxed(lash, 2)
    g = pen.Field.over(lbox, 6, (0, 0, 0))
    g.c = affine(e["lash_map"], g)
    ctx.picture("lash", g.c)
    # The thin line of the lower lid, where the finished drawing has one
    q = e["low"]
    p, drop, tone = A(q["points"]), A(q["drop"]), A(q["colours"])
    strong = V.smoothstep(6, 26, drop)
    low = band(p, 0.15 + 0.55 * strong)
    qbox = boxed([low], 2)
    h = pen.Field.over(qbox, 5, (0, 0, 0))
    h.c = np.stack([np.interp(h.x, p[:, 0], tone[:, i]) for i in range(3)], -1)
    ctx.picture("lower", h.c)
    brow = [A(q) for q in e["brow"]]
    bbox = boxed(brow, 2)
    n = pen.Field.over(bbox, 4, (0, 0, 0))
    n.c = affine(e["brow_map"], n)
    n.c = np.clip(n.c + A(e["brow_seen"]) - np.median(n.c, axis=(0, 1)), 0, 255)
    ctx.picture("brow", n.c)

    def roof(a, y, d):
        return (
            1.3
            * np.exp(-(((np.interp(a, top[:, 0], top[:, 1]) - y - 1.0) / 3.5) ** 2))
            * (y < np.interp(a, top[:, 0], top[:, 1]) + 2)
        )

    for side, s in (("R", -1), ("L", 1)):
        eye = eyes.Eye(depth, s, under=top, over=top - [0, 6], opening=resampled(opening, 90), scale=1.0)
        plate = eye.plate(core, lift=0.30)
        plate.uv = eyes.on_box(plate.points, plate.faces, box)
        standing = traced.laid(lash, depth, s, lift=0.45, bulge=0.4, box=lbox, step=0.5, extra=roof)
        line = traced.laid([low], depth, s, lift=0.40, bulge=0.2, box=qbox, step=0.35)
        closing, shut = blink.Closing(depth, s, opening, standing, lash), f"eye{side}.{BLINK}"
        yield sheet.part(plate, "eye." + side, "eye", moves={shut: closing.lowered(plate.points, behind=True)})
        piece, closed = closing.lashes()
        yield sheet.part(piece, "lash." + side, "lash", moves={shut: closed})
        piece, closed = closing.lid(uv_at)
        yield sheet.part(piece, "lid." + side, "skin", line=0, moves={shut: closed})
        yield sheet.part(line, "lower." + side, "lower", moves={shut: closing.lowered(line.points)})
        yield sheet.part(
            traced.laid(brow, depth, s, lift=0.5, bulge=0.4, box=bbox, step=0.6), "brow." + side, "brow"
        )


def resampled(p, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))]
    s = np.linspace(0, d[-1], n, endpoint=False)
    q = np.vstack([p, p[:1]])
    return np.column_stack([np.interp(s, d, q[:, i]) for i in (0, 1)])


def ear_parts(ctx, sheet, grid, r):
    if r["ear"] is None:
        return
    p = A(r["ear"])
    tall = np.ptp(p[:, 1])
    hole = (p[:, 0].min() + 0.42 * np.ptp(p[:, 0]), p[:, 1].min() + 0.60 * tall)
    box = (p[:, 0].min() - 4, p[:, 1].min() - 4, p[:, 0].max() + 4, p[:, 1].max() + 4)
    q = r["ear_inside"]
    f = pen.Field.over(box, 8, colour(r["skins"]["skin"]))
    f.c = chart(q)(f.x, f.y)
    if q["lines"]:
        f.mix(0.9 * mask(f, *[A(v) for v in q["lines"]]), colour(q["ink"]))
    ctx.picture("ear", f.c)
    flank = forms.flank(grid)
    # How far the ear stands out is what the front view shows
    lo, hi = 2.0, 60.0
    for _ in range(12):
        turn = 0.5 * (lo + hi)
        far = forms.ear(p, hole, flank, box, side=1, turn=turn).points[:, 0].max()
        lo, hi = (turn, hi) if far < r["ear_tip"][0] else (lo, turn)
    for side, s in (("R", -1), ("L", 1)):
        yield sheet.part(forms.ear(p, hole, flank, box, side=s, turn=turn), "ear." + side, "ear")


def neck(r, head):
    """The neck from both outlines. It starts inside the head and ends where the shoulders begin."""
    n = A(r["neck"])
    wide = n[:4, 1].mean()
    n = n[n[:, 1] < 1.18 * wide]
    k = min(5, len(n))
    slope = np.array([0, 0, *(np.polyfit(n[:k, 0], n[:k, i], 1)[0] for i in (2, 3))])
    top = r["nape"][1] - 34
    up = np.arange(top, n[0, 0] - 5, 6.0)
    more = np.array([[y, n[0, 1], *(n[0, i] + slope[i] * (y - n[0, 0]) for i in (2, 3))] for y in up]).reshape(
        -1, 4
    )
    n = np.vstack([more, n])
    n[:, 1:] = gaussian_filter1d(n[:, 1:], 1.5, axis=0, mode="nearest")
    # Above the nape the head itself is the outer surface
    inside = 9 * (1 - V.smoothstep(r["nape"][1] - 16, r["nape"][1] + 6, n[:, 0]))
    n[:, 3] -= inside
    rows = np.linspace(n[0, 0], n[-1, 0], 48)
    w, f, b = (np.interp(rows, n[:, 0], n[:, i]) for i in (1, 2, 3))
    a = np.radians(np.linspace(-180, 180, 72, endpoint=False))[None]
    c, h = 0.5 * (f + b), 0.5 * (b - f)
    g = np.stack(
        np.broadcast_arrays(w[:, None] * np.sin(a), c[:, None] - h[:, None] * np.cos(a), rows[:, None]), -1
    )
    return g, (lambda y: np.interp(y, rows, w)), (lambda y: np.interp(y, rows, c))


def assemble(ctx, r):
    """Yields the parts of the bald head. r: the table of the face, see `face.read`."""
    sheet = Frame(ctx.coords)
    head = Head(r["skull"])
    grid = head.grid(144)
    size = grid.shape[:2]
    oval = grid.copy()  # the colours belong to the smooth oval, not to its hollows
    oval[..., 1] -= np.where(
        grid[..., 1] < np.interp(grid[..., 2], head.rows, head.m),
        head.sunken(np.abs(grid[..., 0]), grid[..., 2]),
        0,
    )
    f, face = skin_picture(
        oval, r, lambda y: np.interp(y, head.rows, head.w), lambda y: np.interp(y, head.rows, head.m), cell=14
    )
    marks(f, face, r)
    under_lids(f, face, r)
    ctx.picture("face", f.c)
    yield sheet.part(Piece(grid.reshape(-1, 3), quads(*size, ring=True), quad_uv(*size, ring=True)), "head", "skin")
    front = (grid[..., 1] < np.interp(grid[..., 2], head.rows, head.m)) & (
        np.abs(grid[..., 0]) < 0.95 * head.w.max()
    )
    yield from eye_parts(ctx, sheet, head.depth, r, eyes.locate(grid, front))
    if ctx.cast is None:  # a design may have given its own table of faces
        ctx.expressions(Cast())
    yield from ear_parts(ctx, sheet, grid, r)
    g, w, c = neck(r, head)
    f, _ = skin_picture(g, r, w, c, "neck", cell=6)
    ctx.picture("neck", f.c)
    yield sheet.part(
        Piece(g.reshape(-1, 3), quads(*g.shape[:2], ring=True), quad_uv(*g.shape[:2], ring=True)), "neck", "neck"
    )
