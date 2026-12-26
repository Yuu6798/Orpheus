"""Horns, ornaments and bands in the round.

Shapes come from outlines: a horn from its outline in two drawings, an ornament by blowing up its outline, a chain or a
collar by laying it on what is behind it.
"""

import numpy as np
from scipy import ndimage as N
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from ..craft.curves import smoothstep
from ..craft.fitting import stand_off
from ..craft.pieces import Piece
from .maps import cover, painted

A = np.array


def blown(a, step):
    """How far an outline blown up like a balloon stands out at every place: a strip gets round, a disc a dome."""
    inside = a > 0.5
    n = np.full(a.shape, -1)
    n[inside] = np.arange(inside.sum())
    i, j = np.nonzero(inside)
    rows, cols, vals = [n[i, j]], [n[i, j]], [np.full(len(i), 4.0)]
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        q = n[np.clip(i + di, 0, a.shape[0] - 1), np.clip(j + dj, 0, a.shape[1] - 1)]
        ok = q >= 0
        rows.append(n[i, j][ok])
        cols.append(q[ok])
        vals.append(np.full(ok.sum(), -1.0))
    m = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))).tocsc()
    out = np.zeros(a.shape)
    out[inside] = np.sqrt(np.maximum(spsolve(m, np.full(len(i), 2.0 * step * step)), 0))
    return out


def mesh_of(a, x0, y0, step, level=0.5):
    """Triangles that fill an outline given as a field: points (n, 2), triangles, and which points lie on the edge."""
    inside = a >= level
    ident, pts, rim = {}, [], []

    def node(k):
        if k not in ident:
            ident[k] = len(pts)
            pts.append((x0 + k[1] * step, y0 + k[0] * step))
            rim.append(False)
        return ident[k]

    def cut(p, q):
        k = (p, q) if p < q else (q, p)
        if k not in ident:
            (i0, j0), (i1, j1) = k
            t = float(np.clip((level - a[i0, j0]) / (a[i1, j1] - a[i0, j0]), 0.05, 0.95))
            ident[k] = len(pts)
            pts.append((x0 + (j0 + (j1 - j0) * t) * step, y0 + (i0 + (i1 - i0) * t) * step))
            rim.append(True)
        return ident[k]

    tri = []
    some = inside[:-1, :-1] | inside[:-1, 1:] | inside[1:, 1:] | inside[1:, :-1]
    for i, j in zip(*(v.tolist() for v in np.nonzero(some)), strict=True):
        ring = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        poly = []
        for p, q in zip(ring, ring[1:] + ring[:1], strict=True):
            if inside[p]:
                poly.append(node(p))
            if inside[p] != inside[q]:
                poly.append(cut(p, q))
        tri += [(poly[0], poly[m], poly[m + 1]) for m in range(1, len(poly) - 1)]
    return A(pts, float), A(tri, int).reshape(-1, 3), A(rim, bool)


def field_of(r, step):
    """The outline of a reading as a field with cells `step` wide."""
    b = r["box"]
    box = (b[0] - 2 * step, b[1] - 2 * step, b[2] + 3 * step, b[3] + 3 * step)
    return cover(r["edge"], box, 1 / step, over=6), box[0] + 0.5 * step, box[1] + 0.5 * step


def on_box(p, box):
    return np.column_stack([(p[:, 0] - box[0]) / (box[2] - box[0]), 1 - (p[:, 1] - box[1]) / (box[3] - box[1])])


def inward(p, a, x0, y0, step, rim=1.8):
    """Places of an outlined thing moved away from its edge, where the drawing shows the ink of the outline."""
    far = N.distance_transform_edt(np.pad(a > 0.5, 4))[4:-4, 4:-4] * step
    f = N.gaussian_filter(far, 1.0)
    g = np.stack([N.gaussian_filter1d(f, 1.0, axis=k, order=1) for k in (1, 0)], -1) / step
    at = [(p[:, 1] - y0) / step, (p[:, 0] - x0) / step]

    def look(v):
        return N.map_coordinates(v, at, order=1, mode="nearest")

    way = np.column_stack([look(g[..., 0]), look(g[..., 1])])
    way /= np.maximum(np.hypot(*way.T), 0.35)[:, None]
    return p + way * np.maximum(rim - look(far), 0)[:, None]


def around(p, a, h, x0, y0, step, rim, near=6.0):
    """Places of the drawing for the points of a thing that was blown up. h: how high it stands at every place.

    Its sides are steep: looked at straight from the front a finger's breadth of drawing would cover them, stretched to
    stripes. The strip beside the edge, without its line, is spread evenly along the way over the side instead.
    """
    near = max(near, rim + 3)
    far = N.distance_transform_edt(np.pad(a > 0.5, 4))[4:-4, 4:-4] * step
    f = N.gaussian_filter(far, 1.0)
    g = np.stack([N.gaussian_filter1d(f, 1.0, axis=k, order=1) for k in (1, 0)], -1) / step

    def look(v, q):
        return N.map_coordinates(v, [(q[:, 1] - y0) / step, (q[:, 0] - x0) / step], order=1, mode="nearest")

    way = np.column_stack([look(g[..., 0], p), look(g[..., 1], p)])
    way /= np.maximum(np.hypot(*way.T), 0.35)[:, None]
    d = look(far, p)
    top = look(h, p + way * np.maximum(near - d, 0)[:, None])
    to = rim + (near - rim) * np.clip((d + look(h, p) * (d > 0)) / np.maximum(near + top, 1e-6), 0, 1)
    return p + way * np.where(d < near, np.maximum(to - d, 0), 0)[:, None]


def outskirts(p, a, x0, y0, step, wide=9.0):
    """The nearest places not farther than `wide` from the edge: from behind, a flower shows its outer leaves only."""
    far = N.distance_transform_edt(np.pad(a > 0.5, 1))[1:-1, 1:-1] * step
    at = N.distance_transform_edt(far > wide, return_distances=False, return_indices=True).astype(float)
    at = [N.gaussian_filter(v, 1.5) for v in at]
    q = [(p[:, 1] - y0) / step, (p[:, 0] - x0) / step]
    return np.column_stack(
        [
            x0 + N.map_coordinates(at[1], q, order=1, mode="nearest") * step,
            y0 + N.map_coordinates(at[0], q, order=1, mode="nearest") * step,
        ]
    )


def cushion(r, at, turn, *, stretch=1.0, limit=14.0, bend=0.0, step=1.5):
    """An ornament blown up from its outline. at: (across, back) of its middle, turn: degrees from facing the front,
    bend: how many degrees its two sides look away from each other, as on something round."""
    a, x0, y0 = field_of(r, step)
    h = blown(a, step)
    p, tri, rim = mesh_of(a, x0, y0, step)
    up = N.map_coordinates(h, [(p[:, 1] - y0) / step, (p[:, 0] - x0) / step], order=1) * ~rim
    up = limit * np.tanh(up / limit)
    b = r["box"]
    u = (p[:, 0] - 0.5 * (b[0] + b[2])) * stretch
    t, k = np.radians(turn), np.radians(bend) / max((b[2] - b[0]) * stretch, 1e-6)
    g = k * u  # every column looks its own way
    flat = np.where(np.abs(g) > 1e-6, np.sin(g) / np.where(np.abs(g) > 1e-6, g, 1), 1) * u
    deep = (
        -k * 0.5 * u * u * np.where(np.abs(g) > 1e-6, 2 * (1 - np.cos(g)) / np.where(np.abs(g) > 1e-6, g * g, 1), 1)
    )

    def place(d):
        return np.column_stack(
            [
                at[0] + flat * np.cos(t) + deep * np.sin(t) + d * np.sin(t + g),
                at[1] + flat * np.sin(t) - deep * np.cos(t) - d * np.cos(t + g),
                p[:, 1],
            ]
        )

    front = place(up)
    # The back shares the edge
    n = len(p)
    back = np.where(rim, np.arange(n), n + np.cumsum(~rim) - 1)
    pts = np.vstack([front, place(-up)[~rim]])
    f = np.vstack([tri[:, ::-1], back[tri]])
    q = around(p, a, limit * np.tanh(h / limit), x0, y0, step, r.get("rim", 1.0) + 0.8)
    uv, rear = on_box(q, b), on_box(outskirts(q, a, x0, y0, step), b)
    c = np.vstack([uv[tri[:, ::-1]], rear[tri]])
    return Piece(pts, f, c)


def placed(q, ahead, beside, facing):
    """An ornament with what a drawing leaves open. One that only one drawing shows lies on the hair there, and faces
    the way that the hair does. ahead, beside: see `gear`. facing(p): that way at points p, in degrees around the head."""
    if q["kind"] != "cushion" or None not in q["at"]:
        return q
    k = q["at"].index(None)  # 0: only the side view shows it
    a, wide, b = q["at"][1 - k], q["wide"][1 - k], q["paint"]["box"]
    along, row = a + 0.4 * wide * A([-1.0, 0.0, 1.0]), np.full(3, 0.5 * (b[1] + b[3]))
    lies = np.ravel((ahead if k else beside)(along, row))
    way = np.radians(facing(np.stack([along, lies, row] if k else [lies, along, row], axis=-1)))
    turn = float(np.degrees(np.arctan2(np.sin(way).mean(), np.cos(way).mean())))
    # Close to the outline of the hair it was seen from its edge. How wide it really is, is then a guess: as wide as high
    away = np.radians(turn if k else 90.0 - turn)
    whole = min(wide / max(np.cos(away), 1e-3), max(wide, b[3] - b[1]))
    known, found = (float(a), float(wide)), (float(lies[1]), float(whole * abs(np.sin(away))))
    at, size = ([u, v] if k else [v, u] for u, v in zip(known, found, strict=True))
    return q | dict(at=at, wide=size, turn=turn)


def laid(r, view, surface, *, lift=2.0, limit=2.5, step=0.9, keep=None, flip=1, moved=None):
    """A thing that lies on what is behind it. surface(a, row) is the unseen coordinate there, seen from the view.
    moved(a, row): the row where a place of the drawing belongs, when that is another one. lift may be a function of a."""
    a, x0, y0 = field_of(r, step)
    moved = moved or (lambda u, row: row)
    if keep is not None:
        g = np.stack(np.meshgrid(x0 + np.arange(a.shape[1]) * step, y0 + np.arange(a.shape[0]) * step), -1)
        a = np.minimum(a, keep(g[..., 0], moved(g[..., 0], g[..., 1])))
    if (a > 0.5).sum() < 6:
        return None
    h = blown(a, step)
    p, tri, rim = mesh_of(a, x0, y0, step)
    q = inward(p, a, x0, y0, step, r.get("rim", 1.0) + 0.8)
    up = (lift(p[:, 0]) if callable(lift) else lift) + limit * np.tanh(
        N.map_coordinates(h, [(p[:, 1] - y0) / step, (p[:, 0] - x0) / step], order=1) / limit
    ) * ~rim
    p = np.column_stack([p[:, 0], moved(p[:, 0], p[:, 1])])
    s = surface(p[:, 0], p[:, 1])
    out = -1 if view == "front" else 1  # towards the viewer the depth falls, the width grows
    v = (
        np.column_stack([p[:, 0], s + out * up, p[:, 1]])
        if view == "front"
        else np.column_stack([flip * (s + up), p[:, 0], p[:, 1]])
    )
    f = tri[:, ::-1] if view == "front" or flip > 0 else tri
    return Piece(v, f, on_box(q, r["box"])[f])


def behind(r, w, c, d, *, angle=24.0, lift=1.6, limit=2.5, shift=0.0, step=1.0, end=None):
    """The far side of a thing that goes all the way round. The side drawing ends there; it goes on as in a mirror.

    w, c, d: half its width, its middle and half its depth as functions of the row. angle: how far the piece reaches to
    both sides of the middle of the back, in degrees. end: the stretch of the drawing, from and to, whose rows count: a
    thing that lies aslant is higher there than in front. None comes back where it does not reach that far.
    """
    a, x0, y0 = field_of(r, step)
    y0 = y0 + shift
    seen = a > 0.5
    if end is not None:
        x = x0 + step * np.arange(a.shape[1])
        seen = seen[:, (x > end[0]) & (x < end[1])]
    k = np.flatnonzero(seen.sum(1) > (3 if end is None else 0.6 * seen.shape[1]))
    if len(k) < 3:
        return None
    row = np.linspace(y0 + k[0] * step, y0 + k[-1] * step, max(6, int(len(k) * step / 3)))
    t = np.radians(np.linspace(-angle, angle, 17))
    edge = np.minimum(row - row[0], row[-1] - row)
    up = (lift + limit * np.tanh(edge / 4 / limit))[:, None] * (edge > 0)[:, None]
    x, y = (w(row)[:, None] + up) * np.sin(t), c(row)[:, None] + (d(row)[:, None] + up) * np.cos(t)
    p = np.stack([x, y, np.broadcast_to(row[:, None], x.shape)], -1)
    far = np.cos(np.radians(angle)) - 0.40 * (1 - np.abs(t) / np.radians(angle))  # where the mirror looks
    q = np.stack([c(row)[:, None] + d(row)[:, None] * far, p[..., 2]], -1).reshape(-1, 2)
    q = inward(q, a, x0, y0, step, r.get("rim", 1.0) + 0.8) - [0, shift]
    n, m = x.shape
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    f = np.stack([i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j], -1).reshape(-1, 4)
    v = p.reshape(-1, 3)
    b = v[f[len(f) // 2]]
    if np.cross(b[1] - b[0], b[2] - b[0])[1] > 0:  # seen from behind its points run the other way round
        f = f[:, ::-1]
    return Piece(v, f, on_box(q, r["box"])[f])


def horn_table(front, side, step=0.5, every=2.0, side_sign=1):
    """Rows of a horn: its span in the front view and in the side view. front, side: (alpha, x0, y0) of each."""

    def spans(a, x0, y0):
        y = np.flatnonzero((a > 0.5).any(1))
        lo, hi = A([np.flatnonzero(a[i] > 0.5)[[0, -1]] for i in y]).T
        return y0 + y * step, x0 + lo * step, x0 + (hi + 1) * step

    fy, f0, f1 = spans(*front)
    sy, s0, s1 = spans(*side)
    rows = np.arange(fy[0], fy[-1], every)
    # Both drawings show the tip; lower down the scale of the table holds
    sy = sy + (fy[0] - sy[0]) * smoothstep(sy[0] + 160, sy[0], sy)
    t = [np.interp(rows, y, v) for y, v in ((fy, f0), (fy, f1), (sy, s0), (sy, s1))]
    return np.round(np.column_stack([rows, *t]), 2)


def horn(table, fronts, sides, *, around=48, px=5.0, power=2.3, flip=1, backs=None):
    """A horn as rings from its outline in two drawings, and its picture. fronts, sides, backs: readings of its paint."""
    t = A(table, float)
    r = t[:, 0]

    def s(v):
        return N.gaussian_filter1d(v, 0.7, mode="nearest")

    cx, hx, cy, hy = (
        s(0.5 * (t[:, 1] + t[:, 2])),
        s(0.5 * (t[:, 2] - t[:, 1])),
        s(0.5 * (t[:, 3] + t[:, 4])),
        s(0.5 * (t[:, 4] - t[:, 3])),
    )
    k = smoothstep(0, 7, r - r[0]) ** 0.5
    hx, hy = np.maximum(hx * (0.35 + 0.65 * k), 0.3), np.maximum(hy * (0.35 + 0.65 * k), 0.3)

    def ring(a, i=slice(None)):
        c, q = np.cos(a), np.sin(a)

        def v(z):
            return np.sign(z) * np.abs(z) ** (2 / power)

        return v(q), -v(c)

    ang = np.linspace(-np.pi, np.pi, around, endpoint=False)
    u, v = ring(ang[None])
    x, y = cx[:, None] + hx[:, None] * u, cy[:, None] + hy[:, None] * v
    g = np.stack([x, y, np.broadcast_to(r[:, None], x.shape)], -1)
    n, m = g.shape[:2]
    tip = np.array([[cx[0], cy[0], r[0] - 1.5]])
    pts = np.vstack([g.reshape(-1, 3), tip])
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    j2 = (j + 1) % m
    f = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j2, i * m + j2], -1).reshape(-1, 4)

    def U(j):
        return j / m

    def V(i):
        return 1 - (i + 0.0) / (n - 1)

    uv = np.stack(
        [
            np.stack([U(j), V(i)], -1),
            np.stack([U(j), V(i + 1)], -1),
            np.stack([U(j + 1), V(i + 1)], -1),
            np.stack([U(j + 1), V(i)], -1),
        ],
        -2,
    ).reshape(-1, 4, 2)
    e = np.arange(m)
    cap = np.stack([np.full(m, n * m), e, (e + 1) % m, np.full(m, -1)], -1)
    cuv = np.stack(
        [
            np.stack([U(e + 0.5), np.ones(m)], -1),
            np.stack([U(e), np.ones(m)], -1),
            np.stack([U(e + 1), np.ones(m)], -1),
            np.zeros((m, 2)),
        ],
        -2,
    )
    piece = Piece(pts, np.vstack([f, cap]), np.concatenate([uv, cuv]))
    # The picture: each place takes its colour from the drawing that shows it best
    H, W = (
        int(np.ceil((r[-1] - r[0]) * px)),
        int(np.ceil(2.6 * px * (np.percentile(hx, 80) + np.percentile(hy, 80)))),
    )
    a = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    rows = r[0] + (np.arange(H) + 0.5) / H * (r[-1] - r[0])

    def at(z):
        return np.interp(rows, r, z)[:, None]

    u, v = ring(a[None])
    X, Y = at(cx) + at(hx) * u * 0.97, at(cy) + at(hy) * v * 0.97
    Rr = np.broadcast_to(rows[:, None], X.shape)
    nx = np.sin(a)[None]

    def look(p, across, row):
        im = painted(p, px)
        b = p["box"]
        q = [
            np.clip((row - b[1]) * px - 0.5, 0, im.shape[0] - 1),
            np.clip((across - b[0]) * px - 0.5, 0, im.shape[1] - 1),
        ]
        return np.stack([N.map_coordinates(im[..., i], q, order=1, mode="nearest") for i in range(3)], -1)

    f0, f1, s0, s1 = (np.interp(rows, r, t[:, i])[:, None] for i in (1, 2, 3, 4))
    fr = look(fronts, np.clip(X, f0 + 1.5, f1 - 1.5), Rr)
    # The tips of both drawings lie at the same place
    lag = (r[0] - sides["top"]) * smoothstep(160, 0, rows - r[0])[:, None]
    si = look(sides["paint"], np.clip(Y, s0 + 1.5, s1 - 1.5), Rr - lag)
    w = smoothstep(0.62, 0.80, np.abs(np.broadcast_to(nx, X.shape)))[..., None]
    return piece, np.clip(fr + (si - fr) * w, 0, 255)


def hidden(p, horns, side):
    """The share of the points of a thing that a horn covers, in the front view or in the side view."""
    worst = 0.0
    for h in horns:
        if h["side"] != side:
            continue
        t = A(h["table"])

        def f(i, t=t):
            return np.interp(p[:, 2], t[:, 0], t[:, i])

        on = (p[:, 2] > t[0, 0]) & (p[:, 2] < t[-1, 0])
        x, y = p[:, 0] * side, p[:, 1]
        x0, x1 = np.sort([f(1) * side, f(2) * side], 0)
        y0, y1 = f(3), f(4)
        u = np.clip((p[:, 0] - 0.5 * (f(1) + f(2))) / np.maximum(0.5 * np.abs(f(2) - f(1)), 1), -1, 1)
        v = np.clip((y - 0.5 * (y0 + y1)) / np.maximum(0.5 * (y1 - y0), 1), -1, 1)
        front = on & (x > x0) & (x < x1) & (y > 0.5 * (y0 + y1) - 0.5 * (y1 - y0) * np.sqrt(1 - u * u) - 1)
        flank = on & (y > y0) & (y < y1) & (x < 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * np.sqrt(1 - v * v) + 1)
        worst = max(worst, float(front.mean()), float(flank.mean()))
    return worst


def seen(piece, p, sight):
    """Which points p of a piece lie on the side that it shows to somebody who looks at it."""
    a, b, c = (p[piece.faces[:, i]] for i in range(3))
    n = np.cross(c - a, b - a)  # outward: rows run down
    return p[np.unique(piece.faces[(n @ sight.way) > 0.2 * np.linalg.norm(n, axis=1)][:, :3])]


def bring_out(piece, ways, most=56.0, share=None):
    """An ornament that lies in the hair comes out of it. It is stiff: bent to the hair, a flower that is fine from the
    side looks crushed from the front. ways: how near the head comes to somebody who looks at it, each a `fitting.Sight`:
    against the way that the ornament faces, then from the side that it was drawn from, where it was in front of all hair.

    The side that is seen comes out, the back may lie in the hair. A strand that passes further in front of it than `most`
    hangs free and does not count. If such hair hides more than a half, a wide ornament is pinned to that. A small one, a
    bead or an earring, hangs from the ear and stays where it is. Unless `share` tells how much of it may stay hidden:
    then it lies on top of everything, whatever its size.
    """
    p = piece.points
    small = share is None and np.ptp(p @ ways[-1].side) < 50
    shares = (0.25, 0.05) if small else (0.03 if share is None else share,) * 2
    for sight, share in zip(ways, shares, strict=True):
        q = seen(piece, p, sight)
        # What did not count before does not count now that the ornament lies nearer to it
        far = most - (p - piece.points)[0] @ sight.way
        if len(q) and np.mean(sight.above(q) < -far) > 0.5:
            if small:
                continue
            far = most = np.inf
        p = p + stand_off(q, sight, gap=1.0, share=share, most=far) * sight.way
    return Piece(p, piece.faces, piece.uv)


def lay_on(piece, chain, hair, most):
    """An ornament that is worn on a chain or a ribbon comes forward until no end of that comes through it. chain, hair:
    how near they come to somebody who looks at it, each a `fitting.Sight` against the way that the ornament faces. What
    lies in the hair is not seen, and what passes further in front than `most` does not count."""
    p = seen(piece, piece.points, chain)
    p = p[hair.above(p) > 0]
    out = stand_off(p, chain, gap=1.0, share=0.005, most=most) if len(p) else 0.0
    return Piece(piece.points + out * chain.way, piece.faces, piece.uv)


def wrap(front, side, w):
    """A scarf or a wide collar: half its width, its middle and half its depth, row by row, from its two outlines.
    None when it lies on the neck."""

    def ends(p):
        g, x0, y0 = field_of(p, 1.0)
        m = g > 0.5
        k = np.flatnonzero(m.sum(1) > 3)
        x = x0 + np.arange(m.shape[1])
        return y0 + k, A([[x[m[i]].min(), x[m[i]].max()] for i in k], float)

    (r0, a), (r1, b) = ends(front), ends(side)
    half = 0.5 * (a[:, 1] - a[:, 0])
    if np.median(half) < 1.3 * float(np.median(w(r0))):
        return None

    def s(v):
        return gaussian_filter1d(v, 3.0, mode="nearest")

    half = np.maximum(np.abs(a).max(1), 1.0)
    return (
        (lambda r: np.interp(r, r0, s(half) + 1.0)),
        (lambda r: np.interp(r, r1, s(b.mean(1)))),
        (lambda r: np.maximum(np.interp(r, r1, s(0.5 * (b[:, 1] - b[:, 0]))), 4.0)),
    )


def join(front, side, W, C, D, stretch=True):
    """Both drawings show one band that goes around. Where they meet the side view gives way: its rows move to those of
    the front view, and so does its height; towards the back it keeps what was drawn. None when they do not meet.

    W, C, D: half the width of what it lies on, its middle and half its depth there.
    """

    def band(p):
        """The middle row and half the height of a band, place by place across."""
        g, x0, y0 = field_of(p, 1.0)
        m = g > 0.5
        k = np.flatnonzero(m.any(0))

        def at(v):
            return gaussian_filter1d(median_filter(v.astype(float), 9, mode="nearest"), 4.0, mode="nearest")

        top, low = m.argmax(0)[k], m.shape[0] - 1 - m[::-1].argmax(0)[k]
        return x0 + k, at(y0 + 0.5 * (top + low)), at(np.maximum(0.5 * (low - top), 1.0))

    (xf, mf, hf), (xs, ms, hs) = band(front), band(side)
    y = C - D * np.linspace(0.80, 0.48, 9)
    x = W * np.sqrt(1 - ((y - C) / D) ** 2)
    y = np.maximum(y, xs[0] + 2)
    if xs[0] > y[-1] - 4 or min(-xf[0], xf[-1]) < x[0]:
        return None
    y = y + 1e-3 * np.arange(9)

    def both(v):
        return 0.5 * (np.interp(x, xf, v) + np.interp(-x, xf, v))

    off = np.clip(both(mf) - np.interp(y, xs, ms), -25, 25)
    high = np.clip(both(hf) / np.interp(y, xs, hs), 0.6, 1.6) if stretch else np.ones(9)

    def moved(u, row):
        far = smoothstep(C + 0.8 * D, C - 0.4 * D, u)
        m = np.interp(u, xs, ms)
        return m + (row - m) * (1 + (np.interp(u, y, high) - 1) * far) + np.interp(u, y, off) * far

    return moved


def gear(o, hair_front, hair_side, neck, px=5.0):
    """Yields (name, piece, picture) but for chains that go around, see `chains`. o: the reading, its ornaments `placed`.
    hair_front(a, row): depth of the hair seen from the front, hair_side(y, row): half its width there; neck: (half
    width, middle, half depth) as functions of the row."""
    for h in o["horns"]:
        s = "L" if h["side"] > 0 else "R"
        yield (f"horn.{s}",) + horn(h["table"], h["front"], o["horn_side"], px=px)
    w, c, d = neck

    def round_f(a, r):
        return c(r) - d(r) * np.sqrt(np.clip(1 - (a / w(r)) ** 2, 0.02, 1))

    def round_s(y, r):
        return w(r) * np.sqrt(np.clip(1 - ((y - c(r)) / d(r)) ** 2, 0.02, 1))

    def shown(f, a, r):
        """1 where a surface looks more to this view than to the one beside it."""
        steep = np.abs(f(a + 3, r) - f(a - 3, r)) / 6
        return smoothstep(1.7, 1.4, steep)

    bands = {q["view"]: q["paint"] for q in o["charms"] if q["kind"] == "band"}
    own = wrap(bands["front"], bands["left"], w) if len(bands) == 2 else None
    if own:
        w, c, d = own  # wider than the neck: it has a shape of its own
    joined = None
    if len(bands) == 2:  # both drawings show one band: it runs on where they meet
        r = 0.5 * (bands["front"]["box"][1] + bands["front"]["box"][3])
        W, C, D = (float(np.ravel(v(A([r])))[0]) for v in (w, c, d))
        joined = join(bands["front"], bands["left"], W, C, D, stretch=own is None)
    n = 0
    for q in o["charms"]:
        p = q["paint"]
        name = f"{q['kind']}.{n}"
        n += 1
        if "sides" in q:
            continue
        pic = painted(p, px)
        if q["kind"] == "cushion":
            (x, y), (wf, ws) = q["at"], q["wide"]
            drawn = wf if q["view"] == "front" else ws
            size = max(wf, ws or 0, 0.5 * (wf + (ws or wf)) * 1.12)
            big = smoothstep(60, 120, size)  # a wide thing lies around the head, a small one is round
            size *= 1 + 0.14 * big

            form = dict(stretch=size / drawn, limit=float(6 + 8 * (1 - big)), bend=float(60 * big))
            # It was drawn in front of the horn beside it: out it goes, until it is. As for the hair, see `bring_out`
            best, k = None, np.radians(q["turn"])
            for out in range(0, 57, 4):
                piece = cushion(p, (x + out * np.sin(k), y - out * np.cos(k)), q["turn"], **form)
                bad = hidden(piece.points, o["horns"], q["side"])
                if best is None or bad < best[0] - 0.01:
                    best = (bad, piece)
                if bad < 0.02:
                    break
            yield name, best[1], pic
        elif q["kind"] == "band" and q["view"] == "front":
            piece = laid(
                p, "front", round_f, keep=lambda a, r: smoothstep(0.86 * w(r) + 1, 0.86 * w(r) - 1, np.abs(a))
            )
            if piece is not None:
                yield name, piece, pic
        elif q["kind"] == "band":
            for s, k in (("L", 1), ("R", -1)):

                def dive(y):
                    return 1.6 - 3.0 * smoothstep(C - 0.52 * D, C - 0.70 * D, y) if joined else np.full(len(y), 1.6)

                piece = laid(
                    p,
                    "left",
                    round_s,
                    lift=dive,
                    keep=lambda y, r: (
                        smoothstep(c(r) - 0.74 * d(r) - 1, c(r) - 0.74 * d(r) + 1, y)
                        * smoothstep(c(r) + 0.97 * d(r), c(r) + 0.95 * d(r), y)
                    ),
                    flip=k,
                    moved=joined,
                )
                if piece is not None:
                    yield name + "." + s, piece, pic
            row = A([0.5 * (p["box"][1] + p["box"][3])])
            at, deep = (float(np.ravel(v(row))[0]) for v in (c, d))
            piece = behind(p, w, c, d, end=None if own else (at + 0.82 * deep, at + 0.95 * deep))
            if piece is not None:
                yield name + ".B", piece, pic
        elif q["view"] == "front":
            piece = laid(p, "front", hair_front, keep=lambda a, r: shown(hair_front, a, r))
            if piece is not None:
                yield name, piece, pic
        else:
            for s, k in (("L", 1), ("R", -1)):
                piece = laid(p, "left", hair_side, keep=lambda y, r: shown(hair_side, y, r), flip=k)
                if piece is not None:
                    yield name + "." + s, piece, pic
