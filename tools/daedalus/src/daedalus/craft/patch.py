"""Work on a skin that is already finished: read its depth, cut it, close it again, pass a movement around.

A skin is points (n, 3) with triangles (m, 3). Places are (across, row): everything here looks from the front.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates


class Depth:
    """The front of a surface as a table: quick to read, defined everywhere, and easy to blur.

    surface(across, row) gives the depth, NaN where there is none; such places take the nearest value. box is
    (left, top, right, bottom). soft blurs the folds between the cells. t holds the values over xs and ys, h apart.
    """

    def __init__(self, surface, box, h=0.5, soft=0.0):
        self.xs, self.ys, self.h = np.arange(box[0], box[2] + h / 2, h), np.arange(box[1], box[3] + h / 2, h), h
        x, y = np.meshgrid(self.xs, self.ys, indexing="ij")
        t = np.asarray(surface(x, y), float)
        bad = ~np.isfinite(t)
        if bad.any():
            t = t[tuple(distance_transform_edt(bad, return_indices=True)[1])]
        self.t = gaussian_filter(t, soft / h, mode="nearest") if soft else t

    def read(self, values, across, row):
        """Another table of the same size, read at the same places."""
        x, y = np.broadcast_arrays(np.asarray(across, float), np.asarray(row, float))
        at = [(x.ravel() - self.xs[0]) / self.h, (y.ravel() - self.ys[0]) / self.h]
        return map_coordinates(values, at, order=1, mode="nearest").reshape(x.shape)

    def __call__(self, across, row):
        return self.read(self.t, across, row)


def edges(triangles):
    """Every edge once, as sorted pairs of points."""
    f = np.asarray(triangles)
    return np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)


def loops(triangles):
    """The open borders of a triangle mesh, each once around: a list of point numbers in the sense of the faces."""
    f = np.asarray(triangles)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).tolist()
    have, after = set(map(tuple, e)), {}
    for a, b in e:
        if (b, a) not in have:
            after.setdefault(a, []).append(b)
    out = []
    while after:
        first = next(iter(after))
        ring = [first]
        while True:
            b = after[ring[-1]].pop()
            if not after[ring[-1]]:
                del after[ring[-1]]
            if b == first or b not in after:
                break
            ring.append(b)
        out.append(np.array(ring))
    return out


class Relax:
    """Pass values from the `fixed` points of a mesh to its `free` points, as heat spreads (Laplace's equation).

    places (n, 2) are the points as seen from the front, pairs the points that touch (see `edges`). Short edges pass
    on more than long ones.
    """

    def __init__(self, places, pairs, free, fixed):
        p, e, n = np.asarray(places, float), np.asarray(pairs), len(places)
        use = np.zeros(n, bool)
        use[free], use[fixed] = True, True
        e = e[use[e].all(axis=1)]
        self.free, self.fixed, self.n = np.asarray(free), np.asarray(fixed), n
        w = 1 / np.maximum(np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1), 0.05)
        both = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
        a = sp.coo_matrix((np.r_[w, w], both), shape=(n, n)).tocsr()
        a = sp.diags(np.asarray(a.sum(axis=1)).ravel()) - a
        self.pull = a[self.free][:, self.fixed]
        self.solve = sla.factorized(a[self.free][:, self.free].tocsc())

    def __call__(self, values):
        """Values of the fixed points to values of all points. Points that take no part get 0."""
        out = np.zeros(self.n)
        out[self.fixed] = values
        out[self.free] = self.solve(-self.pull @ np.asarray(values, float))
        return out


def zipper(a, b):
    """Triangles between two closed rings of places that run the same way and start near each other.

    A table over all steps finds the set with the least total edge length. Stepping greedily to the nearer point
    lets one ragged ring run ahead of the other. Triangles that turn over cost a fortune.
    Returns ((ring, number) * 3) for every triangle.
    """
    na, nb = len(a), len(b)
    p, q = np.concatenate([a, a[:1]]), np.concatenate([b, b[:1]])

    def area(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])

    d = np.linalg.norm(p[:, None] - q[None], axis=2)
    ga, gb = area(p[:-1, None], p[1:, None], q[None]), area(p[:, None], q[None, 1:], q[None, :-1])
    turn = np.sign(np.median(ga))
    pa, pb = np.where(ga * turn > 1e-3, 0, 1e4), np.where(gb * turn > 1e-3, 0, 1e4)
    cost, way = np.full((na + 1, nb + 1), np.inf), np.zeros((na + 1, nb + 1), bool)
    cost[0, 0] = 0
    for i in range(na + 1):
        for j in range(nb + 1):
            u = cost[i - 1, j] + pa[i - 1, j] if i else np.inf
            v = cost[i, j - 1] + pb[i, j - 1] if j else np.inf
            if i or j:
                way[i, j], cost[i, j] = u <= v, min(u, v) + d[i, j]
    out, i, j = [], na, nb
    while i or j:
        if way[i, j]:
            i -= 1
            out.append(((0, i), (0, (i + 1) % na), (1, j % nb)))
        else:
            j -= 1
            out.append(((0, i % na), (1, (j + 1) % nb), (1, j)))
    return out[::-1]


def oval(half, up, down, row, count, power=2.3):
    """A ring of 2 * count places around (0, row): left, over the top, right, underneath. A power above 2 is boxier."""
    a = np.linspace(0, np.pi, 4001)
    c, s = np.cos(a), np.sin(a)
    out = []
    for h in (-up, down):
        q = np.stack([-half * np.sign(c) * np.abs(c) ** (2 / power), row + h * s ** (2 / power)], axis=1)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        k = np.linspace(0, d[-1], count + 1)
        out.append(np.stack([np.interp(k, d, q[:, i]) for i in range(2)], axis=1))
    return np.concatenate([out[0], out[1][1:-1][::-1]])


def inside(outline, places):
    """Which places lie within a closed outline."""
    p, q = np.asarray(outline, float), np.asarray(places, float)
    out = np.zeros(len(q), bool)
    for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, axis=0), strict=True):
        if y0 != y1:
            passed = (y0 > q[:, 1]) != (y1 > q[:, 1])
            out ^= passed & (q[:, 0] < x0 + (x1 - x0) * (q[:, 1] - y0) / (y1 - y0))
    return out


def over(points, triangles, across, row):
    """The nearest depth of a mesh right at these places, read inside its triangles. inf where there is no skin."""
    q = np.stack([np.ravel(across), np.ravel(row)], axis=1).astype(float)
    t = np.asarray(points, float)[triangles]
    lo, hi = t[..., [0, 2]].min(axis=1), t[..., [0, 2]].max(axis=1)
    t = t[(lo <= q.max(axis=0)).all(axis=1) & (hi >= q.min(axis=0)).all(axis=1)]
    a, u, v = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = u[:, 0] * v[:, 2] - u[:, 2] * v[:, 0]
    ok = np.abs(det) > 1e-9
    a, u, v, det = a[ok], u[ok], v[ok], det[ok]
    out = np.full(len(q), np.inf)
    for k in range(0, len(q) if len(a) else 0, 256):
        dx, dy = q[k : k + 256, 0, None] - a[None, :, 0], q[k : k + 256, 1, None] - a[None, :, 2]
        b, c = (dx * v[:, 2] - dy * v[:, 0]) / det, (dy * u[:, 0] - dx * u[:, 2]) / det
        hit = (b >= -1e-6) & (c >= -1e-6) & (b + c <= 1 + 1e-6)
        out[k : k + 256] = np.where(hit, a[:, 1] + b * u[:, 1] + c * v[:, 1], np.inf).min(axis=1)
    return out.reshape(np.shape(across))


def fill(picture, hole, *, soft=1.2, grain=0.49, seed=5):
    """Paint over the pixels of `hole` smoothly from their surroundings (Laplace's equation).

    The colours at the border are read slightly blurred, so the hole has to reach a few pixels beyond what is painted
    over. grain keeps the fill from banding when it is rounded.
    """
    out, h = np.asarray(picture, float).copy(), np.asarray(hole, bool)
    if h[0].any() or h[-1].any() or h[:, 0].any() or h[:, -1].any():
        raise ValueError("a hole needs painted pixels all around it")
    n = int(h.sum())
    k = -np.ones(h.shape, int)
    k[h] = np.arange(n)
    r, c = np.nonzero(h)
    near = gaussian_filter(out, (soft, soft, 0), mode="mirror") if soft else out
    rows, columns, values, known = [np.arange(n)], [np.arange(n)], [np.full(n, 4.0)], np.zeros((n, out.shape[2]))
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        q = k[r + dr, c + dc]
        rows.append(np.flatnonzero(q >= 0))
        columns.append(q[q >= 0])
        values.append(np.full(int((q >= 0).sum()), -1.0))
        known[q < 0] += near[r + dr, c + dc][q < 0]
    a = sp.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(n, n))
    out[h] = sla.splu(a).solve(known)
    if grain:
        out[h] += np.random.default_rng(seed).uniform(-grain, grain, (n, out.shape[2]))
    return out


def lift(picture, hole, margin=16, *, grow=3, **how):
    """Take a drawn line off a picture, such as the closed mouth, before the skin under it is cut open.

    A line that stays is stretched along the cut. hole marks the line itself, and grows by a few pixels for its soft
    border. Returns the whole picture without it, and the box (left, top, right, bottom) around it as shares of the
    picture, from its upper left corner.
    """
    a, h = np.asarray(picture, float), np.asarray(hole, bool)
    h = binary_dilation(h, iterations=grow) if grow else h
    r, c = np.nonzero(h)
    y0, y1 = max(r.min() - margin, 0), min(r.max() + margin + 1, h.shape[0])
    x0, x1 = max(c.min() - margin, 0), min(c.max() + margin + 1, h.shape[1])
    out = a.copy()
    out[y0:y1, x0:x1] = fill(a[y0:y1, x0:x1], h[y0:y1, x0:x1], **how)
    height, width = h.shape
    return out, (x0 / width, y0 / height, x1 / width, y1 / height)
