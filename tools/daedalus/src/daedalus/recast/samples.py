"""Independent checks on posed triangles, before rendering.

Surface depths are estimates at supplied samples. In particular a pair of
open sheets need not enclose a volume. Visibility uses the supplied camera's
subpixel lattice and inverse depth, with no alpha or lens approximation.
"""

import numpy as np
from scipy.spatial import KDTree

from .clearance import dot

BATCH = 131072


def _triangles(value):
    tri = np.asarray(value, float)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri) or not np.isfinite(tri).all():
        raise ValueError("expected a nonempty set of finite triangles")
    return tri


def _runs(counts):
    """Expand variable-length ranges without allocating the full product."""
    ends = counts.cumsum()
    if not len(ends):
        return
    for start in range(0, int(ends[-1]), BATCH):
        at = np.arange(start, min(ends[-1], start + BATCH))
        owner = np.searchsorted(ends, at, side="right")
        yield owner, at - (ends[owner] - counts[owner])


def _pairs(points, tri):
    # Group sample points by a regular grid. Visit every cell touched by
    # each triangle's projected bounds, including both boundary cells.
    bins = min(192, max(1, int(np.sqrt(len(tri)))))
    lo, hi = points.min(0), points.max(0)
    lower, upper = tri.min(1), tri.max(1)
    ids = np.flatnonzero(((lower <= hi) & (upper >= lo)).all(1))
    if not len(ids):
        return
    step = (hi - lo) / bins

    def grid(p):
        return np.clip((np.clip(p, lo, hi) - lo) / np.where(step > 0, step, 1), 0, bins - 1).astype(np.intp)

    x, y = grid(points).T
    key = y * bins + x
    order = np.argsort(key, kind="stable")
    keys = key[order]
    low = grid(lower[ids])
    w, h = (grid(upper[ids]) - low + 1).T
    for face, k in _runs(w * h):
        x0, y0 = low[face].T
        cells = (y0 + k // w[face]) * bins + x0 + k % w[face]
        begin = np.searchsorted(keys, cells)
        count = np.searchsorted(keys, cells, side="right") - begin
        for slot, offset in _runs(count):
            yield order[begin[slot] + offset], ids[face[slot]]


def _hits(p, tri):
    a, b, c = tri.transpose(1, 0, 2)
    ux, uy = (b - a).T
    vx, vy = (c - a).T
    det = ux * vy - uy * vx
    for points, faces in _pairs(p, tri):
        x, y = (p[points] - a[faces]).T
        valid = abs(det[faces]) >= 1e-16
        den = np.where(valid, det[faces], 1)
        u = (x * vy[faces] - y * vx[faces]) / den
        v = (ux[faces] * y - uy[faces] * x) / den
        ok = valid & (u >= 0) & (v >= 0) & (u + v <= 1)
        yield points[ok], faces[ok], u[ok], v[ok], det[faces[ok]] > 0


def _bracket(points, tri, axis):
    plane = [(axis + 1) % 3, (axis + 2) % 3]
    # Nearest outward and inward crossing on both half-rays. Reject an
    # ambiguous tie between opposite orientations at the same distance.
    hits = np.full((len(points), 2, 2), np.inf)
    for i, j, u, v, positive in _hits(points[:, plane], tri[:, :, plane]):
        a, b, c = tri[:, :, axis][j].T
        delta = a + u * (b - a) + v * (c - a) - points[i, axis]
        front = delta > 0
        np.minimum.at(hits, (i, front.astype(int), (front != positive).astype(int)), abs(delta))
    return (hits[:, :, 0] < hits[:, :, 1]).all(1), hits[:, :, 0].min(1)


def _distance(p, tri):
    """Point/triangle distances, with an edge fallback for collapsed faces."""
    a, b, c = tri.transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    d = dot(n, n)
    offset = p - a
    h = dot(np.cross(offset, v), n)
    k = dot(np.cross(u, offset), n)
    inside = (d > 0) & (h >= 0) & (k >= 0) & (h + k <= d)
    best = np.full(len(p), np.inf)
    np.divide(dot(n, offset) ** 2, d, out=best, where=inside)
    for x, y in ((a, b), (b, c), (c, a)):
        edge = y - x
        t = np.clip(dot(p - x, edge) / np.maximum(dot(edge, edge), 1e-30), 0, 1)
        q = p - x - t[:, None] * edge
        best = np.minimum(best, dot(q, q))
    return np.sqrt(best)


def _nearest(points, triangles, upper):
    # Group similar sizes so a long triangle cannot enlarge all search
    # radii. A triangle closer than d has its centroid within d+radius.
    center = triangles.mean(1)
    radius = np.linalg.norm(triangles - center[:, None], axis=-1).max(1)
    power = np.frexp(radius)[1]
    best = upper.copy()
    for exponent in np.unique(power):
        ids = np.flatnonzero(power == exponent)
        tree = KDTree(center[ids], leafsize=16)
        extent = radius[ids].max()
        step = max(1, BATCH // len(ids))
        for start in range(0, len(points), step):
            part = points[start : start + step]
            r = best[start : start + step] + extent + 1e-10
            adjacent = tree.query_ball_point(part, r, return_sorted=True)
            sizes = np.fromiter(map(len, adjacent), dtype=np.intp)
            for who, k in _runs(sizes):
                found = np.fromiter((adjacent[i][j] for i, j in zip(who, k, strict=True)), dtype=np.intp)
                distances = _distance(part[who], triangles[ids[found]])
                np.minimum.at(best, start + who, distances)
    return best


def inside_mm(points, triangles):
    """Sample intrusion in mm. Inputs are in metres, triangles face outwards.

    Two of three orthogonal lines must bracket the sample with outward
    faces on both sides. Find the distance to the nearest triangle in 3D,
    not just to the first intersection along one of the three axes.
    """
    tri = _triangles(triangles)
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError("expected finite sample points")
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    rows = np.flatnonzero(((pts >= lo) & (pts <= hi)).all(1))
    out = np.zeros(len(pts))
    if len(rows):
        p = pts[rows]
        first, d0 = _bracket(p, tri, 0)
        second, d1 = _bracket(p, tri, 1)
        both = first & second
        split = first ^ second
        if split.any():
            both[split] = _bracket(p[split], tri, 2)[0]
        if both.any():
            out[rows[both]] = 1000 * _nearest(p[both], tri, np.minimum(d0, d1)[both])
    return out


def _inverse_depth(points, tri):
    depth = np.zeros(len(points))
    for i, j, u, v, _ in _hits(points, tri[:, :, :2]):
        a, b, c = tri[:, :, 2][j].T
        np.maximum.at(depth, i, (1.0 - u - v) / a + u / b + v / c)
    return depth


def covered(target, face, obstacles, *, size, samples=8, origin=(0.0, 0.0)):
    """Return (visible target samples, covered subset) for one eye.

    Use screen triangles (x_px, y_px, positive camera depth) already
    clipped at the near plane. Supply both eyes with the same grid origin.
    A zero denominator is unobservable, not a passing eye check.
    """
    visible, hidden, _ = covered_by(target, face, {"all": obstacles}, size=size, samples=samples, origin=origin)
    return visible, hidden


def covered_by(target, face, obstacles, *, size, samples=8, origin=(0.0, 0.0)):
    """Count the union of all occluders and the contribution of each one."""
    if not isinstance(obstacles, dict) or not obstacles:
        raise ValueError("expected named occluders")
    iris, shell = _triangles(target), _triangles(face)
    parts = {k: _triangles(v) for k, v in obstacles.items()}
    counts = dict.fromkeys(parts, 0)
    if any((t[:, :, 2] <= 0).any() for t in (iris, shell, *parts.values())):
        raise ValueError("clip triangles before checking visibility")
    visible = hidden = 0
    for samples_xy, depth in visible_rays(iris, shell, size=size, samples=samples, origin=origin):
        visible += len(depth)
        any_front = np.zeros(len(depth), bool)
        for name, tri in parts.items():
            blocked = _inverse_depth(samples_xy, tri) > depth
            any_front |= blocked
            counts[name] += int(blocked.sum())
        hidden += int(any_front.sum())
    return visible, hidden, counts


def visible_rays(iris, shell, *, size, samples, origin):
    """Yield eye samples and inverse depths on a common camera lattice."""
    if len(size) != 2 or any(type(x) is not int or x < 1 for x in (*size, samples)):
        raise ValueError("positive image dimensions and samples per axis required")
    offset = np.asarray(origin, float)
    if offset.shape != (2,) or not np.isfinite(offset).all():
        raise ValueError("invalid sample origin")
    offset = np.remainder(offset, 1 / samples)
    low = np.maximum(0.0, iris[:, :, :2].min((0, 1)))
    high = np.minimum(size, iris[:, :, :2].max((0, 1)))
    if np.any(high <= low):
        return
    first = np.ceil((low - offset) * samples - 0.5).astype(np.int64)
    stop = np.floor((high - offset) * samples - 0.5).astype(np.int64) + 1
    width, height = map(int, stop - first)
    for start in range(0, int(width * height), BATCH):
        k = np.arange(start, min(width * height, start + BATCH))
        p = (np.column_stack((k % width, k // width)) + first + 0.5) / samples + offset
        p = p[((p >= 0) & (p < size)).all(1)]
        if not len(p):
            continue
        eye = _inverse_depth(p, iris)
        keep = (eye > 0) & (eye >= _inverse_depth(p, shell))
        if keep.any():
            yield p[keep], eye[keep]
