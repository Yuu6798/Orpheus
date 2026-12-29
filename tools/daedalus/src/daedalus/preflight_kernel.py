"""Finite ray intersections and nearest-triangle checks on the deformed surface.

The three projections are spatial indexes only. Orientation, ties between
opposite faces and the two-axis enclosure rule follow recast.samples.
Do not use the solver grid for this independent measurement.
"""

import math

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def skin(vertices, joints, weights, pose):
    # Sum each homogeneous dot product before accumulating joint weights.
    out = np.empty((len(vertices), 3), np.float64)
    for i in range(len(vertices)):
        x, y, z = vertices[i]
        for a in range(3):
            s = 0.0
            for j in range(joints.shape[1]):
                w = weights[i, j]
                if w != 0:
                    m = pose[joints[i, j], a]
                    s += w * m[0] * x + w * m[1] * y + w * m[2] * z + w * m[3]
            out[i, a] = s
    return out


@njit(cache=True, fastmath=False)
def _box(t):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for f in range(len(t)):
        for j in range(3):
            for a in range(3):
                lo[a] = min(lo[a], t[f, j, a])
                hi[a] = max(hi[a], t[f, j, a])
    return lo, hi


@njit(cache=True, inline="always", fastmath=False)
def _bin(value, offset, scale, n):
    return min(n - 1, max(0, int((value - offset) * scale)))


@njit(cache=True, fastmath=False)
def _index(tri, lo, hi, axis):
    # Each ray only visits triangles whose projections touch the same bin.
    # Coarsen the index when many long faces cover a large part of the image.
    u, v = (axis + 1) % 3, (axis + 2) % 3
    n = min(256, max(1, int(math.sqrt(len(tri)))))
    bounds = np.empty((len(tri), 4), np.int32)
    while True:
        sx = n / (hi[u] - lo[u]) if hi[u] > lo[u] else 0.0
        sy = n / (hi[v] - lo[v]) if hi[v] > lo[v] else 0.0
        size = 0
        for f in range(len(tri)):
            x0, x1, x2 = tri[f, 0, u], tri[f, 1, u], tri[f, 2, u]
            y0, y1, y2 = tri[f, 0, v], tri[f, 1, v], tri[f, 2, v]
            a = _bin(min(x0, x1, x2), lo[u], sx, n)
            b = _bin(max(x0, x1, x2), lo[u], sx, n)
            c = _bin(min(y0, y1, y2), lo[v], sy, n)
            d = _bin(max(y0, y1, y2), lo[v], sy, n)
            bounds[f, 0], bounds[f, 1], bounds[f, 2], bounds[f, 3] = a, b, c, d
            size += (b - a + 1) * (d - c + 1)
        if size <= max(len(tri) * 16, 32768):
            break
        n = max(1, n // 2)
    offsets = np.zeros(n * n + 1, np.int64)
    for f in range(len(tri)):
        a, b, c, d = bounds[f]
        for y in range(c, d + 1):
            for x in range(a, b + 1):
                offsets[y * n + x + 1] += 1
    for i in range(1, len(offsets)):
        offsets[i] += offsets[i - 1]
    end = offsets[:-1].copy()
    ids = np.empty(size, np.int32)
    for f in range(len(tri)):
        a, b, c, d = bounds[f]
        for y in range(c, d + 1):
            for x in range(a, b + 1):
                pos = y * n + x
                ids[end[pos]] = f
                end[pos] += 1
    return n, sx, sy, offsets, ids


@njit(cache=True, fastmath=False)
def _rays(points, tri, low, axis, grid, hits, upper):
    u, v = (axis + 1) % 3, (axis + 2) % 3
    n, sx, sy, offsets, ids = grid
    for i in range(len(points)):
        if hits[i] < 0 or (axis == 2 and hits[i] != 1):
            continue
        px, py, pz = points[i, u], points[i, v], points[i, axis]
        cell = _bin(px, low[u], sx, n) + n * _bin(py, low[v], sy, n)
        pos, neg, wrong_pos, wrong_neg = np.inf, np.inf, np.inf, np.inf
        for k in range(offsets[cell], offsets[cell + 1]):
            f = ids[k]
            ax, ay = tri[f, 0, u], tri[f, 0, v]
            ux, uy = tri[f, 1, u] - ax, tri[f, 1, v] - ay
            vx, vy = tri[f, 2, u] - ax, tri[f, 2, v] - ay
            det = ux * vy - uy * vx
            if abs(det) < 1e-16:
                continue
            x, y = px - ax, py - ay
            q = (x * vy - y * vx) / det
            if q < 0.0 or q > 1.0:
                continue
            r = (ux * y - uy * x) / det
            if r < 0.0 or q + r > 1.0:
                continue
            z = tri[f, 0, axis]
            dz = z + q * (tri[f, 1, axis] - z) + r * (tri[f, 2, axis] - z) - pz
            if dz > 0.0:
                if det > 0.0:
                    pos = min(pos, dz)
                else:
                    wrong_pos = min(wrong_pos, dz)
            elif det < 0.0:
                neg = min(neg, -dz)
            else:
                wrong_neg = min(wrong_neg, -dz)
        if pos < wrong_pos and neg < wrong_neg:
            hits[i] += 1
        if axis < 2:
            upper[i] = min(upper[i], pos, neg)


@njit(cache=True, fastmath=False)
def _distance2(points, i, tri, f):
    x0, y0, z0 = tri[f, 0]
    x, y, z = points[i, 0] - x0, points[i, 1] - y0, points[i, 2] - z0
    ux, uy, uz = tri[f, 1, 0] - x0, tri[f, 1, 1] - y0, tri[f, 1, 2] - z0
    vx, vy, vz = tri[f, 2, 0] - x0, tri[f, 2, 1] - y0, tri[f, 2, 2] - z0
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    # Reduce the two outer components first, as for the NumPy three-vector dot.
    den = nz * nz + nx * nx + ny * ny
    s = (x * vy - y * vx) * nz + (y * vz - z * vy) * nx + (z * vx - x * vz) * ny
    t = (ux * y - uy * x) * nz + (uy * z - uz * y) * nx + (uz * x - ux * z) * ny
    if den > 0.0 and s >= 0.0 and t >= 0.0 and s + t <= den:
        projection = nz * z + nx * x + ny * y
        return projection * projection / den
    best = np.inf
    for j in range(3):
        k = (j + 1) % 3
        dx = tri[f, k, 0] - tri[f, j, 0]
        dy = tri[f, k, 1] - tri[f, j, 1]
        dz = tri[f, k, 2] - tri[f, j, 2]
        x = points[i, 0] - tri[f, j, 0]
        y = points[i, 1] - tri[f, j, 1]
        z = points[i, 2] - tri[f, j, 2]
        a = max(0.0, min(1.0, (dz * z + dx * x + dy * y) / max(1e-30, dz * dz + dx * dx + dy * dy)))
        x -= a * dx
        y -= a * dy
        z -= a * dz
        best = min(best, z * z + x * x + y * y)
    return best


@njit(cache=True, fastmath=False)
def _nearest(points, tri, low, grid, hits, upper):
    # A bracket gives an upper bound on surface distance. Every closer
    # triangle must touch the projection of that ball on the YZ plane.
    n, sx, sy, offsets, ids = grid
    out = np.zeros(len(points), np.float64)
    visited = np.full(len(tri), -1, np.int64)
    for i in range(len(points)):
        if hits[i] < 2:
            continue
        r = upper[i] + 1e-10
        a = _bin(points[i, 1] - r, low[1], sx, n)
        b = _bin(points[i, 1] + r, low[1], sx, n)
        c = _bin(points[i, 2] - r, low[2], sy, n)
        d = _bin(points[i, 2] + r, low[2], sy, n)
        best = upper[i] ** 2
        for y in range(c, d + 1):
            for x in range(a, b + 1):
                cell = y * n + x
                for k in range(offsets[cell], offsets[cell + 1]):
                    f = ids[k]
                    if visited[f] != i:
                        visited[f] = i
                        best = min(best, _distance2(points, i, tri, f))
        out[i] = math.sqrt(best) * 1000
    return out


@njit(cache=True, fastmath=False)
def _select(points, low, high):
    hits = np.zeros(len(points), np.int8)
    active = 0
    for i in range(len(points)):
        for a in range(3):
            if points[i, a] < low[a] or points[i, a] > high[a]:
                hits[i] = -1
                break
        if hits[i] == 0:
            active += 1
    return hits, active


@njit(cache=True, fastmath=False)
def _centers(vertices, faces):
    points = np.empty((len(faces), 3), np.float64)
    for i in range(len(faces)):
        a, b, c = faces[i]
        for j in range(3):
            points[i, j] = (vertices[a, j] + vertices[b, j] + vertices[c, j]) / 3.0
    return points


@njit(cache=True, fastmath=False)
def _triangles(vertices, faces):
    output = np.empty((len(faces), 3, 3), np.float64)
    for i in range(len(faces)):
        for j in range(3):
            for k in range(3):
                output[i, j, k] = vertices[faces[i, j], k]
    return output


class Surface:
    """One posed mesh. Build each projection once if it is needed."""

    def __init__(self, triangles):
        self.tri = triangles
        self.lo, self.hi = _box(triangles)
        self.grids = {}

    def grid(self, axis):
        if axis not in self.grids:
            self.grids[axis] = _index(self.tri, self.lo, self.hi, axis)
        return self.grids[axis]

    def inside_mm(self, points):
        hits, active = _select(points, self.lo, self.hi)
        if not active:
            return np.zeros(len(points))
        upper = np.full(len(points), np.inf)
        for axis in (0, 1, 2):
            if axis == 2 and not (hits == 1).any():
                break
            _rays(points, self.tri, self.lo, axis, self.grid(axis), hits, upper)
        if not (hits == 2).any():
            return np.zeros(len(points))
        return _nearest(points, self.tri, self.lo, self.grid(0), hits, upper)


class Skin:
    """Bind a subset of the verified mesh once, outside the frame loop."""

    def __init__(self, track, ids):
        self.arrays = tuple(
            np.ascontiguousarray(track.mesh[name][ids], dtype=dtype)
            for name, dtype in (("vertices", float), ("joints", np.int64), ("weights", float))
        )
        self.lookup = track.lookup[ids] if hasattr(track, "lookup") else None

    def at(self, track, f):
        points = skin(*self.arrays, np.ascontiguousarray(track.matrices[f]))
        if self.lookup is not None:
            selected = self.lookup >= 0
            points[selected] += track.offsets[f, self.lookup[selected]]
        return points


def measure(track, group, targets, step, samples):
    moving = Skin(track, group.ids)
    faces = np.searchsorted(group.ids, group.faces)
    bodies = {name: (Skin(track, ids), indices) for name, (ids, indices) in targets.items()}
    peaks = {name: np.zeros(track.frames) for name in targets}
    count = 0
    for f in range(track.frames):
        p = moving.at(track, f)
        fixed = {name: Surface(_triangles(obj.at(track, f), indices)) for name, (obj, indices) in bodies.items()}
        cloud = samples(p, faces, step) if step else (p, _centers(p, faces))
        for points in cloud:
            count += len(points)
            for name, body in fixed.items():
                v = body.inside_mm(np.ascontiguousarray(points))
                peaks[name][f] = max(peaks[name][f], v.max(initial=0))
    return peaks, count
