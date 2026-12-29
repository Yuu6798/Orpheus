"""Projected triangle bins, skinning and contact witnesses."""

import math

import numpy as np


def _mesh(specialize):
    """Bind skinning and the spatial index before testing individual points."""

    @specialize
    def lbs(obj, mat):
        v, js, ws, f = obj
        out = np.zeros_like(v)
        for i in range(len(v)):
            x, y, z = v[i, 0], v[i, 1], v[i, 2]
            for k in range(4):
                w = ws[i, k]
                if w == 0:
                    continue
                q = js[i, k]
                for c in range(3):
                    out[i, c] += w * (mat[q, c, 0] * x + mat[q, c, 1] * y + mat[q, c, 2] * z + mat[q, c, 3])
        return out

    @specialize
    def hash_triangles(v, faces, scale):
        if len(v) == 0 or not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("expected a nonempty body and positive bin scale")
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for i in range(len(v)):
            for j in range(3):
                if not math.isfinite(v[i, j]):
                    raise ValueError("body positions must be finite")
                lo[j] = min(lo[j], v[i, j])
                hi[j] = max(hi[j], v[i, j])
        # Bound both flattened indices and allocation before conversion to int32.
        extent = np.ceil((hi - lo) * scale)
        if extent.max() > 4095:
            raise ValueError("check body units, expected metres")
        dim = extent.astype(np.int32) + np.int32(1)
        start = np.zeros(4, dtype=np.int32)
        for axis in range(3):
            start[axis + 1] = start[axis] + dim[(axis + 1) % 3] * dim[(axis + 2) % 3]
        n = int(start[3])
        if n > 4194304:
            raise ValueError("projected body grid exceeds four million cells")
        cell = np.zeros(n + 1, dtype=np.int32)
        zmin = np.full(n, np.inf)
        zmax = np.full(n, -np.inf)
        box = np.empty((len(faces), 3, 2), dtype=np.int32)
        normal = np.zeros((len(faces), 3))
        micro = np.empty_like(box)
        budget = 16777216
        for t in range(len(faces)):
            a, b, c = faces[t, 0], faces[t, 1], faces[t, 2]
            for j in range(3):
                u = (j + 1) % 3
                w = (j + 2) % 3
                normal[t, j] = (v[b, u] - v[a, u]) * (v[c, w] - v[a, w]) - (v[b, w] - v[a, w]) * (v[c, u] - v[a, u])
                lower = (min(v[a, j], v[b, j], v[c, j]) - lo[j]) * scale
                upper = (max(v[a, j], v[b, j], v[c, j]) - lo[j]) * scale
                box[t, j, 0] = int(lower)
                box[t, j, 1] = int(upper)
                micro[t, j, 0] = int(lower * 8 - 1.0e-8)
                micro[t, j, 1] = int(upper * 8 + 1.0e-8)
        for axis in range(3):
            u = (axis + 1) % 3
            w = (axis + 2) % 3
            for t in range(len(faces)):
                if abs(normal[t, axis]) < 1e-16:
                    continue
                budget -= (box[t, u, 1] - box[t, u, 0] + 1) * (box[t, w, 1] - box[t, w, 0] + 1)
                if budget < 0:
                    raise ValueError("too many triangle references in the body grid")
                for i in range(box[t, u, 0], box[t, u, 1] + 1):
                    s = start[axis] + dim[w] * i
                    for j in range(box[t, w, 0], box[t, w, 1] + 1):
                        cell[s + j + 1] += 1
                        zmin[s + j] = min(zmin[s + j], box[t, axis, 0])
                        zmax[s + j] = max(zmax[s + j], box[t, axis, 1] + 1.0)
        for h in range(n):
            cell[h + 1] += cell[h]
        tri = np.empty(cell[n], dtype=np.int32)
        masks = np.empty(cell[n], np.uint16)
        # Stable output order within a cell matters for exactly coplanar hits.
        cursor = cell.copy()
        for axis in range(3):
            u = (axis + 1) % 3
            w = (axis + 2) % 3
            for t in range(len(faces)):
                if abs(normal[t, axis]) < 1e-16:
                    continue
                for i in range(box[t, u, 0], box[t, u, 1] + 1):
                    s = start[axis] + dim[w] * i
                    # A conservative 8-bin extent in each projected axis.
                    # This only rejects impossible contacts, never approximates the plane.
                    lower = max(0, micro[t, u, 0] - 8 * i)
                    upper = min(7, micro[t, u, 1] - 8 * i)
                    um = ((2 << upper) - (1 << lower)) << 8
                    for j in range(box[t, w, 0], box[t, w, 1] + 1):
                        lower = max(0, micro[t, w, 0] - 8 * j)
                        upper = min(7, micro[t, w, 1] - 8 * j)
                        vm = (2 << upper) - (1 << lower)
                        at = cursor[s + j]
                        masks[at] = um | vm
                        tri[at] = t
                        cursor[s + j] = at + 1
        return lo, hi, dim, start, cell, tri, normal, scale, v, faces, zmin, zmax, masks

    return lbs, hash_triangles


def triangles(specialize):
    """Bin posed triangles and query three orthogonal material exits."""
    lbs, hash_triangles = _mesh(specialize)

    @specialize
    def test_point(p, h):
        lo, hi, dim, start, cell, tri, normal, scale, v, f, zmin, zmax, masks = h
        accepted = 0
        where = -1
        closest = 1.0e3
        if p[0] < lo[0] or p[0] > hi[0] or p[1] < lo[1] or p[1] > hi[1] or p[2] < lo[2] or p[2] > hi[2]:
            return -1, 0.0
        # Each point has three projected-bin addresses. Compute them once.
        # A point missing two projected slabs cannot be bracketed on two axes.
        x0 = (p[0] - lo[0]) * scale
        y0 = (p[1] - lo[1]) * scale
        z0 = (p[2] - lo[2]) * scale
        k0 = int(y0) * dim[2] + int(z0)
        k1 = start[1] + int(z0) * dim[0] + int(x0)
        b0 = zmin[k0] <= x0 <= zmax[k0]
        b1 = zmin[k1] <= y0 <= zmax[k1]
        if not (b0 or b1):
            return -1, 0.0
        k2 = start[2] + int(x0) * dim[1] + int(y0)
        b2 = zmin[k2] <= z0 <= zmax[k2]
        if not b2 and not (b0 and b1):
            return -1, 0.0
        bx = 1 << (int(x0 * 8) & 7)
        by = 1 << (int(y0 * 8) & 7)
        bz = 1 << (int(z0 * 8) & 7)
        for axis in range(3):
            if axis == 0:
                if not b0:
                    continue
                k = k0
                flag = (by << 8) | bz
                u, w = 1, 2
            elif axis == 1:
                if not b1:
                    continue
                k = k1
                flag = (bz << 8) | bx
                u, w = 2, 0
            else:
                if not b2:
                    continue
                k = k2
                flag = (bx << 8) | by
                u, w = 0, 1
            front = 1.0e6
            rear = -1.0e6
            fn = -1
            rn = -1
            for ref in range(cell[k], cell[k + 1]):
                if (masks[ref] & flag) != flag:
                    continue
                t = tri[ref]
                a, b, c = f[t, 0], f[t, 1], f[t, 2]
                x = p[u] - v[a, u]
                y = p[w] - v[a, w]
                den = normal[t, axis]
                alpha = (x * (v[c, w] - v[a, w]) - y * (v[c, u] - v[a, u])) / den
                if alpha < 0 or alpha > 1:
                    continue
                beta = ((v[b, u] - v[a, u]) * y - (v[b, w] - v[a, w]) * x) / den
                if beta < 0 or beta + alpha > 1:
                    continue
                d = v[a, axis] + alpha * (v[b, axis] - v[a, axis]) + beta * (v[c, axis] - v[a, axis]) - p[axis]
                if d > 0 and d < front:
                    front = d
                    fn = t
                if d <= 0 and d > rear:
                    rear = d
                    rn = t
            if fn >= 0 and rn >= 0 and normal[fn, axis] > 0.0 and normal[rn, axis] < 0.0:
                accepted += 1
                if front < closest:
                    closest = front
                    where = fn
                if -rear < closest:
                    closest = -rear
                    where = rn
            if accepted == 0 and (axis == 1 or not b2 or not b1):
                return -1, 0.0
        if accepted < 2:
            return -1, 0.0
        return where, closest

    @specialize
    def witnesses(points, faces, indices, h):
        """Indices may address a vertex or a triangle centroid. Return local supporting planes."""
        lo, hi, dim, start, cell, tri, normal, scale, v, tf, zmin, zmax, masks = h
        ids = np.empty(len(indices), np.int32)
        rows = np.empty((len(indices), 8))
        n = 0
        p = np.empty(3)
        for i in indices:
            if i < len(points):
                p[0] = points[i, 0]
                p[1] = points[i, 1]
                p[2] = points[i, 2]
            else:
                q = i - len(points)
                for k in range(3):
                    p[k] = (points[faces[q, 0], k] + points[faces[q, 1], k] + points[faces[q, 2], k]) / 3.0
            where, s = test_point(p, h)
            if where < 0:
                continue
            # Matched triangle and orientation give the direction of the shortest
            # axis-aligned exit, without using the reference validation BVH.
            x = normal[where, 0]
            y = normal[where, 1]
            z = normal[where, 2]
            r = 1.0 / math.sqrt(x * x + y * y + z * z)
            x *= r
            y *= r
            z *= r
            q = tf[where, 0]
            dist = (v[q, 0] - p[0]) * x + (v[q, 1] - p[1]) * y + (v[q, 2] - p[2]) * z
            ids[n] = i
            rows[n, 0] = p[0]
            rows[n, 1] = p[1]
            rows[n, 2] = p[2]
            rows[n, 3] = x
            rows[n, 4] = y
            rows[n, 5] = z
            rows[n, 6] = max(0.0, dist)
            rows[n, 7] = s
            n += 1
        return ids[:n], rows[:n]

    return lbs, hash_triangles, test_point, witnesses
