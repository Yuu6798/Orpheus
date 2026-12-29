"""Lattice pressure, diffusion and stretch limits."""

import math

import numpy as np


def impulses(specialize, test_point):
    """Scatter support-plane contacts on a triangular lattice."""

    @specialize
    def support(p, table):
        t, ray = test_point(p, table)
        if t < 0:
            return 0.0, 0.0, 0.0, 0.0, -1
        normal = table[6]
        v = table[8]
        faces = table[9]
        nx = normal[t, 0]
        ny = normal[t, 1]
        nz = normal[t, 2]
        z = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
        nx *= z
        ny *= z
        nz *= z
        a = faces[t, 0]
        d = (v[a, 0] - p[0]) * nx + (v[a, 1] - p[1]) * ny + (v[a, 2] - p[2]) * nz
        return max(0.0, min(ray, d * 1.065)), nx, ny, nz, t

    @specialize
    def scatter(data, vid, bary, d, nx, ny, nz, clearance):
        if bary < 1.0e-6:
            return
        w = bary * (0.0009 + d) ** 2
        z = (d + clearance) * w
        data[vid, 0] += nx * z
        data[vid, 1] += ny * z
        data[vid, 2] += nz * z
        data[vid, 3] += w

    @specialize
    def intersects_bins(x, lo, hi, a, b, c, t):
        """Necessary broad phase for two independent oriented brackets anywhere on the face."""
        dim = t[2]
        for axis in range(3):
            x0 = x[a, axis]
            x1 = x[b, axis]
            x2 = x[c, axis]
            lower = min(x0, x1, x2)
            upper = max(x0, x1, x2)
            if lower > t[1][axis] or upper < t[0][axis]:
                return False
            lo[axis] = max(0, int((lower - t[0][axis]) * t[7] - 1.0e-9))
            hi[axis] = min(dim[axis] - 1, int((upper - t[0][axis]) * t[7] + 1.0e-9))
        possible = 0
        for axis in range(3):
            u = (axis + 1) % 3
            w = (axis + 2) % 3
            ok = False
            for i in range(lo[u], hi[u] + 1):
                base = t[3][axis] + i * dim[w]
                for j in range(lo[w], hi[w] + 1):
                    if lo[axis] <= t[11][base + j] and hi[axis] + 1 >= t[10][base + j]:
                        ok = True
                        break
                if ok:
                    break
            if ok:
                possible += 1
                if possible == 2:
                    return True
            elif axis == 1 and possible == 0:
                return False
        return False

    @specialize
    def inspect_faces(x, fi, mask, T, all_faces, edge, clearance, data, side, field, normal):
        maxdepth = 0.0
        num = contacts = 0
        p = np.empty(3)
        sumsq = 0.0
        peak = -1
        lower = np.empty(3, np.int32)
        upper = np.empty(3, np.int32)
        known = np.full(len(x), -2, np.int32)
        vertex = np.empty((len(x), 4))
        for j in range(len(fi)):
            a = fi[j, 0]
            b = fi[j, 1]
            c = fi[j, 2]
            if not all_faces and not (mask[a] or mask[b] or mask[c]):
                continue
            # Reject by the actual posed target extents, then by projected cells.
            maxlen2 = 0.0
            if not intersects_bins(x, lower, upper, a, b, c, T):
                continue
            for k in range(3):
                u = fi[j, k]
                v = fi[j, (k + 1) % 3]
                q = (x[u, 0] - x[v, 0]) ** 2 + (x[u, 1] - x[v, 1]) ** 2 + (x[u, 2] - x[v, 2]) ** 2
                maxlen2 = max(q, maxlen2)
            if not math.isfinite(maxlen2) or maxlen2 > (edge * 512.0) ** 2:
                raise ValueError("garment face too large for the contact spacing")
            steps = max(1, int(math.ceil(math.sqrt(maxlen2) / edge)))
            # Include centroids on all sizes. Edges are shared across triangles.
            inv = 1.0 / steps
            for m in range(-1, steps + 1):
                for n in range(1 if m < 0 else steps + 1 - m):
                    if m < 0:
                        w0 = w1 = w2 = 1.0 / 3.0
                    else:
                        w0 = m * inv
                        w1 = n * inv
                        w2 = (steps - n - m) * inv
                    i = a if w0 == 1.0 else b if w1 == 1.0 else c if w2 == 1.0 else -1
                    if i >= 0 and known[i] != -2:
                        hit = known[i]
                        if hit < 0:
                            continue
                        d, nx, ny, nz = (
                            vertex[i, 0],
                            vertex[i, 1],
                            vertex[i, 2],
                            vertex[i, 3],
                        )
                    else:
                        for k in range(3):
                            p[k] = x[a, k] * w0 + x[b, k] * w1 + x[c, k] * w2
                        num += 1
                        d, nx, ny, nz, hit = support(p, T)
                        if i >= 0:
                            known[i] = hit
                            if hit >= 0:
                                vertex[i, 0] = d
                                vertex[i, 1] = nx
                                vertex[i, 2] = ny
                                vertex[i, 3] = nz
                    if d < 0.00012:
                        continue
                    contacts += 1
                    sumsq += d * d
                    if d > maxdepth:
                        peak = j
                        maxdepth = d
                    if len(field) and side[j] * field[hit] < 0:
                        nx = normal[j, 0]
                        ny = normal[j, 1]
                        nz = normal[j, 2]
                        d = min(0.0055, d * 1.5 + 0.0006)
                    scatter(data, a, w0, d, nx, ny, nz, clearance)
                    scatter(data, b, w1, d, nx, ny, nz, clearance)
                    scatter(data, c, w2, d, nx, ny, nz, clearance)
        return maxdepth, contacts, num, sumsq, peak

    @specialize
    def correction(x, data, topology, gain, mix):
        start, adj, w = topology
        for r in range(len(x)):
            v = 0.0
            dx = dy = dz = 0.0
            for k in range(start[r], start[r + 1]):
                i = adj[k]
                if data[i, 3] == 0.0:
                    continue
                sc = w[k]
                dx += data[i, 0] * sc
                dy += data[i, 1] * sc
                dz += data[i, 2] * sc
                v += data[i, 3] * sc
            scale = 1.0 / (v + 1.8e-7)
            dx *= scale
            dy *= scale
            dz *= scale
            if data[r, 3] > 0:
                own = mix / data[r, 3]
                dx = dx * (1 - mix) + data[r, 0] * own
                dy = dy * (1 - mix) + data[r, 1] * own
                dz = dz * (1 - mix) + data[r, 2] * own
            else:
                dx *= 0.6
                dy *= 0.6
                dz *= 0.6
            h = min(gain, 0.003 / math.sqrt(dx * dx + dy * dy + dz * dz + 1.0e-16))
            x[r, 0] += dx * h
            x[r, 1] += dy * h
            x[r, 2] += dz * h

    return inspect_faces, correction


def stretch(specialize):
    """Constrain distances in the fabric, including sewn seams."""

    @specialize
    def tension(links, p, rest):
        limit = np.empty(len(links))
        for j in range(len(links)):
            a, b = links[j, 0], links[j, 1]
            h = 0.0
            r = 0.0
            for k in range(3):
                h += (p[a, k] - p[b, k]) ** 2
                r += (rest[a, k] - rest[b, k]) ** 2
            limit[j] = max(np.sqrt(h) * 1.04, np.sqrt(r)) + 0.0008
        return limit

    @specialize
    def constrain(links, limit, x, cycles, allow):
        top = 0.0
        for iteration in range(cycles):
            top = 0.0
            for j in range(len(links)):
                n = j if iteration % 2 == 0 else len(links) - 1 - j
                a, b = links[n, 0], links[n, 1]
                d0 = x[a, 0] - x[b, 0]
                d1 = x[a, 1] - x[b, 1]
                d2 = x[a, 2] - x[b, 2]
                h = d0 * d0 + d1 * d1 + d2 * d2
                cap = limit[n] + allow
                if h <= cap * cap:
                    continue
                d = np.sqrt(h)
                top = max(top, d - cap)
                scale = 0.48 * (1.0 - cap / d)
                x[a, 0] -= d0 * scale
                x[a, 1] -= d1 * scale
                x[a, 2] -= d2 * scale
                x[b, 0] += d0 * scale
                x[b, 1] += d1 * scale
                x[b, 2] += d2 * scale
        return top

    return tension, constrain


def diffusion(specialize):
    """Diffuse forces over the local cloth graph."""

    @specialize
    def add_forces(f, hit, x, data, gap, k):
        n = len(data)
        for j in range(len(hit)):
            ic = hit[j]
            c = 1 if ic < n else 3
            # The face plane is accurate in the interior. Bound extrapolation
            # at a glancing face by the length of the short ray to the wall.
            d = min(x[j, 7], x[j, 6] * 1.14 + min(0.0004, x[j, 7] * 0.15))
            if d < 0.00006:
                continue
            force = d + gap
            wt = (0.003 + d) / c
            for r in range(c):
                i = ic if ic < n else f[ic - n, r]
                for m in range(3):
                    data[i, m] += x[j, m + 3] * force * wt
                data[i, 3] += wt

    @specialize
    def moving(moved, faces):
        # Same stable vertex/centroid order as flatnonzero(concatenate(...)).
        ids = np.empty(len(moved) + len(faces), np.int32)
        n = 0
        for i in range(len(moved)):
            if moved[i]:
                ids[n] = i
                n += 1
        for i in range(len(faces)):
            if moved[faces[i, 0]] or moved[faces[i, 1]] or moved[faces[i, 2]]:
                ids[n] = len(moved) + i
                n += 1
        return ids[:n]

    @specialize
    def diffuse(links, v):
        # Fixed order two-vector Jacobi stencil in sparse-row order.
        start, j, w = links
        out = np.empty_like(v)
        for r in range(len(v)):
            a = b = c = d = 0.0
            for k in range(start[r], start[r + 1]):
                i = j[k]
                scale = w[k]
                a += scale * v[i, 0]
                b += scale * v[i, 1]
                c += scale * v[i, 2]
                if v.shape[1] == 4:
                    d += scale * v[i, 3]
            out[r, 0] = a
            out[r, 1] = b
            out[r, 2] = c
            if v.shape[1] == 4:
                out[r, 3] = d
        return out

    return add_forces, moving, diffuse
