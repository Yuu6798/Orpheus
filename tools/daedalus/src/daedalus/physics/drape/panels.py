"""Search adjacent sleeve columns and linearize twist corrections."""

import math

import numpy as np


def columns(specialize, project_chain, test_point):
    """Factor sleeve skin weights into adjacent pairs on a closed ring."""

    @specialize
    def bank_project(bank, t, root, length, offset, field):
        n = len(bank)
        valid = np.ones((8, n), np.bool_)
        for j in range(8):
            first = offset + 4 * j
            for k in range(1, n):
                dep, _ = project_chain(bank[k], root, length, first, first + 4, t, field, 28, 0.00025)
                if dep > 0.00022:
                    valid[j, k] = False
        return valid

    @specialize
    def edges(ids, prefix, garment, offset, mats):
        """Factor the linear blend skin into contributions of the two columns."""
        x = np.zeros((len(mats), len(ids), 3))
        y = np.zeros_like(x)
        v, j, w, f = garment
        for e in range(8):
            for k in range(prefix[e], prefix[e + 1]):
                ix = ids[k]
                n = 1 if ix < len(v) else 3
                for z in range(n):
                    i = ix if n == 1 else f[ix - len(v), z]
                    for u in range(4):
                        if w[i, u] <= 0:
                            continue
                        q = j[i, u]
                        is_other = (q - offset) // 4 == (e + 1) % 8
                        for j0 in range(len(mats)):
                            for r in range(3):
                                value = (
                                    (
                                        mats[j0, q, r, 0] * v[i, 0]
                                        + mats[j0, q, r, 1] * v[i, 1]
                                        + mats[j0, q, r, 2] * v[i, 2]
                                        + mats[j0, q, r, 3]
                                    )
                                    * w[i, u]
                                    / n
                                )
                                if is_other:
                                    y[j0, k, r] += value
                                else:
                                    x[j0, k, r] += value
        return x, y

    @specialize
    def scaled_penetration(point, table):
        where, depth = test_point(point, table)
        if where < 0:
            return 0.0
        g = table[6][where]
        v = table[8][table[9][where, 0]]
        signed = 0.0
        z = 0.0
        for axis in range(3):
            signed += g[axis] * (v[axis] - point[axis])
            z += g[axis] * g[axis]
        return max(0.0, 1.0e3 * signed / np.sqrt(z) - 0.5)

    @specialize
    def risks(x, y, prefix, table, valid):
        # Ring witnesses whose coordinates do not depend on the adjacent
        # column have identical costs for all j. Evaluate these only once per
        # state i, preserving the k reduction order and every candidate pair.
        n = len(x)
        out = np.full((8, n, n), 1.0e8)
        point = np.empty(3)
        solo = np.ones(x.shape[1], np.bool_)
        fixed = np.empty(x.shape[1], np.float64)
        for k in range(x.shape[1]):
            for j in range(1, n):
                if y[0, k, 0] != y[j, k, 0] or y[0, k, 1] != y[j, k, 1] or y[0, k, 2] != y[j, k, 2]:
                    solo[k] = False
                    break
        for e in range(8):
            r = (e + 1) % 8
            for i in range(n):
                if not valid[e, i]:
                    continue
                for k in range(prefix[e], prefix[e + 1]):
                    if solo[k]:
                        for c in range(3):
                            point[c] = x[i, k, c] + y[0, k, c]
                        fixed[k] = scaled_penetration(point, table)
                for j in range(n):
                    if not valid[r, j]:
                        continue
                    area = 0.0
                    deep = 0.0
                    total = 0.0
                    for k in range(prefix[e], prefix[e + 1]):
                        if solo[k]:
                            d = fixed[k]
                        else:
                            for c in range(3):
                                point[c] = x[i, k, c] + y[j, k, c]
                            d = scaled_penetration(point, table)
                        if d > 0:
                            total += d * d
                            deep = max(deep, d)
                            area += 1.0
                    out[e, i, j] = 0.8 * deep * deep + 0.085 * total + 0.16 * area
        return out

    return bank_project, edges, risks


def levers(specialize):
    """Propagate changes to the link directions and to twist angles."""

    @specialize
    def linear_contact(ids, plane, garment, mat, d, roll, head0, first, length, offset, step, passes):
        """Sequential linearized angular impulses, with shared corrections accumulated in theta."""
        verts, js, ws, faces = garment
        L = len(d)
        theta = np.zeros((L, 3))
        touched = np.zeros(L, np.bool_)
        jac = np.zeros((L, 3))
        use = np.zeros(L, np.int32)
        present = np.zeros(L, np.bool_)
        for sp in range(passes):
            for ri in range(len(ids)):
                k = len(ids) - 1 - ri if sp % 2 == 1 else ri
                index = ids[k]
                g = plane[k]
                nx, ny, nz = g[3], g[4], g[5]
                count = 0
                n = 1 if index < len(verts) else 3
                for z in range(n):
                    vi = index if n == 1 else faces[index - len(verts), z]
                    for layer in range(4):
                        w = ws[vi, layer] / n
                        bone = js[vi, layer]
                        if bone < offset or w == 0.0:
                            continue
                        j = bone - offset
                        a = verts[vi, 0] - head0[j, 0]
                        b = verts[vi, 1] - head0[j, 1]
                        c = verts[vi, 2] - head0[j, 2]
                        for i in range(first[j], j + 1):
                            if i == j:
                                x = mat[bone, 0, 0] * a + mat[bone, 0, 1] * b + mat[bone, 0, 2] * c
                                y = mat[bone, 1, 0] * a + mat[bone, 1, 1] * b + mat[bone, 1, 2] * c
                                zz = mat[bone, 2, 0] * a + mat[bone, 2, 1] * b + mat[bone, 2, 2] * c
                            else:
                                x = d[i, 0]
                                y = d[i, 1]
                                zz = d[i, 2]
                            if not present[i]:
                                present[i] = True
                                use[count] = i
                                count += 1
                            jac[i, 0] += (y * nz - zz * ny) * w
                            jac[i, 1] += (zz * nx - x * nz) * w
                            jac[i, 2] += (x * ny - y * nx) * w
                den = 0.000008
                rhs = g[6] + 0.00045
                for k0 in range(count):
                    i = use[k0]
                    for k1 in range(3):
                        val = jac[i, k1]
                        den += val * val
                        rhs -= theta[i, k1] * val
                lam = max(0.0, rhs) / den
                for k0 in range(count):
                    i = use[k0]
                    touched[i] = True
                    for k1 in range(3):
                        theta[i, k1] += lam * jac[i, k1]
                        jac[i, k1] = 0.0
                    present[i] = False
        for i in range(L):
            if not touched[i]:
                continue
            x, y, z = d[i, 0], d[i, 1], d[i, 2]
            ax, ay, az = theta[i, 0], theta[i, 1], theta[i, 2]
            fac = min(step, 0.19 / math.sqrt(1.0e-18 + ax * ax + ay * ay + az * az))
            tx = x + (ay * z - az * y) * fac
            ty = y + (az * x - ax * z) * fac
            tz = z + (ax * y - ay * x) * fac
            scale = length[i] / math.sqrt(tx * tx + ty * ty + tz * tz)
            d[i, 0] = tx * scale
            d[i, 1] = ty * scale
            d[i, 2] = tz * scale
            roll[i] = max(-0.9, min(0.9, roll[i] + (x * ax + y * ay + z * az) * fac / length[i]))
        return touched

    @specialize
    def forward(d, root, above):
        h = np.empty_like(d)
        for i in range(len(d)):
            for j in range(3):
                h[i, j] = root[i, j] if above[i] < 0 else h[above[i], j] + d[above[i], j]
        return h

    return linear_contact, forward
