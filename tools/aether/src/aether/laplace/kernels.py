"""Where points go and which face is seen. Every loop is independent per point, per tile or per row, so the
result does not depend on the number of threads. Of two faces at one depth, the lower number is seen.

Most faces of a figure are hidden behind others. They are left out in bundles, by a test that never leaves out one
that would be seen: what was seen in the last picture is painted first, and then only what may lie in front of it."""

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange

TILE = 64
BLOCK = 8  # pixels a side, for finding out what is hidden
BUNDLE = 128  # faces that lie together, see order
CHUNKS = 96
NEAR = 0.05  # metres before the eye: nothing nearer is drawn


def order(points, faces, part):
    """An order of the faces in which neighbours on the surface are neighbours in the list, part by part."""
    middle = points[faces].mean(1)
    low, size = middle.min(0), max(float(np.ptp(middle, axis=0).max()), 1e-9)
    cell = ((middle - low) / size * 1023).astype(np.int64)
    code = np.zeros(len(faces), np.int64)
    for bit in range(10):
        for i in range(3):
            code |= (cell[:, i] >> bit & 1) << (3 * bit + i)
    return np.lexsort((code, part[faces[:, 0]]))


@njit(parallel=True, cache=True)
def skin(which, rest, normal, tangent, joints, weights, slope, extra_at, extra, bones, P, N):
    """Blend bones. The normal follows the surface including how the weights change along it.

    slope: per point, the change of four weights along the tangent and along normal x tangent. Bones that are not
    among the four but matter for the change are rows of extra (bone, along, across), extra_at = (first, count).
    P and N get one row for each of which.
    """
    for w in prange(len(which)):
        v = which[w]
        x, y, z = rest[v, 0], rest[v, 1], rest[v, 2]
        nx, ny, nz = normal[v, 0], normal[v, 1], normal[v, 2]
        tx, ty, tz = tangent[v, 0], tangent[v, 1], tangent[v, 2]
        bx, by, bz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
        for i in range(3):
            a0 = a1 = a2 = a3 = 0.0
            for k in range(4):
                h = weights[v, k]
                if h != 0:
                    m = bones[joints[v, k], i]
                    a0 += h * m[0]
                    a1 += h * m[1]
                    a2 += h * m[2]
                    a3 += h * m[3]
            p = a0 * x + a1 * y + a2 * z + a3
            u = a0 * tx + a1 * ty + a2 * tz
            t = a0 * bx + a1 * by + a2 * bz
            for k in range(4):
                gu, gv = slope[v, k], slope[v, 4 + k]
                if gu != 0 or gv != 0:
                    m = bones[joints[v, k], i]
                    q = m[0] * x + m[1] * y + m[2] * z + m[3] - p
                    u += gu * q
                    t += gv * q
            for k in range(extra_at[v, 0], extra_at[v, 0] + extra_at[v, 1]):
                m = bones[int(extra[k, 0]), i]
                q = m[0] * x + m[1] * y + m[2] * z + m[3] - p
                u += extra[k, 1] * q
                t += extra[k, 2] * q
            P[w, i] = p
            if i == 0:
                ux, vx = u, t
                sx = a0 * nx + a1 * ny + a2 * nz
            elif i == 1:
                uy, vy = u, t
                sy = a0 * nx + a1 * ny + a2 * nz
            else:
                uz, vz = u, t
                sz = a0 * nx + a1 * ny + a2 * nz
        cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        size = math.sqrt(cx * cx + cy * cy + cz * cz)
        if size < 1e-6:
            cx, cy, cz = sx, sy, sz
            size = max(math.sqrt(cx * cx + cy * cy + cz * cz), 1e-20)
        N[w, 0], N[w, 1], N[w, 2] = cx / size, cy / size, cz / size


@njit(parallel=True, cache=True)
def project(A, B, share, N, swell, sink, cam, S, least=0.0):
    """To the screen: x, y in pixels (y down) and one over the depth. Points move from A to B while the shutter is
    open; share says where between them. swell pushes along the normal, in metres. What swells at all swells by at
    least least pixels: a line thinner than a pixel would be a row of dots. sink: so many metres farther away than it
    is a point counts where one thing hides another. In the picture it stays where it is."""
    e, r, u, f = cam[0:3], cam[3:6], cam[6:9], cam[9:12]
    for v in prange(len(A)):
        w = swell[v]
        x = A[v, 0] + (B[v, 0] - A[v, 0]) * share - e[0]
        y = A[v, 1] + (B[v, 1] - A[v, 1]) * share - e[1]
        z = A[v, 2] + (B[v, 2] - A[v, 2]) * share - e[2]
        if w > 0:
            w = max(w, least * (x * f[0] + y * f[1] + z * f[2]) / cam[12])
            x, y, z = x + N[v, 0] * w, y + N[v, 1] * w, z + N[v, 2] * w
        d = x * f[0] + y * f[1] + z * f[2]
        i = 1.0 / d if d > NEAR else 0.0
        S[v, 0] = (x * r[0] + y * r[1] + z * r[2]) * i * cam[12] + cam[14]
        S[v, 1] = cam[15] - (x * u[0] + y * u[1] + z * u[2]) * i * cam[13]
        S[v, 2] = 1.0 / (d + sink[v]) if min(d, d + sink[v]) > NEAR else 0.0


@njit(parallel=True, cache=True)
def folded(P, N, faces, side, out):
    """Where strong motion turned a surface inside out, its line would show as a dark sheet: those faces get none."""
    for f in prange(len(faces)):
        out[f] = side[f]
        if side[f] == 3:
            continue
        a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
        x1, y1, z1 = P[b, 0] - P[a, 0], P[b, 1] - P[a, 1], P[b, 2] - P[a, 2]
        x2, y2, z2 = P[c, 0] - P[a, 0], P[c, 1] - P[a, 1], P[c, 2] - P[a, 2]
        x, y, z = y1 * z2 - z1 * y2, z1 * x2 - x1 * z2, x1 * y2 - y1 * x2
        turn = size = 0.0
        for i, g in ((0, x), (1, y), (2, z)):
            n = N[a, i] + N[b, i] + N[c, i]
            turn += n * g
            size += n * n
        if turn < -0.5 * math.sqrt(size * (x * x + y * y + z * z)):
            out[f] = 3


@njit(parallel=True, cache=True)
def flatten(P, m, S):
    """Seen from a light: m is 3x4 and gives texels, texels and depth (0..1, larger is farther)."""
    for v in prange(len(P)):
        for i in range(3):
            S[v, i] = m[i, 0] * P[v, 0] + m[i, 1] * P[v, 1] + m[i, 2] * P[v, 2] + m[i, 3]


def bundles(faces):
    return (faces + BUNDLE - 1) // BUNDLE


@njit(parallel=True, cache=True)
def rooms(A, B, faces, out):
    """The box around each bundle of faces while its points go from A to B: its lowest and its highest corner."""
    for g in prange(len(out)):
        for i in range(3):
            out[g, i], out[g, 3 + i] = math.inf, -math.inf
        for f in range(g * BUNDLE, min(g * BUNDLE + BUNDLE, len(faces))):
            for k in range(3):
                v = faces[f, k]
                for i in range(3):
                    out[g, i] = min(out[g, i], A[v, i], B[v, i])
                    out[g, 3 + i] = max(out[g, 3 + i], A[v, i], B[v, i])


@njit(parallel=True, cache=True)
def members(flags, total):
    """The numbers of the faces of all marked bundles, in order."""
    start = np.zeros(len(flags) + 1, np.int64)
    for g in range(len(flags)):
        start[g + 1] = start[g] + (min(g * BUNDLE + BUNDLE, total) - g * BUNDLE if flags[g] else 0)
    out = np.empty(start[-1], np.int32)
    for g in prange(len(flags)):
        for i in range(start[g + 1] - start[g]):
            out[start[g] + i] = g * BUNDLE + i
    return out


@njit(parallel=True, cache=True)
def lowest(Z, out):
    """The smallest one over the depth in each block of a picture: what is farther away than this is hidden."""
    H, W = Z.shape
    for j in prange(out.shape[0]):
        for i in range(out.shape[1]):
            least = math.inf
            for y in range(j * BLOCK, min(j * BLOCK + BLOCK, H)):
                for x in range(i * BLOCK, min(i * BLOCK + BLOCK, W)):
                    least = min(least, Z[y, x])
            out[j, i] = least


@njit(parallel=True, cache=True)
def in_view(rooms, swell, sink, least, cam, W, H, low, out):
    """Marks the bundles that may be seen in a picture. swell, sink: how far, in metres, the faces of each bundle may
    grow in all directions and go back from the eye. least: the same in pixels. low: see lowest."""
    e, r, u, f = cam[0:3], cam[3:6], cam[6:9], cam[9:12]
    for g in prange(len(rooms)):
        out[g] = 0
        more = swell[g] + 2e-5
        x0 = y0 = math.inf
        x1 = y1 = -math.inf
        near, far, behind = math.inf, -math.inf, 0
        for k in range(8):
            x = (rooms[g, 3] + more if k & 1 else rooms[g, 0] - more) - e[0]
            y = (rooms[g, 4] + more if k & 2 else rooms[g, 1] - more) - e[1]
            z = (rooms[g, 5] + more if k & 4 else rooms[g, 2] - more) - e[2]
            d = x * f[0] + y * f[1] + z * f[2]
            far = max(far, d + sink[g])
            if d <= 0.06:
                behind += 1
                continue
            near = min(near, d - least * d / cam[12])
            a = (x * r[0] + y * r[1] + z * r[2]) / d * cam[12] + cam[14]
            b = cam[15] - (x * u[0] + y * u[1] + z * u[2]) / d * cam[13]
            x0, x1, y0, y1 = min(x0, a), max(x1, a), min(y0, b), max(y1, b)
        if far <= NEAR:
            continue
        if behind:  # partly at the eye: no telling where it is
            out[g] = 1
            continue
        x0, x1, y0, y1 = x0 - least - 1, x1 + least + 1, y0 - least - 1, y1 + least + 1
        if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
            continue
        near = 1.00001 / near
        i0, i1 = int(max(x0, 0)) // BLOCK, int(min(x1, W - 1)) // BLOCK
        for j in range(int(max(y0, 0)) // BLOCK, int(min(y1, H - 1)) // BLOCK + 1):
            for i in range(i0, i1 + 1):
                if low[j, i] <= near:
                    out[g] = 1
                    break
            if out[g]:
                break


@njit(parallel=True, cache=True)
def farthest(near, side, wanted, out):
    """The largest depth in each block of a light map, where its tiles are wanted."""
    n, tx = (side + BLOCK - 1) // BLOCK, (side + TILE - 1) // TILE
    for j in prange(n):
        for i in range(n):
            if len(wanted) and not wanted[j * BLOCK // TILE * tx + i * BLOCK // TILE]:
                out[j * n + i] = -1
                continue
            most = -math.inf
            for y in range(j * BLOCK, min(j * BLOCK + BLOCK, side)):
                for x in range(i * BLOCK, min(i * BLOCK + BLOCK, side)):
                    most = max(most, near[y * side + x])
            out[j * n + i] = most


@njit(parallel=True, cache=True)
def in_light(rooms, use, m, side, deep, out):
    """Marks the bundles that may throw a shadow into a light map. use: 0 for those that throw none. deep: see
    farthest; -1 where nobody looks."""
    n = (side + BLOCK - 1) // BLOCK
    for g in prange(len(rooms)):
        out[g] = 0
        if not use[g]:
            continue
        lo, hi = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        for i in range(3):
            at, wide = m[i, 3], 0.0
            for k in range(3):
                at += m[i, k] * (rooms[g, k] + rooms[g, 3 + k]) / 2
                wide += abs(m[i, k]) * (rooms[g, 3 + k] - rooms[g, k]) / 2
            lo[i], hi[i] = at - wide, at + wide
        if hi[0] < -1 or hi[1] < -1 or lo[0] > side + 1 or lo[1] > side + 1:
            continue
        first = lo[2] - 1e-5
        i0, i1 = int(max(lo[0] - 1, 0)) // BLOCK, int(min(hi[0] + 1, side - 1)) // BLOCK
        for j in range(int(max(lo[1] - 1, 0)) // BLOCK, int(min(hi[1] + 1, side - 1)) // BLOCK + 1):
            for i in range(i0, i1 + 1):
                if first <= deep[j * n + i]:
                    out[g] = 1
                    break
            if out[g]:
                break


@njit(cache=True, inline="always")
def _box(S, a, b, c, W, H):
    x0 = min(S[a, 0], S[b, 0], S[c, 0])
    x1 = max(S[a, 0], S[b, 0], S[c, 0])
    y0 = min(S[a, 1], S[b, 1], S[c, 1])
    y1 = max(S[a, 1], S[b, 1], S[c, 1])
    if not (x1 > 0 and y1 > 0 and x0 < W and y0 < H):
        return 1, 0, 1, 0
    return (
        max(int(math.ceil(x0 - 0.5)), 0),
        min(int(math.floor(x1 - 0.5)), W - 1),
        max(int(math.ceil(y0 - 0.5)), 0),
        min(int(math.floor(y1 - 0.5)), H - 1),
    )


@njit(cache=True, inline="always")
def _area(S, a, b, c):
    return (S[b, 0] - S[a, 0]) * (S[c, 1] - S[a, 1]) - (S[b, 1] - S[a, 1]) * (S[c, 0] - S[a, 0])


@njit(parallel=True, cache=True)
def bins(S, faces, which, side, hand, perspective, W, H, wanted):
    """Deal faces to tiles. which: the numbers of those that may be seen, in order. side: 0 both, 1 only towards the
    eye, 2 only away from it, 3 never.

    hand is 1 for a picture and -1 for its mirror image. wanted: one flag per tile, or empty for all tiles.
    """
    tx, ty = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    tiles, total = tx * ty, len(which)
    count = np.zeros((CHUNKS, tiles), np.int64)
    keep = np.zeros(total, np.uint8)
    some = len(wanted) > 0
    for k in prange(CHUNKS):
        for w in range(total * k // CHUNKS, total * (k + 1) // CHUNKS):
            f = which[w]
            sd = side[f]
            if sd == 3:
                continue
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            if perspective and (S[a, 2] == 0 or S[b, 2] == 0 or S[c, 2] == 0):
                continue
            x0, x1, y0, y1 = _box(S, a, b, c, W, H)
            if x0 > x1 or y0 > y1:
                continue
            area = _area(S, a, b, c) * hand  # towards the eye is negative, since y points down
            if area == 0 or (sd == 1 and area > 0) or (sd == 2 and area < 0):
                continue
            keep[w] = 1
            for j in range(y0 // TILE, y1 // TILE + 1):
                for i in range(x0 // TILE, x1 // TILE + 1):
                    if not some or wanted[j * tx + i]:
                        count[k, j * tx + i] += 1
    start = np.zeros(tiles + 1, np.int64)
    at = np.zeros((CHUNKS, tiles), np.int64)
    n = 0
    for t in range(tiles):
        start[t] = n
        for k in range(CHUNKS):
            at[k, t] = n
            n += count[k, t]
    start[tiles] = n
    items = np.empty(n, np.int32)
    for k in prange(CHUNKS):
        for w in range(total * k // CHUNKS, total * (k + 1) // CHUNKS):
            if not keep[w]:
                continue
            f = which[w]
            x0, x1, y0, y1 = _box(S, faces[f, 0], faces[f, 1], faces[f, 2], W, H)
            for j in range(y0 // TILE, y1 // TILE + 1):
                for i in range(x0 // TILE, x1 // TILE + 1):
                    t = j * tx + i
                    if not some or wanted[t]:
                        items[at[k, t]] = f
                        at[k, t] += 1
    return start, items


@njit(parallel=True, cache=True)
def fill(S, faces, start, items, W, H, Z, seen):
    """The number of the nearest face and one over its depth, over what Z and seen hold already."""
    tx = (W + TILE - 1) // TILE
    for t in prange(len(start) - 1):
        X0, Y0 = t % tx * TILE, t // tx * TILE
        X1, Y1 = min(X0 + TILE, W) - 1, min(Y0 + TILE, H) - 1
        for q in range(start[t], start[t + 1]):
            f = items[q]
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            x0, x1, y0, y1 = _box(S, a, b, c, W, H)
            x0, x1, y0, y1 = max(x0, X0), min(x1, X1), max(y0, Y0), min(y1, Y1)
            ax, ay, az = S[a, 0], S[a, 1], S[a, 2]
            bx, by, bz = S[b, 0], S[b, 1], S[b, 2]
            cx, cy, cz = S[c, 0], S[c, 1], S[c, 2]
            k = 1.0 / ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            ux, uy = (cy - ay) * k, -(cx - ax) * k
            vx, vy = -(by - ay) * k, (bx - ax) * k
            for y in range(y0, y1 + 1):
                dx, dy = x0 + 0.5 - ax, y + 0.5 - ay
                u, v = dx * ux + dy * uy, dx * vx + dy * vy
                for x in range(x0, x1 + 1):
                    if u >= 0 and v >= 0 and u + v <= 1:
                        # As exact as what is kept: which face wins must not depend on which one came first
                        z = np.float32(az + u * (bz - az) + v * (cz - az))
                        if z > Z[y, x] or (z == Z[y, x] and f < seen[y, x]):
                            Z[y, x] = z
                            seen[y, x] = f
                    u += ux
                    v += vx


@njit(parallel=True, cache=True)
def silhouettes(P, faces, m, side, near, far):
    """Depth pictures of one shape from many directions: the nearest and the farthest thing in each. One thread draws
    a whole picture, so that threads never wait for one another."""
    for k in prange(len(m)):
        S = np.empty((len(P), 3), np.float32)
        for v in range(len(P)):
            for i in range(3):
                S[v, i] = m[k, i, 0] * P[v, 0] + m[k, i, 1] * P[v, 1] + m[k, i, 2] * P[v, 2] + m[k, i, 3]
        front, back = near[k], far[k]
        front[:] = 2.0
        back[:] = -1.0
        for f in range(len(faces)):
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            x0, x1, y0, y1 = _box(S, a, b, c, side, side)
            if x0 > x1 or y0 > y1 or _area(S, a, b, c) == 0:
                continue
            ax, ay, az = S[a, 0], S[a, 1], S[a, 2]
            bx, by, bz = S[b, 0], S[b, 1], S[b, 2]
            cx, cy, cz = S[c, 0], S[c, 1], S[c, 2]
            q = 1.0 / ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            ux, uy = (cy - ay) * q, -(cx - ax) * q
            vx, vy = -(by - ay) * q, (bx - ax) * q
            for y in range(y0, y1 + 1):
                dx, dy = x0 + 0.5 - ax, y + 0.5 - ay
                u, v = dx * ux + dy * uy, dx * vx + dy * vy
                o = y * side
                for x in range(x0, x1 + 1):
                    if u >= 0 and v >= 0 and u + v <= 1:
                        z = az + u * (bz - az) + v * (cz - az)
                        front[o + x] = min(front[o + x], z)
                        back[o + x] = max(back[o + x], z)
                    u += ux
                    v += vx


@njit(parallel=True, cache=True)
def fill_depth(S, faces, start, items, side, wanted, near, fresh):
    """A square map of the depth of the nearest thing. fresh: its wanted tiles are cleared first, the others stay
    old."""
    tx = (side + TILE - 1) // TILE
    for t in prange(len(start) - 1):
        if len(wanted) and not wanted[t]:
            continue
        X0, Y0 = t % tx * TILE, t // tx * TILE
        X1, Y1 = min(X0 + TILE, side) - 1, min(Y0 + TILE, side) - 1
        if fresh:
            for y in range(Y0, Y1 + 1):
                near[y * side + X0 : y * side + X1 + 1] = 2.0
        for q in range(start[t], start[t + 1]):
            f = items[q]
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            x0, x1, y0, y1 = _box(S, a, b, c, side, side)
            x0, x1, y0, y1 = max(x0, X0), min(x1, X1), max(y0, Y0), min(y1, Y1)
            ax, ay, az = S[a, 0], S[a, 1], S[a, 2]
            bx, by, bz = S[b, 0], S[b, 1], S[b, 2]
            cx, cy, cz = S[c, 0], S[c, 1], S[c, 2]
            k = 1.0 / ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            ux, uy = (cy - ay) * k, -(cx - ax) * k
            vx, vy = -(by - ay) * k, (bx - ax) * k
            for y in range(y0, y1 + 1):
                dx, dy = x0 + 0.5 - ax, y + 0.5 - ay
                u, v = dx * ux + dy * uy, dx * vx + dy * vy
                o = y * side
                for x in range(x0, x1 + 1):
                    if u >= 0 and v >= 0 and u + v <= 1:
                        z = az + u * (bz - az) + v * (cz - az)
                        if z < near[o + x]:
                            near[o + x] = z
                    u += ux
                    v += vx
