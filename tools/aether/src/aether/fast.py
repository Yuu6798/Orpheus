"""Optional Numba kernels. Projection and final decisions near rounding boundaries stay in NumPy."""

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    # Numba 0.63's prange constructs a range, but lacks iterator annotations.
    from builtins import range as prange
else:
    from numba import prange

from .raster import BATCH, SUPPORT, TILE
from .skin import LEVELS


def _xyz_reduction():
    # NumPy's contiguous three-component einsum normally combines X and Z
    # before Y. Do not assume that SIMD reduction across machines or builds.
    a = np.tile([1e20, 1.0, -1e20], (2, 4, 3, 1))
    b = np.ones((2, 3))
    return (np.einsum("nsij,nj->nsi", a, b) == 1).all() and (np.einsum("nij,nj->ni", a[:, 0], b) == 1).all()


@njit(cache=True, fastmath=False, inline="always")
def _transform(m, x, y, z):
    return (m[0] * x + m[2] * z) + m[1] * y + m[3]


@njit(cache=True, fastmath=False, parallel=True)
def _skin(rest, matrices, joints, weights, normals, tangent, au, av, extra, ranges):
    """Per-sample LBS and its two derivatives, retaining even zero-weight gradient contributors."""
    mu = np.empty_like(rest)
    u = np.empty_like(rest)
    v = np.empty_like(rest)
    for i in prange(len(rest)):
        x, y, z = rest[i, 0], rest[i, 1], rest[i, 2]
        tx, ty, tz = tangent[i, 0], tangent[i, 1], tangent[i, 2]
        nx, ny, nz = normals[i, 0], normals[i, 1], normals[i, 2]
        bx, by, bz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
        for a in range(3):
            position = lx = ly = lz = 0.0
            for j in range(joints.shape[1]):
                if weights[i, j] == 0:
                    continue
                m = matrices[joints[i, j], a]
                w = weights[i, j] / LEVELS
                position += w * _transform(m, x, y, z)
                lx += w * m[0]
                ly += w * m[1]
                lz += w * m[2]
            mu[i, a] = position
            gu = gv = 0.0
            for j in range(joints.shape[1]):
                if au[i, j] == 0 and av[i, j] == 0:
                    continue
                delta = _transform(matrices[joints[i, j], a], x, y, z) - position
                gu += au[i, j] * delta
                gv += av[i, j] * delta
            du = ((lx * tx + lz * tz) + ly * ty) + gu
            dv = ((lx * bx + lz * bz) + ly * by) + gv
            start = int(ranges[i, 0])
            for k in range(start, start + int(ranges[i, 1])):
                delta = _transform(matrices[int(extra[k, 0]), a], x, y, z) - position
                du += extra[k, 1] * delta
                dv += extra[k, 2] * delta
            u[i, a], v[i, a] = du, dv
    return mu, u, v


def differentials(data, transforms, rest):
    from .deform import _skin as reference_skin

    # Keep unusual dtypes, including half precision and byte-swapped takes, on the reference path.
    keys = ("joints", "weights", "normals", "tangent", "aU", "aV", "gradient_extra", "gradient_range")
    args = [data[k] for k in keys]
    vectors = [rest, transforms, data["normals"], data["tangent"]]
    if (
        any(a.dtype != np.float64 or not a.flags.c_contiguous for a in vectors)
        or any((a.dtype.kind == "f" and a.dtype != np.float64) or not a.dtype.isnative for a in args)
        or not _xyz_reduction()
    ):
        return reference_skin(data, transforms, rest, differentials=True)
    return _skin(rest, transforms, *args)


# Bound the number of tile references materialised together. Within a tile the
# sequence is always the stable Z order from raster.project, independent of the workers.
MAX_LINKS = 4 * 1024 * 1024


@njit(cache=True, fastmath=False)
def _sizes(lo, hi, nx, ny):
    # Prefix each span once even for a splat covering the entire frame.
    delta = np.zeros(nx * ny + 1, np.int64)
    for i in range(len(lo)):
        for y in range(lo[i, 1], hi[i, 1]):
            delta[y * nx + lo[i, 0]] += 1
            delta[y * nx + hi[i, 0]] -= 1
    return np.cumsum(delta[:-1])


@njit(cache=True, fastmath=False)
def _indices(lo, hi, nx, first, offsets):
    stop = first + len(offsets) - 1
    ids = np.empty(offsets[-1], dtype=np.int64)
    cursor = offsets.copy()
    begin_y, end_y = first // nx, (stop + nx - 1) // nx
    for i in range(len(lo)):
        for y in range(max(begin_y, lo[i, 1]), min(end_y, hi[i, 1])):
            for t in range(max(first, y * nx + lo[i, 0]), min(stop, y * nx + hi[i, 0])):
                ids[cursor[t - first]] = i
                cursor[t - first] += 1
    return ids


def groups(uv, cov, size):
    extent = SUPPORT * np.sqrt(cov.diagonal(axis1=1, axis2=2))
    nx, ny = ((np.asarray(size) + TILE - 1) // TILE).tolist()
    lo = np.clip(np.floor((uv - extent) / TILE), 0, (nx, ny)).astype(np.int64)
    hi = np.clip(np.ceil((uv + extent) / TILE), 0, (nx, ny)).astype(np.int64)
    counts = _sizes(lo, hi, nx, ny)
    offsets = np.r_[0, np.cumsum(counts)]
    first = 0
    while first < len(counts):
        stop = int(np.searchsorted(offsets, offsets[first] + MAX_LINKS, side="right")) - 1
        stop = max(first + 1, stop)  # even one large tile can exceed the budget
        local = offsets[first : stop + 1] - offsets[first]
        if local[-1]:
            yield nx, first, local, _indices(lo, hi, nx, first, local)
        first = stop


@njit(cache=True, fastmath=False, inline="always")
def _protect(alpha, guards, source, z, x, y):
    for g in guards:
        if g[0] <= source < g[1] and z < g[4]:
            radius = g[5] + g[6]
            dx, dy = x - g[2], y - g[3]
            t = min(1.0, max(0.0, (radius - math.sqrt(dx * dx + dy * dy)) / g[6]))
            mask = g[8] * t * t * (3 - 2 * t)
            u = min(1.0, (g[4] - z) / g[7])
            alpha *= 1 - (u * u * (3 - 2 * u)) * mask
    return alpha


@njit(cache=True, fastmath=False, inline="always")
def _byte(value, margin):
    """A negative sentinel asks NumPy to resolve the *whole* tile, with its original batch shapes."""
    v = min(1.0, max(0.0, value)) * 255
    code = np.rint(v)
    return -1 if 0.5 - abs(v - code) <= margin else int(code)


@njit(cache=True, fastmath=False)
def _tile(x0, y0, ids, uv, inv, opacity, rgb, z, order, guards, bg, peak, threshold, near, far, frame, depth):
    transparent = frame.shape[2] == 4
    # exp implementations and fused SIMD reductions can differ by roundoff.
    # Revisit an ambiguous crossing or quantisation in the original implementation.
    tolerance = np.finfo(np.float64).eps * 64 * (len(ids) + 1)
    h, width = min(TILE, frame.shape[0] - y0), min(TILE, frame.shape[1] - x0)
    # Keep all 64 rays in L1. Read each scattered projected splat once per tile.
    colors = np.zeros((TILE, TILE, 3))
    hits = np.zeros((TILE, TILE))
    trans = np.ones((TILE, TILE))
    batch = np.empty_like(colors)
    # Only after a depth hit. For 0 <= alpha <= 1 the total remaining weight
    # is at most T, so the omitted light is below epsilon and inside the retry margin.
    cutoff = np.finfo(np.float64).eps / peak
    for start in range(0, len(ids), BATCH):
        batch.fill(0.0)
        for k in range(start, min(start + BATCH, len(ids))):
            i = ids[k]
            aa, ab, bb = inv[i, 0], inv[i, 1], inv[i, 2]
            u, v = uv[i, 0], uv[i, 1]
            for ty in range(h):
                y = y0 + ty
                dy = y + 0.5 - v
                for tx in range(width):
                    transmission = trans[ty, tx]
                    if transmission < cutoff and hits[ty, tx] > 0:
                        continue
                    x = x0 + tx
                    dx = x + 0.5 - u
                    q = (aa * dx + ab * dy) * dx + (dy * dy) * bb
                    if q > SUPPORT * SUPPORT:
                        continue
                    a = math.exp(-0.5 * q) * opacity[i]
                    if len(guards):
                        a = _protect(a, guards, order[i], z[i], x + 0.5, y + 0.5)
                    w = transmission * a
                    transmission *= 1 - a
                    trans[ty, tx] = transmission
                    batch[ty, tx, 0] += w * rgb[i, 0]
                    batch[ty, tx, 1] += w * rgb[i, 1]
                    batch[ty, tx, 2] += w * rgb[i, 2]
                    if hits[ty, tx] == 0.0:
                        if abs(transmission - threshold) <= tolerance:
                            return True
                        if transmission <= threshold:
                            hits[ty, tx] = z[i]
        done = True
        for ty in range(h):
            for tx in range(width):
                for c in range(3):
                    colors[ty, tx, c] += batch[ty, tx, c]
                if trans[ty, tx] >= cutoff or hits[ty, tx] == 0:
                    done = False
        if done:
            break
    for ty in range(h):
        y = ty + y0
        for tx in range(width):
            x = tx + x0
            r, g, b = colors[ty, tx, 0], colors[ty, tx, 1], colors[ty, tx, 2]
            transmission, hit = trans[ty, tx], hits[ty, tx]
            margin = 255 * tolerance * peak
            if transparent:
                coverage = 1 - transmission
                alpha = _byte(coverage, 255 * tolerance)
                if alpha < 0:
                    return True
                if coverage > 0:
                    margin *= 2 / coverage
                    r, g, b = r / coverage, g / coverage, b / coverage
                elif r or g or b:
                    return True  # unresolved sub-ulp coverage
                frame[y, x, 3] = alpha
            else:
                pixel = 0 if len(bg) == 1 else y * frame.shape[1] + x
                r += transmission * bg[pixel, 0]
                g += transmission * bg[pixel, 1]
                b += transmission * bg[pixel, 2]
            red, green, blue = _byte(r, margin), _byte(g, margin), _byte(b, margin)
            if min(red, green, blue) < 0:
                return True
            frame[y, x, 0], frame[y, x, 1], frame[y, x, 2] = red, green, blue
            if hit > 0:
                norm = min(1.0, max(0.0, (far - hit) / (far - near)))
                depth[y, x] = np.rint(norm * 65535)
    return False


@njit(cache=True, fastmath=False, parallel=True)
def _draw(
    nx, first, offsets, ids, uv, inv, opacity, rgb, z, order, guards, bg, peak, tau, near, far, frame, depth, defer
):
    retry = np.zeros(len(offsets) - 1, np.bool_)
    for tile in prange(len(retry)):
        i = first + np.int64(tile)
        if len(defer) and defer[i]:
            retry[tile] = True
        elif offsets[tile] != offsets[tile + 1]:
            retry[tile] = _tile(
                i % nx * TILE,
                i // nx * TILE,
                ids[offsets[tile] : offsets[tile + 1]],
                uv,
                inv,
                opacity,
                rgb,
                z,
                order,
                guards,
                bg,
                peak,
                1 - tau,
                near,
                far,
                frame,
                depth,
            )
    return retry


def draw(uv, cov, inverse, alpha, rgb, z, order, guards, background, tau, near, far, frame, depth, *, defer=None):
    """Compute disjoint tiles. Yield uncertain ones for exact replacement in the reference loop."""
    params = np.array(
        [[g.start, g.stop, *g.center, g.depth, g.radius_px, g.fade_px, g.fade_m, g.strength] for g in guards],
        dtype=np.float64,
    ).reshape(-1, 9)
    if order is None:
        order = np.empty(0, np.int64)
    bg = np.asarray(background, dtype=np.float64).reshape(-1, 3)
    skip = np.empty(0, bool) if defer is None else defer.ravel()
    peak = max(1.0, float(np.max(rgb, initial=0)), -float(np.min(rgb, initial=0)))
    for nx, first, offsets, ids in groups(uv, cov, (frame.shape[1], frame.shape[0])):
        retry = _draw(
            nx,
            first,
            offsets,
            ids,
            uv,
            inverse,
            alpha,
            rgb,
            z,
            order,
            params,
            bg,
            peak,
            float(tau),
            float(near),
            float(far),
            frame,
            depth,
            skip,
        )
        for tile in np.flatnonzero(retry):
            y, x = divmod(first + int(tile), nx)
            yield x * TILE, y * TILE, ids[offsets[tile] : offsets[tile + 1]]
