"""Resampling for a painted plate. All coordinate maps use pixel-centre indices."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def _taps(radius):
    """Evaluate a Lanczos kernel at 32 offsets per source pixel."""
    t = np.arange(32)[:, None] / 32.0
    d = np.abs(t - np.arange(1 - radius, 1 + radius))
    w = np.sinc(d) * np.sinc(d / radius) * (radius / np.maximum(1e-12, np.sin(np.pi * t)))
    w[0] = 0
    w[0, radius - 1] = 1
    w = w.astype(np.float32)
    total = np.zeros(32, np.float32)
    for k in w.T:
        total += k
    w *= (np.float32(1) / total)[:, None]
    return w


@lru_cache(maxsize=2)
def _weights(radius):
    """Q15 luminance coefficients with exact DC gain for each phase."""
    a = _taps(radius)
    w = a[:, None, :, None] * a[None, :, None, :]
    q = np.rint(w * 32768.0).astype(np.int32)
    q = q.reshape(1024, 2 * radius, 2 * radius)
    residue = 32768 - q.sum(axis=(1, 2))
    for n in np.flatnonzero(residue):
        core = q[n, radius : radius + 2, radius : radius + 2]
        delta = residue[n]
        k = np.argmax(core) if delta > 0 else np.argmin(core)
        core[k // 2, k % 2] += delta
    assert np.all(q.sum(axis=(1, 2)) == 32768)
    return q


def _phase(u, v):
    a = np.rint(u * 32).astype(np.int32)
    b = np.rint(v * 32).astype(np.int32)
    return a >> 5, b >> 5, a & 31, b & 31


def _mirror(i, n):
    k = i % (2 * n - 2)
    return np.minimum(k, 2 * n - 2 - k)


def _plain(f):
    return f


def sampler(specialize=_plain):
    """Use serial loops. Callers may specialize this gather with precise arithmetic."""

    @specialize
    def paint(src, x, y, fraction, weights, border):
        out = np.empty((*x.shape, 3), np.uint8)
        side = weights.shape[1]
        lo = 1 - side // 2
        h, w = src.shape[:2]
        for j in range(out.shape[0]):
            for i in range(out.shape[1]):
                n = fraction[j, i]
                p = x[j, i] + lo
                q = y[j, i] + lo
                a = b = c = 16384
                if p >= 0 and q >= 0 and p + side <= w and q + side <= h:
                    for dy in range(side):
                        for dx in range(side):
                            factor = weights[n, dy, dx]
                            a += src[q + dy, p + dx, 0] * factor
                            b += src[q + dy, p + dx, 1] * factor
                            c += src[q + dy, p + dx, 2] * factor
                else:
                    for dy in range(side):
                        for dx in range(side):
                            factor = weights[n, dy, dx]
                            if not (0 <= q + dy < h and 0 <= p + dx < w):
                                a += border[0] * factor
                                b += border[1] * factor
                                c += border[2] * factor
                            else:
                                a += src[q + dy, p + dx, 0] * factor
                                b += src[q + dy, p + dx, 1] * factor
                                c += src[q + dy, p + dx, 2] * factor
                out[j, i, 0] = min(255, max(0, a >> 15))
                out[j, i, 1] = min(255, max(0, b >> 15))
                out[j, i, 2] = min(255, max(0, c >> 15))
        return out

    return paint


def plate(src, u, v, *, background=(255, 255, 255), kernel=None):
    x, y, fx, fy = _phase(u, v)
    key = fy * 32 + fx
    side = 4
    weights = _weights(side)
    if kernel is not None:
        return kernel(src, x, y, key, weights, np.asarray(background, np.int32))
    h, w = src.shape[:2]
    expanded = np.empty((h + 2 * side, w + 2 * side, 3), np.uint8)
    expanded[:] = background
    expanded[side:-side, side:-side] = src
    x = x + side
    y = y + side
    out = np.full((*x.shape, 3), 16384, np.int32)
    for i in range(2 * side):
        iy = np.clip(y + i - side + 1, 0, h + 2 * side - 1)
        for j in range(2 * side):
            ix = np.clip(x + j - side + 1, 0, w + 2 * side - 1)
            out += expanded[iy, ix] * weights[key, i, j, None]
    return np.clip(out >> 15, 0, 255).astype(np.uint8)


def _cubic_axis(map_, ink):
    p = np.asarray(map_, dtype=np.float32)
    origin = np.floor(p)
    t = p - origin
    back = 1 - t
    tt = t * t
    left = (-0.75 * t) * (back * back)
    centre = 1 + (1.25 * t - 2.25) * tt
    right = (-0.75 * tt) * back
    if ink:
        left = -0.75 * ((back * back) * t)
        centre = ((1.25 * t - 2.25).astype(np.float64) * tt + 1.0).astype(np.float32)
        right = -0.75 * (tt * back)
    return origin.astype(np.int32), (left, centre, 1 - left - centre - right, right)


def expand(src, u, v, *, reflect=False):
    """Keys cubic at unquantized float coordinates. Use the horizontal filter first."""
    h, w = src.shape[:2]
    ink = src.shape[2] == 3
    x, wx = _cubic_axis(u, ink)
    y, wy = _cubic_axis(v, ink)
    total = np.zeros((*np.broadcast_shapes(x.shape, y.shape), src.shape[-1]), np.float32)
    for i, dy in enumerate(wy):
        iy = _mirror(y + i - 1, h) if reflect else np.clip(y + i - 1, 0, h - 1)
        row = np.zeros_like(total)
        for j, dx in enumerate(wx):
            ix = _mirror(x + j - 1, w) if reflect else np.clip(x + j - 1, 0, w - 1)
            term = src[iy, ix]
            if ink:
                term = term.astype(np.float64)
            row += term * dx[..., None]
        total += (row.astype(np.float64) if ink else row) * dy[..., None]
    return total


def cubic(src, u, v):
    return np.clip(np.rint(expand(src, u, v, reflect=True)), 0, 255)
