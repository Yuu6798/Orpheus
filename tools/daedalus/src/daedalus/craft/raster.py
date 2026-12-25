"""The few pixel operations the painters need, with no dependency beyond NumPy and SciPy.

Pixel (column, row) = (j, i) has its centre at exactly (j, i). Call these through the module (`raster.polygon`)
so that a proof against another rasteriser can replace one function without touching the painters.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

F = np.float32


def polygon(points, shape, value=1.0):
    """value times the covered share of every pixel, by exact signed areas. Overlapping strokes stay solid."""
    h, w = shape
    p = np.asarray(points, float) + 0.5
    q = np.roll(p, -1, axis=0)
    cover = np.zeros((h, w + 2))
    x0, y0, x1, y1 = np.r_[p[:, 0]], np.r_[p[:, 1]], np.r_[q[:, 0]], np.r_[q[:, 1]]
    keep = y0 != y1
    x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
    if not len(x0):
        return np.zeros(shape, F)
    # One row at a time: clip each edge to the pixel rows it crosses
    lo, hi = np.minimum(y0, y1), np.maximum(y0, y1)
    first, last = np.clip(np.floor(lo).astype(int), 0, h), np.clip(np.ceil(hi).astype(int), 0, h)
    n = np.maximum(last - first, 0)
    e = np.repeat(np.arange(len(x0)), n)
    row = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + first[e]
    a, b = np.maximum(lo[e], row), np.minimum(hi[e], row + 1)
    ok = b > a
    e, row, a, b = e[ok], row[ok], a[ok], b[ok]
    slope = (x1[e] - x0[e]) / (y1[e] - y0[e])
    xa, xb = x0[e] + (a - y0[e]) * slope, x0[e] + (b - y0[e]) * slope
    dy = (b - a) * np.where(y1[e] > y0[e], 1.0, -1.0)
    left, right = np.clip(np.minimum(xa, xb), 0, w), np.clip(np.maximum(xa, xb), 0, w)
    # Then share each piece among the pixels it passes over
    c0, c1 = np.floor(left).astype(int), np.floor(right).astype(int)
    m = c1 - c0 + 1
    k = np.repeat(np.arange(len(e)), m)
    col = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + c0[k]
    span = np.maximum(right[k] - left[k], 1e-300)
    u, v = np.maximum(left[k], col), np.minimum(right[k], col + 1)
    part = np.where(m[k] == 1, 1.0, np.maximum(v - u, 0) / span) * dy[k]
    middle = np.where(m[k] == 1, 0.5 * (left[k] + right[k]), 0.5 * (u + v)) - col
    np.add.at(cover, (row[k], col), part * (1 - middle))
    np.add.at(cover, (row[k], col + 1), part * middle)
    return (np.clip(np.abs(np.cumsum(cover, axis=1)[:, :w]), 0, 1) * value).astype(F)


def blur(a, sigma):
    """A Gaussian over the first two axes."""
    a = np.asarray(a, F)
    return gaussian_filter(a, (sigma, sigma) + (0,) * (a.ndim - 2), mode="mirror", truncate=4.0)


def pad(a, n):
    return np.pad(a, ((n, n), (n, n)) + ((0, 0),) * (np.ndim(a) - 2), mode="edge")


def shrink(a, shape):
    """Average areas down to a smaller (height, width)."""

    def weights(old, new):
        e = np.linspace(0, old, new + 1)
        lo, hi = e[:-1, None], e[1:, None]
        cell = np.arange(old)[None]
        w = np.clip(np.minimum(hi, cell + 1) - np.maximum(lo, cell), 0, None)
        return w / w.sum(axis=1, keepdims=True)

    a = np.asarray(a, F)
    a = np.tensordot(weights(a.shape[0], shape[0]), a, axes=(1, 0))
    return np.moveaxis(np.tensordot(weights(a.shape[1], shape[1]), a, axes=(1, 1)), 0, 1).astype(F)


def sample(a, column, row, order=1, outside=None):
    """Read a picture between its pixels. The border is held, or fades to the value `outside`."""
    a = np.asarray(a, F)
    at = [np.asarray(row, float), np.asarray(column, float)]
    how = (
        dict(order=order, mode="nearest")
        if outside is None
        else dict(order=order, mode="grid-constant", cval=outside)
    )
    if a.ndim == 2:
        return map_coordinates(a, at, **how).astype(F)
    return np.stack([map_coordinates(a[..., k], at, **how) for k in range(a.shape[2])], -1).astype(F)


def nearest_surface(quads, height, shape, gap=0.7):
    """The largest height seen in every pixel under a set of quads (m,4,2), one height each.

    Every quad is strewn with points that lie closer together than pixels, so that thin ones leave no holes.
    """
    h, w = shape
    out = np.full(h * w, -1e9, F)
    q, z = np.asarray(quads, float), np.asarray(height, F)
    if not len(q):
        return out.reshape(shape)
    e = np.linalg.norm(np.roll(q, -1, axis=1) - q, axis=2)
    need = np.ceil(np.maximum(e[:, :2], e[:, 2:]) / gap) + 1
    need = np.ceil(1.25 ** np.ceil(np.log(np.maximum(need, 2)) / np.log(1.25))).astype(np.int64)
    code = need[:, 0] << 32 | need[:, 1]  # quads that need the same points go together
    order = np.argsort(code, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
        a, b = (v.ravel() for v in np.meshgrid(*(np.linspace(0, 1, n) for n in need[group[0]]), indexing="ij"))
        k = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b])
        for some in np.array_split(group, 1 + len(group) * len(a) // 2_000_000):
            p = np.floor(q[some].transpose(0, 2, 1) @ k + 0.5).astype(np.int64)
            x, y = p[:, 0], p[:, 1]
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            np.maximum.at(out, (y * w + x)[ok], np.broadcast_to(z[some, None], ok.shape)[ok])
    return out.reshape(shape)
