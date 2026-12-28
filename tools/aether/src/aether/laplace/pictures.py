"""Pictures in smaller and smaller copies, and how one is read under a pixel."""

import math

import numpy as np
from numba import njit

LEVELS = 14
LINEAR = np.where(
    np.arange(256) / 255 <= 0.04045,
    np.arange(256) / 255 / 12.92,
    ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4,
).astype(np.float32)


def encoded(linear):
    """Linear light to 0..255, not rounded."""
    v = np.clip(linear, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055) * 255


def copies(image):
    """The picture and its halves down to one pixel, averaged as light and not as code values."""
    out, light = [image], None
    while out[-1].shape[0] > 1 or out[-1].shape[1] > 1:
        h, w = out[-1].shape[:2]
        light = LINEAR[image] if light is None else light
        nh, nw = max(h // 2, 1), max(w // 2, 1)
        a = light[: nh * 2 if h > 1 else 1, : nw * 2 if w > 1 else 1]
        a = a.reshape(nh, 2, a.shape[1], 3).mean(1) if h > 1 else a
        a = a.reshape(nh, nw, 2, 3).mean(2) if w > 1 else a
        light = a.astype(np.float32)
        out.append(np.rint(encoded(light)).astype(np.uint8))
    return out


class Album:
    """All pictures in one row of bytes. places: picture x level x (first pixel, width, height)."""

    def __init__(self, images):
        rows, self.places, at = [], np.zeros((max(len(images), 1), LEVELS, 3), np.int64), 0
        for k, image in enumerate(images):
            levels = copies(np.ascontiguousarray(image[..., :3], np.uint8))
            if len(levels) > LEVELS:
                raise ValueError("a picture is larger than 8192 pixels")
            for i in range(LEVELS):
                if i < len(levels):
                    h, w = levels[i].shape[:2]
                    self.places[k, i] = at, w, h
                    rows.append(levels[i].reshape(-1, 3))
                    at += h * w
                else:
                    self.places[k, i] = self.places[k, i - 1]
        self.data = np.concatenate(rows) if rows else np.zeros((1, 3), np.uint8)

    def replace(self, k, image):
        """The same picture painted again, for example an eye that looks elsewhere."""
        for (at, w, h), level in zip(self.places[k], copies(image), strict=False):
            self.data[at : at + w * h] = level.reshape(-1, 3)


@njit(cache=True)
def _linear(data, places, t, level, u, v):
    o, w, h = places[t, level, 0], places[t, level, 1], places[t, level, 2]
    x, y = u * w - 0.5, v * h - 0.5
    i, j = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - i, y - j
    i0, i1 = min(max(i, 0), w - 1), min(max(i + 1, 0), w - 1)
    j0, j1 = min(max(j, 0), h - 1), min(max(j + 1, 0), h - 1)
    r = g = b = 0.0
    for jj, wy in ((j0, 1 - fy), (j1, fy)):
        for ii, wx in ((i0, 1 - fx), (i1, fx)):
            c = data[o + jj * w + ii]
            q = wx * wy
            r += LINEAR[c[0]] * q
            g += LINEAR[c[1]] * q
            b += LINEAR[c[2]] * q
    return r, g, b


@njit(cache=True)
def between(data, places, t, level, u, v):
    """Between two copies, so that nothing jumps while the camera comes closer."""
    level = min(max(level, 0.0), LEVELS - 1.0)
    k = int(level)
    f = level - k
    r, g, b = _linear(data, places, t, k, u, v)
    if f > 0:
        r2, g2, b2 = _linear(data, places, t, min(k + 1, LEVELS - 1), u, v)
        r += (r2 - r) * f
        g += (g2 - g) * f
        b += (b2 - b) * f
    return r, g, b


@njit(cache=True, inline="always")
def _spline(f):
    f2 = f * f
    f3 = f2 * f
    a, b, d = (1 - f) ** 3 / 6, (4 - 6 * f2 + 3 * f3) / 6, f3 / 6
    return a, b, 1 - a - b - d, d


@njit(cache=True)
def _cubic(data, places, t, u, v):
    o, w, h = places[t, 0, 0], places[t, 0, 1], places[t, 0, 2]
    x, y = u * w - 0.5, v * h - 0.5
    i, j = int(math.floor(x)), int(math.floor(y))
    wx, wy = _spline(x - i), _spline(y - j)
    r = g = b = 0.0
    for n in range(4):
        jj = min(max(j - 1 + n, 0), h - 1)
        for m in range(4):
            c = data[o + jj * w + min(max(i - 1 + m, 0), w - 1)]
            q = wx[m] * wy[n]
            r += LINEAR[c[0]] * q
            g += LINEAR[c[1]] * q
            b += LINEAR[c[2]] * q
    return r, g, b


@njit(cache=True)
def under(data, places, t, u, v, ux, vx, uy, vy, smooth):
    """The light of picture t under one pixel. (ux, vx) and (uy, vy): the way to the pixels right and below.

    Enlarged, a cubic curve. Reduced, a smaller copy, and up to 8 readings along the longer way.
    """
    w, h = places[t, 0, 1], places[t, 0, 2]
    a0, a1, b0, b1 = ux * w, vx * h, uy * w, vy * h
    if smooth and max(abs(a0) + abs(b0), abs(a1) + abs(b1)) <= 1.4:
        return _cubic(data, places, t, u, v)
    a, b = math.sqrt(a0 * a0 + a1 * a1), math.sqrt(b0 * b0 + b1 * b1)
    long, short = max(a, b), min(a, b)
    n = int(min(max(math.ceil(long / max(short, 1e-6)), 1), 8))
    level = math.log2(max(long / n, 1e-6)) - 0.4
    if n == 1:
        return between(data, places, t, level, u, v)
    du, dv = (ux, vx) if a >= b else (uy, vy)
    r = g = c = 0.0
    for k in range(n):
        s = (k + 0.5) / n - 0.5
        r1, g1, c1 = between(data, places, t, level, u + du * s, v + dv * s)
        r += r1
        g += g1
        c += c1
    return r / n, g / n, c / n
