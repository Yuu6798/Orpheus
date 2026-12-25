"""Curves, soft comparisons and repeatable noise. Lengths are sheet pixels unless stated otherwise."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

F = np.float32
_TABLES: dict = {}


def table(rows):
    """Read a `(position, value...)` table without overshoot. Hold the end values outside. Equal tables are shared."""
    a = np.asarray(rows, float)
    key = (a.shape, a.tobytes())
    if key not in _TABLES:
        _TABLES[key] = PchipInterpolator(a[:, 0], a[:, 1:], extrapolate=False)
    f, lo, hi = _TABLES[key], a[0, 0], a[-1, 0]

    def read(x):
        out = f(np.clip(np.asarray(x, float), lo, hi))
        return out[..., 0] if out.shape[-1] == 1 else out

    return read


def steps(rows, x):
    """Straight lines through a `(position, value)` table."""
    return np.interp(x, *np.array(rows, float).T)


def smoothstep(a, b, x):
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def smin(a, b, k):
    """The smaller of two distances, blended over a width k."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def lerp(a, b, k):
    """Mix two arrays. A weight without the channel axis is given one."""
    k = np.asarray(k, F)
    return a + (b - a) * (k[..., None] if np.ndim(k) < np.ndim(a) or np.shape(k)[-1:] != (1,) else k)


def spline(points, closed=False):
    """A cubic through the points on 0..1, spaced by chord length. A closed line may name its first point twice."""
    p = np.asarray(points, float)
    if closed and not np.array_equal(p[0], p[-1]):
        p = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(d / d[-1], p, bc_type="periodic" if closed else "natural")


def resample(points, n, closed=False, sub=2000):
    """n points at equal arc length on `spline`."""
    q = spline(points, closed)(np.linspace(0, 1, sub))
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n + 1)[:-1] if closed else np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, q[:, i]) for i in range(q.shape[1])], axis=1)


def even(q, n, first=1.0):
    """Move a polyline to n points at equal arc length. first < 1 makes the opening steps that much shorter."""
    e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, 1, n)
    s = (first * t + (1 - first) * t * t) * e[-1]
    return np.stack([np.interp(s, e, q[:, i]) for i in range(q.shape[1])], axis=1)


def curve(points, n=400):
    """A drawn stroke through a few points: root-chord spacing keeps tight bends from bulging."""
    p = np.asarray(points, float)
    d = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1)))]
    return even(CubicSpline(d, p, bc_type="natural")(np.linspace(0, d[-1], n * 3)), n)


def tidy(p, n):
    """`curve` for two or more points, also when neighbours coincide."""
    p = np.asarray(p, float)
    if len(p) < 3:
        return np.linspace(p[0], p[-1], n)
    d = np.r_[0, np.cumsum(np.sqrt(np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), 1e-6)))]
    q = CubicSpline(d, p, bc_type="natural")(np.linspace(0, d[-1], n * 3))
    e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0, e[-1], n)
    return np.stack([np.interp(s, e, q[:, i]) for i in range(q.shape[1])], axis=1)


def along(points, share, smooth=True, sub=1500):
    """Places on a drawn line at shares 0..1 of its length. smooth=False keeps the corners of the polyline."""
    p = np.asarray(points, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    k = np.linspace(0, d[-1], sub)
    if smooth and len(p) > 2:
        q = CubicSpline(d, p, bc_type="natural")(k)
    else:
        q = np.stack([np.interp(k, d, p[:, i]) for i in range(p.shape[1])], axis=1)
    e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.asarray(share, float) * e[-1]
    return np.stack([np.interp(s, e, q[:, i]) for i in range(q.shape[1])], axis=1)


# Repeatable noise


def hashed(i, j, seed):
    """A 0..1 value that depends only on the integers, for cells that must agree with their neighbours."""
    n = (
        np.asarray(i, np.int64) * 374761393 + np.asarray(j, np.int64) * 668265263 + int(seed) * 974634777
    ) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 16)) * 2246822519) & 0xFFFFFFFF
    return ((n ^ (n >> 13)) & 0xFFFFFF) / float(0x1000000)


def noise(x, y, lx, ly, seed):
    """Smooth 0..1 values with grains of lx by ly. Stretch ly along the hair to get strands."""
    t = np.random.default_rng(int(seed) % (1 << 31)).random((64, 256), F)
    a, b = np.asarray(x, F) / lx + 7.3, np.asarray(y, F) / ly + 3.1
    i, j = np.floor(a).astype(int), np.floor(b).astype(int)
    f, g = a - i, b - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)

    def at(p, q):
        return t[q % 64, p % 256]

    top = at(i, j) * (1 - f) + at(i + 1, j) * f
    low = at(i, j + 1) * (1 - f) + at(i + 1, j + 1) * f
    return (top * (1 - g) + low * g).astype(F)


def noise1(x, seed, n=512):
    """Smooth 0..1 values along a line."""
    t = np.random.default_rng(seed).random(n)
    i = np.floor(x).astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    return t[i % n] * (1 - f) + t[(i + 1) % n] * f


def beside(d):
    """An axis that a direction does not run along, to build a frame around it: the rows, unless it is vertical."""
    return np.array([0, 0, 1.0] if np.abs(d[:2]).max() > 1e-9 else [1.0, 0, 0])


def directions(n, axis, half_deg):
    """n even directions inside a cone."""
    c = np.asarray(axis, float) / np.linalg.norm(axis)
    i = np.arange(n) + 0.5
    z = 1 - i / n * (1 - np.cos(np.radians(half_deg)))
    a = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z * z)
    u = np.cross(c, beside(c))
    u /= np.linalg.norm(u)
    w = np.cross(c, u)
    return z[:, None] * c + (r * np.cos(a))[:, None] * u + (r * np.sin(a))[:, None] * w
