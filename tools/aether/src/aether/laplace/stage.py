"""A place to stand in, made of formulas: a night sky with a moon, and still water that shows it again.

Everything is a function of the time, so any moment can be asked for in any order, and asking twice gives the same.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from scipy import ndimage

from .light import smooth

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange


def noise(shape, cells, seed, wrap=False):
    """Soft random hills between 0 and 1. cells: how many of them in each direction."""
    rng = np.random.default_rng(seed)
    grid = rng.random((cells[0] + 3, cells[1] if wrap else cells[1] + 3))
    y = np.linspace(1, cells[0] + 1, shape[0])
    x = np.arange(shape[1]) / shape[1] * cells[1] + (0 if wrap else 1)
    if wrap:
        grid = np.concatenate([grid[:, -2:], grid, grid[:, :3]], 1)
        x = x + 2
    return ndimage.map_coordinates(grid, np.meshgrid(y, x, indexing="ij"), order=3, mode="nearest")


def cloudy(shape, cells, seed, octaves=5, wrap=False):
    total = sum(0.5**k for k in range(octaves))
    parts = (0.5**k * noise(shape, (cells[0] * 2**k, cells[1] * 2**k), seed * 31 + k, wrap) for k in range(octaves))
    return (sum(parts) / total).astype(np.float32)


# ------------------------------------------------------------------ sky


def lunar(seed, n=1024):
    """The face of a moon, lit from its upper right: plains, hills and craters."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(-1.02, 1.02, n), np.linspace(1.02, -1.02, n))
    warp = cloudy((n, n), (4, 4), seed + 10, 4) - 0.5
    plains = ndimage.map_coordinates(
        cloudy((n, n), (3, 3), seed + 11, 4),
        [np.arange(n)[:, None] + warp * n * 0.10, np.arange(n)[None] - warp * n * 0.08],
        order=1,
        mode="nearest",
    )
    m = 1.02 - 0.50 * smoother(0.46, 0.62, plains) + 0.50 * (cloudy((n, n), (9, 9), seed + 12, 6) - 0.5)
    for _ in range(90):
        r = 0.010 + 0.10 * rng.random() ** 6
        a, d = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * 0.97
        cx, cy = d * math.cos(a), d * math.sin(a)
        flat = max(math.sqrt(1 - d * d), 0.25)  # towards the limb a crater looks narrow
        dx, dy = (x - cx) * math.cos(a) + (y - cy) * math.sin(a), (y - cy) * math.cos(a) - (x - cx) * math.sin(a)
        q = np.hypot(dx / flat, dy) / r
        lit = (dx * math.cos(a - 0.83) - dy * math.sin(a - 0.83)) / r
        m += np.exp(-(((q - 1) / 0.20) ** 2)) * (0.07 + 0.06 * lit) - 0.07 * np.clip(1 - q * q, 0, 1) * (
            1 + 0.6 * lit
        )
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    side = smoother(-0.55, 1.0, 0.60 * x + 0.50 * y + 0.62 * z)
    return np.clip(m * (0.16 + 0.92 * side) * (0.72 + 0.28 * z**0.5), 0.03, 1.3).astype(np.float32)


def smoother(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Sky:
    """moon: (degrees to the right of +Y, degrees up), size: its radius in degrees. Colours are linear.

    bright, dim: of the moon. high, low: the sky overhead and at the horizon. glow: around the moon. veil: clouds.
    """

    def __init__(self, moon, size, bright, dim, high, low, glow, veil, ridge, stars=0.6, seed=1):
        a, h = (math.radians(v) for v in moon)
        self.way = np.array([math.sin(a) * math.cos(h), math.cos(a) * math.cos(h), math.sin(h)])
        self.row = np.array(
            [*self.way, math.radians(size), *bright, *high, *low, *glow, *veil, *ridge, *dim, stars]
        )
        shape = 900, 3600
        warp = cloudy(shape, (5, 16), seed + 20, 3, True) - 0.5
        base = cloudy(shape, (7, 15), seed, 6, True)
        y, x = np.arange(shape[0])[:, None] + warp * 130, (np.arange(shape[1])[None] + warp * 170) % shape[1]
        self.clouds = ndimage.map_coordinates(base, [y, x], order=1, mode="nearest").astype(np.float32)
        self.face = lunar(seed)
        far = cloudy((1, 2880), (1, 40), seed + 3, 5, True)[0]
        near = cloudy((1, 2880), (1, 90), seed + 4, 5, True)[0]
        self.hills = np.stack([0.042 * far**1.5, 0.022 * near**1.3]).astype(np.float32)
        self.args = self.row, self.clouds, self.face, self.hills

    def at(self, ways, time=0.0):
        """The light from given directions (n x 3)."""
        return np.array([_sky(w[0], w[1], w[2], time, 1e-3, *self.args) for w in np.asarray(ways, float)])

    def mist(self, x, y):
        """What far things on the ground fade into, seen towards (x, y)."""
        return _mists(np.asarray(x, float), np.asarray(y, float), self.row)


@njit(cache=True)
def _mists(x, y, row):
    out = np.empty((len(x), 3))
    for i in range(len(x)):
        s = 1 / max(math.hypot(x[i], y[i]), 1e-9)
        out[i, 0], out[i, 1], out[i, 2] = _mist(x[i] * s, y[i] * s, row)
    return out


@njit(cache=True)
def _mist(x, y, row):
    away = math.acos(min(max(x * row[0] + y * row[1], -1.0), 1.0))
    near, wide = math.exp(-away / 0.20), math.exp(-away / 0.42)
    k = 0.36 * near + 0.15 * wide
    return row[10] + row[13] * k, row[11] + row[14] * k, row[12] + row[15] * k


@njit(cache=True)
def _wrapped(picture, u, v):
    h, w = picture.shape
    x, y = u * w - 0.5, min(max(v * h - 0.5, 0.0), h - 1.001)
    i, j = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - i, y - j
    a = picture[j, i % w] * (1 - fx) + picture[j, (i + 1) % w] * fx
    b = picture[j + 1, i % w] * (1 - fx) + picture[j + 1, (i + 1) % w] * fx
    return a * (1 - fy) + b * fy


@njit(cache=True)
def _sky(x, y, z, time, pixel, row, clouds, face, hills):
    """Light from direction (x, y, z), which is a unit vector and does not point down. pixel: its size as an angle."""
    turn = math.atan2(x, y) / (2 * math.pi)
    c = x * row[0] + y * row[1] + z * row[2]
    away = math.acos(min(max(c, -1.0), 1.0))
    size = row[3]
    up = smooth(-0.02, 0.27, z)
    near = math.exp(-max(away - size, 0.0) / 0.13)
    wide = math.exp(-max(away - size, 0.0) / 0.34)
    veil = _wrapped(clouds, turn + time * 0.0008, 0.97 - 0.92 * math.sqrt(max(z, 0.0)))
    veil = smooth(0.45, 0.70, veil)
    r = [0.0, 0.0, 0.0]
    for i in range(3):
        r[i] = row[10 + i] + (row[7 + i] - row[10 + i]) * up + row[13 + i] * (0.42 * near + 0.12 * wide)
    if row[25] > 0 and away > size:
        # One star in each small field of the sky
        cu, cv = turn * 330, math.asin(min(z, 1.0)) * 52
        iu, iv = math.floor(cu), math.floor(cv)
        h = (int(iu) * 374761393 + int(iv) * 668265263) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        a, b, k = (h & 1023) / 1023, ((h >> 10) & 1023) / 1023, ((h >> 20) & 1023) / 1023
        d = math.hypot(cu - iu - 0.15 - 0.7 * a, cv - iv - 0.15 - 0.7 * b) / 52
        wide_star = max(pixel * 0.75, 0.00034)
        s = k**7 * row[25] * math.exp(-((d / wide_star) ** 2)) * min((0.0006 / wide_star) ** 2, 1.0)
        s *= smooth(0.03, 0.16, z) * (1 - veil) * (0.75 + 0.25 * math.sin(time * (2 + 5 * a) + 40 * b))
        r[0], r[1], r[2] = r[0] + s, r[1] + s * (0.80 + 0.2 * a), r[2] + s * (0.72 + 0.4 * a)
    k = min(max((size - away) / max(pixel, 1e-6) + 0.5, 0.0), 1.0)
    if k > 0 and size > 0:
        # Its face: right and up as seen from here
        s = 1 / max(math.hypot(row[0], row[1]), 1e-9)
        a = (x * row[1] - y * row[0]) * s / size
        b = (z - c * row[2]) * s / size
        h, w = face.shape
        u, v = (
            min(max((a / 2.04 + 0.5) * w - 0.5, 0.0), w - 1.001),
            min(max((0.5 - b / 2.04) * h - 0.5, 0.0), h - 1.001),
        )
        i, j = int(u), int(v)
        fu, fv = u - i, v - j
        m = (face[j, i] * (1 - fu) + face[j, i + 1] * fu) * (1 - fv)
        m += (face[j + 1, i] * (1 - fu) + face[j + 1, i + 1] * fu) * fv
        for i in range(3):
            r[i] += (row[22 + i] + (row[4 + i] - row[22 + i]) * m - r[i] * 0.7) * k
    for i in range(3):
        cloud = row[16 + i] * (0.03 + 0.95 * near + 0.17 * wide)
        r[i] += (cloud - r[i] * 0.55) * veil * (0.55 + 0.35 * k)
    n = hills.shape[1]
    mist = _mist(x / max(math.hypot(x, y), 1e-9), y / max(math.hypot(x, y), 1e-9), row)
    for layer in range(2):
        q = (turn % 1.0) * n
        i = int(q)
        top = hills[layer, i % n] * (1 - q + i) + hills[layer, (i + 1) % n] * (q - i)
        k = min(max((top - z) / max(pixel, 1e-6) + 0.5, 0.0), 1.0)
        if k > 0:
            haze = (0.62 if layer == 0 else 0.30) + (0.38 if layer == 0 else 0.70) * (1 - smooth(0.0, 0.030, z))
            for i in range(3):
                r[i] += (row[19 + i] + haze * (mist[i] - row[19 + i]) - r[i]) * k
    return r[0], r[1], r[2]


# ------------------------------------------------------------------ water


# Small waves that are always there: direction, length in metres, slope, and where they begin
WAVES = np.array(
    [
        [0.31, 0.62, 0.0058, 0.3],
        [1.94, 0.41, 0.0046, 1.7],
        [3.92, 0.27, 0.0040, 4.1],
        [5.21, 0.93, 0.0062, 2.2],
        [2.63, 0.155, 0.0028, 5.3],
    ]
)
DEEP, STRENGTH, HAZE = 0, 3, 4  # its own colour, how strongly it mirrors, and how soon it is lost in the mist


@njit(cache=True)
def _slope(x, y, time, foot, rings):
    """How the water leans at a place. foot: metres that one pixel covers there; finer waves are left out."""
    sx = sy = 0.0
    for i in range(len(WAVES)):
        way, long, steep, begin = WAVES[i, 0], WAVES[i, 1], WAVES[i, 2], WAVES[i, 3]
        fade = 1 / (1 + (2.4 * foot / long) ** 4)
        k = 2 * math.pi / long
        s = (
            steep
            * fade
            * math.cos(k * (x * math.cos(way) + y * math.sin(way)) - math.sqrt(9.81 * k) * time + begin)
        )
        sx += s * math.cos(way)
        sy += s * math.sin(way)
    for i in range(len(rings)):
        age = time - rings[i, 0]
        if age <= 0 or age > 3.2:
            continue
        dx, dy = x - rings[i, 1], y - rings[i, 2]
        d = math.hypot(dx, dy)
        front, wide = 0.05 + 0.62 * age, 0.045 + 0.075 * age
        q = (d - front) / wide
        if abs(q) > 2.6 or d < 1e-4:
            continue
        long = 0.075 + 0.05 * age
        fade = 1 / (1 + (2.4 * foot / long) ** 4)
        s = rings[i, 3] * math.exp(-q * q - age * 1.35) * min(age * 14, 1.0) / (1 + d) * fade
        s *= math.sin(2 * math.pi * (d - front) / long)
        sx += s * dx / d
        sy += s * dy / d
    return sx, sy


@njit(parallel=True, cache=True)
def level(cam, out):
    """One over the depth of the water in every pixel, and 0 above the horizon."""
    for y in prange(out.shape[0]):
        b = (cam[15] - y - 0.5) / cam[13]
        for x in range(out.shape[1]):
            a = (x + 0.5 - cam[14]) / cam[12]
            out[y, x] = max(-(cam[11] + a * cam[5] + b * cam[8]) / cam[2], 0)


@njit(parallel=True, cache=True)
def behind(cam, time, seen, Z, deep, mirror, from_, sky, clouds, face, hills, water, rings, only_sky, out):
    """Sky and water where no figure is seen. mirror: the picture of the world upside down, at half the size, with
    one over the depth in the last place; it is empty while that picture itself is painted. from_: the camera of that
    picture, not mirrored. It may be of a slightly different moment. deep: becomes one over the depth of what the water
    shows, which lies as far below it as the thing itself is above. For the sky it keeps what it holds."""
    H, W = seen.shape
    e, r, u, f = cam[0:3], cam[3:6], cam[6:9], cam[9:12]
    me, mr, mu, mf = from_[0:3], from_[3:6], from_[6:9], from_[9:12]
    pixel = 1 / cam[12]
    half = mirror.shape[1] / W
    for y in prange(H):
        b = (cam[15] - y - 0.5) / cam[13]
        for x in range(W):
            if seen[y, x] >= 0:
                continue
            a = (x + 0.5 - cam[14]) / cam[12]
            dx, dy, dz = f[0] + a * r[0] + b * u[0], f[1] + a * r[1] + b * u[1], f[2] + a * r[2] + b * u[2]
            size = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
            if only_sky or dz * size > -0.0012:
                c = _sky(dx * size, dy * size, max(dz * size, 0.0), time, pixel, sky, clouds, face, hills)
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = c
                continue
            t = -e[2] / dz  # depth along the view, since (dx, dy, dz) has depth 1
            px, py = e[0] + dx * t, e[1] + dy * t
            Z[y, x] = 1 / t
            far = t / size
            sx, sy = _slope(px, py, time, far * pixel / max(-dz * size, 0.02) * 0.5, rings)
            n = 1 / math.sqrt(1 + sx * sx + sy * sy)
            nx, ny = -sx * n, -sy * n
            ux, uy, uz = dx * size, dy * size, dz * size
            c = -(ux * nx + uy * ny + uz * n)
            rx, ry, rz = ux + 2 * c * nx, uy + 2 * c * ny, max(uz + 2 * c * n, 0.004)
            # The mirrored picture shows at this very pixel what a flat mirror would. A leaning one looks elsewhere:
            # follow the leaning ray as far as the flat one went, and see where that lies in the mirrored picture
            mx, my = (
                min(int((x + 0.5) * half), mirror.shape[1] - 1),
                min(int((y + 0.5) * half), mirror.shape[0] - 1),
            )
            m = 0.0  # one over the depth of what is mirrored, taken from a wider patch so that it changes softly
            for q in range(3):
                for i in range(3):
                    j = min(max(my + (q - 1) * 3, 0), mirror.shape[0] - 1)
                    m += mirror[j, min(max(mx + (i - 1) * 3, 0), mirror.shape[1] - 1), 3] / 9
            deep[y, x] = min(m, 1 / t)
            long = min(max(1 / m - t, 0.0), 60.0) / size if m > 1e-3 else 60.0
            qx, qy, qz = px + rx * long - me[0], py + ry * long - me[1], -rz * long - me[2]
            d = 1 / max(qx * mf[0] + qy * mf[1] + qz * mf[2], 0.05)
            vx = ((qx * mr[0] + qy * mr[1] + qz * mr[2]) * d * from_[12] + from_[14]) * half - 0.5
            vy = (from_[15] - (qx * mu[0] + qy * mu[1] + qz * mu[2]) * d * from_[13]) * half - 0.5
            vx, vy = min(max(vx, 0.0), mirror.shape[1] - 1.001), min(max(vy, 0.0), mirror.shape[0] - 1.001)
            i, j = int(vx), int(vy)
            fx, fy = vx - i, vy - j
            k = min(max(1 - c, 0.0), 1.0)
            shine = water[STRENGTH] + (1 - water[STRENGTH]) * k * k * k * k * k
            haze = 1 - math.exp(-((far * water[HAZE]) ** 2))
            s = 1 / max(math.sqrt(dx * dx + dy * dy), 1e-9)
            mist = _mist(dx * s, dy * s, sky)
            for q in range(3):
                s = (mirror[j, i, q] * (1 - fx) + mirror[j, i + 1, q] * fx) * (1 - fy)
                s += (mirror[j + 1, i, q] * (1 - fx) + mirror[j + 1, i + 1, q] * fx) * fy
                s = s * shine + water[DEEP + q] * (1 - shine)
                out[y, x, q] = s + (mist[q] - s) * haze
