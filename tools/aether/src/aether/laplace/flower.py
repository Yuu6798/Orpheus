"""A red spider lily made of curves, and the pictures of it from all around that a field of them is drawn with."""

import math

import numpy as np

from . import kernels
from .pictures import LINEAR

TALL, WIDE, DENSITY = 0.56, 0.27, 960  # metres, metres, texels per metre
TURNS = 24  # pictures all around
UNIT = 1 / 40000  # light per step of a stored number


def _strip(points, sides, widths, colours, out, shift=0.0):
    """A narrow sheet along a curve: two triangles per step. shift 0.5: only the half on one side of the curve."""
    n = len(points)
    base = sum(len(p) for p in out[0])
    w = sides * widths[:, None]
    low = points if shift else points - w / 2
    out[0].append(np.concatenate([low, points + w / 2]))
    out[1].append(np.concatenate([colours * (0.72 if shift else 1), colours]))
    k = np.arange(n - 1)
    out[2].append(np.concatenate([np.stack([k, k + 1, k + n], 1), np.stack([k + 1, k + n + 1, k + n], 1)]) + base)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _along(start, ways, length):
    steps = (ways[1:] + ways[:-1]) / 2 * length / (len(ways) - 1)
    return start + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, 0)])


def lily(seed, petal, tip, thread, stem):
    """Points, colours (linear) and faces. Petals roll back on themselves, threads bow outwards and up."""
    rng, out = np.random.default_rng(seed), ([], [], [])
    s = np.linspace(0, 1, 15)
    lean, swing = rng.uniform(-0.012, 0.012, 2), rng.uniform(0, 2 * math.pi)
    way = _unit(np.stack([lean[0] * s * 4, lean[1] * s * 4, np.ones(15)], 1))
    top = _along(np.zeros(3), way, 0.40)
    green = np.linspace(stem * 0.5, stem * 0.8 + thread * 0.10, 15)
    for side in ([1.0, 0, 0], [0, 1.0, 0]):
        _strip(top, np.tile(side, (15, 1)), np.linspace(0.0068, 0.0052, 15), green, out)
    count = int(rng.integers(6, 8))
    for i in range(count):
        turn, tilt = swing + 2 * math.pi * (i + rng.uniform(-0.16, 0.16)) / count, math.radians(rng.uniform(62, 84))
        a = np.array([math.cos(turn) * math.sin(tilt), math.sin(turn) * math.sin(tilt), math.cos(tilt)])
        e1 = _unit(np.cross(a, [0, 0, 1]))
        e2 = np.cross(a, e1)
        foot = _along(top[-1], _unit(np.linspace([0, 0, 1], a, 7)), 0.026)
        _strip(foot, np.tile(e1, (7, 1)), np.full(7, 0.0040), np.tile(stem * 0.6 + thread * 0.2, (7, 1)), out)
        for j in range(6):
            spin = 2 * math.pi * (j + rng.uniform(-0.10, 0.10)) / 6
            across = math.cos(spin) * e1 + math.sin(spin) * e2
            u = np.linspace(0, 1, 26)
            curl = np.radians(14 + rng.uniform(150, 205) * u**1.25)
            way = np.cos(curl)[:, None] * a + np.sin(curl)[:, None] * across
            line = _along(foot[-1], way, rng.uniform(0.074, 0.088))
            wave = 1 + 0.22 * np.sin(u * 2 * math.pi * 4.5 + rng.uniform(0, 6.28))
            width = 0.0100 * np.sin(math.pi * (0.10 + 0.88 * u) ** 0.85) ** 0.75 * wave
            shade = (petal + (tip - petal) * (u[:, None] ** 1.6)) * (0.50 + 0.50 * u[:, None] ** 0.7)
            flat = np.tile(np.cross(a, across), (26, 1))
            for half in (-1, 1):  # folded along its middle, so that the two halves take the light differently
                _strip(line, _unit(half * flat + 0.45 * np.cross(way, flat)), width, shade, out, 0.5)
        for j in range(7):
            spin, off = 2 * math.pi * j / 7 + rng.uniform(-0.2, 0.2), rng.uniform(0.05, 0.16)
            start = _unit(a + off * (math.cos(spin) * e1 + math.sin(spin) * e2))
            u = np.linspace(0, 1, 22)[:, None]
            way = _unit(start * (1 - 0.55 * u) + np.array([0, 0, 1.0]) * (0.10 + 1.05 * u**1.7))
            line = _along(foot[-1], way, rng.uniform(0.080, 0.102))
            side = _unit(np.cross(way, [math.sin(turn), -math.cos(turn), 0.2]))
            shade = thread * (0.65 + 0.45 * u)
            _strip(line, side, np.linspace(0.0013, 0.0009, 22), shade, out)
            end = line[-1] + np.linspace(-1, 1, 5)[:, None] * side[-1] * 0.0030
            _strip(
                end,
                np.tile(way[-1], (5, 1)),
                np.array([0.0006, 0.0018, 0.0021, 0.0018, 0.0006]),
                np.tile(tip * 0.9, (5, 1)),
                out,
            )
    return np.concatenate(out[0]), np.concatenate(out[1]), np.concatenate(out[2]).astype(np.int32)


def picture(points, colours, faces, turn, tilt=0.14, fine=4):
    """One view with soft edges: light in front, share of cover behind it. Light comes from behind and shines through."""
    W, H = int(WIDE * DENSITY) // 8 * 8, int(TALL * DENSITY) // 8 * 8
    c, s = math.cos(turn), math.sin(turn)
    p = points @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    away = p[:, 1] * math.cos(tilt) - p[:, 2] * math.sin(tilt)
    up = p[:, 2] * math.cos(tilt) + p[:, 1] * math.sin(tilt)
    S = np.stack([(p[:, 0] / WIDE + 0.5) * W * fine, (1 - (up + 0.02) / TALL) * H * fine, 2 - away], 1).astype(
        np.float32
    )
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    n = np.abs(_unit(n + 1e-15) @ _unit(np.array([0.25, 0.75, 0.62])))
    middle = p[faces].mean(1) - [0, 0, 0.42]
    hollow = np.clip(np.linalg.norm(middle, axis=1) / 0.075, 0.35, 1)
    light = colours[faces].mean(1) * ((0.42 + 0.72 * n) * hollow)[:, None]
    Z, seen = np.zeros((H * fine, W * fine), np.float32), np.full((H * fine, W * fine), -1, np.int32)
    side = np.zeros(len(faces), np.uint8)
    start, items = kernels.bins(
        S, faces, np.arange(len(faces), dtype=np.int32), side, 1, False, W * fine, H * fine, np.empty(0, np.uint8)
    )
    kernels.fill(S, faces, start, items, W * fine, H * fine, Z, seen)
    full = np.concatenate([light, np.ones((len(faces), 1))], 1)
    full = np.concatenate([full, np.zeros((1, 4))]).astype(np.float32)[seen]
    return full.reshape(H, fine, W, fine, 4).mean((1, 3))


def cards(seeds, colours):
    """Pictures of several flowers from all around, each with smaller copies: (levels of card x row x column x 4)."""
    rows = []
    for seed, given in zip(seeds, colours, strict=True):
        parts = lily(seed, *(LINEAR[np.array(c)] for c in given))
        rows += [picture(*parts, 2 * math.pi * k / TURNS) for k in range(TURNS)]
    levels = [np.stack(rows)]
    while min(levels[-1].shape[1:3]) > 3:
        a = levels[-1]
        h, w = a.shape[1] // 2, a.shape[2] // 2
        levels.append(a[:, : h * 2, : w * 2].reshape(len(a), h, 2, w, 2, 4).mean((2, 4)))
    return levels
