"""The softness of what a lens does not look at, for a picture without the figure in it: nothing sharp bleeds into it.

How soft a thing is does not stop at its outline either: a thin stem in front of something softer takes on the softness
around it. Otherwise it would show as a hard line."""

from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange

LEVELS = 6
NONE = np.empty((0, 0), np.float32)


@njit(parallel=True, cache=True)
def _halve(a, out):
    """Half the size, each new pixel from 6 x 6 old ones."""
    H, W = a.shape[:2]
    share = np.array([1, 5, 10, 10, 5, 1], np.float32) / np.float32(32)
    for y in prange(out.shape[0]):
        rows = np.zeros((6, out.shape[1], a.shape[2]), np.float32)
        for j in range(6):
            line = a[min(max(2 * y + j - 2, 0), H - 1)]
            for x in range(out.shape[1]):
                for i in range(6):
                    p = min(max(2 * x + i - 2, 0), W - 1)
                    for q in range(a.shape[2]):
                        rows[j, x, q] += line[p, q] * share[i]
        for x in range(out.shape[1]):
            for q in range(a.shape[2]):
                s = np.float32(0)
                for j in range(6):
                    s += rows[j, x, q] * share[j]
                out[y, x, q] = s


def _wide(level):
    """The variance, in pixels of the full picture, of what a level shows after it is spread again."""
    return 0 if level == 0 else 1.25 * (4**level - 1) / 3 + 0.25 * 4**level


SPREAD = np.array([_wide(k) for k in range(LEVELS)])


@njit(cache=True, inline="always")
def _soft(a, u, v):
    """A smooth look between pixels, from 3 x 3 of them."""
    h, w = a.shape[:2]
    i, j = int(u), int(v)
    fu, fv = u - i, v - j
    wu = (0.5 * (1 - fu) ** 2, 0.5 + fu * (1 - fu), 0.5 * fu * fu)
    wv = (0.5 * (1 - fv) ** 2, 0.5 + fv * (1 - fv), 0.5 * fv * fv)
    r = g = b = s = 0.0
    for q in range(3):
        row = a[min(max(j + q - 1, 0), h - 1)]
        for p in range(3):
            k = wu[p] * wv[q]
            c = row[min(max(i + p - 1, 0), w - 1)]
            r, g, b, s = r + c[0] * k, g + c[1] * k, b + c[2] * k, s + c[3] * k
    return r, g, b, s


@njit(cache=True, inline="always")
def _look(levels, spread, x, y, wide):
    """What a pixel shows when everything is spread so wide (the variance, in pixels)."""
    k = 0
    while k < len(spread) - 2 and spread[k + 1] <= wide:
        k += 1
    f = min(max((wide - spread[k]) / (spread[k + 1] - spread[k]), 0.0), 1.0)
    r = g = b = s = 0.0
    for n, share in ((k, 1 - f), (k + 1, f)):
        if share <= 0:
            continue
        if n == 0:
            c = levels[0][y, x]
            r, g, b, s = r + c[0] * share, g + c[1] * share, b + c[2] * share, s + c[3] * share
            continue
        q = 1.0 / (1 << n)
        c0, c1, c2, c3 = _soft(levels[n], (x + 0.5) * q, (y + 0.5) * q)
        r, g, b, s = r + c0 * share, g + c1 * share, b + c2 * share, s + c3 * share
    return r, g, b, s


@njit(parallel=True, cache=True)
def _widths(picture, deep, less, focus, most, out):
    for y in prange(deep.shape[0]):
        for x in range(deep.shape[1]):
            for q in range(3):
                out[y, x, q] = picture[y, x, q]
            wide = ((deep[y, x] * focus - 1) * most) ** 2
            out[y, x, 3] = max(wide - ((less[y, x] * focus - 1) * most) ** 2, 0) if len(less) else wide


@njit(parallel=True, cache=True)
def _mix(levels, spread, out):
    H, W = out.shape[:2]
    for y in prange(H):
        for x in range(W):
            wide = _look(levels, spread, x, y, levels[0][y, x, 3])[3]
            r, g, b, _ = _look(levels, spread, x, y, wide)
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = r, g, b


class Lens:
    def __init__(self, size):
        W, H = size
        self.small = []
        for _ in range(1, LEVELS):
            W, H = (W + 1) // 2, (H + 1) // 2
            self.small.append(np.empty((H, W, 4), np.float32))
        self.copy = np.empty((size[1], size[0], 4), np.float32)

    def __call__(self, picture, deep, focus, most, less=NONE):
        """deep: one over the depth of what each pixel shows. focus: the distance that is sharp. most: how far, in
        pixels, a very distant point is spread. less: one over the depth of a mirror through which the picture will be
        seen, whose own softness is still to come. Changes the picture."""
        _widths(picture, deep, less, focus, most, self.copy)
        a = self.copy
        for b in self.small:
            _halve(a, b)
            a = b
        _mix((self.copy, *self.small), SPREAD, picture)
