"""How much light arrives at the points of a surface. The light belongs to the points and not to the pixels, so it
neither swims nor flickers, and it can be carried from one moment to another."""

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from .kernels import (
    BLOCK,
    BUNDLE,
    TILE,
    bins,
    bundles,
    farthest,
    fill_depth,
    flatten,
    in_light,
    members,
    rooms,
    silhouettes,
)

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange

# What a point keeps: the share of the main light that is stopped, that share times how much a far shadow fades,
# the share of the light from behind that arrives, and the light of all the surroundings as a mean and a slope.
DARK, FADE, REAR, ROUND = 0, 1, 2, 3
WIDTH = 15
GROUPS = 4  # face, hair, body, legs: each has its own direction
SPIRAL = 2.3999632


def disc(n):
    k = np.arange(n)
    r, a = np.sqrt((k + 0.5) / n), k * SPIRAL
    return np.stack([r * np.cos(a), r * np.sin(a)], 1).astype(np.float32)


CLOSE, WIDE, SOME = disc(24), disc(64), disc(48)
ALL = np.empty(0, np.uint8)


def sphere(n):
    """n directions over a half of a sphere. Each one stands for itself and for its opposite."""
    k = np.arange(n)
    z = (k + 0.5) / n
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(k * SPIRAL), r * np.sin(k * SPIRAL), z], 1)


@njit(cache=True, inline="always")
def smooth(a, b, x):
    x = min(max((x - a) / (b - a), 0.0), 1.0)
    return x * x * (3 - 2 * x)


@njit(cache=True, inline="always")
def _open(M, o, n, x, y, z):
    """Four texels around a place, compared and then mixed. 1: nothing is nearer to the light."""
    x, y = x * n - 0.5, y * n - 0.5
    i, j = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - i, y - j
    i0, i1 = min(max(i, 0), n - 1), min(max(i + 1, 0), n - 1)
    j0, j1 = min(max(j, 0), n - 1), min(max(j + 1, 0), n - 1)
    top = (z <= M[o + j0 * n + i0]) * (1 - fx) + (z <= M[o + j0 * n + i1]) * fx
    low = (z <= M[o + j1 * n + i0]) * (1 - fx) + (z <= M[o + j1 * n + i1]) * fx
    return top * (1 - fy) + low * fy


@njit(cache=True)
def _stopped(p, n, lit, least, L, view, M, o, side, body, close, wide):
    """(share of the light that is stopped, distance in metres to what stops it). Near things throw a narrow edge."""
    ndl = max(lit, least)
    if ndl < -0.04:
        return 0.0, 0.0
    k = L[12] * (3 - 2 * min(max(lit, 0.0), 1.0))
    q0, q1, q2 = p[0] + n[0] * k + L[0] * L[13], p[1] + n[1] * k + L[1] * L[13], p[2] + n[2] * k + L[2] * L[13]
    x = view[0, 0] * q0 + view[0, 1] * q1 + view[0, 2] * q2 + view[0, 3]
    y = view[1, 0] * q0 + view[1, 1] * q1 + view[1, 2] * q2 + view[1, 3]
    z = view[2, 0] * q0 + view[2, 1] * q1 + view[2, 2] * q2 + view[2, 3]
    if min(x, y) < 0 or max(x, y) > 1:
        return 0.0, 0.0
    d = max(ndl, 0.22)
    gx = (n[0] * L[3] + n[1] * L[4] + n[2] * L[5]) / d
    gy = (n[0] * L[6] + n[1] * L[7] + n[2] * L[8]) / d
    deep, hits = 0.0, 0
    for i in range(len(close)):
        a, b = close[i, 0] * 0.011 * body, close[i, 1] * 0.011 * body
        u = min(max(int((x + a * L[9]) * side), 0), side - 1)
        v = min(max(int((y + b * L[10]) * side), 0), side - 1)
        e = z + (gx * a + gy * b - 0.0004 * body) * L[11] - M[o + v * side + u]
        if e > 0:
            deep += e
            hits += 1
    if hits == 0:
        return 0.0, 0.0
    far = deep / hits / L[11]
    if hits == len(close):
        return 1.0, far
    r = min(max(far * 0.17, 0.0007 * body), 0.0085 * body)
    s = 0.0
    for i in range(len(wide)):
        a, b = wide[i, 0] * r, wide[i, 1] * r
        s += _open(M, o, side, x + a * L[9], y + b * L[10], z + (gx * a + gy * b) * L[11])
    return 1 - s / len(wide), far


@njit(parallel=True, cache=True)
def measure(which, P, N, group, soft, lights, views, M, at, sides, body, close, wide, some, rear, out):
    """The main light at the points of the list. group: -1 for points that only follow the surroundings.

    soft: 1 where the shadow falls as on skin, 0 where it only tints a painted surface. rear: over how many metres
    the light from behind is averaged. out: one row for each of which, whose light from around stays as it is.
    """
    for w in prange(len(which)):
        v = which[w]
        g = group[v]
        n = N[v]
        if g < 0:
            out[w, DARK] = out[w, FADE] = 0
        else:
            L = lights[g]
            lit = n[0] * L[0] + n[1] * L[1] + n[2] * L[2]
            s, far = _stopped(
                P[v], n, lit, -9.0 if soft[v] else 0.30, L, views[g], M, at[g], sides[g], body, close, wide
            )
            out[w, DARK] = s
            out[w, FADE] = s * (smooth(0.01, 0.16, far / body) if soft[v] else 0.6 * smooth(0.01, 0.10, far / body))
        L, view, o, side = lights[GROUPS], views[GROUPS], at[GROUPS], sides[GROUPS]
        r, s = rear * body, 0.0
        q0, q1, q2 = P[v, 0] + L[0] * L[13], P[v, 1] + L[1] * L[13], P[v, 2] + L[2] * L[13]
        x = view[0, 0] * q0 + view[0, 1] * q1 + view[0, 2] * q2 + view[0, 3]
        y = view[1, 0] * q0 + view[1, 1] * q1 + view[1, 2] * q2 + view[1, 3]
        z = view[2, 0] * q0 + view[2, 1] * q1 + view[2, 2] * q2 + view[2, 3]
        for i in range(len(some)):
            s += _open(M, o, side, x + some[i, 0] * r * L[9], y + some[i, 1] * r * L[10], z)
        out[w, REAR] = s / len(some)


@njit(parallel=True, cache=True)
def gather(P, views, near, far, side, start, wide, ways, colours, out):
    """Light from all sides, kept as a mean and a slope: light on a surface that looks to n is mean + slope . n.

    ways: half of the directions, colours: their light and that of their opposites. start and wide: how far behind
    the nearest thing (in map depth, per direction) a point begins to lose the light, and over what depth.
    """
    K = len(ways)
    for v in prange(len(P)):
        sums = np.zeros(12)
        x0, y0, z0 = P[v, 0], P[v, 1], P[v, 2]
        for k in range(K):
            m = views[k]
            x = (m[0, 0] * x0 + m[0, 1] * y0 + m[0, 2] * z0 + m[0, 3]) * side - 0.5
            y = (m[1, 0] * x0 + m[1, 1] * y0 + m[1, 2] * z0 + m[1, 3]) * side - 0.5
            z = m[2, 0] * x0 + m[2, 1] * y0 + m[2, 2] * z0 + m[2, 3]
            i, j = int(math.floor(x)), int(math.floor(y))
            fx, fy = x - i, y - j
            a = b = 0.0
            for jj, wy in ((j, 1 - fy), (j + 1, fy)):
                for ii, wx in ((i, 1 - fx), (i + 1, fx)):
                    q = min(max(jj, 0), side - 1) * side + min(max(ii, 0), side - 1)
                    a += wx * wy * min(max(1 - (z - near[k, q] - start[k]) / wide[k], 0.0), 1.0)
                    b += wx * wy * min(max(1 - (far[k, q] - z - start[k]) / wide[k], 0.0), 1.0)
            # The map looks along ways: what is first in it stops the light that comes from the other side
            for s, way, c in ((a, -1.0, colours[K + k]), (b, 1.0, colours[k])):
                for q in range(3):
                    e = s * c[q]
                    sums[4 * q] += e
                    sums[4 * q + 1] += e * ways[k, 0] * way
                    sums[4 * q + 2] += e * ways[k, 1] * way
                    sums[4 * q + 3] += e * ways[k, 2] * way
        for q in range(3):
            out[v, 4 * q] = sums[4 * q] / (2 * K)
            for i in range(1, 4):
                out[v, 4 * q + i] = sums[4 * q + i] / K


@njit(parallel=True, cache=True)
def spread(near, share, few, out):
    """The light of the surroundings changes slowly along a surface: every point takes it from three measured ones."""
    for v in prange(len(near)):
        for c in range(12):
            s = 0.0
            for k in range(3):
                s += share[v, k] * few[near[v, k], c]
            out[v, ROUND + c] = s


def steady(size, step=1.12):
    """A size that stays the same while the true one changes a little."""
    return step ** math.ceil(math.log(size) / math.log(step))


def axes_of(way):
    """Light space, increasing depth away from the light."""
    x = np.cross([0, 1, 0] if math.hypot(way[0], way[1]) < 1e-6 else [0, 0, 1], way)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(way, x), -way])


def aim(ways, P, group, stops, body, grid=2048):
    """The rooms of the parallel lights: across each one the points that it lights, along it also all that stand in
    its way. ways: directions to the light of each group and to the one from behind. stops: per light and point whether
    it throws a shadow. Returns (one row per light for measure, one 3x4 per light to 0..1)."""
    lights, views = np.zeros((GROUPS + 1, 14)), np.zeros((GROUPS + 1, 3, 4))
    margin = np.array([0.02, 0.02, 0.015]) * body
    for g, way in enumerate(np.asarray(ways, float)):
        here = P if g == GROUPS else P[group == g]
        here = here if len(here) else P[:3]
        there = P[stops[g]] if stops[g].any() else here
        axes = axes_of(way)
        at, along = here @ axes.T.astype(np.float32), there @ axes[2].astype(np.float32)
        a, b = at.min(0).astype(float), at.max(0).astype(float)
        a[2], b[2] = min(a[2], along.min()), max(b[2], along.max())
        a, size = a - margin, b - a + 2 * margin
        size[:2] = steady(size[:2].max())  # square texels, and the same ones in the next frame
        a[:2] = np.floor(a[:2] / size[:2] * grid) * size[:2] / grid
        views[g] = np.concatenate([axes / size[:, None], (-a / size)[:, None]], 1)
        lights[g, :12] = [*way, *axes[0], *axes[1], *(1 / size)]
    return lights, views


class Lamps:
    """The main lights and the one from behind, for one shape: what stops them, and how much arrives at its points.
    Their depth pictures stay in place from frame to frame, since fresh memory is slow."""

    def __init__(self, faces, kinds, group, soft, body, sides, rear):
        """kinds: per light and face 0 if the face stops the light and 3 if not. sides: texels of the pictures."""
        self.faces, self.kinds, self.group, self.soft, self.body, self.rear = faces, kinds, group, soft, body, rear
        self.sides = np.array(sides, np.int64)
        self.at = np.concatenate([[0], np.cumsum(self.sides**2)])
        self.data = np.empty(self.at[-1], np.float32)
        self.used = [*((group == g).any() for g in range(GROUPS)), True]
        self.every = np.arange(len(group))
        self.rooms = np.empty((bundles(len(faces)), 6), np.float32)
        at = np.arange(0, len(faces), BUNDLE)
        self.throws = np.array([np.logical_or.reduceat(k != 3, at) for k in kinds], np.uint8)
        self.last = self.throws.copy()  # the bundles that were near the light in the last whole picture
        self.deep = [np.empty(((n + BLOCK - 1) // BLOCK) ** 2, np.float32) for n in self.sides]

    def point(self, lights, views):
        """How far a point is moved away from its own surface depends on the grain of the pictures."""
        self.lights, self.views = lights.copy(), views
        texel = 1 / (lights[:, 9] * self.sides)
        self.lights[:, 12] = 1.1 * texel + 0.00005 * self.body
        self.lights[:, 13] = 0.6 * texel + 0.00012 * self.body

    def _picture(self, g, n, m, S, wanted):
        """The depth picture of one light. Its first look is at what was near the light last time, the second at what
        may lie in front of that."""
        near, deep, more = self.data[self.at[g] : self.at[g + 1]], self.deep[g], np.empty(len(self.rooms), np.uint8)
        first = self.last[g]
        if len(wanted):
            k = np.repeat(np.repeat(wanted.reshape(-1, (n + TILE - 1) // TILE), TILE // BLOCK, 0), TILE // BLOCK, 1)
            q = (n + BLOCK - 1) // BLOCK
            deep[:] = np.where(k[:q, :q], 2, -1).ravel()
            in_light(self.rooms, first, m, n, deep, more)
            first = more.copy()
        for flags, fresh in ((first, True), (more, False)):
            if not fresh:
                farthest(near, n, wanted, deep)
                in_light(self.rooms, self.throws[g] & (first ^ 1), m, n, deep, more)
            some = members(flags, len(self.faces))
            start, items = bins(S, self.faces, some, self.kinds[g], 1, False, n, n, wanted)
            fill_depth(S, self.faces, start, items, n, wanted, near, fresh)
        if not len(wanted):
            farthest(near, n, wanted, deep)
            in_light(self.rooms, self.throws[g], m, n, deep, self.last[g])

    def shine(self, P, N, S, out, which=None):
        """Measures all points, or some and then only those tiles of the pictures that they look at. out: one row for
        each of them."""
        rooms(P, P, self.faces, self.rooms)
        for g, n in enumerate(self.sides.tolist()):
            if not self.used[g]:
                continue
            m = (self.views[g] * [[n], [n], [1]]).astype(np.float32)
            wanted = ALL
            if which is not None:
                wanted = np.zeros(((n + TILE - 1) // TILE) ** 2, np.uint8)
                reach = max(0.012, self.rear * 1.05) * self.body * self.lights[g, 9] * n + 4
                reads(which, P, N, self.group, g if g < GROUPS else -9, 3 * self.lights[g, 12], m, n, reach, wanted)
                if not wanted.any():
                    continue
            flatten(P, m, S)
            self._picture(g, n, m, S, wanted)
        measure(
            self.every if which is None else which,
            P,
            N,
            self.group,
            self.soft,
            self.lights,
            self.views,
            self.data,
            self.at,
            self.sides,
            self.body,
            CLOSE,
            WIDE,
            SOME,
            self.rear,
            out,
        )


@njit(parallel=True, cache=True)
def reads(which, P, N, group, g, off, m, side, reach, wanted):
    """Marks the tiles of a light map that these points will look at. g: only points of this group, -9 for all. It does
    not matter that several threads may mark the same tile at once."""
    n = (side + TILE - 1) // TILE
    for w in prange(len(which)):
        v = which[w]
        if g != -9 and group[v] != g:
            continue
        q0, q1, q2 = P[v, 0] + off * N[v, 0], P[v, 1] + off * N[v, 1], P[v, 2] + off * N[v, 2]
        x = m[0, 0] * q0 + m[0, 1] * q1 + m[0, 2] * q2 + m[0, 3]
        y = m[1, 0] * q0 + m[1, 1] * q1 + m[1, 2] * q2 + m[1, 3]
        i0, i1 = max(int(math.floor((x - reach) / TILE)), 0), min(int(math.floor((x + reach) / TILE)), n - 1)
        j0, j1 = max(int(math.floor((y - reach) / TILE)), 0), min(int(math.floor((y + reach) / TILE)), n - 1)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                wanted[j * n + i] = 1


def around(P, faces, ways, side, body, near, far):
    """Depth pictures of a coarse figure along many directions: the nearest and the farthest thing in each."""
    views = np.empty((len(ways), 3, 4))
    low, high = P.min(0), P.max(0)
    middle, radius = (low + high) / 2, steady(float(np.linalg.norm(high - low)) / 2 + 0.03 * body)
    grid = 2 * radius / side
    for k, way in enumerate(ways):
        x = np.cross([0, 1, 0] if abs(way[2]) > 0.99 else [0, 0, 1], way)
        x /= np.linalg.norm(x)
        axes = np.stack([x, np.cross(way, x), way])
        start = np.floor((axes @ middle - radius) / grid) * grid
        views[k] = np.concatenate([axes, -start[:, None]], 1) / (2 * radius)
    silhouettes(P, faces, (views * [[side], [side], [1]]).astype(np.float32), side, near, far)
    texel = 1 / side
    return views, np.full(len(ways), 1.2 * texel), np.full(len(ways), 0.010 * body / (2 * radius))
