"""Colour that belongs to the skin itself: warmth beside the hair, and the deepening of hollows.

Paint only what stays when the light moves. Shadows that hair or clothes throw belong to the renderer.
"""

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter

from . import raster
from .curves import F, beside, directions, unit
from .pieces import square


def hidden(points, normals, blockers, ways, *, lift=1.0, px=1.0, reach=1e9):
    """The share of the sky (0..1) that blockers (m,4,3) hide from every point, weighted by how it faces the sky.

    ways are directions towards the sky, see `curves.directions`. Each one is a depth picture of the blockers, so
    thousands of locks cost seconds. lift starts above the surface. reach ignores what is farther away.
    """
    hit, total = np.zeros(len(points)), np.zeros(len(points))
    for d in ways:
        u = unit(np.cross(d, beside(d)))
        w = np.cross(d, u)
        q, z = np.stack([blockers @ u, blockers @ w], axis=-1), (blockers @ d).mean(axis=1)
        p = np.stack([points @ u, points @ w], axis=-1)
        lo = p.min(axis=0) - 3
        size = np.ceil((p.max(axis=0) + 3 - lo) / px).astype(int)
        q = (q - lo) / px
        near = (q.max(axis=1) > 0).all(axis=1) & (q.min(axis=1) < size).all(axis=1)
        picture = raster.nearest_surface(q[near], z[near], (size[1], size[0]))
        i = np.clip(((p - lo) / px).astype(int), 0, size - 1)
        k = np.maximum(normals @ d, 0)
        z0, z1 = points @ d + lift, picture[i[:, 1], i[:, 0]]
        hit += k * ((z1 > z0) & (z1 < z0 + reach))
        total += k
    return hit / np.maximum(total, 1e-6)


def warmth(
    grid, normals, hair, *, inside, ways=None, floor=0.20, gain=1.30, power=1.15, folds=0.22, soft=(1.3, 1.6)
):
    """How far each point of a ring-shaped (rows, columns, 3) skin grid should take the warm tone (0..1).

    Counts the hair above it and, weaker, the folds of the skin itself. inside marks the points to measure. Below
    `floor` nothing happens, or the whole forehead turns pink. folds may be an array.
    """
    ways = directions(72, (0, -0.93, -0.30), 66) if ways is None else ways
    a, own = np.zeros(grid.shape[:2]), np.zeros(grid.shape[:2])
    a[inside] = hidden(grid[inside], normals[inside], hair, ways)
    q = np.concatenate([grid, grid[:, :1]], axis=1)[::2, ::2]
    q = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], axis=2).reshape(-1, 4, 3)
    own[inside] = hidden(grid[inside], normals[inside], q, ways, lift=3.0)
    a, own = (gaussian_filter(z, soft, mode=("nearest", "wrap")) for z in (a, own))
    return 1 - (1 - np.clip((a - floor) * gain, 0, 1) ** power) * (1 - np.clip(own * folds, 0, 1))


def spread(values, shape, ring=True):
    """Values of a (rows, columns) grid as a smooth picture laid out like `pieces.quad_uv`."""
    k = np.concatenate([values, values[:, :1]], axis=1).astype(F) if ring else np.asarray(values, F)
    (h, w), (rows, columns) = shape, k.shape
    x = (np.arange(w) + 0.5) / w * (columns - 1)
    y = (np.arange(h) + 0.5) / h * (rows - 1)
    return np.clip(raster.sample(k, *(a.astype(F) for a in np.meshgrid(x, y)), order=3), 0, 1)


def stain(picture, share, factor, strength=0.66):
    """Pull a picture towards colour * factor. factor = the skin next to hair on the sheet / the plain skin."""
    return picture * (1 - strength * np.asarray(share, F)[..., None] * (1 - np.asarray(factor, F)))


def deepen(colour, amount, rates=(0.30, 1.0, 0.97)):
    """Darker skin keeps its red: every channel fades at its own rate. Grey shadows make skin look dead."""
    return colour * np.exp(-np.clip(amount, 0, 3)[..., None] * np.asarray(rates))


def hollow(points, faces, normals, turns=40):
    """How hollow a surface is at every point, in curvature per pixel. Ridges are negative.

    Use it to redden hollows and lighten ridges such as the collar bones, which flat front light would erase.
    """
    q = square(faces)
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    n = len(points)
    pairs = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    a = sparse.coo_matrix((np.ones(2 * len(e)), pairs), shape=(n, n)).tocsr()
    m = 0.5 * sparse.identity(n) + 0.5 * sparse.diags(1 / np.maximum(np.asarray(a.sum(1)).ravel(), 1)) @ a
    p = points
    for _ in range(turns):
        p = m @ p
    step = np.median(np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1))
    return ((p - points) * normals).sum(1) / (turns * 0.25 * step**2)
