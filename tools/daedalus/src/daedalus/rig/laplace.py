"""Harmonic weights on a six-neighbour interior graph. No edges across exterior voxels."""

from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg
from scipy.spatial import KDTree

from .skinning import normalized


def harmonic(inside, seeds, bone_count, *, tolerance=1e-9):
    """seeds is an integer volume, -1 free, otherwise the local bone index."""
    inside = np.asarray(inside, bool)
    seeds = np.asarray(seeds)
    if (
        inside.ndim != 3
        or not inside.any()
        or seeds.shape != inside.shape
        or seeds.dtype.kind != "i"
        or seeds.min() < -1
        or seeds.max() >= bone_count
        or np.any((seeds >= 0) & ~inside)
    ):
        raise ValueError("invalid voxel labels")
    components, n = ndimage.label(inside)
    if len(np.unique(components[seeds >= 0])) != n:
        raise ValueError("every interior component needs a seed")
    ids = np.full(inside.shape, -1, dtype=np.int32)
    ids[inside] = np.arange(inside.sum())
    pairs = []
    for axis in range(3):
        a = np.moveaxis(ids, axis, 0)
        keep = (a[:-1] >= 0) & (a[1:] >= 0)
        pairs.append(np.stack((a[:-1][keep], a[1:][keep])))
    i, j = np.hstack(pairs)
    size = int(inside.sum())
    upper = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(size, size)).tocsr()
    graph = sparse.csgraph.laplacian(upper + upper.T).tocsr()
    labels = seeds[inside]
    fixed, free = np.flatnonzero(labels >= 0), np.flatnonzero(labels < 0)
    solution = np.zeros((size, bone_count))
    solution[fixed, labels[fixed]] = 1
    if len(free):
        system = graph[free][:, free]
        rhs = -graph[free][:, fixed] @ solution[fixed]
        pre = sparse.diags(1 / system.diagonal())
        for k in range(bone_count):
            x, status = cg(system, rhs[:, k], M=pre, rtol=tolerance, atol=0, maxiter=4000)
            if status != 0 or not np.isfinite(x).all():
                raise ValueError(f"harmonic solve failed for seed {k}: {status}")
            solution[free, k] = np.clip(x, 0, 1)
    return normalized(solution)


@cache
def _corner_labels():
    """Six-neighbour components of each of the 256 possible cell occupancy masks."""
    occupancy = (np.arange(256)[:, None] >> np.arange(8)) & 1
    return np.array([ndimage.label(mask.reshape(2, 2, 2))[0].ravel() for mask in occupancy], np.int8)


@dataclass
class Field:
    origin: np.ndarray
    step: float
    inside: np.ndarray
    weights: np.ndarray

    def sample(self, points):
        """Interpolate only the closest connected patch inside each incident cell.

        The two legs may meet at the hip but not in this cell. A component
        label computed for the whole body cannot distinguish that case.
        """
        cells = (np.asarray(points) - self.origin) / self.step
        low = np.floor(cells).astype(int)
        index = np.full(self.inside.shape, -1, np.int32)
        index[self.inside] = np.arange(len(self.weights))
        neighbors = np.empty((len(cells), 8), np.int32)
        coeff = np.empty(neighbors.shape)
        nearest = np.zeros(len(cells), np.int32)
        best = np.full(len(cells), np.inf)
        for k, corner in enumerate(product((0, 1), repeat=3)):
            ijk = low + corner
            at = tuple(np.clip(ijk, 0, np.array(index.shape) - 1).T)
            valid = np.all((ijk >= 0) & (ijk < index.shape), axis=1)
            neighbors[:, k] = np.where(valid, index[at], -1)
            delta = ijk - cells
            coeff[:, k] = np.prod(1 - abs(delta), axis=1)
            dist = np.sum(delta * delta, axis=1)
            closer = (neighbors[:, k] >= 0) & (dist < best)
            best[closer], nearest[closer] = dist[closer], k
        mask = np.packbits(neighbors >= 0, axis=1, bitorder="little")[:, 0]
        labels = _corner_labels()[mask]
        target = labels[np.arange(len(cells)), nearest]
        answer = np.zeros((len(cells), self.weights.shape[1]))
        for k in range(8):
            use = (target > 0) & (labels[:, k] == target)
            answer[use] += coeff[use, k, None] * self.weights[neighbors[use, k]]
        empty = mask == 0
        if empty.any():
            dist, fallback = KDTree(np.argwhere(self.inside), leafsize=16).query(cells[empty])
            if (dist > 2.0).any():
                raise ValueError("vertex outside harmonic field, refine grid or specify a shared height map")
            answer[empty] = self.weights[fallback]
        boundary = answer.sum(1) <= 0
        answer[boundary] = self.weights[neighbors[boundary, nearest[boundary]]]
        return normalized(answer)


def solve(part, segments, step):
    """segments contains (a, b, radius) in metres. Resolve competing seeds by normalised depth."""
    if part.sdf_ref is None or not segments or step <= 0:
        raise ValueError("volume binding needs a solid, positive spacing and seeds")
    lo = part.vertices.min(0) - 2 * step
    shape = np.ceil((part.vertices.max(0) - lo) / step) + 3
    if np.prod(shape) > 4_000_000:
        raise ValueError("harmonic grid too large")
    axes = [lo[i] + step * np.arange(n) for i, n in enumerate(shape.astype(int))]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    inside = part.sdf_ref(grid) < 0
    p = grid[inside]
    lattice = np.argwhere(inside)
    owner = np.full(len(p), -1, int)
    best = np.ones(len(p))
    for k, (a, b, radius) in enumerate(segments):
        if radius <= 0:
            raise ValueError("positive seed radius required")
        d = np.asarray(b) - a
        t = np.clip(((p - a) * d).sum(1) / max(d @ d, 1e-20), 0, 1)
        distance = np.linalg.norm(p - a - t[:, None] * d, axis=1) / radius
        # A large capsule can overlap the other side of an air gap. Stamp
        # only the connected patch attached to the segment's middle.
        candidates = np.flatnonzero(distance < 1)
        if not len(candidates):
            raise ValueError(f"missing seed {k} inside volume")
        local = lattice[candidates]
        local -= local.min(0)
        patch = np.zeros(local.max(0) + 1, bool)
        patch[tuple(local.T)] = True
        components, count = ndimage.label(patch)
        if count > 1:
            anchor = np.argmin(np.sum((p[candidates] - (a + d * 0.5)) ** 2, axis=1))
            labels = components[tuple(local.T)]
            candidates = candidates[labels == labels[anchor]]
        use = candidates[distance[candidates] < best[candidates]]
        owner[use] = k
        best[use] = distance[use]
    if set(range(len(segments))) - set(owner):
        raise ValueError("missing seed inside volume, refine spacing or change seed")
    labels = np.full(inside.shape, -1, int)
    labels[inside] = owner
    return Field(lo, step, inside, harmonic(inside, labels, len(segments)))


def height_weights(rows, keys):
    """Shared cardinal basis for all layers referencing the same ordered row boundaries."""
    keys = np.asarray(keys, float)
    if not len(keys) or not np.isfinite(keys).all() or (np.diff(keys) <= 0).any():
        raise ValueError("layer rows must increase")
    return np.column_stack([np.interp(rows, keys, col) for col in np.eye(len(keys))])
