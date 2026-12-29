"""Sample both coarse and locally refined garment contacts after skinning.

Sample raw distances in millimetres. The ordered grid includes every vertex
once, every face centre, then edge and interior samples (shared edges repeat).
The spacing controls sampling resolution, not a bound on continuous penetration.
"""

from dataclasses import dataclass

import numpy as np

from .probes import BoundPart
from .samples import inside_mm


@dataclass(frozen=True)
class Depth:
    raw_mm: float
    coarse_mm: float
    samples: int
    refined: int
    refined_faces: int
    longest_m: float


def _grid(vertices, faces, spacing, *, coarse):
    triangles = vertices[faces]
    d = triangles - triangles[:, [1, 2, 0]]
    longest = np.sqrt(np.square(d).sum(-1).max(1))
    steps = np.maximum(1.0, np.ceil(longest / spacing))
    if not np.isfinite(steps).all() or steps.max() > 4096:
        raise ValueError("subdivision too fine")
    steps = steps.astype(np.int64)
    sizes = (steps + 1) * (steps + 2) // 2 - 3
    first = len(vertices) if coarse else 0
    base = first + len(faces)
    count = base + int(sizes.sum())
    if count > 16_000_000:
        raise ValueError("too many surface samples for one pair")
    cloud = np.empty((count, 3), float)
    owner = np.empty(count, np.intp)
    if coarse:
        cloud[:first] = vertices
        owner[:first] = -1
    cloud[first:base] = triangles.mean(axis=1)
    owner[first:base] = np.arange(len(triangles))
    # Group by subdivision for the calculation. Scatter back in source order.
    cursor = base + sizes.cumsum() - sizes
    for k in np.unique(steps[steps > 1]):
        rows = np.flatnonzero(steps == k)
        u, v = np.triu_indices(k + 1)
        v = v - u
        keep = (u < k) & (v < k) & ((u + v) > 0)
        u, v = u[keep], v[keep]
        block = max(1, 131072 // len(u))
        for low in range(0, len(rows), block):
            ix = rows[low : low + block]
            a, b, c = np.moveaxis(triangles[ix], 1, 0)
            index = cursor[ix, None] + np.arange(len(u))
            owner[index] = ix[:, None]
            cloud[index] = (
                a[:, None] * (k - u - v)[:, None] + b[:, None] * u[:, None] + c[:, None] * v[:, None]
            ) / k
    return cloud, owner, float((longest / steps).max())


class Lattice:
    """Audit one disjoint pair independently of solver contact bars.

    The two-axis test uses oriented shell triangles and cannot certify a
    closed solid from an open mesh. Inputs and spacing use world metres.
    """

    def __init__(self, mesh, garment, shell):
        if set(garment) & set(shell):
            raise ValueError("select two disjoint sides")
        self.outer = BoundPart(mesh, garment)
        self.inner = BoundPart(mesh, shell)

    def sample(self, pose, *, offsets=None, spacing=0.0055, refine=0.001, trigger_mm=0.3):
        """Also refine triangles incident to a vertex exceeding trigger_mm."""
        if not (0 < refine <= spacing < np.inf and 0 <= trigger_mm < np.inf):
            raise ValueError("invalid surface spacing or refinement threshold")
        vertices = self.outer.at(pose, offsets=offsets)
        shell = self.inner.at(pose, offsets=offsets)[self.inner.faces]
        faces = self.outer.faces
        points, owner, edge = _grid(vertices, faces, spacing, coarse=True)
        values = inside_mm(points, shell)
        original = float(values.max())
        marked = values > trigger_mm
        selected = marked[: len(vertices)][faces].any(axis=1)
        labels = owner[marked]
        selected[labels[labels >= 0]] = True
        count = len(points)
        del points, owner
        if not selected.any():
            return Depth(original, original, count, 0, 0, edge)
        extra, _, _ = _grid(vertices, faces[selected], refine, coarse=False)
        best = max(original, float(inside_mm(extra, shell).max()))
        return Depth(best, original, count, len(extra), int(selected.sum()), edge)
