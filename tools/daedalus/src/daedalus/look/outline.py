"""Variable-width inverted hulls in the viewer, plus optional ink tubes for exposed cloth edges."""

import numpy as np

from ..geometry.loft import surface
from ..geometry.mesh import unit


def rim_tube(name, ring, radius, material, *, sides=6):
    """Close a tube round a sampled simple boundary. The ring omits the duplicate final point."""
    p = np.asarray(ring, float)
    if len(p) < 3 or radius <= 0 or sides < 3:
        raise ValueError("invalid outline tube")
    tangent = unit(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0))
    # A single best-fit plane provides a stable frame around a curved hem.
    axis = unit(np.cross(p - p.mean(0), np.roll(p, -1, axis=0) - p.mean(0)).sum(0))
    outward = unit(np.cross(tangent, axis))
    if (np.linalg.norm(outward, axis=1) < 0.9).any():
        raise ValueError("ambiguous rim, split the loop at its fold")
    right = unit(np.cross(outward, tangent))
    theta = np.linspace(-np.pi, np.pi, sides + 1)[None, :, None]
    points = p[:, None, :] + radius * (np.cos(theta) * outward[:, None, :] + np.sin(theta) * right[:, None, :])
    tube = surface(name, np.concatenate((points, points[:1])), line=0)
    tube.seam[-sides - 1 :] = tube.seam[: sides + 1]
    tube.material = material
    return tube
