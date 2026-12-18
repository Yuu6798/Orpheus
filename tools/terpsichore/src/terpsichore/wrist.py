"""Optional wrist placement on rigs with different proportions."""

import numpy as np

from .kinematics import dot, norm, unit
from .temporal import columns, optimize


def sightline(goal, camera):
    origin = np.array([0.0, -camera.distance, camera.height])
    return origin, unit(goal - origin)


def align(shoulder, original, lengths, goal, fps, *, camera=None, loop=False):
    """Fit two directions per arm. Only the angular corrections are regularized in time."""
    if min(lengths) < 1e-8:
        raise ValueError("wrist alignment requires nonzero arm lengths")
    # Include the other side of a loop in the temporal neighborhood of the seam.
    pad = max(2, round(0.25 * fps)) if loop else 0
    indices = np.arange(-pad, len(goal) + pad) % len(goal)
    first = np.stack(original, axis=1)[indices]
    shoulder, goal = shoulder[indices], goal[indices]
    hinge = np.cross(first[:, 0], first[:, 1])
    normal, margin = unit(hinge), np.minimum(norm(hinge), 0.05)
    if camera is not None:
        _, ray = sightline(goal, camera)

    def rotated(x):
        # A bounded tangent displacement keeps each swing below 45 degrees.
        d = x.reshape(first.shape)
        tangent = d - dot(first, d)[..., None] * first
        return unit(first + tangent / np.sqrt(1 + dot(tangent, tangent))[..., None])

    def terms(x):
        upper, lower = rotated(x).transpose(1, 0, 2)
        error = shoulder + lengths[0] * upper + lengths[1] * lower - goal
        # In camera mode allow more error along the sightline (40 vs 9 mm).
        if camera is not None:
            error = error - (1 - 0.009 / 0.040) * dot(error, ray)[:, None] * ray
        reverse = np.minimum(0.0, dot(np.cross(upper, lower), normal) - margin)
        local = columns(error / 0.009, x / 0.32, reverse / 0.015)
        step = 60 / fps
        return local, x / (0.045 * step), x / (0.008 * step**2)

    solution, _ = optimize(np.zeros((len(goal), 6)), terms, 12, np.full(6, 0.25))
    return rotated(solution)[pad : len(goal) - pad].transpose(1, 0, 2)


def distances(points, goal, shoulder, reach, camera):
    """Report the final wrist gap from the actor, including any manual edits."""
    mm = norm(points - goal) * 1000
    result = {
        "median_mm": float(np.median(mm)),
        "max_mm": float(mm.max()),
        "max_mm_frame": int(mm.argmax()) + 1,
        "beyond_reach_frames": int(np.count_nonzero(norm(shoulder - goal) > reach + 1e-6)),
    }
    if camera is not None:
        px = norm(camera.project(points) - camera.project(goal))
        # Even an exactly straight arm cannot reach a ray outside its sphere.
        origin, ray = sightline(goal, camera)
        nearest = origin + np.maximum(dot(shoulder - origin, ray), 0)[:, None] * ray
        result.update(
            median_px=float(np.median(px)),
            max_px=float(px.max()),
            max_px_frame=int(px.argmax()) + 1,
            beyond_ray_reach_frames=int(np.count_nonzero(norm(shoulder - nearest) > reach + 1e-6)),
        )
    return result
