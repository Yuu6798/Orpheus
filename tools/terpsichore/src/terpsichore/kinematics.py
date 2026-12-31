"""Vectorized swing/twist and fixed-length inverse kinematics."""

from graphlib import TopologicalSorter
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import convolve1d, gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation

from .contract import MOTION_LIMITS
from .motion import mv

X, Y, Z = np.eye(3)
IK_MARGIN = 0.00042


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-9)


def dot(x, y):
    return np.sum(x * y, axis=-1)


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return (3.0 - 2.0 * t) * t**2


def window(frames, keys):
    a, b, c, d = keys
    if not 0 <= a < b <= c < d:
        raise ValueError("an envelope needs four ordered frames (in, hold, release, out)")
    return ease((frames - a) / (b - a)) * (1 - ease((frames - c) / (d - c)))


def blur(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def turn(axis, degrees):
    return Rotation.from_rotvec(axis * np.deg2rad(degrees)[..., None]).as_matrix()


def swing(a, b):
    cross = np.cross(a, b)
    cosine = dot(a, b)
    # A straight reversal has no preferred axis. Choose one perpendicular to the input.
    antiparallel = (norm(cross) < 1e-9) & (cosine < 0)
    axis = unit(cross)
    if np.any(antiparallel):
        other = np.eye(3)[np.argmin(abs(a), axis=-1)]
        axis = np.where(antiparallel[..., None], unit(np.cross(a, other)), axis)
    return Rotation.from_rotvec(axis * np.arctan2(norm(cross), cosine)[..., None]).as_matrix()


def fraction(q, amount):
    return Rotation.from_rotvec(Rotation.from_matrix(q).as_rotvec() * np.asarray(amount)[..., None]).as_matrix()


def blend(a, b, amount):
    return fraction(b @ a.swapaxes(-1, -2), amount) @ a


def smooth_rotation(q, sigma):
    u, _, v = np.linalg.svd(blur(q, sigma))
    u[:, :, -1] *= np.where(np.linalg.det(u @ v) < 0, -1.0, 1.0)[:, None]
    return u @ v


def smooth_upper_bound(values, kernel, mode):
    """Each minimum contributing at i includes values[i], so the mean cannot exceed it."""
    lower = minimum_filter1d(values, size=len(kernel), mode=mode)
    return convolve1d(lower, kernel, mode=mode)


def two_link(start, target, upper, lower, pole, margin=IK_MARGIN):
    """Clamp unreachable goals, bend in the given pole plane, never stretch a segment."""
    if min(upper, lower) < 0.003 or max(upper, lower) > 3:
        raise ValueError("limb length outside usable range, check bind pose units")
    delta = target - start
    aim = unit(delta)
    aim = np.where((norm(delta) < 1e-9)[:, None], -Z, aim)
    d = norm(delta).clip(abs(lower - upper) + 0.002, upper + lower - margin)
    along = (upper**2 - lower**2 + d * d) / (2 * d)
    bend = pole - aim * dot(aim, pole)[:, None]
    bad = norm(bend) < 1e-9
    if bad.any():
        helper = np.eye(3)[np.argmin(abs(aim[bad]), axis=1)]
        bend[bad] = np.cross(aim[bad], helper)
    off = np.sqrt(np.maximum(1.0e-9, upper**2 - along**2))
    mid = start + aim * along[:, None] + unit(bend) * off[:, None]
    return mid, start + d[:, None] * aim


def leg(start, old_ankle, thigh, shin, target, upper, lower):
    direction = unit(target - start)
    plane = mv(swing(unit(old_ankle - start), direction), thigh[:, :, 0])
    knee, ankle = two_link(start, target, upper, lower, np.cross(direction, plane))
    q1 = swing(-thigh[:, :, 2], unit(knee - start)) @ thigh
    q2 = swing(-shin[:, :, 2], unit(ankle - knee)) @ shin
    return knee, ankle, q1, q2


def hinged(thigh, start, knee, end, pole):
    """Turn a thigh about its own length until its knee is a hinge across the plane the leg bends in.

    The knee and the ankle stay where they are. Only the thigh's own rotation changes.
    """
    v = unit(knee - start)
    n = np.cross(pole, unit(end - start))
    n = unit(n - v * dot(n, v)[:, None])
    x = thigh[:, :, 0]
    return turn(v, np.rad2deg(np.arctan2(dot(np.cross(x, n), v), dot(x, n)))) @ thigh


def _motion_inputs(matrices, rest, parent):
    mat, rest, parent = map(np.asarray, (matrices, rest, parent))
    if (
        mat.ndim != 4 or mat.shape[2:] != (4, 4) or not mat.size
        or rest.shape != (mat.shape[1], 3) or parent.shape != (mat.shape[1],)
    ):
        raise ValueError("expected nonempty matrices [T, J, 4, 4], rest [J, 3], parent [J]")
    if parent.dtype.kind not in "iu" or np.any(parent >= len(parent)) or np.any(parent < -1):
        raise ValueError("parent indices must be integers in [-1, J)")
    # A bind may list a child before its parent. TopologicalSorter rejects cycles before any indexing.
    par = parent.astype(np.int64, copy=False)
    order = tuple(TopologicalSorter({j: () if p < 0 else (p,) for j, p in enumerate(par.tolist())}).static_order())
    if any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (mat, rest)):
        raise ValueError("expected finite numerical matrices and rest points")
    mat = mat.astype(np.float64, copy=False)
    world = mat[..., :3, :3]
    if (
        not np.allclose(mat[..., 3, :], [0, 0, 0, 1], rtol=0, atol=1e-6)
        or not np.allclose(world.swapaxes(-2, -1) @ world, np.eye(3), rtol=0, atol=1e-5)
        or np.any(np.linalg.det(world) < 0)
    ):
        raise ValueError("expected rigid skinning transforms")
    return mat, rest.astype(np.float64, copy=False), par, order


def _local_rotations(world, parent):
    local = world.copy()
    child = parent >= 0
    local[..., child, :, :] = world[..., parent[child], :, :].swapaxes(-2, -1) @ world[..., child, :, :]
    return local


def motion_peaks(matrices, points, parent, fps):
    """Measure the actual returned poses with the same local-angle and unit-mass formulas as Daedalus."""
    if len(matrices) < 2:
        return 0.0, 0.0
    local = _local_rotations(matrices[..., :3, :3], parent)
    cosine = (np.einsum("tnij,tnij->tn", local[:-1], local[1:]) - 1.0) * 0.5
    peak = np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).max() * fps
    velocity = np.diff(points, axis=0) * fps
    energy = 0.5 * np.sum(velocity * velocity, axis=2).mean(1).max()
    if not np.isfinite([peak, energy]).all():
        raise ValueError("non-finite motion after projection")
    return float(peak), float(energy)


def _forward_pose(local, offsets, parent, order):
    world = np.empty_like(local)
    points = np.empty_like(offsets)
    for j in order:
        p = parent[j]
        if p < 0:
            world[j], points[j] = local[j], offsets[j]
        else:
            world[j] = world[p] @ local[j]
            points[j] = points[p] + world[p] @ offsets[j]
    return world, points


def _bounded_pose(previous, target, start, parent, order, max_rad, max_step):
    """Interpolate from the last *accepted* local pose, then bound the FK displacement."""
    before, origins = previous
    local, offsets = target
    vectors = Rotation.from_matrix(before.swapaxes(-2, -1) @ local).as_rotvec()
    angles = np.linalg.norm(vectors, axis=-1)
    over = angles > max_rad
    vectors[over] *= (max_rad / angles[over])[:, None]

    def trial(alpha):
        rotations = before @ Rotation.from_rotvec(vectors * alpha).as_matrix()
        translations = origins + alpha * (offsets - origins)
        world, points = _forward_pose(rotations, translations, parent, order)
        step = float(np.linalg.norm(points - start))
        return step, ((rotations, translations), world, points)

    step, pose = trial(1.0)
    if step <= max_step:
        return pose

    # sqrt(E_limit/E) is exact for translation. With rotation, the end effector
    # follows an arc. Keep a feasible lower endpoint even for a non-monotone path.
    alpha = max_step / step
    step, pose = trial(alpha)
    if step <= max_step:
        return pose
    low, high = 0.0, alpha
    best = None
    for _ in range(18):
        mid = (low + high) * 0.5
        step, pose = trial(mid)
        if step <= max_step:
            low, best = mid, pose
        else:
            high = mid
    return best


def _joint_positions(mat, rest):
    return np.einsum("tnij,nj->tni", mat[..., :3, :3], rest) + mat[..., :3, 3]


def _project_intervals(mat, rest, parent, order, max_rad, max_step):
    child = parent >= 0
    ancestors = parent[child]
    out = mat.copy()
    points = _joint_positions(mat, rest)
    clamped = 0
    previous = None
    for t, sample in enumerate(mat):
        world = sample[:, :3, :3]
        local = _local_rotations(world, parent)
        offsets = points[t].copy()
        offsets[child] = np.einsum("nji,nj->ni", world[ancestors], points[t, child] - points[t, ancestors])
        target = (local, offsets)
        if previous is None:
            previous = target
            continue
        # Most ordinary steps need no interpolation. Keep their original values exactly.
        cosine = (np.einsum("nij,nij->n", previous[0], local) - 1.0) * 0.5
        if (np.arccos(np.clip(cosine.min(), -1, 1)) <= max_rad
                and np.linalg.norm(points[t] - points[t - 1]) <= max_step):
            previous = target
            continue
        pose = _bounded_pose(previous, target, points[t - 1], parent, order, max_rad, max_step)
        clamped += 1
        if pose is None:
            # The step is below numerical resolution. Holding the previous pose is always feasible.
            out[t], points[t] = out[t - 1], points[t - 1]
            continue
        previous, projected, points[t] = pose
        out[t, :, :3, :3] = projected
        out[t, :, :3, 3] = points[t] - np.einsum("nij,nj->ni", projected, rest)
    return out, clamped


def project_motion_limits(
    matrices: ArrayLike,
    rest: ArrayLike,
    parent: ArrayLike,
    fps: float,
    *,
    max_deg_s: float = MOTION_LIMITS["max_deg_s"],
    max_energy: float = MOTION_LIMITS["max_energy"],
    safety: float = MOTION_LIMITS["safety"],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Clamp local SO(3) speeds (deg/s) and mean specific joint energy (J/kg) without changing frame times."""
    for value in (fps, max_deg_s, max_energy, safety):
        if not isinstance(value, Real) or isinstance(value, bool) or not 0 < value <= np.finfo(float).max:
            raise ValueError("fps and motion limits must be finite positive numbers")
    if not 0.1 <= safety <= 1.0:
        raise ValueError("safety must be in [0.1, 1]")
    fps = float(fps)
    mat, rest, parent, order = _motion_inputs(matrices, rest, parent)
    # Daedalus compares unrounded values. At safety=1, reconstruction or
    # arccos can land just over a limit. Retry from the original poses only.
    margins = (safety, 0.999999) if safety > 0.999999 else (safety,)
    for margin in margins:
        max_rad = np.deg2rad(margin * max_deg_s / fps)
        # E = fps² * ||P(t+1) - P(t)||² / (2 * number of joints).
        max_step = np.sqrt(2 * len(parent) * margin * max_energy) / fps
        out, clamped = _project_intervals(mat, rest, parent, order, max_rad, max_step)
        points = _joint_positions(out, rest)
        peak, energy = motion_peaks(out, points, parent, fps)
        if peak <= max_deg_s and energy <= max_energy:
            break
    else:
        raise ValueError("motion_limits exceeded at float64 precision, lower safety or relax the limits")
    return out, points, {
        "clamped_intervals": clamped,
        "peak_deg_s": round(peak, 4),
        "limit_deg_s": float(max_deg_s),
        "max_mean_energy_j_kg": round(energy, 4),
        "limit_j_kg": float(max_energy),
    }
