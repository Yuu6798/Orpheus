"""Bound local joint rotations and the equal-mass joint energy of a skinning track."""

import math
from graphlib import TopologicalSorter
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_MAX_DEG_S = 2160.0
DEFAULT_MAX_ENERGY = 50.0
DEFAULT_SAFETY = 0.995


def _positive(value, name):
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if math.isfinite(number) and number > 0:
            return number
    raise ValueError(f"{name} must be a positive finite number")


def parse_motion_limits(config=None, *, max_deg_s=None, max_energy=None):
    """Omission leaves motion alone. False is an explicit opt-out, even for the CLI."""
    if config is False:
        if max_deg_s is not None or max_energy is not None:
            raise ValueError("motion_limits cannot be both disabled and overridden")
        return None
    if config is None and max_deg_s is None and max_energy is None:
        return None
    values = dict(max_deg_s=DEFAULT_MAX_DEG_S, max_energy=DEFAULT_MAX_ENERGY, safety=DEFAULT_SAFETY)
    if isinstance(config, dict):
        for key, value in config.items():
            if key not in values:
                raise ValueError(f"unknown motion_limits field: {key}")
            values[key] = _positive(value, f"motion_limits.{key}")
    elif config is not None and config is not True:
        raise ValueError("motion_limits must be a boolean or an object")
    if max_deg_s is not None:
        values["max_deg_s"] = _positive(max_deg_s, "motion_limits.max_deg_s")
    if max_energy is not None:
        values["max_energy"] = _positive(max_energy, "motion_limits.max_energy")
    if not 0.1 <= values["safety"] <= 1.0:
        raise ValueError("motion_limits.safety must be in [0.1, 1]")
    return values


def _rate(fps):
    if isinstance(fps, (list, tuple, np.ndarray)):
        if np.shape(fps) != (2,):
            raise ValueError("expected fps or [numerator, denominator]")
        fps = _positive(fps[0], "fps numerator") / _positive(fps[1], "fps denominator")
    return _positive(fps, "fps")


def _local_rotations(world, parent):
    local = world.copy()
    child = parent >= 0
    local[..., child, :, :] = world[..., parent[child], :, :].swapaxes(-2, -1) @ world[..., child, :, :]
    return local


def joint_positions(matrices, rest):
    return np.einsum("tnij,nj->tni", matrices[..., :3, :3], rest) + matrices[..., :3, 3]


def motion_peaks(matrices, points, parent, fps):
    """Measure the exact two quantities used by preflight_surface.motion_limits."""
    rate = _rate(fps)
    if len(matrices) < 2:
        return 0.0, 0.0
    local = _local_rotations(matrices[..., :3, :3], np.asarray(parent))
    cosine = (np.einsum("tnij,tnij->tn", local[:-1], local[1:]) - 1.0) * 0.5
    peak = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))).max() * rate
    velocity = np.diff(points, axis=0) * rate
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


def _offset_path(before, target, parent):
    """Interpolate roots in space. Follow an arc for a turning link so a chord cannot shorten it."""
    a, b = (np.linalg.norm(v, axis=1) for v in (before, target))
    links = (parent >= 0) & (a > 0) & (b > 0)
    x, y = before[links] / a[links, None], target[links] / b[links, None]
    axis = np.cross(x, y)
    sine = np.linalg.norm(axis, axis=1)
    cosine = np.einsum("ij,ij->i", x, y)
    opposite = (sine < 1e-12) & (cosine < 0)
    if opposite.any():
        # At a half-turn either arc is valid. Pick a stable perpendicular deterministically.
        v = x[opposite]
        axis[opposite] = np.cross(v, np.eye(3)[np.abs(v).argmin(axis=1)])
    length = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, cosine)
    arc = axis * np.divide(angle, length, out=np.zeros_like(angle), where=length > 0)[:, None]

    def at(alpha):
        offsets = before + alpha * (target - before)
        if len(x):
            radii = a[links] + alpha * (b[links] - a[links])
            offsets[links] = Rotation.from_rotvec(arc * alpha).apply(x) * radii[:, None]
        return offsets

    return at


def _bounded_pose(previous, target, start, parent, order, max_rad, max_step):
    before, origins = previous
    local, offsets = target
    vectors = Rotation.from_matrix(before.swapaxes(-2, -1) @ local).as_rotvec()
    angles = np.linalg.norm(vectors, axis=-1)
    over = angles > max_rad
    vectors[over] *= (max_rad / angles[over])[:, None]
    path = _offset_path(origins, offsets, parent)

    def trial(alpha):
        rotations = before @ Rotation.from_rotvec(vectors * alpha).as_matrix()
        translations = offsets if alpha == 1.0 else path(alpha)
        world, points = _forward_pose(rotations, translations, parent, order)
        return np.linalg.norm(points - start), ((rotations, translations), world, points)

    step, pose = trial(1.0)
    if step <= max_step:
        return pose
    low, high, best = 0.0, 1.0, None
    for _ in range(18):
        mid = (low + high) * 0.5
        step, pose = trial(mid)
        if step <= max_step:
            low, best = mid, pose
        else:
            high = mid
    return best


def _project_intervals(mat, rest, parent, order, angular, distance, margin):
    child = parent >= 0
    ancestors = parent[child]
    out = mat.copy()
    points = joint_positions(mat, rest)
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
        # Use the actual limits for deciding what to keep. Only corrected intervals need headroom.
        cosine = (np.einsum("nij,nij->n", previous[0], local) - 1.0) * 0.5
        if (
            np.arccos(np.clip(cosine.min(), -1.0, 1.0)) <= angular
            and np.linalg.norm(points[t] - points[t - 1]) <= distance
        ):
            previous = target
            continue
        pose = _bounded_pose(
            previous, target, points[t - 1], parent, order, angular * margin, distance * math.sqrt(margin)
        )
        clamped += 1
        if pose is None:
            out[t], points[t] = out[t - 1], points[t - 1]
            continue
        previous, projected, points[t] = pose
        out[t, :, :3, :3] = projected
        out[t, :, :3, 3] = points[t] - np.einsum("nij,nj->ni", projected, rest)
    return out, clamped


def _hierarchy(mat, rest, parent):
    if (
        mat.ndim != 4
        or mat.shape[2:] != (4, 4)
        or not mat.shape[0]
        or not mat.shape[1]
        or rest.shape != (mat.shape[1], 3)
        or parent.shape != (mat.shape[1],)
        or parent.dtype.kind not in "iu"
    ):
        raise ValueError("expected nonempty matrices [T, J, 4, 4], rest [J, 3], integer parent [J]")
    if (
        np.any(parent < -1)
        or np.any(parent >= len(parent))
        or not (np.isfinite(mat).all() and np.isfinite(rest).all())
    ):
        raise ValueError("invalid skeleton hierarchy or non-finite transforms")
    world = mat[..., :3, :3]
    if (
        not np.allclose(mat[..., 3, :], [0, 0, 0, 1], rtol=0, atol=1e-6)
        or not np.allclose(world.swapaxes(-2, -1) @ world, np.eye(3), rtol=0, atol=1e-5)
        or np.any(np.linalg.det(world) <= 0)
    ):
        raise ValueError("expected rigid skinning transforms")
    tree = {j: () if p < 0 else (p,) for j, p in enumerate(parent.tolist())}
    return tuple(TopologicalSorter(tree).static_order())


def project_motion_limits(
    matrices,
    rest,
    parent,
    fps,
    *,
    max_deg_s=DEFAULT_MAX_DEG_S,
    max_energy=DEFAULT_MAX_ENERGY,
    safety=DEFAULT_SAFETY,
):
    """Bound the next local pose relative to the last accepted one. Never mutate the input."""
    limits = parse_motion_limits(dict(max_deg_s=max_deg_s, max_energy=max_energy, safety=safety))
    assert limits is not None
    rate = _rate(fps)
    mat, rest, parent = np.asarray(matrices, np.float64), np.asarray(rest, np.float64), np.asarray(parent)
    order = _hierarchy(mat, rest, parent)
    points = joint_positions(mat, rest)
    raw_peak, raw_energy = motion_peaks(mat, points, parent, rate)
    peak, energy = raw_peak, raw_energy
    clamped = 0
    if raw_peak <= limits["max_deg_s"] and raw_energy <= limits["max_energy"]:
        out = np.asarray(matrices).copy()
    else:
        angular = np.deg2rad(limits["max_deg_s"] / rate)
        distance = math.sqrt(2.0 * len(parent) * limits["max_energy"]) / rate
        for margin in (limits["safety"], 0.999999):
            out, clamped = _project_intervals(mat, rest, parent, order, angular, distance, margin)
            points = joint_positions(out, rest)
            peak, energy = motion_peaks(out, points, parent, rate)
            if peak <= limits["max_deg_s"] and energy <= limits["max_energy"]:
                break
        else:
            raise ValueError("motion_limits exceeded at float64 precision")
    return (
        out,
        points,
        dict(
            clamped_intervals=clamped,
            raw_peak_deg_s=raw_peak,
            peak_deg_s=peak,
            limit_deg_s=limits["max_deg_s"],
            raw_max_mean_energy_j_kg=raw_energy,
            max_mean_energy_j_kg=energy,
            limit_j_kg=limits["max_energy"],
        ),
    )
