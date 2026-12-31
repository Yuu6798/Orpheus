"""Vectorized swing/twist and fixed-length inverse kinematics."""

import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation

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


def _topological_order(parent: np.ndarray) -> list[int]:
    n = len(parent)
    visited = [False] * n
    order: list[int] = []

    def visit(idx: int) -> None:
        if visited[idx]:
            return
        p = int(parent[idx])
        if p >= 0:
            visit(p)
        visited[idx] = True
        order.append(idx)

    for j in range(n):
        visit(j)
    return order


def project_motion_limits(
    matrices: np.ndarray,
    rest: np.ndarray,
    parent: np.ndarray,
    fps: float,
    *,
    max_deg_s: float = 2160.0,
    max_energy: float = 50.0,
    safety: float = 0.98,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Project skinning matrices [T, J, 4, 4] onto SO(3) angular-rate and kinetic-energy bounds.

    Matches Daedalus ``preflight_surface.motion_limits`` kinematics identically:
    - Local joint rotation speed <= ``safety * max_deg_s`` (deg/s)
    - Mean specific joint kinetic energy <= ``safety * max_energy`` (J/kg)
    """
    if fps <= 0 or max_deg_s <= 0 or max_energy <= 0 or not (0.1 <= safety <= 1.0):
        raise ValueError("fps, max_deg_s, max_energy and safety must be positive")
    mat = np.asarray(matrices, dtype=np.float64)
    rest_pos = np.asarray(rest, dtype=np.float64)
    par = np.asarray(parent, dtype=np.int64)
    t_count, j_count = mat.shape[:2]
    if mat.shape != (t_count, j_count, 4, 4) or rest_pos.shape != (j_count, 3) or par.shape != (j_count,):
        raise ValueError("expected matrices [T, J, 4, 4], rest [J, 3], parent [J]")

    world = mat[:, :, :3, :3].copy()
    pts = np.einsum("tnij,nj->tni", world, rest_pos) + mat[:, :, :3, 3]
    if t_count < 2:
        return mat.copy(), pts, {"clamped_intervals": 0, "peak_deg_s": 0.0, "max_mean_energy_j_kg": 0.0}

    children = par >= 0
    local = world.copy()
    local[:, children] = world[:, par[children]].swapaxes(-2, -1) @ world[:, children]

    # Parent-local bone offsets preserve exact IK joint positions and pelvis trajectory when unclamped
    offsets = pts.copy()
    offsets[:, children] = np.einsum(
        "tnji,tnj->tni",
        world[:, par[children]],
        pts[:, children] - pts[:, par[children]],
    )

    topo = _topological_order(par)
    max_rad = np.deg2rad(safety * max_deg_s / float(fps))
    target_energy = safety * max_energy

    hat_world = np.empty_like(world)
    hat_local = np.empty_like(local)
    hat_offsets = np.empty_like(offsets)
    hat_pts = np.empty_like(pts)

    hat_world[0] = world[0]
    hat_local[0] = local[0]
    hat_offsets[0] = offsets[0]
    hat_pts[0] = pts[0]

    def fk_step(loc_frame: np.ndarray, off_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_out = np.empty((j_count, 3, 3), dtype=np.float64)
        p_out = np.empty((j_count, 3), dtype=np.float64)
        for j in topo:
            p_idx = int(par[j])
            if p_idx < 0:
                w_out[j] = loc_frame[j]
                p_out[j] = off_frame[j]
            else:
                w_out[j] = w_out[p_idx] @ loc_frame[j]
                p_out[j] = p_out[p_idx] + w_out[p_idx] @ off_frame[j]
        return w_out, p_out

    clamped_intervals = 0
    for t in range(t_count - 1):
        rel = hat_local[t].swapaxes(-2, -1) @ local[t + 1]
        rotvec = Rotation.from_matrix(rel).as_rotvec()
        angles = np.linalg.norm(rotvec, axis=-1)
        over_ang = angles > max_rad
        did_clamp = bool(np.any(over_ang))
        if did_clamp:
            scale = np.where(over_ang, max_rad / np.maximum(angles, 1e-12), 1.0)
            rotvec = rotvec * scale[:, None]
        cand_local = hat_local[t] @ Rotation.from_rotvec(rotvec).as_matrix()
        cand_off = offsets[t + 1].copy()
        cand_w, cand_p = fk_step(cand_local, cand_off)

        vel = (cand_p - hat_pts[t]) * float(fps)
        energy = float(0.5 * np.sum(vel * vel, axis=-1).mean())
        if energy > target_energy:
            did_clamp = True
            alpha = float(np.sqrt(target_energy / energy))
            for _ in range(8):
                step_loc = hat_local[t] @ Rotation.from_rotvec(rotvec * alpha).as_matrix()
                step_off = hat_offsets[t] + alpha * (offsets[t + 1] - hat_offsets[t])
                cand_w, cand_p = fk_step(step_loc, step_off)
                vel = (cand_p - hat_pts[t]) * float(fps)
                energy = float(0.5 * np.sum(vel * vel, axis=-1).mean())
                if energy <= target_energy:
                    cand_local, cand_off = step_loc, step_off
                    break
                alpha *= float(np.sqrt(target_energy / max(energy, 1e-12))) * 0.99
            else:
                cand_local, cand_off = step_loc, step_off

        if did_clamp:
            clamped_intervals += 1
        hat_local[t + 1] = cand_local
        hat_offsets[t + 1] = cand_off
        hat_world[t + 1] = cand_w
        hat_pts[t + 1] = cand_p

    out_mat = np.broadcast_to(np.eye(4, dtype=np.float64), (t_count, j_count, 4, 4)).copy()
    out_mat[:, :, :3, :3] = hat_world
    out_mat[:, :, :3, 3] = hat_pts - np.einsum("tnij,nj->tni", hat_world, rest_pos)

    cos = (np.einsum("tnij,tnij->tn", hat_local[:-1], hat_local[1:]) - 1.0) * 0.5
    peak_deg_s = float((np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))) * float(fps)).max())
    final_vel = np.diff(hat_pts, axis=0) * float(fps)
    max_e = float((0.5 * np.sum(final_vel * final_vel, axis=2).mean(1)).max())

    return out_mat, hat_pts, {
        "clamped_intervals": clamped_intervals,
        "peak_deg_s": round(peak_deg_s, 4),
        "limit_deg_s": float(max_deg_s),
        "max_mean_energy_j_kg": round(max_e, 4),
        "limit_j_kg": float(max_energy),
    }
