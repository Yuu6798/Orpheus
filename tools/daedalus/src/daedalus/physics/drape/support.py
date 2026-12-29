"""Plant a loaded toe patch while the hips turn. Metres, world Z up, rotations in degrees."""

import numpy as np

from ...rig import quaternion as Q

UP = np.array([0.0, 0.0, 1.0])
LEFT = np.array([1.0, 0.0, 0.0])


def _direction(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError("degenerate bind direction")
    return v / length


def _numbers(value, shape):
    data = np.asarray(value, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"expected finite numbers of shape {shape}")
    return data


def _leg(rest, hip_shift, rotation, ankle, pole, twist, sign, yaw, roll, pitch, toe, axis):
    pelvis, thigh, shin, foot, _ = rest
    leg_axis = _direction(foot - thigh)
    hinge = _direction(axis - leg_axis * (axis @ leg_axis))
    base = pelvis + hip_shift + Q.rotate(rotation, thigh - pelvis)
    ray = Q.rotate(Q.back(rotation), foot + ankle - base)
    length = np.linalg.norm(ray, axis=-1)
    if np.any(length < 1e-9):
        raise ValueError("ankle coincides with hip")

    def reach(angle):
        return (shin - thigh) + Q.rotate(Q.about(hinge, angle), foot - shin)

    lo, hi = np.full(len(ray), -6.0), np.full(len(ray), 155.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        far = np.linalg.norm(reach(mid), axis=-1) > length
        lo, hi = np.where(far, mid, lo), np.where(far, hi, mid)
    angle = (lo + hi) / 2
    v = reach(angle)
    err = length - np.linalg.norm(v, axis=-1)
    if np.max(np.abs(err)) > 1.0e-6:
        raise ValueError("pivot outside leg reach")
    align = Q.arc(v, ray)
    aim = ray / length[:, None]
    current = Q.rotate(align, pole)
    preferred = Q.rotate(Q.back(rotation), Q.rotate(Q.about(UP, sign * twist + 0.7 * yaw * sign), pole))
    a = current - aim * (current * aim).sum(-1, keepdims=True)
    b = preferred - aim * (preferred * aim).sum(-1, keepdims=True)
    if np.any(np.linalg.norm(a, axis=1) < 1e-9) or np.any(np.linalg.norm(b, axis=1) < 1e-9):
        raise ValueError("no stable knee pole")
    correction = np.degrees(np.arctan2((np.cross(a, b) * aim).sum(-1), (a * b).sum(-1)))
    hip = Q.multiply(Q.about(aim, correction), align)
    knee = Q.about(hinge, angle)
    world = Q.multiply(Q.multiply(rotation, hip), knee)
    across = _direction(axis)
    shoe = Q.multiply(Q.about(UP, sign * yaw), Q.multiply(Q.about(across, pitch), Q.about(pole, sign * roll)))
    return np.stack((hip, knee, Q.multiply(Q.back(world), shoe), Q.about(across, -toe)), axis=1), err


def turn_patch(
    local,
    rest,
    sole,
    toe_share,
    *,
    side,
    spin,
    pivot,
    offset,
    hip,
    yaw,
    knee,
    ankle,
    envelope,
    heel_deg=16.0,
    toe_deg=28.0,
    bank_deg=4.0,
    floor_band_m=0.0005,
    load_band_m=0.004,
):
    """Correct one leg. Inputs are local XYZW keys for thigh, shin, foot, toe.

    Rest points start at the pelvis. The sole includes the heel and uses one row per
    distinct skin sample. Supply the pelvis XYZ offset and yaw/pitch/roll around Z/X/Y
    in the pre-spin frame. The patch is selected before the first active exposure.
    """
    count = len(local)
    result = _numbers(local, (count, 4, 4)).copy()
    if np.max(abs(np.linalg.norm(result, axis=2) - 1), initial=0.0) > 1e-6:
        raise ValueError("expected unit leg rotations")
    rest = _numbers(rest, (5, 3))
    vertices = _numbers(sole, (len(sole), 3))
    mix = _numbers(toe_share, (len(sole),))
    if not len(vertices) or (mix < 0).any() or (mix > 1).any():
        raise ValueError("invalid sole blending")
    if side not in ("L", "R"):
        raise ValueError("expected L or R")
    sign = 1.0 if side == "L" else -1.0
    offset = _numbers(offset, (count, 3))
    hip = _numbers(hip, (count, 3))
    pivot = _numbers(pivot, (3,))
    ankle = _numbers(ankle, (count, 3))
    spin, yaw, knee, gain = (_numbers(x, (count,)) for x in (spin, yaw, knee, envelope))
    if (gain < 0).any() or (gain > 1).any():
        raise ValueError("envelope must be in [0,1]")
    active = np.flatnonzero(gain > 0.0)
    if not active.size or not active[0] or (np.diff(active) != 1).any():
        raise ValueError("expected one turn preceded by a planted frame")
    _numbers((heel_deg, toe_deg, bank_deg, floor_band_m, load_band_m), (5,))
    if floor_band_m <= 0 or load_band_m <= 0:
        raise ValueError("invalid contact bands")
    first = active[0] - 1
    foot, tips = rest[-2:]
    pole = _direction((tips - foot) * [1, 1, 0])
    axis = -np.cross(pole, UP)
    across = _direction(axis)

    def patch(f, h, t, r):
        shoe = Q.multiply(Q.about(UP, sign * yaw[f]), Q.multiply(Q.about(across, h), Q.about(pole, sign * r)))
        rolled = Q.rotate(Q.about(across, -t), vertices - tips)
        return Q.rotate(shoe, (tips - foot) + (vertices - tips) * (1 - mix[:, None]) + rolled * mix[:, None])

    low = np.flatnonzero(vertices[:, 2] < floor_band_m)
    if len(low) < 3:
        raise ValueError("insufficient sole samples near the floor")
    sample = patch(first, heel_deg, toe_deg, bank_deg)
    ids = low[sample[low, 2] <= sample[:, 2].min() + load_band_m]
    if len(ids) < 3:
        raise ValueError("no supported toe patch")
    anchor = patch(first, 0.0, 0.0, 0.0)[ids].mean(0) + foot + ankle[first]
    anchor[2] = 0.0
    pitch, toe, bank = heel_deg * gain, toe_deg * gain, bank_deg * gain
    shifts = []
    centers = []
    for f in active:
        shell = patch(f, pitch[f], toe[f], bank[f])
        target = pivot + Q.rotate(Q.about(UP, -spin[f]), anchor - pivot)
        place = target - shell[ids].mean(0)
        place[2] = -shell[:, 2].min()
        shifts.append(place - foot)
        centers.append(pivot + Q.rotate(Q.about(UP, spin[f]), place + shell[ids].mean(0) - pivot))
    y, p, r = hip[active].T
    rotation = Q.multiply(Q.about(UP, y), Q.multiply(Q.about(LEFT, p), Q.about([0.0, 1.0, 0.0], r)))
    solved, gap = _leg(
        rest,
        offset[active],
        rotation,
        np.array(shifts),
        pole,
        knee[active],
        sign,
        yaw[active],
        bank[active],
        pitch[active],
        toe[active],
        axis,
    )
    result[active] = solved * np.where((solved * result[active]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    return result, dict(active=active, loaded=ids, axis=anchor, centers=np.array(centers), reach_m=gap)
