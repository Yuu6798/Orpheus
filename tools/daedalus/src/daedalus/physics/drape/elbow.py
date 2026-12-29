"""Make space at the elbow, with locked wrist position and world orientation."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ...rig import quaternion as Q
from .support import UP, _direction, _numbers


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _unit(x):
    length = _norm(x)
    return x / np.maximum(1e-12, length)[..., None]


def _dot(a, b):
    return (a * b).sum(-1)


def _local(a, b):
    x = _unit(a)
    z = _unit(np.cross(x, b))
    return np.stack([x, np.cross(z, x), z], axis=-1)


def _smooth(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def free_elbow(local, joints, *, side, sweep_deg=21.0, rise_deg=9.0, swing=0.86):
    """Lift and turn a clavicle only when the elbow crosses the forward chest.

    Feed XYZW keys for clavicle, arm, forearm, hand. Bind points in the same
    order use metres, with the sternum on the X midplane and negative Y in front.
    """
    q = _numbers(local, (len(local), 4, 4))
    if not len(q) or np.max(abs(_norm(q) - 1)) > 1e-6 or side not in ("L", "R"):
        raise ValueError("expected unit rotations and an arm side")
    _numbers((sweep_deg, rise_deg, swing), (3,))
    if not 0 <= swing <= 1:
        raise ValueError("invalid elbow swing")
    start, upper, elbow, wrist = _numbers(joints, (4, 3))
    a, b = elbow - upper, wrist - elbow
    sign = 1.0 if side == "L" else -1.0
    if _norm(b) < 1.0e-10:
        raise ValueError("zero forearm length")
    # Keep float64 inputs with round-off alone byte-for-byte. Normalise
    # quantised input for the IK calculation without touching quiet keys.
    rotations = q
    if np.max(abs(_norm(q) - 1)) > 1e-13:
        rotations = _unit(q)
    hinge = _direction(np.cross(_direction(a), _direction(np.array([-sign * 0.36, -1.0, 0.0]))))
    clavicle, arm, forearm, hand = np.moveaxis(rotations, 1, 0)
    u = Q.multiply(clavicle, arm)
    v = Q.multiply(u, forearm)
    palm = Q.multiply(v, hand)
    socket = start + Q.rotate(clavicle, upper - start)
    joint = socket + Q.rotate(u, a)
    tip = joint + Q.rotate(v, b)
    forward = _smooth((-joint[:, 1] - 0.064) / 0.082)
    inward = _smooth((0.242 - joint[:, 0] * sign) / 0.145)
    slack = _smooth((_norm(a) + _norm(b) - _norm(tip - socket) - 0.012) / 0.040)
    request = forward * inward * slack
    gain = np.maximum(request, gaussian_filter1d(request, 1.16, mode="nearest"))
    gain = gaussian_filter1d(gain, 0.68, mode="nearest") * slack
    active = np.flatnonzero(gain > 1.0e-7)
    new_clavicle = Q.multiply(
        Q.about(UP, -sign * sweep_deg * gain),
        Q.multiply(Q.about([0.0, 1.0, 0.0], -sign * rise_deg * gain), clavicle),
    )
    moved = start + Q.rotate(new_clavicle, upper - start)
    ray = tip - moved
    distance = _norm(ray)
    if np.any(distance[active] > _norm(a) + _norm(b) + 1.0e-8) or np.any(
        distance[active] <= abs(_norm(a) - _norm(b)) + 1.0e-10
    ):
        raise ValueError("wrist outside two-link reach")
    dist = np.maximum(distance, 1.0e-10)
    aim = _unit(ray)
    mid = moved + aim * ((_norm(a) ** 2 - _norm(b) ** 2 + dist**2) / (2 * dist))[:, None]
    radius = np.sqrt(np.maximum(0.0, _norm(a) ** 2 - _norm(mid - moved) ** 2))
    pole = joint - mid
    pole = _unit(pole - aim * _dot(pole, aim)[:, None])
    outer = np.array([sign, 0.0, -0.08])
    lateral = _unit(outer - aim * _dot(aim, outer)[:, None])
    arc = pole + (lateral - pole) * (gain * swing)[:, None]
    final = mid + radius[:, None] * _unit(arc)
    va, vb = _unit(a), _unit(b)
    h = _dot(va, hinge) * _dot(vb, hinge)
    c = _dot(va, vb) - h
    d = _dot(va, np.cross(hinge, vb))
    if np.hypot(c, d) < 1.0e-10:
        raise ValueError("invalid elbow axis")
    cosine = (_dot(_unit(final - moved), _unit(tip - final)) - h) / np.hypot(c, d)
    angle = np.arccos(np.clip(cosine, -1, 1)) + np.arctan2(d, c)
    bend = Q.about(hinge, np.degrees(angle))
    source = _local(np.broadcast_to(a, final.shape), Q.rotate(bend, b))
    target = _local(final - moved, tip - final)
    rotations = target[active] @ source[active].transpose(0, 2, 1)
    if np.any(np.linalg.det(rotations) < 0.9999):
        raise ValueError("degenerate elbow plane")
    result = q.copy()
    error = 0.0
    if len(active):
        turn = Rotation.from_matrix(rotations).as_quat()
        away = Q.multiply(Q.back(new_clavicle[active]), turn)
        end = Q.multiply(turn, bend[active])
        grasp = Q.multiply(Q.back(end), palm[active])
        actual = moved[active] + Q.rotate(turn, a) + Q.rotate(end, b)
        error = float(_norm(actual - tip[active]).max())
        if error >= 1.0e-10:
            raise ValueError("wrist drift")
        solved = np.stack((new_clavicle[active], away, bend[active], grasp), axis=1)
        result[active] = solved * np.where(_dot(solved, q[active]) < 0.0, -1.0, 1.0)[..., None]
    return result, dict(
        active=active,
        gain=gain,
        elbow_mm=_norm(joint - final) * 1000,
        shoulder_mm=_norm(socket - moved) * 1000,
        wrist_error_mm=error * 1000,
    )
