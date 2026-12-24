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
