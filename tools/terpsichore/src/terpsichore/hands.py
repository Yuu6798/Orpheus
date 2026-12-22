"""Track arm roll separately from flexion. Authored poses are optional input tracks."""

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import X, Y, Z, blur, dot, ease, fraction, norm, smooth_rotation, swing, unit
from .motion import DIGITS, mv, number


def mix(a, b, t):
    delta = b - a
    t = np.asarray(t)
    return a + delta * t.reshape(t.shape + (1,) * (delta.ndim - t.ndim))


def rotate(axis, angle):
    return Rotation.from_rotvec(axis * np.asarray(angle)[..., None]).as_matrix()


def euler(z, y, x):
    z, y, x = np.broadcast_arrays(z, y, x)
    a, b, c, d, e, f = np.cos(z), np.sin(z), np.cos(y), np.sin(y), np.cos(x), np.sin(x)
    return np.stack(
        [
            a * c,
            a * d * f - b * e,
            a * d * e + b * f,
            b * c,
            b * d * f + a * e,
            b * d * e - a * f,
            -d,
            c * f,
            c * e,
        ],
        -1,
    ).reshape(z.shape + (3, 3))


def orth(axis, v):
    return unit(v - axis * dot(axis, v)[..., None])


def transported(axis, v, reference, sigma, guide=None, weight=None):
    """Parallel transport of an arm tangent avoids elbow roll flips near straight poses."""
    q0 = swing(unit(mv(reference, axis)), unit(v)) @ reference
    steps = swing(v[:-1], v[1:])
    ref = np.empty_like(q0)
    ref[0] = q0[0]
    for t in range(1, len(v)):
        ref[t] = steps[t - 1] @ ref[t - 1]
    z = orth(unit(axis), -Y)
    a, b = mv(ref, z), mv(q0, z)
    if guide is not None:
        b = unit(mix(b, orth(v, guide), weight))
    twist = np.unwrap(np.arctan2(dot(v, np.cross(a, b)), dot(a, b)))
    return rotate(v, blur(twist, sigma)) @ ref


def angle(u, v):
    return np.arccos(np.clip(dot(unit(u), unit(v)), -1, 1))


def arm(clavicle, u, v, sign, hand_obs, wrist, scale, controls, k):
    bend = angle(u, v)
    upper = transported(sign * X, u, clavicle, 6.6, v, 0.42 * ease(bend / 1.35))
    side = mv(upper, -Y)
    twist = np.arctan2(dot(u, np.cross(side, v)), dot(side, v))
    upper = rotate(u, blur(0.60 * twist * ease((bend - 0.2) / 0.76), 3.8)) @ upper
    lower = transported(sign * X, v, swing(u, v) @ upper, 5.6)
    if "palm" in controls:
        edit = controls["palm"][:, k]
        palm = mv(lower, -Z)
        goal = unit(edit[:, :3])
        error = np.arctan2(dot(v, np.cross(palm, goal)), dot(orth(v, palm), orth(v, goal)))
        lower = rotate(v, blur(np.clip(error, -1.43, 1.43) * edit[:, 3], 4.5)) @ lower

    # The passes share one lens. A residual is a consistency weight, not a probability.
    vec = (hand_obs[:, :, [5, 9, 13, 17], :2].mean(axis=2) - hand_obs[:, :, 0, :2]) * scale
    error = norm(hand_obs[:, :, 0, :2] - wrist[None, :]) * scale
    score = (
        np.clip((hand_obs[:, :, :, 3].mean(axis=2) - 0.35) / 0.32, 0, 1)
        * np.exp(-0.5 * (error / 12) ** 2)
        * ease(norm(vec) / 10.0)
    )
    score *= 1 - ease((norm(vec) - 24.0) / 12.0)
    score = score.T
    weight = blur(score.sum(1), 2.5)
    vec = blur(np.sum(np.moveaxis(vec, 0, 1) * score[:, :, None], axis=1), 2.5) / np.maximum(0.02, weight[:, None])
    observed = unit(np.c_[vec[:, 0] / 21, v[:, 1] * 0.88 - 0.07, -vec[:, 1] / 21])
    aim = unit(mix(v, observed, 0.59 * ease(weight / 1.02)))
    if "directions" in controls:
        for edit in controls["directions"][:, :, k]:
            if np.any(edit[:, 3]):
                aim = unit(mix(aim, unit(edit[:, :3]), edit[:, 3]))
    target = unit(blur(aim, 1.7))
    amount = np.minimum(1.0, np.deg2rad(55.0) / np.maximum(0.0001, angle(v, target)))
    hand = fraction(swing(v, target), amount) @ lower
    return upper, lower, smooth_rotation(hand, 1.35), ease(weight / 1.02)


# Curl of each digit from 0 (straight) to 1 (closed), in the order of DIGITS.
SHAPES = {
    "open": (0.05, 0.02, 0.02, 0.02, 0.02),
    "relaxed": (0.15, 0.18, 0.22, 0.26, 0.30),
    "fist": (0.95, 1.0, 1.0, 1.0, 1.0),
    "point": (0.9, 0.02, 1.0, 1.0, 1.0),
    "peace": (0.95, 0.02, 0.02, 1.0, 1.0),
    "thumb": (0.0, 1.0, 1.0, 1.0, 1.0),
}


def shaped(curl, beat, sign, shapes):
    """Blend named hand shapes into a curl track. Returns one column per digit when any shape is used."""
    if shapes is None:
        return curl
    if not isinstance(shapes, list):
        raise ValueError("hands is a list of {hand, beats, shape}")
    result = np.repeat(np.asarray(curl)[:, None], len(DIGITS), axis=1)
    for row in shapes:
        if not isinstance(row, dict) or set(row) != {"hand", "beats", "shape"}:
            raise ValueError("a hand shape needs hand, beats and shape")
        if row["hand"] not in ("R", "L"):
            raise ValueError("a hand shape uses hand R or L")
        if not isinstance(row["shape"], str) or row["shape"] not in SHAPES:
            raise ValueError(f"unknown hand shape, use one of {sorted(SHAPES)}")
        span = row["beats"]
        if not isinstance(span, list) or len(span) != 2:
            raise ValueError("a hand shape is held between two beats")
        start, stop = (number(v, "hand shape beat", 0, 100_000) for v in span)
        if stop - start < 0.25:
            raise ValueError("hold a hand shape for at least a quarter of a beat")
        if (row["hand"] == "L") != (sign > 0):
            continue
        # Reach the shape on its first beat and release it after the last one.
        weight = ease((beat - start + 0.3) / 0.3) * (1 - ease((beat - stop) / 0.3))
        result = mix(result, np.broadcast_to(SHAPES[row["shape"]], result.shape), weight)
    return result


def fingers(hand, sign, curl, pointing=None):
    """``curl`` is one track for the hand, or one column per digit."""
    poses = {}
    each = np.asarray(curl)
    for h, name in enumerate(DIGITS):
        if each.ndim == 2:
            curl = each[:, h]
        proximal = 0.08 + 0.045 * (h - 1) + curl * 1.02
        distal = 0.10 + 0.045 * (h - 1) + curl * 1.2
        if name == "Thumb":
            p = hand @ euler(-sign * (0.045 + 0.23 * curl), sign * (0.06 + 0.51 * curl), -0.07)
            q = p @ euler(sign * 0.41 * curl, sign * (0.14 + 0.2 * curl), 0.0)
        else:
            p = hand @ euler(sign * (h - 2.5) * (0.082 - 0.054 * curl), sign * proximal, 0.0)
            q = p @ rotate(Y, sign * distal)
        if name == "Index" and pointing is not None:
            envelope = pointing[:, 3]
            axis = sign * X
            target = unit(blur(unit(pointing[:, :3]), 1.45))
            lead = unit(mix(target, mv(hand, axis), 0.135))
            p = fraction(swing(mv(p, axis), lead), envelope) @ p
            q = p @ rotate(Y, sign * mix(distal, 0.115, envelope))
        poses[name + "1"] = p
        poses[name + "2"] = q
    return poses
