"""An original eight-beat study for testing the whole pipeline without source assets."""

from fractions import Fraction

import numpy as np
from scipy.interpolate import CubicSpline

from .hands import euler, fingers
from .kinematics import X, Y, Z, ease, norm, swing, turn, two_link, unit
from .motion import MAX_FRAMES, SIDES, mv, number
from .skeleton import Body, assemble


def score_leg(beat, sign, body, travel):
    # Move only one foot at a time. Both heel and toe are stationary on the support intervals.
    phase = (beat - (0 if sign > 0 else 2)) % 8
    out = np.clip((phase - 0.2) / 1.2, 0, 1)
    returning = np.clip((phase - 4.2) / 1.2, 0, 1)
    change = ease(out) - ease(returning)
    lift_a = np.sin(np.pi * out) ** 2
    lift_b = np.sin(np.pi * returning) ** 2
    pace = (body.thigh + body.shank) / 0.81
    x = sign * (body.hip_radius + 0.042 * pace + travel * change)
    y = pace * (-0.113 * lift_a - 0.26 * lift_b)
    z = body.ankle_height + pace * (0.095 * lift_a + 0.225 * lift_b)
    foot = np.stack((x, y, z), axis=-1)
    planted = (lift_a + lift_b) < 1e-12
    groups = np.cumsum(planted & ~np.r_[False, planted[:-1]])
    return (
        foot,
        np.where(planted, groups, 0),
        turn(Z, sign * (7.0 + 10 * change)) @ turn(X, 18 * lift_b + 7 * lift_a),
    )


def score_arm(beat, sign, body, torso, reach):
    # Wrist path relative to the shoulder. A delayed hand follows the leading clavicle.
    phase = (beat + (0 if sign > 0 else 4)) % 8
    keys = np.array(
        [
            [0.50, -0.20, -0.73],
            [0.97, -0.17, 0.18],
            [0.57, -0.23, 0.79],
            [-0.37, -0.55, 0.20],
            [-0.20, -0.52, -0.30],
            [0.74, -0.40, -0.30],
            [0.94, -0.22, 0.21],
            [0.32, -0.49, 0.48],
            [0.50, -0.20, -0.73],
        ]
    )
    path = CubicSpline(np.arange(9), keys, bc_type="periodic")
    wrist = path((phase - 0.07) % 8)
    axis = sign * X
    clavicle = torso @ turn(Y, -sign * 16 * path(phase)[:, 2]) @ turn(Z, sign * 14 * path(phase)[:, 1])
    target = mv(torso, wrist * [sign, 1, 1]) * (body.upper_arm + body.forearm) * reach
    pole = mv(torso, [sign * 0.60, 0.24, -1.0])
    elbow, end = two_link(np.zeros_like(target), target, body.upper_arm, body.forearm, pole)
    upper = swing(mv(clavicle, axis), unit(elbow)) @ clavicle
    fore = swing(unit(elbow), unit(end - elbow)) @ upper
    curl = 0.19 + 0.16 * np.sin(np.pi * (phase - 0.23)) + 0.24 * np.sin(np.pi * phase / 2) ** 2
    hand = (
        fore @ turn(Y, sign * 15 * np.sin(np.pi * (phase - 0.14))) @ turn(X, sign * 21 * np.cos(phase * np.pi / 2))
    )
    return {
        "Clavicle": clavicle,
        "UpperArm": upper,
        "Forearm": fore,
        "Hand": hand,
        **fingers(hand, sign, curl),
    }, curl


def generate(body: Body, fps: Fraction, *, bpm=120, beats=8, travel_m=0.105, reach=0.96):
    """Generate a neutral rig from a musical clock, rounded to the nearest complete frame."""
    number(bpm, "bpm", 40, 220)
    if type(beats) is not int or beats < 1:
        raise ValueError("beats must be a positive integer")
    number(travel_m, "travel_m", 0, 0.22)
    number(reach, "reach", 0.55, 1.10)
    count = round(Fraction(60 * beats) * fps / Fraction(str(bpm)))
    if not 3 <= count <= MAX_FRAMES:
        raise ValueError("score frame count outside supported range")
    beat = np.arange(count) * fps.denominator / fps.numerator * bpm / 60
    phase = (beat - 0.82) * np.pi / 2
    hip = euler(0.15 * np.sin(phase), -0.088 * np.cos(phase), 0.036 * np.sin(2 * phase))
    spine = euler(
        0.075 * np.sin(phase - 0.18), 0.043 * np.cos(phase - 0.15), 0.085 + 0.043 * np.sin(2 * phase - 0.24)
    )
    chest = euler(
        -0.21 * np.sin(phase - 0.35), 0.12 * np.cos(phase - 0.36), 0.055 + 0.092 * np.sin(2 * phase - 0.45)
    )
    neck = euler(-0.076 * np.sin(phase - 0.56), 0.068 * np.cos(phase - 0.45), 0.032 * np.cos(2 * phase))
    head = euler(-0.24 * np.sin(phase - 0.60), 0.085 * np.cos(phase - 0.52), 0.052 * np.cos(2 * phase - 0.4))
    poses = dict(Hips=hip, Spine=spine, Chest=spine, UpperChest=chest, Neck=neck, Head=head)
    targets = []
    offsets = []
    support = []
    curls = []
    for side, sign in zip(SIDES, (-1, 1)):
        foot, stamp, q = score_leg(beat, sign, body, travel_m)
        targets.append(foot)
        offsets.append(mv(hip, X * (body.hip_radius * sign)))
        support.append(stamp)
        poses["Foot." + side] = q
        poses["Toe." + side] = q
        arm, curl = score_arm(beat, sign, body, chest, reach)
        curls.append(curl)
        for name, value in arm.items():
            poses[name + "." + side] = value
    # Anticipate each transfer; avoid a hard minimum between left and right reach limits.
    span = body.thigh + body.shank
    center = np.column_stack(
        (-0.147 * span * np.cos(phase + 0.12), 0.026 * span * np.sin(2 * phase), np.zeros(count))
    )
    reach2 = [
        (0.993 * span) ** 2 - norm((target - offset - center)[:, :2]) ** 2
        for target, offset in zip(targets, offsets)
    ]
    if np.min(reach2) <= 0:
        raise ValueError("reduce travel for the specified leg lengths")
    z = [target[:, 2] - off[:, 2] + np.sqrt(r) for target, off, r in zip(targets, offsets, reach2)]
    center[:, 2] = -0.008 * np.logaddexp(-z[0] / 0.008, -z[1] / 0.008) - span * (
        0.025 + 0.04 * np.cos(beat * np.pi + 0.36) ** 2
    )
    for k, (side, sign) in enumerate(zip(SIDES, (-1, 1))):
        start = center + offsets[k]
        pole = mv(hip, [0.18 * sign, -1.0, 0])
        knee, end = two_link(start, targets[k], body.thigh, body.shank, pole)
        if norm(end - targets[k]).max() > 1e-6:
            raise ValueError("score cannot reach its ankle goals with these proportions")
        thigh = swing(-hip[:, :, 2], unit(knee - start)) @ hip
        poses["Thigh." + side] = thigh
        poses["Shin." + side] = swing(unit(knee - start), unit(end - knee)) @ thigh
    return assemble(
        body,
        fps,
        center - 0.03 * hip[:, :, 2],
        poses,
        support=np.stack(support, 1),
        height=np.full((count, 2), body.ankle_height),
        fist=np.stack(curls, 1),
    )
