"""Generate a rehearsal study or a two-part phrase with fixed-length limbs."""

from fractions import Fraction

import numpy as np
from scipy.interpolate import CubicSpline

from . import clock
from .hands import euler, fingers, shaped
from .kinematics import X, Y, Z, ease, norm, swing, turn, two_link, unit
from .motion import SIDES, mv, number
from .patterns import PATTERNS, resolve
from .phrasing import accent_curve, arm_path
from .skeleton import Body, assemble

ARRANGEMENTS = ("study", "phrase", *PATTERNS)


def score_leg(beat, sign, body, travel, arrangement):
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
    if arrangement == "phrase":
        # Answer the high return with a forward knee on the way out and
        # a low recovery. Blend only the swing arc, never the planted foot.
        answer = (beat % 16 >= 8).astype(float)
        y += answer * pace * (-0.075 * lift_a + 0.135 * lift_b)
        z += answer * pace * (0.071 * lift_a - 0.13 * lift_b)
    foot = np.stack((x, y, z), axis=-1)
    planted = (lift_a + lift_b) < 1e-12
    groups = np.cumsum(planted & ~np.r_[False, planted[:-1]])
    return (
        foot,
        np.where(planted, groups, 0),
        turn(Z, sign * (7.0 + 10 * change)) @ turn(X, 18 * lift_b + 7 * lift_a),
    )


def study_path(phase):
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
    return path(phase), path((phase - 0.07) % 8)


def score_arm(beat, sign, body, torso, reach, path, accent, legacy, hands=None):
    """``path`` gives the wrist at a beat. None selects the repeating study."""
    phase = (beat + (0 if sign > 0 else 4)) % 8
    if path is not None:
        # Clavicle anticipates; the wrist arrives on the beat and the fingers settle last.
        lead = path(beat + 0.09, sign)
        wrist = path(beat, sign)
    else:
        lead, wrist = study_path(phase)
    if not legacy:
        wrist *= 1 + 0.07 * accent[:, None]
    axis = sign * X
    clavicle = torso @ turn(Y, -sign * 16 * lead[:, 2]) @ turn(Z, sign * 14 * lead[:, 1])
    target = mv(torso, wrist * [sign, 1, 1]) * (body.upper_arm + body.forearm) * reach
    if not legacy:
        # Avoid snapping through the elbow's fully extended IK limit.
        span = body.upper_arm + body.forearm
        distance = norm(target)
        cap = span - 0.0005
        width = span * 0.035
        target = unit(target) * (cap - width * np.logaddexp(0, (cap - distance) / width))[:, None]
    pole = mv(torso, [sign * 0.60, 0.24, -1.0])
    elbow, end = two_link(np.zeros_like(target), target, body.upper_arm, body.forearm, pole)
    upper = swing(mv(clavicle, axis), unit(elbow)) @ clavicle
    fore = swing(unit(elbow), unit(end - elbow)) @ upper
    if path is not None:
        # Follow the held gesture instead of adding a separate finger and wrist cycle.
        trailing = path(beat - 0.11, sign)
        curl = np.clip(0.53 - 0.4 * trailing[:, 0] - 0.18 * trailing[:, 2], 0.06, 0.8)
        hand = fore @ turn(Y, sign * 17 * trailing[:, 2]) @ turn(X, sign * 20 * trailing[:, 0])
    else:
        curl = 0.19 + 0.16 * np.sin(np.pi * (phase - 0.23)) + 0.24 * np.sin(np.pi * phase / 2) ** 2
        hand = (
            fore
            @ turn(Y, sign * 15 * np.sin(np.pi * (phase - 0.14)))
            @ turn(X, sign * 21 * np.cos(phase * np.pi / 2))
        )
    curl = shaped(curl, beat, sign, hands)
    return {
        "Clavicle": clavicle,
        "UpperArm": upper,
        "Forearm": fore,
        "Hand": hand,
        **fingers(hand, sign, curl),
    }, curl if curl.ndim == 1 else curl.mean(axis=1)


def generate(
    body: Body,
    fps: Fraction,
    *,
    bpm=None,
    beats=8,
    travel_m=0.105,
    reach=0.96,
    arrangement=None,
    accents=None,
    pattern=None,
    tempo=None,
    beat_times=None,
    lead_s=None,
    hands=None,
    legacy=False,
):
    """Generate a neutral rig from a musical clock, rounded to the nearest complete frame."""
    times = clock.beat_times(beats, bpm=bpm, tempo=tempo, times=beat_times, lead_s=lead_s)
    if times is None:
        timing = clock.constant(120 if bpm is None else bpm, beats, fps)
    else:
        timing = clock.variable(times, beats, fps)
    number(travel_m, "travel_m", 0, 0.22)
    number(reach, "reach", 0.55, 1.10)
    beat = timing.beat
    count = len(beat)
    if arrangement is None and pattern is None:
        arrangement = "phrase" if beats >= 16 and not legacy else "study"
    if pattern is None and arrangement not in ARRANGEMENTS:
        raise ValueError(f"arrangement must be one of {', '.join(ARRANGEMENTS)}")
    steps = resolve(arrangement, pattern)
    path = steps.arm if steps else arm_path if arrangement == "phrase" else None
    accent = accent_curve(beat, beats, accents)
    phase = (beat - 0.82) * np.pi / 2
    hip = euler(0.15 * np.sin(phase), -0.088 * np.cos(phase), 0.036 * np.sin(2 * phase))
    spine = euler(
        0.075 * np.sin(phase - 0.18), 0.043 * np.cos(phase - 0.15), 0.085 + 0.043 * np.sin(2 * phase - 0.24)
    )
    chest = euler(
        -0.21 * np.sin(phase - 0.35), 0.12 * np.cos(phase - 0.36), 0.055 + 0.092 * np.sin(2 * phase - 0.45)
    )
    if steps:
        # Lean with the weight transfer of the pattern instead of the fixed four-beat sway.
        sway = steps.weight(beat)
        hip = euler(0.15 * np.sin(phase), 0.088 * sway, 0.036 * np.sin(2 * phase))
        spine = euler(0.075 * np.sin(phase - 0.18), -0.043 * sway, 0.085 + 0.043 * np.sin(2 * phase - 0.24))
        chest = euler(-0.21 * np.sin(phase - 0.35), -0.12 * sway, 0.055 + 0.092 * np.sin(2 * phase - 0.45))
    neck = euler(-0.076 * np.sin(phase - 0.56), 0.068 * np.cos(phase - 0.45), 0.032 * np.cos(2 * phase))
    head = euler(-0.24 * np.sin(phase - 0.60), 0.085 * np.cos(phase - 0.52), 0.052 * np.cos(2 * phase - 0.4))
    poses = dict(Hips=hip, Spine=spine, Chest=spine, UpperChest=chest, Neck=neck, Head=head)
    targets = []
    offsets = []
    support = []
    curls = []
    for side, sign in zip(SIDES, (-1, 1), strict=True):
        if steps:
            foot, stamp, q = steps.leg(beat, sign, body, travel_m)
        else:
            foot, stamp, q = score_leg(beat, sign, body, travel_m, arrangement)
        targets.append(foot)
        offsets.append(mv(hip, X * (body.hip_radius * sign)))
        support.append(stamp)
        poses["Foot." + side] = q
        poses["Toe." + side] = q
        arm, curl = score_arm(beat, sign, body, chest, reach, path, accent, legacy, hands)
        curls.append(curl)
        for name, value in arm.items():
            poses[name + "." + side] = value
    # Anticipate each transfer; avoid a hard minimum between left and right reach limits.
    span = body.thigh + body.shank
    center = np.column_stack(
        (-0.147 * span * np.cos(phase + 0.12), 0.026 * span * np.sin(2 * phase), np.zeros(count))
    )
    if steps:
        center[:, :2] = steps.center(beat, targets)
    if legacy:
        reach2 = [
            (0.993 * span) ** 2 - norm((target - offset - center)[:, :2]) ** 2
            for target, offset in zip(targets, offsets, strict=True)
        ]
        if np.min(reach2) <= 0:
            raise ValueError("reduce travel for the specified leg lengths")
        z = [target[:, 2] - off[:, 2] + np.sqrt(r) for target, off, r in zip(targets, offsets, reach2, strict=True)]
        center[:, 2] = -0.008 * np.logaddexp(-z[0] / 0.008, -z[1] / 0.008) - span * (
            0.025 + 0.04 * np.cos(beat * np.pi + 0.36) ** 2
        )
    else:
        # Plan against the projected stance, not the height of a rapidly swinging
        # ankle. Keep a smooth lower envelope and reduce bounce at high tempos.
        ground = []
        for target, off in zip(targets, offsets, strict=True):
            xy = target[:, :2] * ([1, 1] if steps else [1, 0]) - off[:, :2] - center[:, :2]
            limit = (0.993 * span) ** 2 - norm(xy) ** 2
            if np.min(limit) <= 0:
                raise ValueError("reduce travel for the specified leg lengths")
            ground.append(body.ankle_height - off[:, 2] + np.sqrt(limit))
        width = 0.025 * span
        envelope = -width * np.logaddexp(-ground[0] / width, -ground[1] / width)
        damping = np.minimum(1, (130 / np.maximum(timing.bpm, clock.BPM[0])) ** 2)
        bounce = 0.04 * np.cos(beat * np.pi + 0.36) ** 2 + 0.008 * accent
        center[:, 2] = envelope - span * (0.025 + damping * bounce)
    for k, (side, sign) in enumerate(zip(SIDES, (-1, 1), strict=True)):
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
