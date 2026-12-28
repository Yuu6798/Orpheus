"""Cut-local clamped boundary curves and fixed-length retargeting for a second actor."""

from dataclasses import dataclass

import numpy as np

from .contract import BODY, LIMB, SIDES
from .kinematics import X, Z, norm, swing, turn, two_link, unit
from .motion import forward, mv, number

NAMES = (*BODY, *(f"{p}.{side}" for side in SIDES for p in LIMB))
PARENT = np.array([-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 0, 10, 11, 12, 3, 14, 15, 16, 0, 18, 19, 20])


def minimum_jerk(t):
    """Unique minimum of integral jerk² with fixed endpoints and zero velocity and acceleration."""
    t = np.clip(t, 0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


def phase(keys, frames, fps, profile):
    """Solve the counter-move and release with a stationary join, without crossing a cut.

    Effective mass includes rotational inertia reflected through the hip (lever 0.60 m).
    Balance a normalized impulse deficit against extra travel, q(a-d)^2 + a^2.
    The optimum a = q*d/(1+q) is bounded even for a very heavy costume.
    """
    mass = number(profile["mass_kg"], "mass_kg", 1, 800)
    inertia = number(profile["inertia_kg_m2"], "inertia_kg_m2", 0.01, 400)
    left = np.clip(np.searchsorted(keys, frames, "right") - 1, 0, max(0, len(keys) - 2))
    right = np.minimum(left + 1, len(keys) - 1)
    span = keys[right] - keys[left]
    duration = span / fps
    t = np.clip((frames - keys[left]) / np.maximum(span, 1), 0, 1)
    q = (mass + inertia / 0.60**2) / (75 * np.maximum(duration, 0.3))
    load = q / (1 + q)
    join = 0.36 - 0.18 * load
    active = (duration >= 0.3) & (duration <= 1.2)
    trough = np.where(active, 0.24 * load, 0)
    up = minimum_jerk((t - join) / (1 - join))
    down = minimum_jerk(t / join)
    push = trough * (down - up)
    return left, right, np.where(active, up - push, minimum_jerk(t)), push


def contacts(keys, frames, side, targets, sole):
    """Keep a support ID, sole height and horizontal position until toe-off."""
    planted = np.zeros(len(frames), dtype=int)
    current = 0
    for j, key in enumerate(keys):
        if side not in key["contacts"]:
            continue
        first = frames[0] if j == 0 else key["frame"]
        if j and side in keys[j - 1]["contacts"]:
            first = keys[j - 1]["frame"]
        else:
            current += 1
        last = frames[-1] if j == len(keys) - 1 else key["frame"]
        planted[(frames >= first) & (frames <= last)] = current
    targets[:, 2] = np.maximum(sole, targets[:, 2])
    for group in range(1, current + 1):
        use = planted == group
        targets[use, :2] = targets[use, :2].mean(axis=0)
        targets[use, 2] = sole
    return planted


def lengths(rest, index):
    return norm(np.diff(rest[index : index + 3], axis=0))


def anticipate_arms(goals, poses, lo, backward):
    """Extrapolate the directions of the two arm segments, keeping their starting lengths."""
    if not backward.any():
        return
    for side in SIDES:
        a = NAMES.index("UpperArm." + side)
        arm = goals[backward, a : a + 3]
        start = poses[lo[backward], a : a + 3]
        lengths_m = norm(np.diff(start, axis=1))
        segments = unit(np.diff(arm, axis=1)) * lengths_m[..., None]
        goals[backward, a + 1 : a + 3] = arm[:, :1] + np.cumsum(segments, axis=1)


def aim(rotations, start, index, target, pole, rest):
    upper, lower = lengths(rest, index)
    mid, end = two_link(start, target, upper, lower, pole, margin=1e-5)
    for joint, segment in ((index, mid - start), (index + 1, end - mid)):
        rotations[:, joint] = swing(unit(rest[joint + 1] - rest[joint]), unit(segment))
    return norm(end - target)


def root_ceiling(rest, thigh, ankle, hip, on):
    """A planted foot can lower the pelvis. An unreachable stance is an error."""
    reach = lengths(rest, thigh).sum() - 1e-5
    height2 = reach**2 - ((ankle[:, :2] - hip[:, :2]) ** 2).sum(axis=1)
    if (height2[on] < 0).any():
        raise ValueError("planted feet exceed leg reach")
    z = ankle[:, 2] - hip[:, 2] + np.sqrt(np.maximum(height2, 0))
    return np.where(on, z, np.inf)


@dataclass
class Retarget:
    source: np.ndarray
    rest: np.ndarray
    soles: dict
    profile: dict
    fps: float

    def leg_scale(self, side):
        i = NAMES.index("Thigh." + side)
        return lengths(self.rest, i).sum() / lengths(self.source, i).sum()

    def cut(self, shot, poses):
        keys = shot["key_anchors"]
        times = np.array([k["frame"] for k in keys])
        start, stop = shot["frame_range"]
        frames = np.arange(start, stop + 1)
        lo, hi, u, counter = phase(times, frames, self.fps, self.profile)
        goals = poses[lo] + (poses[hi] - poses[lo]) * u[:, None, None]
        anticipate_arms(goals, poses, lo, u < 0)

        def degrees(name):
            angles = np.unwrap([number(k.get(name, 0), name, -180, 180) for k in keys], period=360)
            return angles[lo] + (angles[hi] - angles[lo]) * u

        yaw = turn(Z, degrees("body_yaw_deg"))
        rotations = np.broadcast_to(yaw[:, None], (len(frames), len(NAMES), 3, 3)).copy()
        rotations[:, 5] = yaw @ turn(Z, degrees("head_yaw_deg")) @ turn(X, degrees("head_pitch_deg"))
        scale = np.mean([self.leg_scale(s) for s in SIDES])
        root = self.rest[0] + (goals[:, 0] - self.source[0]) * scale
        # Lower the centre of mass in proportion to the required endpoint travel.
        effort = norm(poses[hi] - poses[lo]).max(axis=1) * scale
        root[:, 2] -= np.minimum(0.17, 0.4 * effort) * counter
        targets, support = self.feet(keys, frames, goals, root, yaw)
        fixed = forward(self.rest, PARENT, rotations, root)
        arm_error = np.zeros(len(frames))
        for side in SIDES:
            a = NAMES.index("UpperArm." + side)
            gain = lengths(self.rest, a).sum() / lengths(self.source, a).sum()
            wrist = fixed[:, a] + gain * mv(yaw, goals[:, a + 2] - goals[:, a])
            error = aim(rotations, fixed[:, a], a, wrist, mv(yaw, goals[:, a + 1] - goals[:, a]), self.rest)
            arm_error = np.maximum(arm_error, error)
            i = NAMES.index("Thigh." + side)
            aim(rotations, fixed[:, i], i, targets[side], mv(yaw, goals[:, i + 1] - goals[:, i]), self.rest)
        points = forward(self.rest, PARENT, rotations, root)
        error = self.check_feet(points, support, targets)
        return dict(
            points=points,
            rotations=rotations,
            support=support,
            u_ant=counter,
            wrist_error_m=arm_error,
            support_error_m=error,
            shot_id=np.full(len(frames), shot["shot_id"], int),
        )

    def feet(self, keys, frames, goals, root, yaw):
        targets = {}
        support = np.zeros((len(root), 2), dtype=int)
        for j, side in enumerate(SIDES):
            i = NAMES.index("Thigh." + side)
            delta = (goals[:, i + 2] - self.source[i + 2]) * self.leg_scale(side)
            ankle = self.rest[i + 2] + delta
            # Rotate actor-local feet about the moving pelvis before pinning world contacts.
            pivot = root[:, :2]
            ankle[:, :2] = pivot + mv(yaw[:, :2, :2], ankle[:, :2] - pivot)
            ankle[:, 2] += self.soles[side] - self.rest[i + 2, 2]
            support[:, j] = contacts(keys, frames, side, ankle, self.soles[side])
            hip = mv(yaw, self.rest[i] - self.rest[0])
            offset = hip.copy()
            offset[:, :2] += root[:, :2]
            root[:, 2] = np.minimum(root[:, 2], root_ceiling(self.rest, i, ankle, offset, support[:, j] > 0))
            targets[side] = ankle
        return targets, support

    def check_feet(self, points, support, targets):
        errors = np.zeros_like(support, dtype=float)
        for j, side in enumerate(SIDES):
            foot = points[:, NAMES.index("Foot." + side)]
            active = support[:, j] > 0
            errors[active, j] = norm((foot - targets[side])[active])
            if np.min(foot[:, 2]) < self.soles[side] - 1e-8 or np.max(errors[:, j]) > 1e-8:
                raise ValueError("support can no longer be reached without stretching the leg")
        return errors
