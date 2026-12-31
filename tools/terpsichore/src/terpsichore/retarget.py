"""Retarget a motion to a humanoid bind pose, separating timed edits from the solver."""

import numpy as np
from scipy.ndimage import convolve1d

from . import wrist
from .contract import ALIGNMENTS, PROFILE, TARGET, check_motion_limits
from .kinematics import (
    X,
    Y,
    Z,
    blend,
    blur,
    ease,
    fraction,
    leg,
    motion_peaks,
    norm,
    project_motion_limits,
    smooth_rotation,
    smooth_upper_bound,
    swing,
    turn,
    unit,
    window,
)
from .motion import DIGITS, SIDES, Motion, labels, mv, number, numeric, require


def sole_depth(samples, foot, toe, offset):
    """Height at which the lowest skinned sole sample touches the floor.

    Input columns are forward coordinate Y, height Z (both ankle-relative),
    and toe weight. The sagittal approximation assumes zero lateral roll.
    """
    y, z, w = samples.T
    y0, z0 = offset[1:]
    ankle_angle = np.arctan2(foot[:, 2, 1], foot[:, 2, 2])
    toe_angle = np.arctan2(toe[:, 2, 1], toe[:, 2, 2])
    angles, inverse = np.unique(np.round(np.stack([ankle_angle, toe_angle], 1), 5), axis=0, return_inverse=True)
    depths = []
    for a, b in angles:
        half = (b - a) * 0.5
        theta = a + 2.0 * np.arctan2(w * np.sin(half), 1.0 - w + w * np.cos(half))
        depths.append(
            -(y0 * np.sin(a) + z0 * np.cos(a) + (y - y0) * np.sin(theta) + (z - z0) * np.cos(theta)).min()
        )
    return np.array(depths)[inverse.ravel()]


def standing_pitch(samples):
    """Degrees by which a foot has to pitch so that its shoe stands flat: on the longest edge of its lower outline.

    Soles are a little round, and their toes point up a little. Standing on a wrong edge, the dance would
    think of a full sole where only the tip of the heel touches.
    """
    p = samples[np.argsort(samples[:, 0], kind="stable"), :2]
    hull = []
    for q in p:  # the lower side of the convex outline
        while len(hull) > 1:
            (a, b), (c, d) = hull[-1] - hull[-2], q - hull[-2]
            if a * d - b * c > 0:
                break
            hull.pop()
        hull.append(q)
    edges = np.diff(hull, axis=0)
    if not len(edges):
        return 0.0
    y, z = edges[np.argmax((edges**2).sum(1))]
    return float(-np.degrees(np.arctan2(z, y)))


def neutral_pitch(bind):
    """The pitch of both feet (right, left) at which this character's shoes stand flat. A bind may name it."""
    if "sole_neutral_deg" in bind:
        return tuple(map(float, numeric(bind, "sole_neutral_deg", (2,))))
    return tuple(standing_pitch(np.asarray(bind[side], float)) for side in SIDES)


def shod(m, bind):
    """The motion's rotations. Where it knows its contact pad, a foot also takes the pitch at which this shoe stands flat."""
    # A motion with a pad of its own knows how a sole rolls: there, flat has to mean flat.
    neutral = neutral_pitch(bind) if "pad_offset" in m.data else (0.0, 0.0)
    angles = {f"{part}.{side}": neutral[k] for k, side in enumerate(SIDES) for part in ("Foot", "Toe")}

    def rotation(name):
        angle = angles.get(name, 0.0)
        return m.rotation(name) @ turn(X, angle) if angle else m.rotation(name)

    return rotation


def manual_pivots(m, profile):
    pivots = profile.get("pivot", {})
    if not set(pivots) <= set(SIDES):
        raise ValueError("foot pivots must be keyed by R or L")
    if pivots and "pad_offset" in m.data:
        raise ValueError("a manual pivot conflicts with the motion's own contact pad")
    return pivots


def over_pad(m, side, target, samples, ball, foot, toe):
    """Where the ankle has to be, seen from above, so that the motion's own contact pad lies under this ball of the foot.

    The two feet can have different toe joints. The height keeps its separate estimate. ``ball``: from the ankle to
    the joint of the toes, ``foot`` and ``toe``: rotations of the target. A motion without a pad keeps its ankles.
    """
    if "pad_offset" not in m.data:
        return target[:, :2]
    e, f = "Foot." + side, "Toe." + side
    pad = numeric(m.data, "pad_offset", (3,))
    foot_to_pad = m.rest[m.index[f]] - m.rest[m.index[e]] + pad
    foot_to_pad[2] = np.min(samples[:, 1])
    goal = m.point(f) + mv(m.rotation(f), pad) - mv(foot, ball) - mv(toe, foot_to_pad - ball)
    return goal[:, :2]


def adjust_arms(directions, frames, edits):
    for edit in edits:
        if set(edit) != {"bone", "axis", "angle", "frames"}:
            raise ValueError("a swing edit needs bone, axis, angle and frames")
        bone = edit["bone"]
        if bone not in directions or edit["axis"] not in ("x", "y", "z"):
            raise ValueError("unsupported arm correction")
        axis = {"x": X, "y": Y, "z": Z}[edit["axis"]]
        angle = number(edit["angle"], "angle", -180, 180)
        w = window(frames, edit["frames"])
        directions[bone] = turn(axis, angle * w) @ directions[bone]
    return directions


# Vertical slack left below a straight leg, and the softness of that limit (metres). A motion that
# plans its own pelvis height asks for less in its data (leg_room), or the straighter knee never opens.
LEG_ROOM = 0.009, 0.012


def pelvis_correction(gaps, fps, loop=False, room=LEG_ROOM):
    """Smooth the vertical correction without overshooting either leg's reach limit."""
    # A soft lower envelope across the legs avoids a cusp when support changes.
    # Filter in seconds, keeping the first and last poses independent unless looped.
    radius = max(1, round(0.10 * float(fps)))
    kernel = np.hanning(2 * radius + 3)[1:-1]
    kernel /= kernel.sum()
    mode = "wrap" if loop else "nearest"
    limits = np.stack(gaps, axis=1)
    slack, width = room
    soft = -width * np.logaddexp.reduce(np.column_stack((np.zeros(len(limits)), -limits / width)), axis=1)
    base = convolve1d(soft, kernel, mode=mode)
    # Leave some vertical slack near extension. Each minimum entering the
    # convolution at i includes residual[i], so their weighted mean cannot
    # exceed it. A final per-frame clamp would reintroduce the sharp corner.
    residual = np.minimum(0, limits.min(axis=1) - slack - base)
    return base + smooth_upper_bound(residual, kernel, mode)


class _RetargetRig:
    def __init__(self, m: Motion, bind: dict):
        names = labels(bind)
        self.idx = {name: i for i, name in enumerate(names)}
        self.rest = numeric(bind, "rest", (len(names), 3))
        self.matrices = np.broadcast_to(np.eye(4), (m.count, len(names), 4, 4)).copy()
        self.points = np.zeros((m.count, len(names), 3))

    def bp(self, name):
        return self.rest[self.idx[name]]

    def rel(self, start, end):
        return self.bp(end) - self.bp(start)

    def at(self, name):
        return self.points[:, self.idx[name]]

    def rotation(self, name):
        return self.matrices[:, self.idx[name], :3, :3]

    def put(self, name, p, q):
        i = self.idx[name]
        self.points[:, i] = p
        self.matrices[:, i, :3, :3] = q
        self.matrices[:, i, :3, 3] = p - mv(q, self.bp(name))

    def child(self, name, parent):
        return self.at(parent) + mv(self.rotation(parent), self.rel(parent, name))

    def pivot(self, name, parent, q):
        self.put(name, self.child(name, parent), q)

    def adapt(self, offset, reference, q):
        return q @ swing(unit(offset), unit(reference))


def _validate_retarget_inputs(m: Motion, bind: dict, profile: dict, camera):
    if unknown := set(profile) - set(PROFILE):
        raise ValueError(f"unknown profile keys: {sorted(unknown)}")
    alignment = profile.get("wrist_alignment", "none")
    if alignment not in ALIGNMENTS:
        raise ValueError("wrist_alignment must be none, world or camera")
    if alignment == "camera" and camera is None:
        raise ValueError("camera wrist_alignment requires a calibrated camera")
    limit = number(profile.get("clavicle_limit_deg", 0), "clavicle_limit_deg", 0, 15)
    if limit and (alignment == "none" or limit < 0.01):
        raise ValueError("clavicle_limit_deg requires wrist_alignment and a limit of at least 0.01 degrees")
    if not limit and "arm_clearance" in profile:
        raise ValueError("arm_clearance requires a positive clavicle_limit_deg")
    require(bind, "names", "rest", "R", "L")
    require(m.data, "height")
    require(m.index, *(name for name in TARGET if name.endswith((".L", ".R"))))
    return alignment, limit


def _solve_legs(rig: _RetargetRig, m: Motion, bind: dict, profile: dict, rot, frames, base, center, anticipate, loop, room):
    pos = m.point
    lift = number(profile.get("pelvis_lift_m", 0), "pelvis_lift_m", -0.2, 0.2)
    clearance = number(profile.get("clearance_m", 0.0003), "clearance_m", 0, 0.05)
    pelvis = pos("Spine") - mv(base, center - rig.bp("Hips")) + lift * Z
    legs, gaps = [], []
    pivots = manual_pivots(m, profile)
    for k, side in enumerate(SIDES):
        b, c, e, f = [name + "." + side for name in ("Thigh", "Shin", "Foot", "Toe")]
        upper, lower = norm(rig.rel(b, c)), norm(rig.rel(c, e))
        target = pos(e).copy()
        if side in pivots:
            entry = pivots[side]
            start, stop = entry["frames"]
            if not 0 <= start < stop < m.count:
                raise ValueError("forefoot pivot outside motion")
            delta = m.rest[m.index[f]] - m.rest[m.index[e]] - rig.rel(e, f)
            correction = number(entry.get("y_m", 0), "y_m", -0.2, 0.2)
            plate = mv(rot(e), delta) + correction * Y
            target[:, :2] += ease((frames - start) / (stop - start))[:, None] * plate[:, :2]
        samples = numeric(bind, side, (len(bind[side]), 3))
        if not len(samples) or np.any((samples[:, 2] < 0) | (samples[:, 2] > 1)):
            raise ValueError("expected sole samples with toe weights in [0,1]")
        floor = sole_depth(samples, rot(e), rot(f), rig.rel(e, f)) + clearance
        target[:, 2] = floor + np.maximum(0.0, pos(e)[:, 2] - m.data["height"][:, k])
        target[:, :2] = over_pad(m, side, target, samples, rig.rel(e, f), rot(e), rot(f))
        offset = mv(base, rig.rel("Hips", b))
        radius2 = (upper + lower - 0.00065) ** 2 - norm((target - (pelvis + offset))[:, :2]) ** 2
        gaps.append(target[:, 2] + np.sqrt(np.maximum(0.001, radius2)) - (pelvis + offset)[:, 2])
        legs.append((b, c, e, f, offset, target, upper, lower))
    if anticipate:
        pelvis += Z * pelvis_correction(gaps, m.fps, loop, room)[:, None]
    else:
        # Preserve already frozen 0.1 and 0.2 target states.
        ceiling = -0.001 * np.logaddexp(0, -np.stack(gaps, 1).min(1) / 0.001)
        pelvis += Z * np.minimum(ceiling, blur(ceiling, 2.0))[:, None]
    if "pelvis_edits" in bind:
        edits = numeric(bind, "pelvis_edits", (len(bind["pelvis_edits"]), 4))
        ids = edits[:, 0].astype(int)
        if np.any(ids != edits[:, 0]) or np.any((ids < 0) | (ids >= m.count)) or len(np.unique(ids)) != len(ids):
            raise ValueError("invalid pelvis edit frames")
        pelvis[ids] += edits[:, 1:]
    rig.put("Hips", pelvis, base)
    goals = {}
    for b, c, e, f, _, target, upper, lower in legs:
        start = rig.child(b, "Hips")
        knee, ankle, q1, q2 = leg(start, pos(e), rot(b), rot(c), target, upper, lower)
        rig.put(b, start, rig.adapt(rig.rel(b, c), -Z, q1))
        rig.put(c, knee, rig.adapt(rig.rel(c, e), -Z, q2))
        rig.put(e, ankle, rot(e))
        rig.pivot(f, e, rot(f))
        goals[e] = target
    return goals


def _solve_torso_and_followers(rig: _RetargetRig, m: Motion, rot, base, center, frames, followers):
    pos = m.point
    spine, chest = rot("Spine"), rot("UpperChest")
    line = (
        mv(base, rig.bp("Spine") - center)
        + mv(spine, rig.rel("Spine", "Chest"))
        + mv(chest, 0.5 * (rig.bp("UpperArm.L") + rig.bp("UpperArm.R")) - rig.bp("Chest"))
    )
    correction = fraction(swing(unit(line), unit(pos("UpperChest") - pos("Spine"))), 0.66)
    spine = correction @ spine
    chest = correction @ chest
    rig.pivot("Spine", "Hips", spine)
    rig.pivot("Chest", "Spine", chest)
    head = rot("Head")
    rig.pivot("Neck", "Chest", blend(chest, head, 0.55))
    rig.pivot("Head", "Neck", head)
    for name, delay in followers.items():
        if type(delay) is not int or not 0 <= delay < m.count:
            raise ValueError("head follower delay must be an integer frame count")
        delayed = head[np.maximum(0, frames - delay)]
        rig.pivot(name, "Head", blend(head, smooth_rotation(delayed, 1.8), 0.83))
    return chest


def _prepare_arm_reach(rig: _RetargetRig, m: Motion, profile: dict, rot, chest, alignment, limit, camera, loop):
    pos = m.point
    arms, links, goals, offsets = [], [], [], []
    for side in SIDES:
        b, c, e, f = [name + "." + side for name in ("Clavicle", "UpperArm", "Forearm", "Hand")]
        rig.pivot(b, "Chest", blend(chest, rot(b), 0.86))
        if limit:
            arms.append(np.stack([rig.at(b), rig.child(c, b), unit(pos(e) - pos(c)), unit(pos(f) - pos(e))], axis=1))
            links.append([norm(rig.rel(b, c)), norm(rig.rel(c, e)), norm(rig.rel(e, f))])
            goals.append(pos(f))
            tips = []
            for digit in DIGITS:
                one, two = f"{digit}1.{side}", f"{digit}2.{side}"
                tips.append(mv(rot(f), rig.rel(f, one)) + mv(rot(one), rig.rel(one, two)))
            offsets.append(np.stack(tips, axis=1))
    if not limit:
        return arms, links, None, None
    from . import reach

    guards = reach.guides(profile, rig.at("Chest"), chest)
    solved = reach.fit(
        np.stack(arms, axis=1), np.array(links), np.stack(goals, axis=1), np.stack(offsets, axis=1),
        guards, float(m.fps), limit, camera if alignment == "camera" else None, loop,
    )
    return arms, links, guards, solved


def _solve_arms_and_hands(rig: _RetargetRig, m: Motion, profile: dict, rot, chest, frames, alignment, limit, camera, loop):
    pos = m.point
    directions = {
        f"{part}.{side}": np.broadcast_to(np.eye(3), (m.count, 3, 3))
        for side in SIDES
        for part in ("UpperArm", "Forearm")
    }
    adjust_arms(directions, frames, profile.get("arm_edits", []))
    arms, links, guards, solved = _prepare_arm_reach(rig, m, profile, rot, chest, alignment, limit, camera, loop)
    wrist_goals = {}
    for index, (side, sign) in enumerate(zip(SIDES, (-1, 1), strict=True)):
        b, c, e, f = [name + "." + side for name in ("Clavicle", "UpperArm", "Forearm", "Hand")]
        original = (unit(pos(e) - pos(c)), unit(pos(f) - pos(e)))
        aligned = original
        lengths: tuple[float, ...] | list[float] = ()
        if limit:
            assert solved is not None
            lengths = links[index][1:]
            direction = unit(rig.child(c, b) - rig.at(b))
            rig.pivot(b, "Chest", swing(direction, solved[:, index, 0]) @ rig.rotation(b))
            aligned = (solved[:, index, 1], solved[:, index, 2])
        elif alignment != "none":
            lengths = (norm(rig.rel(c, e)), norm(rig.rel(e, f)))
            aligned = wrist.align(
                rig.child(c, b),
                original,
                lengths,
                pos(f),
                float(m.fps),
                camera=camera if alignment == "camera" else None,
                loop=loop,
            )
        for key, end, axis, aim in zip((c, e), (e, f), original, aligned, strict=True):
            orientation = swing(axis, mv(directions[key], aim))
            rig.pivot(key, b if key == c else c, orientation @ rig.adapt(rig.rel(key, end), sign * X, rot(key)))
            if key == e:
                rig.pivot(f, e, orientation @ rot(f))
        if alignment != "none":
            source = unit(arms[index][:, 1] - arms[index][:, 0]) if limit else None
            wrist_goals[side] = (pos(f), sum(lengths), source)
        for finger in DIGITS:
            parent = f
            for i in (1, 2):
                key = f"{finger}{i}.{side}"
                rig.pivot(key, parent, rig.rotation(f) @ rot(f).swapaxes(-1, -2) @ rot(key))
                parent = key
    return wrist_goals, guards


def _wrist_report(rig, goals, camera):
    result = {}
    for side, (target, length, source) in goals.items():
        upper = rig.at(f"UpperArm.{side}")
        result[side] = wrist.distances(rig.at(f"Hand.{side}"), target, upper, length, camera)
        if source is not None:
            direction = unit(upper - rig.at(f"Clavicle.{side}"))
            angle = np.arccos(np.clip((source * direction).sum(axis=-1), -1, 1))
            result[side]["max_clavicle_deg"] = float(np.rad2deg(angle.max()))
    return result


def _solve_panels(rig: _RetargetRig, m: Motion, base, panels):
    for i, name in enumerate(panels):
        theta = i * np.pi / (len(panels) / 2.0)
        radial = np.array([np.sin(theta), -np.cos(theta), 0.0])
        angle = np.zeros(m.count)
        for side, sign in zip(SIDES, (-1, 1), strict=True):
            thigh = mv(base.swapaxes(-1, -2), rig.at("Shin." + side) - rig.at("Thigh." + side))
            elevation = np.rad2deg(np.arccos(np.clip(unit(thigh) @ (-Z), -1, 1)))
            direction = unit(thigh * [1, 1, 0] + X * sign * 0.184)
            sector = np.maximum(0, ((direction * radial).sum(-1) + 0.36) / 1.36) ** 2.28
            angle = np.maximum(angle, sector * np.maximum(elevation - 19.0, 0) * 0.937)
        tilt = np.minimum(86.0, blur(angle, 1.86) + 0.75 * blur(np.gradient(angle), 2))
        rig.pivot(name, "Hips", base @ turn(np.cross(-Z, radial), tilt))


def retarget_parents(names, followers=(), panels=()):
    """Parent index array [-1 for Root] matching _RetargetRig's forward kinematics hierarchy."""
    idx = {str(n): i for i, n in enumerate(names)}
    parent_name = {
        "Hips": "Root",
        "Spine": "Hips",
        "Chest": "Spine",
        "Neck": "Chest",
        "Head": "Neck",
    }
    for name in followers:
        parent_name[str(name)] = "Head"
    for name in panels:
        parent_name[str(name)] = "Hips"
    for side in SIDES:
        parent_name[f"Thigh.{side}"] = "Hips"
        parent_name[f"Shin.{side}"] = f"Thigh.{side}"
        parent_name[f"Foot.{side}"] = f"Shin.{side}"
        parent_name[f"Toe.{side}"] = f"Foot.{side}"
        parent_name[f"Clavicle.{side}"] = "Chest"
        parent_name[f"UpperArm.{side}"] = f"Clavicle.{side}"
        parent_name[f"Forearm.{side}"] = f"UpperArm.{side}"
        parent_name[f"Hand.{side}"] = f"Forearm.{side}"
        for digit in DIGITS:
            parent_name[f"{digit}1.{side}"] = f"Hand.{side}"
            parent_name[f"{digit}2.{side}"] = f"{digit}1.{side}"
    return np.array([idx[parent_name[str(n)]] if str(n) in parent_name else -1 for n in names], dtype=np.int64)


def _project_target(rig, bind, followers, panels, fps, options):
    parent = np.asarray(bind["parent"]) if "parent" in bind else retarget_parents(rig.idx, followers, panels)
    # A boundary value (especially safety=1) can round up when the take is stored.
    # Retry from the original motion with a small margin only if the actual float32 poses need it.
    attempts = [options]
    if options.get("safety", 0) > 0.999:
        attempts.append({**options, "safety": 0.999})
    for limits in attempts:
        matrices, points, report = project_motion_limits(rig.matrices, rig.rest, parent, fps, **limits)
        stored = matrices.astype("f").astype(float)
        loaded = np.einsum("tnij,nj->tni", stored[..., :3, :3], rig.rest) + stored[..., :3, 3]
        peak, energy = motion_peaks(stored, loaded, parent, fps)
        if peak <= report["limit_deg_s"] and energy <= report["limit_j_kg"]:
            if report["clamped_intervals"]:
                rig.matrices, rig.points = matrices, points
            report.update(peak_deg_s=round(peak, 4), max_mean_energy_j_kg=round(energy, 4))
            return report
    raise ValueError("motion_limits exceeded at float32 precision, lower safety or relax the limits")


def retarget(
    m: Motion,
    bind: dict,
    profile: dict,
    *,
    anticipate=True,
    loop=False,
    camera=None,
    max_deg_s=None,
    max_energy=None,
):
    """Solve FK and IK. Only an explicit motion_limits profile or keyword opts into projection."""
    alignment, limit = _validate_retarget_inputs(m, bind, profile, camera)
    options = profile.get("motion_limits", {})
    check_motion_limits(options)
    overrides = {key: val for key, val in (("max_deg_s", max_deg_s), ("max_energy", max_energy)) if val is not None}
    room = numeric(m.data, "leg_room", (2,)) if "leg_room" in m.data else LEG_ROOM
    rig = _RetargetRig(m, bind)
    followers = profile.get("followers", {})
    panels = profile.get("panels", [])
    all_names = [*TARGET, *followers, *panels]
    if len(all_names) != len(rig.idx) or set(all_names) != set(rig.idx):
        raise ValueError("bind must contain the required body and only the declared followers and panels")
    frames = np.arange(m.count)
    rot = shod(m, bind)
    rig.put("Root", np.zeros((m.count, 3)), np.eye(3))
    base = rot("Hips")
    center = 0.5 * (rig.bp("Thigh.L") + rig.bp("Thigh.R"))
    ankle_goals = _solve_legs(rig, m, bind, profile, rot, frames, base, center, anticipate, loop, room)
    chest = _solve_torso_and_followers(rig, m, rot, base, center, frames, followers)
    wrist_goals, guards = _solve_arms_and_hands(rig, m, profile, rot, chest, frames, alignment, limit, camera, loop)
    _solve_panels(rig, m, base, panels)
    if not np.isfinite(rig.matrices).all() or not np.isfinite(rig.points).all():
        raise ValueError("non-finite retarget result")
    limits_report = None
    if "motion_limits" in profile or overrides:
        limits_report = _project_target(rig, bind, followers, panels, float(m.fps), {**options, **overrides})
    result = dict(
        mat=rig.matrices.astype("f"),
        points=rig.points.astype("f"),
        names=bind["names"],
        src=m.points.astype("f"),
        snames=m.data["names"],
    )
    miss = [norm(goal - rig.at(name)) for name, goal in ankle_goals.items()]
    report = {"max_ankle_goal_error_m": float(np.max(miss))}
    if limits_report is not None:
        report["motion_limits"] = limits_report
    if wrist_goals:
        wrist_report = _wrist_report(rig, wrist_goals, camera)
        report["wrist_alignment"] = {"mode": alignment, "from_actor": wrist_report}
        if limit:
            from . import reach

            if limits_report is not None:
                guards = reach.guides(profile, rig.at("Chest"), rig.rotation("Chest"))
            report["wrist_alignment"].update(
                clavicle_limit_deg=limit, clearance_guides=reach.clearance_report(rig.at, guards)
            )
            if camera is not None:
                report["wrist_alignment"]["framing"] = {
                    "actor": reach.framing(camera, m.point), "target": reach.framing(camera, rig.at)
                }
    return result, report
