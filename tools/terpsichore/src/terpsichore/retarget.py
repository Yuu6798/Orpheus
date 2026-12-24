"""Retarget a motion to a humanoid bind pose, separating timed edits from the solver."""

import numpy as np
from scipy.ndimage import convolve1d

from . import wrist
from .contract import ALIGNMENTS, PROFILE, TARGET
from .kinematics import (
    X,
    Y,
    Z,
    blend,
    blur,
    ease,
    fraction,
    leg,
    norm,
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


def retarget(m: Motion, bind: dict, profile: dict, *, anticipate=True, loop=False, camera=None):
    """FK for the torso and hands, two-link knee solve with corrected pelvis height."""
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
    room = numeric(m.data, "leg_room", (2,)) if "leg_room" in m.data else LEG_ROOM
    names = labels(bind)
    idx = {name: i for i, name in enumerate(names)}
    rest = numeric(bind, "rest", (len(names), 3))
    followers = profile.get("followers", {})
    panels = profile.get("panels", [])
    require(m.index, *(name for name in TARGET if name.endswith((".L", ".R"))))
    all_names = [*TARGET, *followers, *panels]
    if len(all_names) != len(idx) or set(all_names) != set(idx):
        raise ValueError("bind must contain the required body and only the declared followers and panels")
    frames = np.arange(m.count)
    matrices = np.broadcast_to(np.eye(4), (m.count, len(names), 4, 4)).copy()
    points = np.zeros((m.count, len(names), 3))
    pos = m.point
    rot = shod(m, bind)

    def bp(name):
        return rest[idx[name]]

    def rel(start, end):
        return bp(end) - bp(start)

    def at(name):
        return points[:, idx[name]]

    def rotation(name):
        return matrices[:, idx[name], :3, :3]

    def put(name, p, q):
        i = idx[name]
        points[:, i] = p
        matrices[:, i, :3, :3] = q
        matrices[:, i, :3, 3] = p - mv(q, bp(name))

    def child(name, parent):
        return at(parent) + mv(rotation(parent), rel(parent, name))

    def pivot(name, parent, q):
        put(name, child(name, parent), q)

    def adapt(offset, reference, q):
        return q @ swing(unit(offset), unit(reference))

    put("Root", np.zeros((m.count, 3)), np.eye(3))
    base = rot("Hips")
    center = 0.5 * (bp("Thigh.L") + bp("Thigh.R"))
    lift = number(profile.get("pelvis_lift_m", 0), "pelvis_lift_m", -0.2, 0.2)
    clearance = number(profile.get("clearance_m", 0.0003), "clearance_m", 0, 0.05)
    pelvis = pos("Spine") - mv(base, center - bp("Hips")) + lift * Z
    legs = []
    gaps = []
    pivots = manual_pivots(m, profile)
    for k, side in enumerate(SIDES):
        b, c, e, f = [name + "." + side for name in ("Thigh", "Shin", "Foot", "Toe")]
        upper, lower = norm(rel(b, c)), norm(rel(c, e))
        target = pos(e).copy()
        if side in pivots:
            entry = pivots[side]
            start, stop = entry["frames"]
            if not 0 <= start < stop < m.count:
                raise ValueError("forefoot pivot outside motion")
            delta = m.rest[m.index[f]] - m.rest[m.index[e]] - rel(e, f)
            correction = number(entry.get("y_m", 0), "y_m", -0.2, 0.2)
            plate = mv(rot(e), delta) + correction * Y
            target[:, :2] += ease((frames - start) / (stop - start))[:, None] * plate[:, :2]
        samples = numeric(bind, side, (len(bind[side]), 3))
        if not len(samples) or np.any((samples[:, 2] < 0) | (samples[:, 2] > 1)):
            raise ValueError("expected sole samples with toe weights in [0,1]")
        floor = sole_depth(samples, rot(e), rot(f), rel(e, f)) + clearance
        target[:, 2] = floor + np.maximum(0.0, pos(e)[:, 2] - m.data["height"][:, k])
        target[:, :2] = over_pad(m, side, target, samples, rel(e, f), rot(e), rot(f))
        offset = mv(base, rel("Hips", b))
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
    put("Hips", pelvis, base)
    miss = []
    for b, c, e, f, _, target, upper, lower in legs:
        start = child(b, "Hips")
        knee, ankle, q1, q2 = leg(start, pos(e), rot(b), rot(c), target, upper, lower)
        put(b, start, adapt(rel(b, c), -Z, q1))
        put(c, knee, adapt(rel(c, e), -Z, q2))
        put(e, ankle, rot(e))
        pivot(f, e, rot(f))
        miss.append(norm(target - ankle))

    spine = rot("Spine")
    chest = rot("UpperChest")
    line = (
        mv(base, bp("Spine") - center)
        + mv(spine, rel("Spine", "Chest"))
        + mv(chest, 0.5 * (bp("UpperArm.L") + bp("UpperArm.R")) - bp("Chest"))
    )
    correction = fraction(swing(unit(line), unit(pos("UpperChest") - pos("Spine"))), 0.66)
    spine = correction @ spine
    chest = correction @ chest
    pivot("Spine", "Hips", spine)
    pivot("Chest", "Spine", chest)
    head = rot("Head")
    pivot("Neck", "Chest", blend(chest, head, 0.55))
    pivot("Head", "Neck", head)
    for name, delay in followers.items():
        if type(delay) is not int or not 0 <= delay < m.count:
            raise ValueError("head follower delay must be an integer frame count")
        delayed = head[np.maximum(0, frames - delay)]
        pivot(name, "Head", blend(head, smooth_rotation(delayed, 1.8), 0.83))

    directions = {
        f"{part}.{side}": np.broadcast_to(np.eye(3), (m.count, 3, 3))
        for side in SIDES
        for part in ("UpperArm", "Forearm")
    }
    adjust_arms(directions, frames, profile.get("arm_edits", []))
    wrist_report = {}
    arms, links, goals, offsets = [], [], [], []
    for side in SIDES:
        b, c, e, f = [name + "." + side for name in ("Clavicle", "UpperArm", "Forearm", "Hand")]
        pivot(b, "Chest", blend(chest, rot(b), 0.86))
        if limit:
            arms.append(np.stack([at(b), child(c, b), unit(pos(e) - pos(c)), unit(pos(f) - pos(e))], axis=1))
            links.append([norm(rel(b, c)), norm(rel(c, e)), norm(rel(e, f))])
            goals.append(pos(f))
            tips = []
            for digit in DIGITS:
                one, two = f"{digit}1.{side}", f"{digit}2.{side}"
                tips.append(mv(rot(f), rel(f, one)) + mv(rot(one), rel(one, two)))
            offsets.append(np.stack(tips, axis=1))
    if limit:
        from . import reach

        guards = reach.guides(profile, at("Chest"), chest)
        solved = reach.fit(
            np.stack(arms, axis=1), np.array(links), np.stack(goals, axis=1), np.stack(offsets, axis=1),
            guards, float(m.fps), limit, camera if alignment == "camera" else None, loop,
        )
    for index, (side, sign) in enumerate(zip(SIDES, (-1, 1))):
        b, c, e, f = [name + "." + side for name in ("Clavicle", "UpperArm", "Forearm", "Hand")]
        original = (unit(pos(e) - pos(c)), unit(pos(f) - pos(e)))
        aligned = original
        if limit:
            lengths = links[index][1:]
            direction = unit(child(c, b) - at(b))
            pivot(b, "Chest", swing(direction, solved[:, index, 0]) @ rotation(b))
            aligned = (solved[:, index, 1], solved[:, index, 2])
        elif alignment != "none":
            lengths = (norm(rel(c, e)), norm(rel(e, f)))
            aligned = wrist.align(
                child(c, b),
                original,
                lengths,
                pos(f),
                float(m.fps),
                camera=camera if alignment == "camera" else None,
                loop=loop,
            )
        for key, end, axis, aim in zip((c, e), (e, f), original, aligned):
            orientation = swing(axis, mv(directions[key], aim))
            pivot(key, b if key == c else c, orientation @ adapt(rel(key, end), sign * X, rot(key)))
            if key == e:
                pivot(f, e, orientation @ rot(f))
        if alignment != "none":
            wrist_report[side] = wrist.distances(at(f), pos(f), at(c), sum(lengths), camera)
            if limit:
                source = unit(arms[index][:, 1] - arms[index][:, 0])
                angle = np.arccos(np.clip((source * unit(at(c) - at(b))).sum(axis=-1), -1, 1))
                wrist_report[side]["max_clavicle_deg"] = float(np.rad2deg(angle.max()))
        for finger in DIGITS:
            parent = f
            for i in (1, 2):
                key = f"{finger}{i}.{side}"
                pivot(key, parent, rotation(f) @ rot(f).swapaxes(-1, -2) @ rot(key))
                parent = key

    for i, name in enumerate(panels):
        theta = i * np.pi / (len(panels) / 2.0)
        radial = np.array([np.sin(theta), -np.cos(theta), 0.0])
        angle = np.zeros(m.count)
        for side, sign in zip(SIDES, (-1, 1)):
            thigh = mv(base.swapaxes(-1, -2), at("Shin." + side) - at("Thigh." + side))
            elevation = np.rad2deg(np.arccos(np.clip(unit(thigh) @ (-Z), -1, 1)))
            direction = unit(thigh * [1, 1, 0] + X * sign * 0.184)
            sector = np.maximum(0, ((direction * radial).sum(-1) + 0.36) / 1.36) ** 2.28
            angle = np.maximum(angle, sector * np.maximum(elevation - 19.0, 0) * 0.937)
        tilt = np.minimum(86.0, blur(angle, 1.86) + 0.75 * blur(np.gradient(angle), 2))
        pivot(name, "Hips", base @ turn(np.cross(-Z, radial), tilt))
    if not np.isfinite(matrices).all() or not np.isfinite(points).all():
        raise ValueError("non-finite retarget result")
    result = dict(
        mat=matrices.astype("f"),
        points=points.astype("f"),
        names=bind["names"],
        src=m.points.astype("f"),
        snames=m.data["names"],
    )
    report = {"max_ankle_goal_error_m": float(np.max(miss))}
    if wrist_report:
        report["wrist_alignment"] = {"mode": alignment, "from_actor": wrist_report}
        if limit:
            report["wrist_alignment"].update(
                clavicle_limit_deg=limit, clearance_guides=reach.clearance_report(at, guards)
            )
            if camera is not None:
                report["wrist_alignment"]["framing"] = {
                    "actor": reach.framing(camera, pos), "target": reach.framing(camera, at)
                }
    return result, report
