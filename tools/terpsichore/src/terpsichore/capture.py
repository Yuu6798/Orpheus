"""Recompose fitted body and arm tracks with support, palm and finger constraints."""

import numpy as np

from .camera import Camera
from .hands import arm, euler, fingers, mix
from .kinematics import Z, blend, blur, ease, leg, norm, swing, unit
from .motion import MAX_FRAMES, SIDES, numeric, require
from .skeleton import Body, assemble


def feet(angles, markers, stamps):
    """Pitch is split between the heel lift and toe bend near the floor."""
    yaw, tip = angles.T
    toe = blur(tip - np.maximum(tip, 0.0) * (1.0 - ease((markers[:, 2] - 0.168) / 0.083)), 1.0)
    heel = 0.112 * np.cos(tip) + np.maximum(0.068 * np.sin(tip), -0.045 * np.sin(tip))
    front = 0.09 * np.sin(tip) + 0.072 * np.cos(tip) + 0.040 * np.cos(toe) + np.maximum(0.065 * np.sin(toe), 0)
    floor = np.maximum(heel, front)
    target = markers.copy()
    target[:, 2] = np.maximum(floor, target[:, 2])
    for k in np.unique(stamps):
        if not k:
            continue
        same = stamps == k
        target[same, :2] = np.median(target[same, :2], axis=0)
        target[same, 2] = np.where(markers[same, 2] - floor[same] < 0.0005, floor[same], markers[same, 2])
    return target, euler(yaw, 0, tip), euler(yaw, 0, toe), floor


def check_tracks(fit, arms, marks, edits):
    require(fit, "P")
    n = len(fit["P"])
    if not 3 <= n <= MAX_FRAMES:
        raise ValueError("invalid fitted track length")
    for data, fields in [
        (
            fit,
            {
                "P": (3,),
                "S": (3,),
                "H": (2, 3),
                "A": (2, 3),
                "hip": (3, 3),
                "head": (3, 3),
                "chest": (3, 3),
                "Q": (2, 3, 3),
                "R": (2, 3, 3),
                "foot": (2, 2),
                "stamps": (2,),
            },
        ),
        (arms, {"clav": (2, 3, 3), "u": (2, 3), "v": (2, 3), **{k: (2, 3) for k in ("W", "E") if k in arms}}),
        (marks, {"xy": (17, 2), "quality": (17,)}),
    ]:
        require(data, *fields)
        for field, shape in fields.items():
            numeric(data, field, (n, *shape), integral=field == "stamps")
    require(marks, "full")
    passes = len(marks["full"])
    if not 1 <= passes <= 8:
        raise ValueError("expected one to eight normalized whole-body passes")
    numeric(marks, "full", (passes, n, 133, 4))
    if np.any(fit["stamps"] < 0):
        raise ValueError("invalid support stamps")
    for key in edits:
        shapes = {"pelvis": (n, 3), "palm": (n, 2, 4), "pointing": (n, 2, 4), "curl": (n, 2), "foot_lock": (n, 2)}
        if key == "directions":
            shape = (len(edits[key]), n, 2, 4)
        elif key in shapes:
            shape = shapes[key]
        else:
            raise ValueError(f"unknown correction track {key}")
        a = numeric(edits, key, shape)
        if key != "pelvis":
            w = a[..., 3] if a.ndim >= 3 else a
            if np.min(w) < 0 or np.max(w) > 1:
                raise ValueError(f"weight out of range for {key}")
    return n


def capture(fit, arms, marks, edits, body: Body, fps, camera: Camera):
    n = check_tracks(fit, arms, marks, edits)
    hip, head, chest = fit["hip"], fit["head"], fit["chest"]
    torso = unit(fit["S"] - fit["P"])
    targets = []
    height = []
    poses = {}
    for k, side in enumerate(SIDES):
        ankle, foot, toe, floor = feet(fit["foot"][:, k], fit["A"][:, k], fit["stamps"][:, k])
        if "foot_lock" in edits:
            lock = edits["foot_lock"][:, k]
            if np.any(lock):
                if not np.any(lock == 1):
                    raise ValueError("forefoot lock requires at least one fully locked frame")
                fixed = np.median(ankle[lock == 1, :2], axis=0)
                ankle[:, :2] = mix(ankle[:, :2], fixed, lock)
                ankle[:, 2] = mix(ankle[:, 2], floor, lock)
        targets.append(ankle)
        height.append(floor)
        poses["Foot." + side] = foot
        poses["Toe." + side] = toe

    target = np.stack(targets, 1)
    horizontal = norm((target - fit["H"])[..., :2])
    reach = (body.thigh + body.shank - 0.00030) ** 2 - horizontal**2
    gap = target[..., 2] + np.sqrt(np.maximum(0.001, reach)) - fit["H"][..., 2]
    change = np.minimum(gap.min(1), 0.0)
    change = -0.0007 * np.logaddexp(0, -change / 0.0007) + 0.00048
    correction = np.minimum(change, blur(change, 2.3))[:, None] * Z
    if "pelvis" in edits:
        correction += edits["pelvis"]
    center = fit["P"] + correction
    starts = fit["H"] + correction[:, None, :]
    spine = blend(hip, chest, 0.42)
    upper = swing(chest[:, :, 2], torso) @ chest
    poses.update(
        Hips=hip, Spine=swing(spine[:, :, 2], torso) @ spine, Chest=upper, UpperChest=chest, Neck=upper, Head=head
    )
    confidence = []
    curls = []
    for k, (side, sign) in enumerate(zip(SIDES, (-1, 1))):
        clav = arms["clav"][:, k]
        first = 112 if side == "R" else 91
        u, v, w, score = arm(
            clav,
            arms["u"][:, k],
            arms["v"][:, k],
            sign,
            marks["full"][:, :, first : first + 21],
            marks["xy"][:, 10 - k],
            540.0 / camera.pixels[0],
            edits,
            k,
        )
        curl = edits["curl"][:, k] if "curl" in edits else np.full(n, 0.18)
        tips = fingers(w, sign, curl, edits["pointing"][:, k] if "pointing" in edits else None)
        confidence.append(score)
        curls.append(curl)
        _, ankle, thigh, shin = leg(
            starts[:, k],
            fit["A"][:, k] + correction,
            fit["Q"][:, k],
            fit["R"][:, k],
            target[:, k],
            body.thigh,
            body.shank,
        )
        if norm(ankle - target[:, k]).max() > 0.0002:
            raise ValueError("ankle outside leg reach, check fitted proportions and anchors")
        for name, rotation in dict(
            Clavicle=clav, UpperArm=u, Forearm=v, Hand=w, Thigh=thigh, Shin=shin, **tips
        ).items():
            poses[name + "." + side] = rotation
    actor = assemble(
        body,
        fps,
        center - 0.03 * hip[:, :, 2],
        poses,
        support=fit["stamps"],
        height=np.stack(height, 1),
        wrist_confidence=np.stack(confidence, 1),
        fist=np.stack(curls, 1),
        cam=camera.parameters,
    )
    for k, side in enumerate(SIDES):
        if norm(actor.point("Foot." + side) - target[:, k]).max() > 0.0002:
            raise ValueError("fit and actor leg lengths disagree")
        for field, name in (("E", "Forearm"), ("W", "Hand")):
            if (
                field in arms
                and norm(actor.point(name + "." + side) - arms[field][:, k] - correction).max() > 1.0e-5
            ):
                raise ValueError(f"fit and actor {name} lengths disagree")
    actor.data["project"] = camera.landmarks(actor)
    return actor
