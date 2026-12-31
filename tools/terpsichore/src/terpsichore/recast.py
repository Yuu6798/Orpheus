"""Retarget only the confirmed poses of a sealed video ledger. No source media or assembly code."""

from fractions import Fraction

import numpy as np

from .anticipate import NAMES, PARENT, Retarget, lengths
from .contract import SIDES
from .jobs import new_output, read, write
from .motion import MAX_FRAMES, Motion, arrays, number, numeric, sha256


def target_rig(path):
    manifest = read(path / "manifest.json")
    if manifest["schema_version"] != "daedalus-manifest/0.1" or manifest["accepted"] is not False:
        raise ValueError("expected a sealed Daedalus take")
    for name in ("bind.npz", "skeleton.json", "playback.json"):
        if sha256(path / name) != manifest["files"][name]:
            raise ValueError("target rig checksum mismatch")
    sk = read(path / "skeleton.json")
    index = [sk["names"].index(n) for n in NAMES]
    if [sk["parent"][i] for i in index] != [-1, *(index[p] for p in PARENT[1:])]:
        raise ValueError("expected Daedalus body hierarchy")
    rest = np.asarray(sk["rest"], float)[index]
    bind = arrays(path / "bind.npz")
    if rest.shape != (len(NAMES), 3) or not np.isfinite(rest).all():
        raise ValueError("invalid target rig")
    for i, name in enumerate(NAMES):
        if name != "UpperChest" and not np.array_equal(rest[i], bind["rest"][bind["names"].tolist().index(name)]):
            raise ValueError("bind geometry disagrees with skeleton")
    if any(read(path / "playback.json")["soles"][s] != "skinned_vertices" for s in SIDES):
        raise ValueError("measured shoe soles required")
    soles = {s: -float(numeric(bind, s, (len(bind[s]), 3))[:, 1].min()) for s in SIDES}
    for s in SIDES:
        number(soles[s], "ankle height", 0.001, 1.0)
    return rest, soles


def anchor_table(shots, total):
    row = []
    cursor = 0
    for i, shot in enumerate(shots, 1):
        first, last = shot["frame_range"]
        keys = shot["key_anchors"]
        if (
            shot["shot_id"] != i
            or first != cursor
            or not first <= last < total
            or shot["mode_basis"] != "reviewed_landmarks"
            or not 1 <= len(keys) <= 3
        ):
            raise ValueError("need contiguous shots with reviewed landmarks")
        prev = first - 1
        for key in keys:
            if type(key["frame"]) is not int or not prev < key["frame"] <= last:
                raise ValueError("key out of order or outside shot")
            if not isinstance(key["contacts"], list) or set(key["contacts"]) - set(SIDES):
                raise ValueError("unknown support")
            row.append((i, key["frame"], key["pose_id"]))
            prev = key["frame"]
        cursor = last + 1
    if cursor != total:
        raise ValueError("truncated ledger")
    return row


def read_cues(folder):
    ledger = read(folder / "video_ledger.json")
    source = ledger["source_provenance"]
    if (
        ledger["schema_version"] != "orpheus-video-ledger/0.1"
        or ledger["accepted"] is not False
        or source["category"] not in {"self_rendered", "self_ai_storyboard", "licensed_reference"}
        or not isinstance(source["creator_signature"], str)
        or not source["creator_signature"].strip()
    ):
        raise ValueError("signed ledger required")
    fps = Fraction(str(number(source["fps"], "fps", 1, 240))).limit_denominator(100000)
    total = source["total_frames"]
    if type(total) is not int or not 3 <= total <= MAX_FRAMES:
        raise ValueError("invalid ledger frame count")
    rows = anchor_table(ledger["shots"], total)
    file = folder / "key_anchors.npz"
    if sha256(file) != ledger["anchors_sha256"] or sha256(folder / "cameras.json") != ledger["cameras_sha256"]:
        raise ValueError("ledger checksum mismatch")
    data = arrays(file)
    if tuple(data["joint_names"].tolist()) != NAMES or any(
        data[field].tolist() != [row[i] for row in rows] for i, field in enumerate(("shot_id", "frame", "pose_id"))
    ):
        raise ValueError("anchor identity mismatch")
    shape = (len(NAMES), 3)
    rest = numeric(data, "rest_m", shape)
    poses = numeric(data, "joints_m", (len(rows), *shape))
    weights = numeric(data, "confidence", (len(rows), len(NAMES)))
    if np.min(weights) < 0 or np.max(weights) > 1 or np.max(abs(poses)) > 100:
        raise ValueError("invalid joint data")
    for i in (7, 10, 15, 18):
        if min(lengths(rest, i)) < 0.003:
            raise ValueError("invalid source limb")
    return ledger["shots"], fps, rest, poses, weights


def generate(shots, poses, actor):
    pieces = []
    cursor = 0
    support = np.zeros(2, dtype=int)
    for shot in shots:
        count = len(shot["key_anchors"])
        result = actor.cut(shot, poses[cursor : cursor + count])
        local = result["support"]
        result["support"] = np.where(local > 0, local + support, 0)
        support += local.max(axis=0)
        pieces.append(result)
        cursor += count
    return {k: np.concatenate([piece[k] for piece in pieces]) for k in pieces[0]}


def recast(ledger, take, profile, directory):
    with new_output(directory) as out:
        return _recast(ledger, take, profile, out)


def _recast(ledger, take, profile, out):
    plan = read(profile)
    if plan["schema_version"] != "orpheus-recast/0.1":
        raise ValueError("unknown recast profile")
    sources = [ledger / "video_ledger.json", take / "manifest.json", profile]
    before = [sha256(f) for f in sources]
    shots, fps, source, poses, confidence = read_cues(ledger)
    rest, soles = target_rig(take)
    actor = Retarget(source, rest, soles, plan, float(fps))
    data = generate(shots, poses, actor)
    tips = rest - rest[np.maximum(PARENT, 0)]
    for i in range(len(NAMES) - 1, 0, -1):
        tips[PARENT[i]] = rest[i] - rest[PARENT[i]]
    data.update(
        names=np.array(NAMES), parent=PARENT, rest=rest, tips=tips, fps=np.array([fps.numerator, fps.denominator])
    )
    motion = Motion(data)
    if before != [sha256(f) for f in sources]:
        raise ValueError("recast inputs changed")
    np.savez(out / "motion.npz", **data)
    report = dict(
        accepted=False,
        frames=motion.count,
        shots=len(shots),
        keys=len(poses),
        fps=data["fps"].tolist(),
        source_ledger_sha256=before[0],
        take_sha256=before[1],
        profile_sha256=before[2],
        motion_sha256=sha256(out / "motion.npz"),
        leg_scale={s: float(actor.leg_scale(s)) for s in SIDES},
        inferred_foot_keys=int((confidence[:, [12, 20]] == 0).sum()),
        support_samples=int((motion.support > 0).sum()),
        ankle_height_m=soles,
        max_support_error_mm=float(data["support_error_m"].max() * 1000),
        max_wrist_clamp_mm=float(data["wrist_error_m"].max() * 1000),
        peak_u_ant=float(data["u_ant"].max()),
        height_ratio=float(rest[5, 2] / source[5, 2]),
    )
    write(out / "retarget.json", report)
    return report
