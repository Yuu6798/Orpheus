"""From a finished performance to files that other engines read."""

from pathlib import Path

import numpy as np

from .body import soles
from .contract import BIND, CONTACTS, CUES, write
from .geometry import mv
from .plan import Gripping, Touching
from .skeleton import JOINTS, SIDES, TARGET
from .weapons import STATES

# BVH is read with +Y up and the figure looking along +Z, in centimetres.
UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
STILL_M = 1e-7


def fighter_files(folder, fighter, fps):
    """Everything about one fighter. Gives the matrices of the weapon for the viewer."""
    folder.mkdir(parents=True)
    stage, rig = fighter.stage, fighter.stage.rig
    rate, names = np.array([fps, 1], np.int64), np.array(JOINTS)
    write(folder / "bind.json", rig.record() | dict(schema_version=BIND))
    contacts = _contacts(fighter)
    write(folder / "contacts.json", dict(
        schema_version=CONTACTS, contacts=contacts, cuts=_spans(stage.t, fighter.plan.cuts),
        warps=_spans(stage.t, fighter.plan.warps), stops=[list(v[:2]) for v in fighter.clock.stops],
    ))  # fmt: skip
    np.savez(
        folder / "motion.npz", names=names, parent=rig.parent, rest=rig.rest, tips=rig.tips, points=stage.points,
        rotations=stage.turns, fps=rate, support=_standing(stage, contacts), height=_ankle_heights(stage),
    )  # fmt: skip
    matrices = _matrices(stage.points, stage.turns)
    np.savez(folder / "poses.npz", matrices=matrices, names=names, fps=rate)
    np.savez(folder / "target.npz", **_target(rig, stage))
    write_bvh(folder / "motion.bvh", rig, stage.points, stage.turns, fps)
    flat = stage.points.copy()
    flat[:, :, :2] += rig.at("Hips")[:2] - stage.points[:, :1, :2]
    write_bvh(folder / "motion_in_place.bvh", rig, flat, stage.turns, fps)
    if fighter.plan.weapon is not None:
        np.savez(folder / "props.npz", fps=rate, **props(fighter))


def _matrices(points, turns):
    out = np.zeros((*turns.shape[:-2], 4, 4))
    out[..., :3, :3], out[..., :3, 3], out[..., 3, 3] = turns, points, 1
    return out


def _target(rig, stage):
    """The joints that Terpsichore and Daedalus exchange: a world root and one chest joint."""
    points, turns = np.zeros((len(stage.t), len(TARGET), 3)), np.zeros((len(stage.t), len(TARGET), 3, 3))
    turns[:, 0] = np.eye(3)
    rows = [rig.index[n] for n in TARGET[1:]]
    points[:, 1:], turns[:, 1:] = stage.points[:, rows], stage.turns[:, rows]
    # A joint moves the points that lie around it at rest: mat @ rest is where they are now.
    rest = np.concatenate([np.zeros((1, 3)), rig.rest[rows]])
    return dict(names=np.array(TARGET), mat=_matrices(points - mv(turns, rest), turns), points=points)


def _contacts(fighter):
    """What is said to stay where it is, with the frames in which it does."""
    plan, t, out = fighter.plan, fighter.stage.t, []
    for hold in (*plan.holds["Foot.R"], *plan.holds["Foot.L"], *plan.planted):
        on = np.flatnonzero((t >= hold.begin - 1e-9) & (t <= (np.inf if hold.end is None else hold.end + 1e-9)))
        if len(on):
            out.append(dict(part=hold.part, kind=hold.kind, point_m=hold.point, first=on[0], last=on[-1]))
    return sorted(out, key=lambda c: (c["first"], c["part"]))


def _spans(t, rows):
    """The frames that lie within some seconds of the performance: [first, last, whatever else belongs to it]."""
    out = []
    for begin, end, *more in rows:
        on = np.flatnonzero((t >= begin - 1e-9) & (t <= end + 1e-9))
        if len(on):
            out.append([on[0], on[-1], *more])
    return out


def _standing(stage, contacts):
    """Terpsichore counts a foot as standing while its ankle stays, so a heel that comes up ends it."""
    out = np.zeros((len(stage.t), 2), np.int64)
    for k, s in enumerate(SIDES):
        ankle = stage.at(f"Foot.{s}")
        still = np.zeros(len(ankle), bool)
        for c in contacts:
            if c["part"] == f"Foot.{s}" and c["kind"] == "pin":
                still[c["first"] : c["last"] + 1] = True
        same = np.r_[False, np.linalg.norm(np.diff(ankle, axis=0), axis=1) < STILL_M]
        on = still & (same | np.r_[same[1:], False])
        new = on & ~(np.r_[False, on[:-1]] & same)
        out[:, k] = np.where(on, np.cumsum(new), 0)
    return out


def _ankle_heights(stage):
    """How high each ankle is when the sole just touches the floor in the pose of the frame."""
    low = soles(stage.rig, stage.points, stage.turns).min(axis=2)
    return np.column_stack([stage.at(f"Foot.{s}")[:, 2] for s in SIDES]) - low


def holding(fighter):
    """[frames, 2]: does the right, the left palm lie on the handle? Hands that are on their way do not."""
    t, out = fighter.stage.t, np.zeros((len(fighter.stage.t), 2), bool)
    for k, s in enumerate(SIDES):
        items = fighter.plan.hands[s].items
        for i, (_, end, item) in enumerate(items):
            until = items[i + 1][0] if i + 1 < len(items) else np.inf
            if isinstance(item, Gripping) and not isinstance(item, Touching):
                out[(t >= end - 1e-9) & (t <= until + 1e-9), k] = True
    return out


def props(fighter):
    """The weapon in every frame: where it is, how it is held, and what its blade sweeps over."""
    stage, weapon = fighter.stage, fighter.plan.weapon
    place, turned = stage.blade
    n, held = len(place), holding(fighter)
    share = np.ones(n)
    tip = place + mv(turned, weapon.curve(share, stage.scale))
    root = place + mv(turned, weapon.curve(0.35 * share, stage.scale))
    out = dict(
        weapon_matrices=_matrices(place, turned),
        draw_fraction=stage.drawn,
        holding=held,
        two_hand_weight=held.all(axis=1).astype(float),
        live_grip_span_m=np.broadcast_to(stage.span, n).copy(),
        attachment_state=stage.state.astype(np.int64),
        attachment_names=np.array(STATES),
        construct_scale=stage.scale,
        capsules_m=weapon.capsules(place, turned, stage.drawn, stage.scale),
        trail_ribbon=np.stack([root, tip], axis=1),
    )
    if stage.sheath is not None:
        out["scabbard_matrices"] = _matrices(*stage.sheath)
    return out


def cues_file(path, cues, fps, frames):
    write(path, dict(schema_version=CUES, accepted=False, fps=[fps, 1], frames=frames, cues=cues))


def write_bvh(path, rig, points, turns, fps):
    """One hierarchy with absolute root places. The order of the angles is Z, X, Y."""
    lines, columns = ["HIERARCHY"], [points[:, 0] @ UPRIGHT.T * 100]

    def row(vector):
        return " ".join(f"{v:.8f}" for v in vector)

    def branch(i, level):
        pad, p = "  " * level, rig.parent[i]
        offset = np.zeros(3) if p < 0 else UPRIGHT @ (rig.rest[i] - rig.rest[p]) * 100
        places = "6 Xposition Yposition Zposition " if p < 0 else "3 "
        lines.extend(pad + text for text in (
            ("ROOT " if p < 0 else "JOINT ") + JOINTS[i], "{", "  OFFSET " + row(offset),
            "  CHANNELS " + places + "Zrotation Xrotation Yrotation",
        ))  # fmt: skip
        local = turns[:, i] if p < 0 else turns[:, p].swapaxes(-2, -1) @ turns[:, i]
        columns.append(_angles(UPRIGHT @ local @ UPRIGHT.T))
        children = np.flatnonzero(rig.parent == i)
        for child in children:
            branch(child, level + 1)
        if not len(children):
            lines.extend(pad + text for text in (
                "  End Site", "  {", "    OFFSET " + row(UPRIGHT @ rig.tips[i] * 100), "  }",
            ))  # fmt: skip
        lines.append(pad + "}")

    branch(0, 0)
    lines += ["MOTION", f"Frames: {len(points)}", f"Frame Time: {1 / fps:.14f}"]
    with Path(path).open("w", encoding="ascii", newline="\n") as out:
        out.write("\n".join(lines) + "\n")
        np.savetxt(out, np.column_stack(columns), fmt="%.6f")


def _angles(m):
    """Degrees about Z, X and Y without jumps of a full turn between two frames."""
    x = np.arcsin(np.clip(m[:, 2, 1], -1, 1))
    z, y = np.arctan2(-m[:, 0, 1], m[:, 1, 1]), np.arctan2(-m[:, 2, 0], m[:, 2, 2])
    first, other = np.stack([z, x, y], axis=1), np.stack([z + np.pi, np.pi - x, y + np.pi], axis=1)
    out, full = first.copy(), 2 * np.pi
    for i in range(1, len(out)):
        near = [v + np.rint((out[i - 1] - v) / full) * full for v in (first[i], other[i])]
        out[i] = min(near, key=lambda v: float(np.sum((v - out[i - 1]) ** 2)))
    return np.degrees(out)
