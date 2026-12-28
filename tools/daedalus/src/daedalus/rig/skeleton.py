"""A 52-bone humanoid in the same +X left, -Y front, +Z up basis as the mesh."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .skinning import LEVELS

SIDES = ("R", "L")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
LIMBS = ("Clavicle", "UpperArm", "Forearm", "Hand", "Thigh", "Shin", "Foot", "Toe")
BODY = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")


@dataclass
class Skeleton:
    names: list[str]
    parent: np.ndarray
    rest: np.ndarray
    helpers: dict
    chains: dict
    sway: dict = field(default_factory=dict)  # bones of the chains of `craft.sway`, by the name of the chain

    def index(self, name):
        return self.names.index(name)

    def record(self):
        swaying = dict(sway=self.sway) if self.sway else {}
        return dict(
            names=self.names,
            parent=self.parent.tolist(),
            rest=self.rest.tolist(),
            helpers=self.helpers,
            chains=self.chains,
            unit="m",
            up="+Z",
            forward="-Y",
            weight_levels=LEVELS,
            **swaying,
        )


def full_helpers(side, pos):
    """Bones that pass every bend and every twist on in steps: (name, carrier, position, what it turns).

    Two bones that share a point draw it towards the straight line between them, and a joint that bends far loses its
    thickness. Helpers in between keep it. At a shoulder and a hip the turn is split first, the direction of the limb
    from the twist around it. The skin around the joint follows the direction only, and the twist grows along the
    limb. A hand is split the other way round, because its twist happens in the forearm.
    """
    s = 1.0 if side == "L" else -1.0
    third = ((1 / 3, 33), (2 / 3, 67))
    for start, end, tip, away in (
        ("Clavicle", "UpperArm", "Forearm", [s, 0.0, 0.0]),
        ("Hips", "Thigh", "Shin", None),
    ):
        before = start if start == "Hips" else f"{start}.{side}"
        joint: dict[str, Any] = dict(start=before, end=f"{end}.{side}", tip=f"{tip}.{side}", kind="ball")
        if away:
            joint["away"] = away
        for tag, swing, twist in (
            *((f"f{int(100 * f)}", f, 0.0) for f in (0.25, 0.5, 0.75)),
            *((f"t{k}", 1.0, f) for f, k in ((0.0, 0), *third)),
        ):
            name = f"{end}.{side}.{tag}"
            yield name, before, pos(f"{end}.{side}"), dict(joint, swing=swing, twist=twist)
    a, b, c = (f"{k}.{side}" for k in ("UpperArm", "Forearm", "Hand"))
    for f in (0.25, 0.5, 0.75):
        yield f"{b}.f{int(100 * f)}", a, pos(b), dict(start=a, end=b, share=f, kind="bend")
    for f, k in (*third, (1.0, 100)):
        yield f"{b}.t{k}", b, pos(b) + (pos(c) - pos(b)) * f, dict(start=b, end=c, swing=0.0, twist=f, kind="wrist")
    yield f"{c}.f50", b, pos(c), dict(start=b, end=c, swing=0.5, twist=1.0, kind="wrist")
    a, b, c = (f"{k}.{side}" for k in ("Thigh", "Shin", "Foot"))
    for f in (0.25, 0.5, 0.75):
        yield f"{b}.f{int(100 * f)}", a, pos(b), dict(start=a, end=b, share=f, kind="bend")
    yield f"{b}.twist", b, (pos(b) + pos(c)) * 0.5, dict(start=b, end=c, share=0.5, kind="twist")
    yield f"{c}.f50", b, pos(c), dict(start=b, end=c, share=0.5, kind="bend")
    for finger in DIGITS:
        start = f"Hand.{side}"
        for i in (1, 2, 3):
            end = f"{finger}{i}.{side}"
            yield f"{end}.f50", start, pos(end), dict(start=start, end=end, share=0.5, kind="bend")
            start = end


def humanoid(coords, config):
    """Defaults are proportions. Explicit landmarks and swing paths are absolute SSOT pixels.

    helpers  true: bends of elbows and knees, half the twist of forearms and shins. "full": see `full_helpers`.
             false: none
    """
    names, parent, positions = [], [], []
    helpers, chains = {}, {}
    explicit = config.get("joints", {})
    crown = config.get("crown_row", 0)
    if not np.isfinite(crown) or crown >= coords.floor_row:
        raise ValueError("crown_row must be above the floor")
    scale = (coords.floor_row - crown) / 346

    def add(name, carrier, value):
        if not name or name in names or any(c.isspace() for c in name):
            raise ValueError(f"invalid or duplicate joint {name}")
        parent.append(names.index(carrier) if carrier else -1)
        names.append(name)
        positions.append(np.asarray(explicit.get(name, value), float))

    def pos(name):
        return positions[names.index(name)]

    for i, (name, row) in enumerate(zip(BODY, [185, 172, 132, 112, 99, 85], strict=True)):
        add(name, BODY[i - 1] if i else None, [0, 0, crown + row * scale])
    for side, s in zip(SIDES, (-1, 1), strict=True):

        def key(b, side=side):
            return f"{b}.{side}"

        for start, chain, points in (
            ("UpperChest", LIMBS[:4], [(10, 0, 110), (32, 0, 111), (53, 0, 145), (71, 1, 179)]),
            ("Hips", LIMBS[4:], [(17, 0, 181), (21, 3, 252), (23, 0, 323), (23, 21, 341)]),
        ):
            for part, (x, f, r) in zip(chain, points, strict=True):
                add(key(part), start, np.array([x * s, f, r]) * scale + [0, 0, crown])
                start = key(part)
        axis = pos(key("Hand")) - pos(key("Forearm"))
        if np.linalg.norm(axis) < 1e-7:
            raise ValueError("hand must be distinct from forearm")
        axis /= np.linalg.norm(axis)
        for k, finger in enumerate(DIGITS):
            start = key("Hand")
            for i in (1, 2, 3):
                name = key(finger + str(i))
                d = (6 if k == 0 else 10) if i == 1 else (3.5 if k in (0, 4) else 4.5)
                shift = np.array([0, (2 - k) * 3, 0]) if i == 1 else np.zeros(3)
                add(name, start, pos(start) + scale * (d * axis + shift))
                start = name
    style = config.get("helpers", True)
    if isinstance(style, str) and style != "full":
        raise ValueError('rig.helpers must be true, false or "full"')
    if style == "full":
        for side in SIDES:
            for name, carrier, place, info in list(full_helpers(side, pos)):
                add(name, carrier, place)
                helpers[name] = info
    elif style:
        for side in SIDES:
            for before, joint, end in (("UpperArm", "Forearm", "Hand"), ("Thigh", "Shin", "Foot")):
                a, b, c = (s + "." + side for s in (before, joint, end))
                for share in (0.25, 0.5, 0.75):
                    name = f"{b}.f{int(100 * share)}"
                    add(name, a, pos(b))
                    helpers[name] = dict(start=a, end=b, share=share, kind="bend")
                name = b + ".twist"
                add(name, b, (pos(b) + pos(c)) * 0.5)
                helpers[name] = dict(start=b, end=c, share=0.5, kind="twist")
    for name, spec in config.get("chains", {}).items():
        carrier = spec["parent"]
        if any(carrier in other for other in chains.values()):
            raise ValueError(f"the chain {name} hangs from {carrier}, which swings itself. Use a bone of the body")
        chain = []
        if len(spec["points"]) < 2:
            raise ValueError("swing chains need at least two points")
        for i, p in enumerate(spec["points"]):
            bone = f"{name}.{i:02}"
            add(bone, carrier, p)
            chain.append(bone)
            carrier = bone
        chains[name] = chain
    if unknown := set(explicit) - set(names):
        raise ValueError(f"unknown bones {sorted(unknown)}")
    rest = coords.points(positions)
    if not np.isfinite(rest).all() or len(names) > 65535:
        raise ValueError("invalid skeleton")
    if np.any(np.linalg.norm(rest[1:] - rest[np.array(parent[1:])], axis=1) < 1e-7):
        raise ValueError("zero length rest offset")
    return Skeleton(names, np.asarray(parent), rest, helpers, chains)


def arc(a, b):
    """The shortest turns that take the directions a to the directions b."""
    from scipy.spatial.transform import Rotation

    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    w = 1 + (a * b).sum(-1, keepdims=True)
    return Rotation.from_quat(np.concatenate([np.cross(a, b), np.maximum(w, 1e-9)], axis=-1))


def swing_twist(turn, axis, away=None):
    """Split the turns of a limb: turn = swing * twist, the twist first and around `axis`, the limb at rest.

    The swing is the shortest way to where the limb points. A limb that points straight back along its rest direction
    has no shortest way, and near it the split jumps. An arm that hangs at rest gets there whenever it is raised.
    `away` is a direction the limb can never point against, such as straight out from the body. Measured from there,
    the jump lies inside the trunk.
    """
    way = turn.apply(axis)
    swing = arc(axis, way) if away is None else arc(away, way) * arc(away, axis).inv()
    return swing, swing.inv() * turn


def twist_of(turn, axis):
    """The part of the turns that goes around an axis, the near way round."""
    from scipy.spatial.transform import Rotation

    q = turn.as_quat()
    angle = 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    return Rotation.from_rotvec(angle[:, None] * axis)


def helper_rotation(sk, info, rotation):
    from scipy.spatial.transform import Rotation

    a, b = sk.index(info["start"]), sk.index(info["end"])
    base = rotation[:, a]
    delta = Rotation.from_matrix(base.transpose(0, 2, 1) @ rotation[:, b])
    if info["kind"] in ("ball", "wrist"):
        ball = info["kind"] == "ball"
        axis = sk.rest[sk.index(info["tip"])] - sk.rest[b] if ball else sk.rest[b] - sk.rest[a]
        axis = axis / np.linalg.norm(axis)
        if ball:
            swing, twist = swing_twist(delta, axis, info.get("away"))
            part = swing ** info["swing"] * twist ** info["twist"]
        else:
            twist = twist_of(delta, axis)
            part = twist ** info["twist"] * (twist.inv() * delta) ** info["swing"]
        return base @ part.as_matrix()
    if info["kind"] == "twist":
        # Swing-twist decomposition: project the vector part of the relative quaternion onto the shaft.
        axis = sk.rest[b] - sk.rest[a]
        axis /= np.linalg.norm(axis)
        q = delta.as_quat()
        angle = 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])
        angle = (angle + np.pi) % (2 * np.pi) - np.pi
        vec = angle[:, None] * axis
    else:
        vec = delta.as_rotvec()
    return base @ Rotation.from_rotvec(vec * info["share"]).as_matrix()


def frames(sk, root, rotations, *, local=False, targets=None):
    """Evaluate affine skinning matrices. Missing joints inherit the transform of their parent."""
    m = np.broadcast_to(np.eye(4), (len(root), len(sk.names), 4, 4)).copy()
    rotation = m[:, :, :3, :3]
    for i, name in enumerate(sk.names):
        parent = sk.parent[i]
        basis = rotation[:, parent] if parent >= 0 else np.broadcast_to(np.eye(3), (len(root), 3, 3))
        if targets is not None and name in targets:
            m[:, i] = targets[name]
            continue
        if name in sk.helpers:
            q = helper_rotation(sk, sk.helpers[name], rotation)
        elif name in rotations:
            q = basis @ rotations[name] if local else rotations[name]
        else:
            q = basis
        rotation[:, i] = q
        pivot = basis @ sk.rest[i] + m[:, parent, :3, 3] if parent >= 0 else root
        m[:, i, :3, 3] = pivot - q @ sk.rest[i]
    return m
