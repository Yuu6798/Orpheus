"""A 52-bone humanoid in the same +X left, -Y front, +Z up basis as the mesh."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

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

    def index(self, name):
        return self.names.index(name)

    def record(self):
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
        )


def humanoid(coords, config):
    """Defaults are proportions. Explicit landmarks and swing paths are absolute SSOT pixels."""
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
    if config.get("helpers", True):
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


def helper_rotation(sk, info, rotation):
    a, b = sk.index(info["start"]), sk.index(info["end"])
    base = rotation[:, a]
    delta = Rotation.from_matrix(base.transpose(0, 2, 1) @ rotation[:, b])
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
