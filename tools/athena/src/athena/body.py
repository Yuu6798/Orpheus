"""How thick a body is, roughly. Capsules for the floor, for the own weapon and for blows that should arrive.

The radii are those of a slim figure of 1.62 m and grow with it. They are estimates, not the surface of a character.
"""

import numpy as np

from .geometry import mv
from .skeleton import SIDES

TRUNK = (
    ("Hips", "Spine", 0.098),
    ("Spine", "Chest", 0.095),
    ("Chest", "UpperChest", 0.105),
    ("UpperChest", "Neck", 0.07),
)
HEAD = (("Neck", "Head", 0.05), ("Head", None, 0.088))
ARM = (("UpperArm", "Forearm", 0.040, 1.0), ("Forearm", "Hand", 0.031, 1.0), ("Hand", "Middle1", 0.026, 0.86))
LEG = (("Thigh", "Shin", 0.066, 0.0, 0.55), ("Thigh", "Shin", 0.050, 0.55, 1.0), ("Shin", "Foot", 0.044, 0.0, 1.0))
KNUCKLE = 0.014  # how far the skin of a fist is in front of the joint
NAMES = (
    *((a, "trunk") for a, _, _ in TRUNK),
    *((a, "head") for a, _, _ in HEAD),
    *((f"{a}.{s}", "arm") for s in SIDES for a, *_ in ARM),
    *((f"{a}.{s}", "leg") for s in SIDES for a, *_ in LEG),
)


def volumes(rig, points, rotations):
    """[frames, volumes, 7]: start, end and radius of every capsule, in the order of NAMES."""
    size = rig.height / 1.62
    rows = []

    def add(start, end, radius, first=0.0, last=1.0):
        a = points[:, rig.index[start]]
        if end is None:
            b = a + mv(rotations[:, rig.index[start]], 0.62 * rig.tips[rig.index[start]])
        else:
            b = points[:, rig.index[end]]
        rows.append(np.column_stack([a + first * (b - a), a + last * (b - a), np.full(len(a), radius * size)]))

    for start, end, radius in (*TRUNK, *HEAD):
        add(start, end, radius)
    for s in SIDES:
        for start, end, radius, last in ARM:
            add(f"{start}.{s}", f"{end}.{s}", radius, last=last)
    for s in SIDES:
        for start, end, radius, first, last in LEG:
            add(f"{start}.{s}", f"{end}.{s}", radius, first, last)
    return np.stack(rows, axis=1)


def soles(rig, points, rotations):
    """Heights of all points of both soles, [frames, 2, samples] with unused ones at infinity. Order right, left."""
    most = max(len(rig.soles[s]) for s in SIDES)
    out = np.full((len(points), 2, most), np.inf)
    for k, s in enumerate(SIDES):
        y, z, w = rig.soles[s].T
        sole = np.column_stack([np.zeros(len(y)), y, z])
        toe = rig.offset(f"Toe.{s}")
        foot, toes = rotations[:, rig.index[f"Foot.{s}"], 2], rotations[:, rig.index[f"Toe.{s}"], 2]
        low = (1 - w) * (foot @ sole.T) + w * (toes @ (sole - toe).T + (foot @ toe)[:, None])
        out[:, k, : len(y)] = points[:, rig.index[f"Foot.{s}"], 2:3] + low
    return out
