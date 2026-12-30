"""Small diagnostic pose loop. No gait or choreography solver."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..crew import together
from ..rig.skeleton import frames
from ..rig.skinning import LEVELS, blend
from .motion import read_bvh, read_npz


def playback(sk, design):
    motion = design.data.get("motion")
    if motion is None:
        mode = design.data.get("pose", "pose")
        if mode not in ("pose", "step"):
            raise ValueError("diagnostic pose must be pose, step or tour")
        return check_pose(sk, step=mode == "step"), (30, 1), mode
    if isinstance(motion, str):
        motion = {"file": motion}
    path = design.file(motion["file"])
    readers = {".npz": read_npz, ".bvh": read_bvh}
    if path.suffix.lower() not in readers:
        raise ValueError("use a Terpsichore motion.npz, motion.bvh or target.npz")
    return readers[path.suffix.lower()](sk, path, motion.get("fps"))


def check_pose(sk, count=60, *, step=False):
    phase = np.arange(count) * 2 * np.pi / count
    swing = np.sin(phase)
    nod = np.sin(phase * 2)
    rotations = {}
    if step:
        for side, sign in (("L", 1), ("R", -1)):
            lift = np.maximum(0, sign * swing) ** 2
            for bone, angle in (("Thigh", -28), ("Shin", 48), ("Foot", -20)):
                rotations[bone + "." + side] = Rotation.from_euler(
                    "X", angle * lift[:, None], degrees=True
                ).as_matrix()
    for name, axis, values in (
        ("Head", "Z", swing * 22),
        ("Chest", "Y", nod * 6),
        ("Spine", "Z", swing * 9),
        ("UpperArm.L", "Y", -swing * 26),
        ("UpperArm.R", "Y", swing * 19),
        ("Forearm.L", "X", -35 * (1 - np.cos(phase))),
        ("Forearm.R", "X", -12 * (1 - np.cos(phase))),
        ("Hand.L", "Z", nod * 38),
        ("Hand.R", "Z", -nod * 28),
    ):
        rotations[name] = Rotation.from_euler(axis, values[:, None], degrees=True).as_matrix()
    return frames(sk, np.broadcast_to(sk.rest[0], (count, 3)), rotations, local=True)


def contacts(sk, mesh, poses):
    """Report actual skinned minima. No synthesis, target adjustment or acceptance threshold."""
    result = {}
    for side in ("L", "R"):
        joints = [sk.index(b + "." + side) for b in ("Foot", "Toe")]
        influence = np.where(np.isin(mesh["joints"], joints), mesh["weights"], 0).sum(axis=1)
        rows = influence > LEVELS / 2
        if not rows.any():
            result[side] = None
            continue
        v, ids, w = mesh["vertices"][rows], mesh["joints"][rows], mesh["weights"][rows] / LEVELS
        clearance = together(lambda t, v=v, ids=ids, w=w: float(1000 * blend(v, ids, w, t)[:, 2].min()), poses)
        result[side] = dict(
            vertices=int(rows.sum()), min_mm=min(clearance), max_mm=max(clearance), clearance_mm=clearance
        )
    return result
