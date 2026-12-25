"""Describe this rig to Terpsichore without a Blender probe or a second retarget solver."""

import numpy as np

from ..contract import write
from ..rig.skeleton import BODY, DIGITS, LIMBS, SIDES
from ..rig.skinning import LEVELS

FINGERS = tuple(f"{finger}{i}" for finger in DIGITS for i in (1, 2))
TARGET = (
    "Root",
    *(n for n in BODY if n != "UpperChest"),
    *(f"{bone}.{side}" for side in SIDES for bone in (*LIMBS, *FINGERS)),
)


def sole(sk, mesh, side):
    """Ankle-relative Y, Z and toe fraction, lower envelope in 4 mm slices like a rig probe."""
    foot, toe = [sk.index(f"{bone}.{side}") for bone in ("Foot", "Toe")]
    w_foot, w_toe = [np.where(mesh["joints"] == index, mesh["weights"], 0).sum(1) for index in (foot, toe)]
    active = w_foot + w_toe
    ids = np.flatnonzero(active > LEVELS / 2)
    if not len(ids):
        floor = -sk.rest[foot, 2]
        ball = sk.rest[toe, 1] - sk.rest[foot, 1]
        return np.array([[0.045, floor, 0], [ball, floor, 1]]), "flat_substitute"
    y, z = (mesh["vertices"][ids, 1:] - sk.rest[foot, 1:]).T
    section = np.rint(y / 0.004)
    order = np.lexsort((z, section))
    keep = order[np.r_[True, np.diff(section[order]) != 0]]
    return np.column_stack((y, z, w_toe[ids] / active[ids]))[keep], "skinned_vertices"


def export_bind(folder, sk, mesh):
    rest = np.vstack((np.zeros(3), sk.rest[[sk.index(n) for n in TARGET[1:]]]))
    samples = {}
    sources = {}
    for side in SIDES:
        samples[side], sources[side] = sole(sk, mesh, side)
    np.savez(folder / "bind.npz", names=np.array(TARGET), rest=rest, **samples)
    known = [*TARGET[1:], *(f"{d}3.{s}" for s in SIDES for d in DIGITS)]
    write(folder / "map.json", dict(schema_version="terpsichore-rig-map/0.1", joints={n: n for n in known}))
    return sources
