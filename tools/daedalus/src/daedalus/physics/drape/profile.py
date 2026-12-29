"""Semantic names for a fitted rig with two eight-column, four-link sleeves.

Rows and signed coordinates are fixed. Names, the rigid bone count, and mesh
packing are entirely caller-owned. Lengths and corrections are in metres.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Side:
    sleeve: tuple[str, ...]
    strands: tuple[str, ...]
    side: tuple[str, ...]
    hand: str
    shoulder: str
    arm_guide: str
    lower: str
    thigh: str
    coat: str
    lining: str
    arm: str
    upper: str


@dataclass(frozen=True)
class Profile:
    left: Side
    right: Side
    front: tuple[str, ...]
    rear: tuple[str, ...]
    skirt: tuple[str, ...]
    ribbons: tuple[str, ...]
    chest: str
    hips: str
    head: str
    hair: tuple[str, ...]
    outer: str
    trunk: tuple[str, ...]
    profile: tuple[str, ...]
    hem: tuple[str, ...]
    legs: tuple[str, ...]

    def category(self, chain):
        if chain in self.front:
            return "A"
        if chain in self.left.sleeve:
            return "B"
        if chain in self.right.sleeve:
            return "C"
        if chain in self.rear + self.strands + self.temples:
            return "D"
        return "E"

    @property
    def sides(self):
        return self.left, self.right

    @property
    def strands(self):
        return self.left.strands + self.right.strands

    @property
    def temples(self):
        return self.left.side + self.right.side

    @property
    def lower_cloth(self):
        return self.skirt + self.ribbons

    @property
    def pairs(self):
        return {
            "sleeve_arm": (
                tuple(n for arm in self.sides for n in (arm.coat, arm.lining)),
                tuple(n for arm in self.sides for n in (arm.arm, arm.upper)),
            ),
            "hair_trunk": (self.hair, self.trunk),
            "hem_leg": (self.hem, self.legs),
        }


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(labels, known):
    return bool(len(labels)) and len(set(labels)) == len(labels) and set(labels) <= set(known)


def validate_mesh(z, n_bones):
    """Fail before converting indices or handing any arrays to a native loop."""
    v, f, idx, sub, j, w = (
        np.asarray(z[k]) for k in ("vertices", "faces", "part", "part_names", "joints", "weights")
    )
    _require(
        v.ndim == 2 and v.shape[1] == 3 and v.dtype.kind == "f" and len(v) > 0 and np.isfinite(v).all(),
        "invalid vertices",
    )
    _require(
        sub.ndim == 1 and sub.dtype.kind == "U" and len(sub) == len(set(sub)) and len(sub) > 0, "invalid part names"
    )
    _require(
        f.ndim == 2 and f.shape[1] == 3 and len(f) > 0 and len(v) + len(f) < 2**31, "expected a triangular mesh"
    )
    _require(idx.shape == (len(v),) and j.shape == w.shape == (len(v), 4), "invalid mesh binding dimensions")
    for a, n in ((f, len(v)), (idx, len(sub)), (j, n_bones)):
        _require(a.dtype.kind in "iu" and a.min() >= 0 and a.max() < n, "mesh index out of range")
    _require(
        w.dtype.kind in "iu" and w.min() >= 0 and w.max() <= 4095 and np.all(w.sum(axis=1) == 4095),
        "expected 12-bit normalized skin weights",
    )
    for i in (1, 2):
        _require(np.array_equal(idx[f[:, 0]], idx[f[:, i]]), "a triangle may not straddle materials")


def validate(rig, sk, sw, z):
    """Check the column topology used by the cyclic search, not a name prefix."""
    _require(len(sk.names) == len(set(sk.names)), "expected a skeleton with distinct names")
    for key, obj in (("left", rig.left), ("right", rig.right)):
        _require(isinstance(obj, Side), f"invalid {key} labels")
    for obj in (rig, rig.left, rig.right):
        for label in obj.__dataclass_fields__:
            item = getattr(obj, label)
            if label in {"left", "right"}:
                continue
            if label in {
                "sleeve",
                "strands",
                "side",
                "front",
                "rear",
                "skirt",
                "ribbons",
                "hair",
                "trunk",
                "profile",
                "hem",
                "legs",
            }:
                _require(
                    isinstance(item, tuple) and all(isinstance(v, str) and v for v in item),
                    "expected a tuple of nonempty labels",
                )
            else:
                _require(isinstance(item, str) and item, "expected a nonempty label")
    validate_mesh(z, len(sk.names))
    first = len(sk.names) - len(sw.bones)
    _require(
        first > 0 and list(sk.names[first:]) == [b["name"] for b in sw.bones],
        "rig suffix and sway links do not agree",
    )
    body = [rig.chest, rig.hips, rig.head]
    for side in rig.sides:
        body.extend((side.arm_guide, side.lower, side.thigh, side.hand, side.shoulder))
    _require(_unique(body, sk.names[:first]), "missing or overlapping guide bones")
    slots = {}
    for index, info in enumerate(sw.bones):
        tag = info["chain"]
        if tag not in slots:
            slots[tag] = []
        rows = slots[tag]
        _require(
            info["level"] == len(rows) and (not rows or index == rows[-1] + 1),
            "sway chains must be contiguous from root to tip",
        )
        _require(info["above"] == (rows[-1] if rows else -1), "sway chains must be linear")
        rows.append(index)
    groups = (rig.front, rig.rear, rig.left.sleeve, rig.right.sleeve, rig.skirt, rig.strands, rig.temples)
    _require(all(groups) and _unique(sum(groups, ()) + rig.ribbons, slots), "missing or overlapping sway roles")
    _require(all(len(slots[c]) >= 3 for c in rig.strands), "a side lock needs at least three links")
    for tag in rig.front:
        _require(len(slots[tag]) <= 2, "fringe chains have at most two links")
    _require(
        rig.outer in rig.hair and _unique(rig.profile, z["part_names"]), "invalid outer hair or torso envelope"
    )
    for left, right in rig.pairs.values():
        _require(left and right and _unique(tuple(left) + tuple(right), z["part_names"]), "invalid contact pair")
    _require(
        all(np.any(z["part"] == list(z["part_names"]).index(n)) for n in (rig.outer, *rig.profile)),
        "expected actual garment and torso geometry",
    )
    _require(rig.outer not in rig.pairs["sleeve_arm"][0], "a corrected vertex belongs to exactly one cloth")
    for side in rig.sides:
        _require(len(side.strands) == 2 and len(side.side) == 1, "expected two locks and a temple on each side")
        _require(
            len(side.sleeve) == 8 and all(len(slots[c]) == 4 for c in side.sleeve),
            "a sleeve needs eight columns of four links",
        )
        ordered = [i for c in side.sleeve for i in slots[c]]
        _require(ordered == list(range(ordered[0], ordered[0] + 32)), "sleeve columns must follow the rig order")
        start = first + ordered[0]
        selected = np.isin(z["part_names"], (side.coat, side.lining))[z["part"]]
        faces = z["faces"][selected[z["faces"][:, 0]]]
        _require(len(faces) > 0, "missing sleeve faces")
        bones = z["joints"][selected].astype(np.int64)
        active = (z["weights"][selected] > 0) & (bones >= first)
        _require(np.all(~active | ((bones >= start) & (bones < start + 32))), "unexpected sleeve driver")
