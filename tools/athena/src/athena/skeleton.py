"""The bones an action is solved on: a neutral body, or the rest pose of a finished character."""

import json
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .geometry import FORWARD, Y, Z, across, cross, norm, unit

SIDES = ("R", "L")
SIGN = {"R": -1.0, "L": 1.0}
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
BODY = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")
LIMB = ("Clavicle", "UpperArm", "Forearm", "Hand", "Thigh", "Shin", "Foot", "Toe")
JOINTS = (*BODY, *(f"{n}.{s}" for s in SIDES for n in (*LIMB, *(f"{d}{i}" for d in DIGITS for i in (1, 2, 3)))))
# What Terpsichore and Daedalus exchange as target.npz: a world root, one chest joint, two joints per finger.
TARGET = (
    "Root",
    *(n for n in BODY if n != "UpperChest"),
    *(f"{n}.{s}" for s in SIDES for n in (*LIMB, *(f"{d}{i}" for d in DIGITS for i in (1, 2)))),
)
CARRIER = {
    **dict(zip(BODY[1:], BODY, strict=False)),
    **{
        f"{child}.{s}": parent if parent in BODY else f"{parent}.{s}"
        for s in SIDES
        for child, parent in (
            ("Clavicle", "UpperChest"), ("UpperArm", "Clavicle"), ("Forearm", "UpperArm"), ("Hand", "Forearm"),
            ("Thigh", "Hips"), ("Shin", "Thigh"), ("Foot", "Shin"), ("Toe", "Foot"),
            *((f"{d}{i}", f"{d}{i - 1}" if i > 1 else "Hand") for d in DIGITS for i in (1, 2, 3)),
        )
    },
}  # fmt: skip
MAX_BYTES = 64 * 1024**2


def _arrays(path):
    with zipfile.ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > MAX_BYTES:
            raise ValueError(f"{path.name} is too large for a skeleton")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _points(names, values, label):
    values = np.asarray(values, float)
    if len(set(names)) != len(names) or values.shape != (len(names), 3) or not np.isfinite(values).all():
        raise ValueError(f"{label}: expected one finite rest position for every joint name")
    return dict(zip(names, values, strict=True))


def _sole(samples, label):
    samples = np.asarray(samples, float)
    if samples.ndim != 2 or samples.shape[1] != 3 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"{label}: expected sole samples [n, 3]")
    return samples


@dataclass(eq=False)
class Rig:
    """Joint positions at rest. Both arms may hang or be spread, the fingers only need to point along the arm."""

    rest: np.ndarray  # [joints, 3] in the order of JOINTS
    soles: dict  # side -> [n, 3]: distance from the ankle along y and z, and the weight of the toe bone
    source: str = "default"
    stiff_chest: bool = False  # the character has no UpperChest of its own
    index: dict = field(default_factory=lambda: {n: i for i, n in enumerate(JOINTS)})

    def __post_init__(self):
        self.parent = np.array([self.index[CARRIER[n]] if n in CARRIER else -1 for n in JOINTS])
        for child, lower, upper in (
            ("Forearm", 0.03, 1),
            ("Hand", 0.03, 1),
            ("Shin", 0.05, 1.5),
            ("Foot", 0.05, 1.5),
        ):
            for s in SIDES:
                if not lower < norm(self.offset(f"{child}.{s}")) < upper:
                    raise ValueError(f"the bone that ends at {child}.{s} has an unusable length")
        if self.at("Head")[2] <= self.at("Hips")[2] or self.at("Hand.L")[0] <= self.at("Hand.R")[0]:
            raise ValueError("expected a standing figure that faces -Y, with its left hand at +X")

    def at(self, name):
        return self.rest[self.index[name]]

    def offset(self, name):
        return self.at(name) - self.at(CARRIER[name])

    def way(self, start, end):
        return self.at(end) - self.at(start)

    @cached_property
    def height(self):
        return float(self.at("Head")[2] * 1.62 / 1.46)

    @cached_property
    def lengths(self):
        """Of the two bones of every arm and leg. A character that does not stand evenly at rest has two kinds of legs."""
        return {
            f"{root}.{s}": tuple(float(norm(self.offset(f"{n}.{s}"))) for n in ends)
            for s in SIDES
            for root, ends in (("UpperArm", ("Forearm", "Hand")), ("Thigh", ("Shin", "Foot")))
        }

    @cached_property
    def leg(self):
        """Thigh and shin to plan with. Both sides of a mirrored body agree, the shorter one decides otherwise."""
        return tuple(min(both) for both in zip(*(self.lengths[f"Thigh.{s}"] for s in SIDES), strict=True))

    @cached_property
    def arm(self):
        return tuple(min(both) for both in zip(*(self.lengths[f"UpperArm.{s}"] for s in SIDES), strict=True))

    @cached_property
    def size(self):
        """How much larger than the neutral body of 1.62 m the legs are. Stances and steps scale with it."""
        return sum(self.leg) / sum(NEUTRAL_LEG)

    @cached_property
    def reach(self):
        """How much longer than those of the neutral body the arms are."""
        return sum(self.arm) / sum(NEUTRAL_ARM)

    @cached_property
    def belly(self):
        """How much further than that of the neutral body, in metres, the belly is ahead of the shoulders at rest."""
        shoulders = (self.at("UpperArm.R")[1] + self.at("UpperArm.L")[1]) / 2
        return max(0.0, float(shoulders - min(self.at("Hips")[1], self.at("Spine")[1])) - 0.01 * self.size)

    @cached_property
    def stand(self):
        """Height of the hips of a figure that stands with soft knees."""
        return float(self.at("Hips")[2]) - 0.012 * self.size

    @cached_property
    def limbs(self):
        """For every arm and leg the two bone directions at rest and the axes their hinge turns about.

        A hinge turns positively when an elbow brings the hand forward, or a knee the foot back.
        """
        out = {}
        for s in SIDES:
            for root, middle, end, towards in (
                ("UpperArm", "Forearm", "Hand", FORWARD), ("Thigh", "Shin", "Foot", Y)
            ):  # fmt: skip
                a, b = unit(self.way(f"{root}.{s}", f"{middle}.{s}")), unit(self.way(f"{middle}.{s}", f"{end}.{s}"))
                hinge = unit(cross(a, towards))
                out[f"{root}.{s}"] = a, hinge, b, unit(across(hinge, b))
        return out

    @cached_property
    def hands(self):
        """Columns of each hand at rest: to the knuckles, to the thumb side, out of the palm. And where things lie."""
        out = {}
        for s in SIDES:
            far = unit(self.way(f"Hand.{s}", f"Middle1.{s}"))
            thumb = unit(across(self.way(f"Little1.{s}", f"Index1.{s}"), far))
            palm = cross(far, thumb) * SIGN[s]
            size = norm(self.way(f"Hand.{s}", f"Middle1.{s}"))
            out[s] = np.stack([far, thumb, palm], axis=1), np.array([0.84 * size, 0.0, 0.24 * size])
        return out

    @cached_property
    def roll(self):
        """Seen from the ankle, the point of each foot that stays on the floor while the heel comes up.

        That is the joint of the toes. A shoe that does not bend there rolls over its front edge.
        """
        out = {}
        for s in SIDES:
            toe, (y, z, toes) = self.offset(f"Toe.{s}"), self.soles[s].T
            front = (y < 1.1 * toe[1]) & (z < z.min() + 0.01 * self.size)
            out[s] = toe
            if front.any() and toes[front].mean() < 0.5:
                edge = np.flatnonzero(front)[np.argmin(y[front])]
                out[s] = np.array([toe[0], y[edge], z[edge]])
        return out

    @cached_property
    def tips(self):
        """Ends of the last bones, relative to their joints."""
        out = np.zeros_like(self.rest)
        for i, name in enumerate(JOINTS):
            child = np.flatnonzero(self.parent == i)
            if name.startswith("Toe"):
                tip = self.soles[name[-1]]
                out[i] = [0, tip[:, 0].min() - self.offset(name)[1], tip[:, 1].min() - self.offset(name)[2]]
            elif name == "Head":
                out[i] = Z * 0.1 * self.height
            elif len(child):
                out[i] = self.rest[child[0]] - self.rest[i]
            else:
                out[i] = 0.75 * self.offset(name)
        return out

    def record(self):
        return dict(
            source=self.source, joints=list(JOINTS), parent=self.parent.tolist(), rest_m=self.rest.tolist(),
            soles={s: v.tolist() for s, v in self.soles.items()}, stiff_chest=self.stiff_chest, height_m=self.height,
        )  # fmt: skip

    @classmethod
    def default(cls, height=1.62):
        if not 0.6 <= height <= 3.0:
            raise ValueError("height_m must be between 0.6 and 3 metres")
        return cls(NEUTRAL * (height / 1.62), {s: NEUTRAL_SOLE * [height / 1.62, height / 1.62, 1] for s in SIDES})

    @classmethod
    def load(cls, path):
        """The skeleton.json or bind.npz of a Daedalus take, its folder, or a bind.npz from a rig probe."""
        path = Path(path)
        if path.is_dir():
            path = path / ("skeleton.json" if (path / "skeleton.json").is_file() else "bind.npz")
        soles = {}
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text("utf-8-sig"))
            if str(data.get("schema_version", "")).startswith("athena-bind/"):  # written by an earlier take
                if data["joints"] != list(JOINTS):
                    raise ValueError(f"{path.name} was written for other joints")
                shoes = {s: _sole(data["soles"][s], path.name) for s in SIDES}
                places = _points(JOINTS, data["rest_m"], path.name)
                rest = np.array([places[n] for n in JOINTS])
                return cls(rest, shoes, str(data["source"]), bool(data["stiff_chest"]))
            places = _points(data["names"], data["rest"], path.name)
            bind = path.with_name("bind.npz")
            if bind.is_file():
                soles = {s: _sole(v, bind.name) for s, v in _arrays(bind).items() if s in SIDES}
        elif path.suffix.lower() == ".npz":
            data = _arrays(path)
            places = _points(data["names"].tolist(), data["rest"], path.name)
            soles = {s: _sole(data[s], path.name) for s in SIDES if s in data}
        else:
            raise ValueError("expected a bind.npz, a skeleton.json or the folder of a Daedalus take")
        return cls.from_points(places, soles, path.name)

    @classmethod
    def from_points(cls, places, soles=None, source="points"):
        places = dict(places)
        needed = [n for n in TARGET[1:] if n not in places]
        if needed:
            raise ValueError(f"the skeleton lacks {', '.join(needed[:6])}")
        stiff = "UpperChest" not in places
        if stiff:  # follows the chest as one piece with it
            places["UpperChest"] = 0.35 * places["Chest"] + 0.65 * places["Neck"]
        for s in SIDES:
            for d in DIGITS:
                last = places[f"{d}2.{s}"] - places[f"{d}1.{s}"]
                places.setdefault(f"{d}3.{s}", places[f"{d}2.{s}"] + 0.7 * last)
        shoes = {}
        for s in SIDES:
            floor, ball = -places[f"Foot.{s}"][2], places[f"Toe.{s}"][1] - places[f"Foot.{s}"][1]
            flat = [[0.4 * abs(ball), floor, 0], [ball, floor, 0.5], [1.6 * ball, floor, 1]]
            shoes[s] = (soles or {}).get(s, np.array(flat))
        return cls(np.array([places[n] for n in JOINTS], float), shoes, source, stiff)


def _neutral():
    """A body of 1.62 m with spread arms, palms down and thumbs forward."""
    places = {
        "Hips": [0, 0, 0.88], "Spine": [0, 0.008, 0.99], "Chest": [0, 0.014, 1.12], "UpperChest": [0, 0.014, 1.24],
        "Neck": [0, 0.01, 1.37], "Head": [0, 0, 1.46],
    }  # fmt: skip
    for s in SIDES:
        body = {
            "Clavicle": (0.025, 0.006, 1.315), "UpperArm": (0.165, 0.01, 1.31), "Forearm": (0.425, 0.014, 1.31),
            "Hand": (0.665, 0.01, 1.31), "Thigh": (0.092, 0, 0.855), "Shin": (0.094, -0.006, 0.465),
            "Foot": (0.095, 0.012, 0.078), "Toe": (0.097, -0.112, 0.022),
        }  # fmt: skip
        for d, along, side, joints in (
            ("Index", 0.087, -0.023, (0.042, 0.025)), ("Middle", 0.088, -0.003, (0.046, 0.028)),
            ("Ring", 0.082, 0.016, (0.042, 0.027)), ("Little", 0.075, 0.033, (0.033, 0.020)),
        ):  # fmt: skip
            x = 0.665 + along
            body |= {f"{d}{i + 1}": (x + sum(joints[:i]), 0.01 + side, 1.308) for i in range(3)}
        way = unit(np.array([0.74, -0.62, -0.26]))
        for i, far in enumerate((0, 0.042, 0.073)):
            body[f"Thumb{i + 1}"] = tuple(np.array([0.687, -0.016, 1.302]) + far * way)
        places |= {f"{n}.{s}": [p[0] * SIGN[s], *p[1:]] for n, p in body.items()}
    return np.array([places[n] for n in JOINTS], float)


NEUTRAL = _neutral()
NEUTRAL_SOLE = np.array([
    [0.052, -0.078, 0], [0.02, -0.078, 0], [-0.05, -0.078, 0], [-0.1, -0.078, 0.1], [-0.124, -0.078, 0.5],
    [-0.15, -0.078, 1], [-0.185, -0.074, 1],
])  # fmt: skip
NEUTRAL_LEG = (norm(NEUTRAL[JOINTS.index("Shin.L")] - NEUTRAL[JOINTS.index("Thigh.L")]),
               norm(NEUTRAL[JOINTS.index("Foot.L")] - NEUTRAL[JOINTS.index("Shin.L")]))  # fmt: skip
NEUTRAL_ARM = (norm(NEUTRAL[JOINTS.index("Forearm.L")] - NEUTRAL[JOINTS.index("UpperArm.L")]),
               norm(NEUTRAL[JOINTS.index("Hand.L")] - NEUTRAL[JOINTS.index("Forearm.L")]))  # fmt: skip
