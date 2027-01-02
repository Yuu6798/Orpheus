"""Helpers: forward kinematics for made-up poses, and a doll in stiff shoes with short arms."""

import json
from typing import Any

import numpy as np

from athena.contract import arrays, read
from athena.gates import Take
from athena.geometry import mv
from athena.skeleton import CARRIER, JOINTS, SIDES, Rig
from athena.weapons import WeaponSpec


def posed(rig, turns=None, lift=0.0, frames=3):
    """Everybody at rest, except for the local turns given by name."""
    points, world = np.zeros((frames, len(JOINTS), 3)), np.zeros((frames, len(JOINTS), 3, 3))
    for i, name in enumerate(JOINTS):
        local = np.asarray((turns or {}).get(name, np.eye(3)), float)
        if name not in CARRIER:
            points[:, i], world[:, i] = rig.rest[i] + [0, 0, lift], local
            continue
        above = rig.index[CARRIER[name]]
        points[:, i] = points[:, above] + mv(world[:, above], rig.offset(name))
        world[:, i] = world[:, above] @ local
    return dict(points=points, rotations=world, fps=np.array([60, 1]))


class Files:
    """The arrays of one fighter of a take, free to be changed before they are measured."""

    def __init__(self, folder, name="hero"):
        self.name, self.spec = name, read(folder / "spec.frozen.json")
        place = folder / "actors" / name
        self.rig, self.motion, self.notes = (
            Rig.load(place / "bind.json"),
            arrays(place / "motion.npz"),
            read(place / "contacts.json"),
        )
        (entry,) = [a for a in self.spec["actors"] if a["name"] == name]
        self.weapon = WeaponSpec.from_dict(entry["weapon"]) if entry["weapon"] else None
        self.props: Any = arrays(place / "props.npz") if self.weapon else None

    @property
    def points(self):
        return self.motion["points"]

    @property
    def turns(self):
        return self.motion["rotations"]

    def contact(self, part, kind="pin", least=5):
        """The first contact of a part that lasts for some frames."""
        return next(
            c
            for c in self.notes["contacts"]
            if c["part"] == part and c["kind"] == kind and c["last"] - c["first"] > least
        )

    def take(self):
        if self.weapon:  # the capsules stand for the blade, so they go where it goes
            m = self.props["weapon_matrices"]
            self.props["capsules_m"] = self.weapon.capsules(
                m[:, :3, 3], m[:, :3, :3], self.props["draw_fraction"], self.props["construct_scale"]
            )
        return Take(
            self.name, self.rig, self.motion, self.notes["contacts"], self.notes["warps"], self.weapon, self.props
        )


def doll(path, height=1.30, arms=0.88):
    """A skeleton.json with one chest joint, two joints per finger, short arms and boots that do not bend."""
    rig = Rig.default(height)
    places = {n: rig.at(n).copy() for n in JOINTS if n != "UpperChest" and not n[-3:-2] == "3"}
    for s in SIDES:
        shoulder = places[f"UpperArm.{s}"]
        for name in places:
            if name.endswith(f".{s}") and name.split(".")[0].rstrip("123") in (
                "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little",
            ):  # fmt: skip
                places[name] = shoulder + arms * (places[name] - shoulder)
    path.mkdir()
    (path / "skeleton.json").write_text(
        json.dumps(dict(names=list(places), rest=[v.tolist() for v in places.values()])), encoding="utf-8"
    )
    sole = np.array(
        [[y * height / 1.62, -rig.at("Foot.L")[2], 0.0] for y in (0.05, 0.0, -0.05, -0.10, -0.15, -0.19)]
    )
    np.savez(path / "bind.npz", R=sole, L=sole)
    return path


def standing(path, height=1.62, out=0.0, back=0.0):
    """A skeleton.json of somebody who does not stand like the neutral body at rest.

    The left foot is `out` metres further to the side, so that its shin is longer than the right one. Everything from
    the chest upwards is `back` metres behind the hips.
    """
    rig = Rig.default(height)
    places = {n: rig.at(n).copy() for n in JOINTS}
    for name, place in places.items():
        if name in ("Foot.L", "Toe.L"):
            place[0] += out
        if not name.startswith(("Hips", "Spine", "Thigh", "Shin", "Foot", "Toe")):
            place[1] += back
    path.mkdir()
    (path / "skeleton.json").write_text(
        json.dumps(dict(names=list(places), rest=[v.tolist() for v in places.values()])), encoding="utf-8"
    )
    return path
