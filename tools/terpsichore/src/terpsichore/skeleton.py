"""A neutral 42-joint dancer shared by the score and fitted-track inputs."""

from dataclasses import dataclass, fields
from fractions import Fraction

import numpy as np

from .kinematics import X, Y, Z, unit
from .motion import DIGITS, SIDES, Motion, mv, number

ANKLE_HEIGHT = 0.112
# Heights for which a fitted foot still has a sole under the toe joint and an ordinary shoe.
FITTED_ANKLE = (0.08, 0.16)


@dataclass(frozen=True)
class Body:
    hip_radius: float = 0.095
    thigh: float = 0.405
    shank: float = 0.405
    ankle_height: float = ANKLE_HEIGHT
    trunk: float = 0.47
    sternum: float = 0.05
    collar: float = 0.117
    upper_arm: float = 0.265
    forearm: float = 0.235

    def __post_init__(self):
        for field in fields(self):
            number(getattr(self, field.name), field.name, 0.01, 1.5)
        if self.trunk <= 0.218:
            raise ValueError("trunk must exceed the lower spine length of 0.218 m")

    @property
    def rise(self):
        """Extra ankle height over the 0.112 m that the sole profile was measured with.

        The foot keeps its length and the 0.072 m from ankle to toe joint, so only the sole gets thicker.
        """
        return self.ankle_height - ANKLE_HEIGHT

    def bones(self):
        """(name, parent, bind offset, end site). Parents are emitted in traversal order."""
        yield "Hips", None, Z * (self.ankle_height + self.thigh + self.shank - 0.03), 0.03 * Z
        yield "Spine", "Hips", Z * 0.03, Z * 0.218
        yield "Chest", "Spine", Z * 0.218, Z * (self.trunk - 0.218)
        yield "UpperChest", "Chest", Z * (self.trunk - 0.218), Z * 0.052
        yield "Neck", "Chest", Z * (self.trunk - 0.218), Z * 0.058
        yield "Head", "Neck", Z * 0.058, Z * 0.212
        for side, sign in zip(SIDES, (-1, 1), strict=True):
            axis = X * sign

            def key(name, side=side):
                return name + "." + side

            yield key("Clavicle"), "UpperChest", axis * self.sternum, axis * self.collar
            yield key("UpperArm"), key("Clavicle"), axis * self.collar, axis * self.upper_arm
            yield key("Forearm"), key("UpperArm"), axis * self.upper_arm, axis * self.forearm
            yield key("Hand"), key("Forearm"), axis * self.forearm, axis * 0.079
            for i, name in enumerate(DIGITS):
                a = (0.033, 0.034, 0.038, 0.034, 0.025)[i]
                b = (0.029, 0.031, 0.036, 0.031, 0.026)[i]
                w = (-0.024, -0.0225, -0.006, 0.010, 0.025)[i]
                mount = axis * (0.027, 0.075, 0.078, 0.075, 0.068)[i] + Y * w - Z * (0.009 if i == 0 else 0.002)
                direction = axis if i else unit(0.74 * axis - 0.52 * Y - 0.3 * Z)
                yield key(name + "1"), key("Hand"), mount, direction * a
                yield key(name + "2"), key(name + "1"), direction * a, direction * b
            yield key("Thigh"), "Hips", Z * 0.03 + axis * self.hip_radius, -Z * self.thigh
            yield key("Shin"), key("Thigh"), -Z * self.thigh, -Z * self.shank
            yield key("Foot"), key("Shin"), -Z * self.shank, np.array([0, -0.09, -0.072])
            yield key("Toe"), key("Foot"), np.array([0, -0.09, -0.072]), np.array([0, -0.077, -0.013])


def assemble(body: Body, fps: Fraction, root, rotations, **extras):
    names, parents, rest, tips, points = [], [], [], [], []
    for name, parent, offset, tail in body.bones():
        i = names.index(parent) if parent is not None else -1
        rest.append(rest[i] + offset if i >= 0 else offset)
        points.append(points[i] + mv(rotations[parent], offset) if i >= 0 else root)
        names.append(name)
        parents.append(i)
        tips.append(tail)
    return Motion(
        dict(
            names=np.array(names),
            parent=np.array(parents),
            rest=np.array(rest),
            tips=np.array(tips),
            points=np.stack(points, axis=1),
            rotations=np.stack([rotations[n] for n in names], axis=1),
            fps=np.array([fps.numerator, fps.denominator]),
            **extras,
        )
    )
