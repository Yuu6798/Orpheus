"""Shapes of a sword and a spear, how hands hold them, and the capsules that stand for them in a collision check.

A weapon has its own axes. Its origin is the guard of a sword or the front hand of a spear. +Z runs to the tip,
-Y is the cutting edge and +Y the back of the blade.
"""

from dataclasses import asdict, dataclass, fields, replace

import numpy as np

from .geometry import cross, mv, unit

HELD, FLYING, PLANTED, RECALLED = range(4)
STATES = ("held", "flying", "planted", "recalled")
# A 1.5 mm distance grid may overlook a tip that is sharper than this. Every tip therefore carries a ball of its own.
TIP_RADIUS = 0.00131
HAND_SPACE = 0.05  # from the guard to the middle of the right palm
CAPSULES = 5


@dataclass(frozen=True)
class WeaponSpec:
    name: str = "sword"
    kind: str = "katana"
    length_m: float = 0.885  # from the guard, or from the front hand of a spear, to the tip
    tail_m: float = 0.26  # the hilt, or the shaft behind the front hand
    grip_span_m: float = 0.175
    grip_span_range_m: tuple[float, float] = (0.175, 0.175)
    sori_m: float = 0.027  # how far the curve of the blade takes the tip to the back
    radius_mm: float = 14.0

    def __post_init__(self):
        if self.kind not in ("katana", "spear"):
            raise ValueError("a weapon is a katana or a spear")
        if not isinstance(self.name, str) or not self.name or len(self.name) > 80:
            raise ValueError("a weapon needs a name of 1 to 80 characters")
        for key, low, high in (
            ("length_m", 0.2, 4.0), ("tail_m", 0.1, 3.0), ("sori_m", 0.0, 0.12), ("radius_mm", 2.0, 60.0)
        ):  # fmt: skip
            _inside(getattr(self, key), low, high, f"weapon {key}")
        low, high = self.grip_span_range_m
        _inside(low, 0.1, 1.5, "weapon grip_span_range_m")
        _inside(high, low, 1.5, "weapon grip_span_range_m")
        _inside(self.grip_span_m, low, high, "weapon grip_span_m")
        if self.sori_m > 0.2 * self.length_m:
            raise ValueError("the blade is curved too much for its length")
        if high + (HAND_SPACE if self.kind == "katana" else 0) > self.tail_m + 0.03:
            raise ValueError("both hands must find room on the hilt or on the shaft behind the front hand")

    @classmethod
    def katana(cls, name="sword", length_m=0.885, sori_m=0.027, grip_span_m=0.175, **more):
        return cls(name, "katana", length_m, more.pop("tail_m", max(0.26, grip_span_m + 0.085)), grip_span_m,
                   (grip_span_m, grip_span_m), sori_m, **more)  # fmt: skip

    @classmethod
    def spear(
        cls, name="spear", forward_length_m=1.52, tail_length_m=0.48, grip_span_m=0.34,
        grip_span_range_m=(0.22, 0.46), shaft_radius_mm=15.0,
    ):  # fmt: skip
        span = tuple(float(v) for v in grip_span_range_m)
        return cls(
            name, "spear", forward_length_m, tail_length_m, grip_span_m, (span[0], span[1]), 0.0, shaft_radius_mm
        )

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        if not isinstance(data, dict) or set(data) - known:
            raise ValueError(f"a weapon takes only {sorted(known)}")
        data = dict(data)
        if "grip_span_range_m" in data:
            data["grip_span_range_m"] = tuple(data["grip_span_range_m"])
        return cls(**data)

    def fitted(self, factor):
        """The same weapon for somebody whose arms are longer or shorter by this factor."""
        low, high = (max(0.1, v * factor) for v in self.grip_span_range_m)
        return replace(self, length_m=self.length_m * factor, tail_m=self.tail_m * factor, sori_m=self.sori_m * factor,
                       grip_span_m=max(0.1, self.grip_span_m * factor), grip_span_range_m=(low, high))  # fmt: skip

    def record(self):
        return asdict(self) | {"grip_span_range_m": list(self.grip_span_range_m)}

    @property
    def bow(self):
        """Radius of the circle that the blade is a part of, or None for a straight one. Only a circle slides in itself."""
        return self.length_m**2 / (2 * self.sori_m) if self.sori_m > 1e-6 else None

    def curve(self, share, scale=1.0):
        """Points of the weapon. 0 is the guard, 1 the tip, and -1 the end of the hilt or the shaft."""
        share, scale = np.broadcast_arrays(np.asarray(share, float), np.asarray(scale, float))
        out = np.zeros((*share.shape, 3))
        ahead = np.maximum(share, 0) * self.length_m
        if self.bow:
            out[..., 1], out[..., 2] = (
                self.bow * (1 - np.cos(ahead / self.bow)),
                self.bow * np.sin(ahead / self.bow),
            )
        else:
            out[..., 2] = ahead
        out *= scale[..., None]
        out[..., 2] += np.minimum(share, 0) * self.tail_m
        return out

    def slide(self, drawn):
        """Where the weapon is, seen from the mouth of its scabbard, after this share of the blade has come out."""
        drawn = np.asarray(drawn, float)
        turn = np.zeros((*drawn.shape, 4, 4))
        a = -drawn * self.length_m / self.bow if self.bow else np.zeros_like(drawn)
        turn[..., 0, 0] = turn[..., 3, 3] = 1
        # Along its own circle: a turn about the x axis around the centre (0, bow, 0).
        turn[..., 1, 1] = turn[..., 2, 2] = np.cos(a)
        turn[..., 2, 1], turn[..., 1, 2] = -np.sin(a), np.sin(a)
        if self.bow:
            centre = np.array([0.0, self.bow, 0.0])
            turn[..., :3, 3] = centre - mv(turn[..., :3, :3], centre)
        else:
            turn[..., 2, 3] = -drawn * self.length_m
        return turn

    def capsules(self, place, turn, drawn, scale):
        """[n, 5, 7]: start, end and radius. Three along the blade, the ball at its tip, and the hilt or the shaft."""
        n = len(place)
        out = np.zeros((n, CAPSULES, 7))
        shares = (1 - drawn)[:, None] + drawn[:, None] * np.linspace(0, 1, 4)
        points = place[:, None] + mv(turn[:, None], self.curve(shares, scale[:, None]))
        size = self.radius_mm * 1e-3
        if self.kind == "katana":
            size *= 0.45  # a blade is thin, the radius is that of the hilt
        for k, taper in enumerate((1.0, 0.9, 0.8)):
            out[:, k, :3], out[:, k, 3:6], out[:, k, 6] = points[:, k], points[:, k + 1], size * taper
        out[:, 3, :3] = out[:, 3, 3:6] = points[:, 3]
        out[:, 3, 6] = TIP_RADIUS
        out[:, 4, :3] = place + mv(turn, self.curve(np.full(n, -1.0)))
        out[:, 4, 3:6], out[:, 4, 6] = place, self.radius_mm * 1e-3
        return out

    def grip(self, side, span):
        """Distance behind the origin where the middle of a palm lies. The right hand leads on a sword, the left on a spear."""
        if self.kind == "katana":
            return HAND_SPACE + (span if side == "L" else 0.0)
        return span if side == "R" else 0.0


def _inside(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{label} must be a number from {low} to {high}")
    return float(value)


def hold(turn, side, diagonal):
    """How a closed hand sits on a handle: columns to its knuckles, to its thumb side and out of its palm.

    The thumb side looks along the blade and the knuckles look where the edge looks. `diagonal` (degrees) lets the
    handle run slanted through the palm, as it does when the arm is stretched.
    """
    a = np.radians(diagonal)[..., None]
    along, edge = turn[..., :, 2], -turn[..., :, 1]
    thumb = unit(np.cos(a) * along - np.sin(a) * edge)
    far = unit(np.sin(a) * along + np.cos(a) * edge)
    palm = cross(far, thumb) * (1 if side == "L" else -1)
    return np.stack([far, thumb, palm], axis=-1)


def slant(turn, arm, low=-8.0, high=36.0):
    """The diagonal that keeps the wrist straight for a forearm direction, as far as a palm allows it."""
    along, edge = turn[..., :, 2], -turn[..., :, 1]
    ahead = np.sum(arm * edge, axis=-1)
    return np.clip(np.degrees(np.arctan2(np.sum(arm * along, axis=-1), np.maximum(ahead, 0.15))), low, high)
