"""Feet that roll over the floor: heel, sole, ball, tip. A foot that stands does not slip and does not sink in.

A step is told by when it lands and leaves, where it stands, and a style. Shares run from 0 to 1.

    heel, slap      how far the toes point up at landing, degrees, and how fast they come down, degrees per second
    flat            share of the contact after which the sole lies flat
    rise, heave     share at which the heel starts to lift, and (share of the rest, degrees) on the way
    tip, off_toe    share at which the plate of the toes starts to lift, and its angle at the end
    off, off_speed  angle of the foot when it leaves, and how fast it turns then
    fold            (share of the flight, bend of the knee)
    reach           (share of the flight, way of the leg from where it left, 0, to where it lands, 1)
    draw, give      speed of the leg and of the knee at landing, degrees per second
    swing           (share of the flight, angle of the foot, toes down positive)
    bow             how far the foot swings out past the other one, metres

In the air the direction of the leg and the bend of the knee are led, not the path of the ankle. A path of the ankle
that looks harmless can ask for a leg that snaps straight just before it lands.
"""

import numpy as np
from scipy.interpolate import make_interp_spline

from ..rig import quaternion as Q
from .posing import SIGN, UP

LONG = 0.6  # seconds of contact that the shares of a foot mean which stood there from the start, or stays


# ---------------------------------------------------------------------------------------------------- curves in time
def quintic(t0, t1, start, end, t):
    """From (value, speed, acceleration) at t0 to the same at t1. Values may be numbers or vectors."""
    span = t1 - t0
    u = np.clip((np.asarray(t, float) - t0) / span, 0, 1)
    if np.ndim(start[0]):
        u = u[..., None]
    (a, v, c), (b, w, d) = ([np.asarray(x, float) * span**i for i, x in enumerate(p)] for p in (start, end))
    k3 = 10 * (b - a) - 6 * v - 4 * w - 1.5 * c + 0.5 * d
    k4 = -15 * (b - a) + 8 * v + 7 * w + 1.5 * c - d
    k5 = 6 * (b - a) - 3 * v - 3 * w - 0.5 * c + 0.5 * d
    return a + u * (v + u * (0.5 * c + u * (k3 + u * (k4 + u * k5))))


def through(t, knots, start, end):
    """A smooth curve through (time, value), with the speed and the acceleration given at both ends."""
    x, y = (np.array([k[i] for k in knots], float) for i in (0, 1))
    if len(x) == 2:
        return quintic(x[0], x[1], (y[0], *start), (y[1], *end), t)
    bounds = [tuple(enumerate(e, 1)) for e in (start, end)]
    return make_interp_spline(x, y, k=5, bc_type=tuple(map(list, bounds)))(np.clip(t, x[0], x[-1]))


def ease(t, a, b):
    """0 before a, 1 after b, without a jerk at either."""
    u = np.clip((np.asarray(t, float) - a) / (b - a), 0, 1)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def bump(t, a, b):
    return np.sin(np.pi * np.clip((np.asarray(t, float) - a) / (b - a), 0, 1)) ** 2


def sided(degrees):
    a = np.radians(degrees)
    return np.sin(a), np.cos(a)


# ---------------------------------------------------------------------------------------------------- the foot
class Rim:
    """The end of a shoe, seen from the side: corners (metres in front of the ankle, height) from the sole on. It
    rolls over them one after the other, and lays every edge down on the floor on the way."""

    def __init__(self, corners, ahead, down):
        self.along, high = np.asarray(corners, float).T
        run, rise = np.diff(self.along), np.diff(high)
        self.turns = np.degrees(np.arctan2(rise, np.abs(run)))  # from here on it stands on the next corner
        if (np.diff(np.r_[0, self.turns]) < 0).any():
            raise ValueError("the end of a shoe has to curve up, more and more")
        way = self.along[0] + np.r_[0, np.cumsum(np.sign(run) * np.hypot(run, rise))]
        self.points = ahead * self.along[:, None] + UP * high[:, None] + down
        self.meets = ahead * way[:, None] + down  # the spots of the floor that the corners touch

    def under(self, pitch):
        """The corner that stands on the floor."""
        return np.searchsorted(self.turns, np.abs(pitch))


class Shoe:
    """
    leg              the `Leg` it belongs to
    ball             place of the joint of the toes at rest
    heel, tip        back edge and tip of the sole, metres in front of the ankle (the heel is negative)
    behind, before   corners of a `Rim`, where a shoe is round at the heel or at the tip. Without them it has an edge
    """

    def __init__(self, side, leg, ball, heel, tip, behind=None, before=None):
        self.side, self.sign, self.leg = side, SIGN[side], leg
        self.ankle, self.ahead, self.left = leg.ankle, leg.ahead, leg.left
        self.out = np.degrees(np.arctan2(self.sign * self.ahead[0], -self.ahead[1]))  # how far the toes point out
        self.back, self.front = heel, tip
        down = -self.ankle[2] * UP
        self.behind = Rim([(heel, 0.0)] if behind is None else behind, self.ahead, down)
        self.before = Rim([(tip, 0.0)] if before is None else before, self.ahead, down)
        self.ball = ball - self.ankle
        self.toes = self.ball @ self.ahead
        # where the floor pushes: at landing, lying flat, heel lifting, toes lifting, leaving, and standing still
        sole, plate = tip - heel, tip - self.toes
        marks = heel + 0.05 * sole, heel + 0.24 * sole, self.toes + 0.05 * plate, self.toes + 0.42 * plate
        self.marks = np.maximum.accumulate([*marks, tip - 0.25 * plate])
        self.rests = 0.7 * self.toes

    def turn(self, yaw, pitch):
        """Toes `yaw` degrees outward in the world, and `pitch` degrees down."""
        return Q.multiply(Q.about(UP, self.sign * (np.asarray(yaw, float) - self.out)), Q.about(self.left, pitch))

    def spot(self, stand, yaw, v):
        """A point of the foot, told from the ankle, when the foot stands flat at (x, y)."""
        return np.array([*stand, self.ankle[2]]) + Q.rotate(self.turn(yaw, 0.0), v)

    def roll(self, stand, yaw, pitch, toe):
        """The ankle of a foot that rolls over its heel (pitch below 0), or over the ball and the tip.

        pitch, toe   angles of the foot and of the plate of the toes, toes down positive
        """
        pitch, toe = np.broadcast_arrays(np.asarray(pitch, float), np.asarray(toe, float))
        r, heel, tip = self.turn(yaw, pitch), self.behind, self.before
        i, k = heel.under(pitch), tip.under(toe)
        over = self.spot(stand, yaw, heel.meets[i]) - Q.rotate(r, heel.points[i])
        ball = self.spot(stand, yaw, tip.meets[k]) - Q.rotate(self.turn(yaw, toe), tip.points[k] - self.ball)
        return np.where((pitch < 0)[..., None], over, ball - Q.rotate(r, self.ball))

    def corners(self, wide=0.03):
        """Points of the shoe that may touch the floor: (bone, place at rest)."""
        across, floor = np.cross(self.ahead, UP), self.ankle * [1, 1, 0]
        back, front = self.behind.along[0], 0.9 * self.before.along[0]
        rows = ((back + 0.008, wide, "Foot"), (0.6 * self.toes, wide, "Foot"))
        rows += ((min(1.3 * self.toes, front), wide, "Toe"), (front, 0.8 * wide, "Toe"))
        return [
            *(
                (f"{bone}.{self.side}", floor + self.ahead * a + across * b * k)
                for a, b, bone in rows
                for k in (1, -1)
            ),
            *((f"Foot.{self.side}", self.ankle + p) for p in self.behind.points),
            *((f"Toe.{self.side}", self.ankle + p) for p in self.before.points),
        ]


class Step:
    """One landing of a foot. lands and leaves are times, one of them may be infinite. stand is the (x, y) of the
    ankle while the sole lies flat, yaw how far the toes point outward."""

    def __init__(self, shoe, lands, leaves, stand, yaw, style):
        self.shoe, self.lands, self.leaves, self.yaw, self.style = shoe, lands, leaves, yaw, style
        self.stand = np.asarray(stand, float)
        long = leaves - lands
        long = long if np.isfinite(long) else style.get("long", LONG)
        self.flat = lands + style["flat"] * long
        self.rise = leaves - (1 - style["rise"]) * long
        self.lift = leaves - (1 - style["tip"]) * long

    def on(self, t):
        return (t >= self.lands) & (t <= self.leaves)

    def pitch(self, t):
        s, t = self.style, np.asarray(t, float)
        a = np.zeros_like(t)
        if np.isfinite(self.lands):
            down = quintic(self.lands, self.flat, (-s["heel"], s["slap"], 0), (0, 0, 0), t)
            a = np.where(t < self.flat, down, a)
        if np.isfinite(self.leaves):
            long = self.leaves - self.rise
            knots = [(self.rise, 0.0), *((self.rise + u * long, h) for u, h in s["heave"]), (self.leaves, s["off"])]
            a = np.where(t > self.rise, through(t, knots, (0.0, 0.0), (s["off_speed"], 0.0)), a)
        return a

    def toe(self, t):
        """The plate of the toes points up with the foot that stands on its heel, and lifts last."""
        s, t = self.style, np.asarray(t, float)
        a = np.where(t < self.flat, self.pitch(t), 0.0)
        if np.isfinite(self.leaves):
            up = quintic(self.lift, self.leaves, (0, 0, 0), (s["off_toe"], s["off_speed"] * 0.8, 0), t)
            a = np.where(t > self.lift, up, a)
        return a

    def ankle(self, t):
        return self.shoe.roll(self.stand, self.yaw, self.pitch(t), self.toe(t))

    def pressure(self, t):
        """Where on the floor it pushes. It moves forward from the heel to the ball and on to the tip."""
        t, sh = np.asarray(t, float), self.shoe
        x, y = [self.lands, self.flat, self.rise, self.lift, self.leaves], list(sh.marks)
        if not np.isfinite(self.lands):
            x, y = [self.rise - 0.25, *x[2:]], [sh.rests, *y[2:]]
        if not np.isfinite(self.leaves):
            x, y = [self.lands, self.flat + 0.25], [y[0], sh.rests]
        way = Q.rotate(sh.turn(self.yaw, 0.0), sh.ahead)
        return self.stand + np.interp(t, x, y)[..., None] * way[:2]


# ---------------------------------------------------------------------------------------------------- in the air
def polar(leg, ankle, hip):
    """The direction of a leg, degrees to the front, and the bend of its knee."""
    d = ankle - hip
    return np.stack([np.degrees(np.arctan2(-d[..., 1], -d[..., 2])), leg.bend(np.linalg.norm(d, axis=-1))])


def flight(a, b, t, hip):
    """The way of a foot from the step a to the step b: ankle, angle of the foot, angle of the toes, yaw.

    hip   a function from times to the place of the joint of the hip
    """
    s, shoe, leg = b.style, b.shoe, b.shoe.leg
    long, h = b.lands - a.leaves, 0.004
    before = [np.array([a.leaves - k * h]) for k in range(3)]
    back = np.stack([polar(leg, a.ankle(x)[0], hip(x)[0]) for x in before])
    speed = (3 * back[0] - 4 * back[1] + back[2]) / (2 * h)
    pull = np.clip((back[0] - 2 * back[1] + back[2]) / (h * h), -4000, 4000)
    land = np.array([b.lands])
    foot = b.ankle(land)[0]
    end = polar(leg, foot, hip(land)[0])

    def led(knots, first, last, start, stop):
        return through(
            t, [(a.leaves, first), *((a.leaves + u * long, k) for u, k in knots), (b.lands, last)], start, stop
        )

    lean = led(
        [(u, back[0][0] + k * (end[0] - back[0][0])) for u, k in s["reach"]],
        back[0][0],
        end[0],
        (speed[0], pull[0]),
        (s["draw"], 0.0),
    )
    knee = led(s["fold"], back[0][1], end[1], (speed[1], pull[1]), (s["give"], 0.0))
    u = np.clip((np.asarray(t) - a.leaves) / long, 0, 1)
    left, e = a.ankle(np.array([a.leaves]))[0], 1e-3
    drift = (left - a.ankle(np.array([a.leaves - e]))[0]) / e
    x = quintic(a.leaves, b.lands, (left[0], drift[0], 0), (foot[0], 0, 0), t)
    x = x + shoe.sign * s.get("bow", 0.0) * 16 * u * u * (1 - u) ** 2
    from_hip = hip(t)
    r = np.sqrt(np.maximum(leg.span(np.maximum(knee, 2.0)) ** 2 - (x - from_hip[..., 0]) ** 2, 1e-6))
    sin, cos = sided(lean)
    path = np.stack([x, from_hip[..., 1] - r * sin, from_hip[..., 2] - r * cos], -1)
    last = a.style
    pitch = led(s["swing"], last["off"], -s["heel"], (last["off_speed"], 0.0), (s["slap"], 0.0))
    soon = a.leaves + min(0.30 * long, 0.16)
    curl = quintic(a.leaves, soon, (last["off"] - last["off_toe"], last["off_speed"] * 0.2, 0), (0, 0, 0), t)
    path[:, 2] += clear(shoe, path[:, 2], pitch, pitch - curl, (4 * u * (1 - u)) ** 2)
    return path, pitch, pitch - curl, a.yaw + (b.yaw - a.yaw) * u * u * (3 - 2 * u)


def clear(shoe, height, pitch, toe, middle, room=0.010):
    """How much the ankle has to rise so that the lowest point of the shoe passes over the floor, by `room` midway."""
    (sp, cp), (st, ct) = sided(pitch), sided(toe)
    ball = -shoe.toes * sp + shoe.ball[2] * cp
    low = [-shoe.toes * sp - shoe.ankle[2] * cp]
    low += [-a * sp + z * cp for a, z in zip(shoe.behind.along, shoe.behind.points[:, 2], strict=True)]
    for a, z in zip(shoe.before.along, shoe.before.points[:, 2], strict=True):
        low.append(ball - (a - shoe.toes) * st + (z - shoe.ball[2]) * ct)
    low = np.minimum.reduce(low)
    x, k = height + low - room * middle, 0.004 * middle + 1e-6
    return k * np.logaddexp(0, -x / k)


def feet(steps, t, hips):
    """Numbers for `Poser` from rows of steps, and which step a foot stands on, -1 in the air.

    steps, hips   {"L": ..., "R": ...}: steps in the order of time, and functions from times to the joint of the hip
    """
    legs, touch = {}, {}
    for side, row in steps.items():
        n, shoe = len(t), row[0].shoe
        ankle, pitch, toe, yaw, on = np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, -1)
        for i, step in enumerate(row):
            m = step.on(t)
            ankle[m], pitch[m], toe[m], yaw[m], on[m] = (
                step.ankle(t[m]),
                step.pitch(t[m]),
                step.toe(t[m]),
                step.yaw,
                i,
            )
            if i + 1 < len(row):
                m = (t > step.leaves) & (t < row[i + 1].lands)
                if m.any():
                    ankle[m], pitch[m], toe[m], yaw[m] = flight(step, row[i + 1], t[m], hips[side])
        shift = ankle - shoe.ankle
        legs[side] = dict(shift=tuple(shift.T), yaw=yaw - shoe.out, pitch=pitch, toe=pitch - toe)
        touch[side] = on
    return legs, touch
