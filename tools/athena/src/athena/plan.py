"""What one fighter intends: curves for the body, places for the feet, and who or what each hand belongs to.

Every action writes into the same plan. Times are those of the performance, before the clock stops for a hit.
Directions are given as seen by the fighter: to the left, forward, up. Lengths are those of the neutral body.
"""

from copy import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .body import KNUCKLE
from .geometry import Z, about, across, arch, cross, dot, frame, hump, mv, norm, turn, unit
from .skeleton import SIDES, SIGN
from .solve import cheapest, comfort, soften, trunk, wrist_angles
from .timeline import Curve, Relay
from .weapons import hold, slant

OTHER = {"R": "L", "L": "R"}
GIVE = 18.0  # degrees that even a firm hand gives way around a handle
# For each foot: how far outwards and forwards of the hips, toes outwards (degrees), heel up (degrees).
STANCES = {
    "natural": {"R": (0.105, 0.0, 10, 0), "L": (0.115, 0.03, 14, 0)},
    "sword": {"R": (0.085, 0.19, 2, 0), "L": (0.10, -0.24, 6, 14)},
    "low": {"R": (0.11, 0.34, 2, 0), "L": (0.12, -0.34, 12, 22)},
    "spear": {"R": (0.13, -0.30, 52, 0), "L": (0.10, 0.30, 4, 0)},
    "wide": {"R": (0.27, -0.16, 30, 0), "L": (0.24, 0.24, 20, 0)},
    "run": {"R": (0.07, 0.0, 2, 0), "L": (0.07, 0.0, 2, 0)},
    "landed": {"R": (0.19, -0.36, 26, 46), "L": (0.19, 0.12, 20, 0)},
    "deep": {"R": (0.20, -0.06, 30, 10), "L": (0.20, 0.08, 26, 6)},
    "strike": {"R": (0.15, -0.46, 42, 18), "L": (0.10, 0.34, 6, 0)},
    "throw": {"R": (0.14, -0.34, 44, 16), "L": (0.10, 0.38, 6, 0)},
}


@dataclass
class Pass:
    """A key that is passed with some speed."""

    value: Any
    slope: Any


@dataclass
class Hold:
    """Something that stays where it is: a foot on its ball, a fist, a planted weapon."""

    part: str
    begin: float
    kind: str  # "pin" stays, "pivot" turns on the spot, "slide" goes with the body
    point: np.ndarray
    end: float | None = None


@dataclass
class Still:
    """A foot on the floor."""

    ball: np.ndarray
    heading: float
    heel: float = 0.0

    def __call__(self, t):
        angles = np.column_stack([np.full(len(t), self.heading), np.full(len(t), self.heel)])
        return np.broadcast_to(self.ball, (len(t), 3)).copy(), angles


@dataclass
class Turning:
    """A foot that stays on its ball and turns there with the body."""

    plan: Any
    ball: np.ndarray
    toes: float  # degrees against the heading of the body
    heel: float

    def __call__(self, t):
        heading = self.plan.yaw(t) + self.toes
        return np.broadcast_to(self.ball, (len(t), 3)).copy(), np.column_stack(
            [heading, np.full(len(t), self.heel)]
        )


@dataclass
class Riding:
    """A foot that goes along with the hips: in the air, or sliding over the floor."""

    plan: Any
    side: str
    offset: tuple  # left, forward, up
    heading: float
    heel: float
    lifted: bool = True

    def __call__(self, t):
        root, yaw = self.plan.root(t), self.plan.yaw(t)
        ball = np.column_stack([root, np.full(len(t), self.plan.ball_height)])
        ball += mv(turn("z", yaw), self.plan.local(*self.offset))
        ball += mv(turn("z", yaw + self.heading), self.plan.beyond[self.side])
        if self.lifted:
            ball[:, 2] += self.plan.air(t)
        return ball, np.column_stack([yaw + self.heading, np.full(len(t), self.heel)])


class Plan:
    def __init__(self, rig, clock, xy, yaw, weapon=None, stance="natural"):
        self.rig, self.clock, self.weapon = rig, clock, weapon
        self.size, self.reach = rig.size, rig.reach
        # The point of a foot that stays on the floor when the heel comes up. All places of feet are places of this point.
        self.ball_height = float(min(rig.at(f"Foot.{s}")[2] + rig.roll[s][2] for s in SIDES))
        self.behind = {s: float(rig.soles[s][:, 0].max() - rig.roll[s][1]) for s in SIDES}  # from there to the heel
        self.beyond = {s: (rig.roll[s] - rig.offset(f"Toe.{s}")) * [1, 1, 0] for s in SIDES}
        self.root = Curve(np.asarray(xy, float))
        self.yaw = Curve(float(yaw))
        self.air = Curve(0.0)
        self.hips = Curve(1.0)  # share of the standing height
        self.shift = Curve(np.zeros(2))  # hips to the left and forward of the root
        self.pelvis = Curve(np.zeros(3))  # degrees: forward, to the left, turned to the left
        self.chest = Curve(np.zeros(3))
        self.head = Curve(np.zeros(2))  # degrees: down, turned to the left
        self.leans = []  # (begin, end, most degrees forward, most degrees back)
        self.calm = [(-1.0, 0.0, 1.0)]  # how much of the breath is left from when on: begin, end, share
        self.feet, self.holds = {}, {"Foot.R": [], "Foot.L": []}
        self.planted = []  # holds of a fist or a weapon
        self.fields = []  # centres of fields between planted anchors
        self.fingers = {s: [(-1.0, 0.0, "relaxed")] for s in SIDES}
        self.cues, self.warps, self.cuts = [], [], []
        self.remarks = []  # what the score wants and the body cannot do, and what was done instead
        self.states = [(-1.0, 0)]
        self.worries = []  # numbers that a search for a better pose also has to keep small
        self.scale = Curve(1.0)
        self.limits = []  # (begin, end, point): the tip of a grown weapon stays in front of a point
        self.drawn = Curve(1.0 if weapon is None or weapon.kind == "spear" else 0.0)
        self.span = Curve(weapon.grip_span_m if weapon else 0.2)
        self.stage = None
        self.blade = self.scabbard = None  # relays, set up by the first guard
        self.hands = {s: Hand([(-1.0, -1.0, Resting(self, s))]) for s in SIDES}
        self.ready, self.out = stance, False
        self.away = False  # the weapon stands somewhere else
        self.into = None  # where the tip is driven into the ground
        self.braced = None  # the stance behind a planted spear, once it has been found
        for s in SIDES:
            ball, heading, heel = self.place(stance, s, 0.0)
            self.feet[s] = Relay(Still(ball, heading, heel))
            self.holds[f"Foot.{s}"].append(Hold(f"Foot.{s}", -1.0, "pin", ball))

    def fork(self):
        """A sketch to try something on. Nothing that is done to it changes this plan."""
        other = copy(self)
        for key, value in vars(self).items():
            if isinstance(value, (Curve, Relay, Hand)):
                setattr(other, key, value.copy())
            elif isinstance(value, list):
                setattr(other, key, list(value))
        other.feet = {k: v.copy() for k, v in self.feet.items()}
        other.hands = {k: v.copy() for k, v in self.hands.items()}
        other.fingers = {k: list(v) for k, v in self.fingers.items()}
        other.holds = {k: [copy(h) for h in v] for k, v in self.holds.items()}
        for relay in (other.blade, other.scabbard):
            if relay:
                relay.move(other)
        return other

    # Directions and places

    def local(self, left, forward, up=0.0, arm=False):
        return np.array([left, -forward, up]) * (self.reach if arm else self.size)

    def carriage(self, t, twist, tilt):
        """The heading of the chest without all of its bending. What a body carries follows this."""
        chest = self.chest(t)
        return turn("z", self.yaw(t) + twist * chest[:, 2]) @ turn("x", tilt * chest[:, 0])

    def world(self, t, left, forward, up=0.0, arm=False):
        """A direction of the fighter at one moment, turned into the world."""
        return mv(turn("z", self.yaw(t)), self.local(left, forward, up, arm))

    def point(self, t):
        return np.array([*self.root(t), 0.0])

    def place(self, stance, side, t, at=None, heading=None):
        out, ahead, toes, heel = STANCES[stance][side]
        yaw = float(self.yaw(t)) if heading is None else heading
        ball = mv(turn("z", yaw), self.local(SIGN[side] * out, ahead + 0.1))
        ball = ball + mv(turn("z", yaw + SIGN[side] * toes), self.beyond[side])
        ball[:2] += self.root(t) if at is None else at
        ball[2] = self.ball_height
        return ball, yaw + SIGN[side] * toes, float(heel)

    def torso(self, t):
        """Hips and shoulders as the curves want them, before the legs have their say."""
        return trunk(self, np.atleast_1d(np.asarray(t, float)))

    def body(self, t):
        """The same, or the finished body once the legs are solved."""
        return self.stage.look(t) if self.stage else trunk(self, t)

    # Feet

    def _close(self, side, t):
        last = self.holds[f"Foot.{side}"]
        while last and last[-1].begin >= t - 1e-9:
            last.pop()
        if last and (last[-1].end is None or last[-1].end > t):
            last[-1].end = t

    def step(self, side, begin, end, ball, heading, heel=0.0, lift=None, kind="pin"):
        """Lift one foot and put it down somewhere else."""
        far = float(np.linalg.norm(ball[:2] - self.feet[side](np.array([begin]))[0][0, :2]))
        height = (0.035 + 0.16 * min(far, 1.0)) * self.size if lift is None else lift
        # Of all ways to turn to the new heading, a foot takes the one that the body takes, too.
        near = self.feet[side](np.array([begin]))[1][0, 0] + float(self.yaw(end) - self.yaw(begin))
        heading = near + (heading - near + 180) % 360 - 180
        roll = min(1.0, far / 0.7)
        land = roll * min(1.0, height / (0.10 * self.size))  # low steps do not come down heel first

        def bump(_, u, value, on):
            value[0][on, 2] += height * arch(u)
            # The heel leaves first and arrives first on long steps.
            value[1][on, 1] += roll * 42 * hump(np.clip(u * 1.5, 0, 1)) - land * 16 * hump(np.clip(u * 2 - 1, 0, 1))
            # A long shoe would reach the floor with its heel too soon, and scrape over it until the foot is there.
            free = 0.8 * np.maximum(0, value[0][on, 2] - self.ball_height) / self.behind[side]
            value[1][on, 1] = np.maximum(value[1][on, 1], -np.degrees(np.arcsin(np.minimum(1, free))))
            return value

        self._close(side, begin)
        self.feet[side].hand(begin, end, Still(np.asarray(ball, float), heading, heel), bump)
        self.holds[f"Foot.{side}"].append(Hold(f"Foot.{side}", end, kind, np.asarray(ball, float)))

    def ride(self, side, begin, end, left, forward, up, heading=0.0, heel=0.0, slide=False):
        """Take a foot along with the body, off the floor or sliding over it."""
        riding = Riding(self, side, (left, forward, up), heading, heel, not slide)
        # A foot that has to get there first is lifted, it does not wipe the floor.
        way = riding(np.array([end]))[0][0, :2] - self.feet[side](np.array([begin]))[0][0, :2]
        way = way - (self.root(end) - self.root(begin))
        height = min(0.3 * float(np.hypot(*way)), 0.07 * self.size)

        def bump(_, u, value, on):
            value[0][on, 2] += height * arch(u)
            return value

        self._close(side, begin)
        self.feet[side].hand(begin, end, riding, bump)
        if slide:
            self.holds[f"Foot.{side}"].append(
                Hold(f"Foot.{side}", end if height > 1e-3 else begin, "slide", np.zeros(3))
            )

    def pivot(self, side, begin, end, heel=12.0):
        """Turn with the body on the ball of a foot that stays where it is."""
        ball, now = self.feet[side](np.array([begin]))
        ball[0, 2] = self.ball_height
        self._close(side, begin)
        turning = Turning(self, ball[0], now[0, 0] - float(self.yaw(begin)), heel)
        self.feet[side].hand(begin, begin + 0.25 * (end - begin), turning)
        self.holds[f"Foot.{side}"].append(Hold(f"Foot.{side}", begin, "pivot", ball[0]))
        self.plant(side, end)

    def plant(self, side, t):
        """Put a foot down for good exactly where it is at this moment."""
        ball, now = self.feet[side](np.array([t]))
        ball[0, 2] = self.ball_height
        self._close(side, t)
        self.feet[side].hand(t, t, Still(ball[0], now[0, 0], now[0, 1]))
        self.holds[f"Foot.{side}"].append(Hold(f"Foot.{side}", t, "pin", ball[0]))

    def stand(self, stance, begin, end, lead=None, least=0.03):
        """Bring both feet into a stance around the place where the hips will be, one after the other."""
        goals = {s: self.place(stance, s, end) for s in SIDES}
        far = {}
        for s in SIDES:
            ball, now = self.feet[s](np.array([begin]))
            off = abs((goals[s][1] - now[0, 0] + 180) % 360 - 180)
            far[s] = np.linalg.norm(goals[s][0][:2] - ball[0, :2]) + off / 400
        order = [lead, OTHER[lead]] if lead else sorted(SIDES, key=lambda s: -far[s])
        moving = [s for s in order if far[s] > least * self.size]
        for i, s in enumerate(moving):
            share = (end - begin) / len(moving)
            self.step(s, begin + i * share, begin + (i + 1) * share, *goals[s])
        self.ready = stance

    # Body

    def pose(self, t, **parts):
        """Key several curves at once. They come to rest there unless the value is a ``Pass``."""
        for name, value in parts.items():
            if isinstance(value, Pass):
                getattr(self, name).to(t, value.value, value.slope)
            else:
                getattr(self, name).to(t, value)

    def cut(self, t, *names):
        for name in names:
            getattr(self, name).cut(t)

    def breathe(self, begin, end, share):
        self.calm.append((begin, end, share))

    # Hands, fingers and notes

    def finger(self, side, t, preset, seconds=0.09):
        row = self.fingers[side]
        while row and row[-1][0] >= t - 1e-9:
            row.pop()
        row.append((t, t + seconds, preset))

    def cue(self, kind, t, **data):
        self.cues.append(dict(kind=kind, time_s=float(t), **data))

    def warp(self, begin, end, **data):
        """The body goes faster than any body can. Cloth and hair must not be dragged along."""
        self.warps.append((begin, end))
        self.cue("afterimage_window", begin, end_s=float(end), cloth_velocity_clamp=True, **data)

    def state(self, t, state):
        self.states = [s for s in self.states if s[0] < t - 1e-9] + [(t, state)]


@dataclass
class Behind:
    """A point behind the shoulders. Hands that change places around it go in front of the body, not through it."""

    plan: Any

    def __call__(self, t):
        body = self.plan.body(t)
        return body["shoulders"] - mv(body["chest_turn"], self.plan.local(0, 0.16, 0.0, arm=True))


# Things a weapon can do. Each one is called with times and gives places and turns in the world.


@dataclass
class Carried:
    """Held in front of or beside a body, which takes it along."""

    plan: Any
    place: tuple  # left, forward, up from the middle of the shoulders, in lengths of the neutral arm
    along: tuple  # where the tip looks
    edge: tuple = (0.0, 0.0, -1.0)
    twist: float = 0.6  # how much of the turn of the chest it follows
    tilt: float = 0.35

    def __call__(self, t):
        body = self.plan.carriage(t, self.twist, self.tilt)
        along, edge = mv(body, unit(seen(*self.along))), mv(body, seen(*self.edge))
        place = mv(body, seen(*self.place) * self.plan.reach)
        return self.plan.body(t)["shoulders"] + place, frame(along, edge)


@dataclass
class Aimed:
    """Carried by a body and pointed at something that stays where it is."""

    plan: Any
    place: tuple
    target: np.ndarray
    twist: float = 1.0
    tilt: float = 0.5

    @classmethod
    def through(cls, plan, t, point, target):
        """Carried so that the front hand is at a point of the world at one moment."""
        now, aimed = np.array([t]), cls(plan, (0.0, 0.0, 0.0), target)
        body = plan.carriage(now, aimed.twist, aimed.tilt)[0]
        aimed.place = tuple(body.T @ (point - plan.body(now)["shoulders"][0]) / plan.reach * [1, -1, 1])
        return aimed

    def __call__(self, t):
        body = self.plan.carriage(t, self.twist, self.tilt)
        place = self.plan.body(t)["shoulders"] + mv(body, seen(*self.place) * self.plan.reach)
        return place, frame(unit(self.target - place), -Z)


@dataclass
class Fixed:
    """Stands where it is."""

    place: np.ndarray
    turn: np.ndarray

    def __call__(self, t):
        return np.broadcast_to(self.place, (len(t), 3)).copy(), np.broadcast_to(self.turn, (len(t), 3, 3)).copy()


@dataclass
class Plane:
    """A flat cut. Hands and blade stay in one plane of the world, so the edge looks exactly where the blade goes.

    `ahead` and `across` span the plane, `blade` is the heading of the tip in it (0 straight ahead, rising on the way
    of the cut), `hand` that of the guard seen from `centre`, and `radius` how far the guard is from there.
    """

    centre: Any  # times -> points in the world, only their part inside the plane is used
    origin: np.ndarray
    ahead: np.ndarray
    across: np.ndarray
    blade: Curve
    hand: Curve
    radius: Curve

    def ray(self, degrees):
        a = np.radians(np.asarray(degrees, float))[..., None]
        return np.cos(a) * self.ahead + np.sin(a) * self.across

    def __call__(self, t):
        normal = cross(self.ahead, self.across)
        centre = self.centre(t) - self.origin
        centre = self.origin + centre - (centre @ normal)[:, None] * normal
        place = centre + self.radius(t)[:, None] * self.ray(self.hand(t))
        along, edge = self.ray(self.blade(t)), self.ray(self.blade(t) + 90)
        return place, np.stack([cross(-edge, along), -edge, along], axis=-1)


@dataclass
class Sheathed:
    """In the scabbard, or on its way along it. The scabbard goes with the hips and with the left hand."""

    plan: Any

    def __call__(self, t):
        mouth, turned = self.plan.scabbard(t)
        slide = self.plan.weapon.slide(np.clip(self.plan.drawn(t), 0, 1))
        return mouth + mv(turned, slide[:, :3, 3]), turned @ slide[:, :3, :3]


@dataclass
class Scabbard:
    """Where the mouth is and where the sheath points, seen from the hips."""

    plan: Any
    place: tuple = (0.165, 0.085, 0.05)  # left, forward, up from the hips
    out: tuple = (-0.34, 0.86, 0.30)  # the way a blade comes out
    edge: tuple = (0.15, 0.0, 1.0)

    def __call__(self, t):
        now = self.plan.body(t)
        mouth = now["hips"] + mv(now["hips_turn"], seen(*self.place) * self.plan.size)
        return mouth, frame(-mv(now["hips_turn"], seen(*self.out)), mv(now["hips_turn"], seen(*self.edge)))


# Things a hand can do. `grasp` gives the wrist, the turn of the hand, and how binding that turn is (0 to 1).


@dataclass
class Gripping:
    """On a handle. `firm` 0 lets the hand lie around it as the arm likes, 1 puts the knuckles over the edge.

    A sword is held by its edge. The shaft of a spear is round and turns in the hands.
    """

    plan: Any
    side: str
    firm: Any = 1.0
    upright: bool = False  # the thumb to the other end, as on a pole that stands on the ground
    thing = "weapon"

    def grasp(self, stage, t, fore, on):
        place, turned = (v[on] for v in stage.blade)
        behind = np.broadcast_to(self.plan.weapon.grip(self.side, stage.span[on]), len(t))
        point = place - behind[:, None] * turned[:, :, 2]
        firm = 0.0 if self.plan.weapon.kind == "spear" else _at(self.firm, t)
        if self.upright:
            turned = turned * [-1.0, 1.0, -1.0]
        lower = stage.lower.get(self.side)
        if self.plan.weapon.kind == "spear" and lower is not None:
            now = _around_shaft(stage.rig, turned, self.side, fore, lower[on], t)
            return _palm_at(stage, self.side, point, hold(now, self.side, slant(now, fore)))
        return _palm_at(stage, self.side, point, closed(turned, self.side, fore, firm, t))


@dataclass
class Touching(Gripping):
    """Open on the handle, about to hold it another way. The wrist stays there, its turn is up to the arm."""

    def grasp(self, stage, t, fore, on):
        wrist, turned, _ = super().grasp(stage, t, fore, on)
        return wrist, turned, np.zeros(len(t))


@dataclass
class Resting:
    """An open hand somewhere beside the body: outwards, forward and up from its shoulder, in lengths of the arm."""

    plan: Any
    side: str
    place: tuple = (0.10, 0.10, -0.50)
    twist: float = 0.8
    tilt: float = 0.5
    thing = ""

    def grasp(self, stage, t, fore, on):
        body = self.plan.carriage(t, self.twist, self.tilt)
        out, forward, up = self.place
        wrist = stage.trunk[f"shoulder.{self.side}"][on]
        wrist = wrist + mv(body, seen(SIGN[self.side] * out, forward, up) * self.plan.reach)
        return wrist, np.broadcast_to(np.eye(3), (len(t), 3, 3)).copy(), np.zeros(len(t))


@dataclass
class Holding:
    """Around the scabbard, right behind its mouth."""

    plan: Any
    side: str = "L"
    thing = "scabbard"

    def grasp(self, stage, t, fore, on):
        mouth, turned = (v[on] for v in stage.sheath)
        free = frame(-turned[:, :, 2], fore)
        return _palm_at(stage, self.side, mouth + 0.05 * turned[:, :, 2], hold(free, self.side, slant(free, fore)))


@dataclass
class Pressing:
    """A fist on a point of the ground, its back to the front."""

    plan: Any
    side: str
    point: np.ndarray
    heading: float
    thing = "ground"

    def grasp(self, stage, t, fore, on):
        ahead = turn("z", self.heading)
        far, thumb = ahead @ seen(0, 0.22, -1), ahead @ np.array([-SIGN[self.side], 0, 0])
        far = unit(far)
        now = np.stack([far, thumb, cross(far, thumb) * SIGN[self.side]], axis=1)
        size = norm(stage.rig.offset(f"Middle1.{self.side}"))
        wrist = self.point - far * size + Z * KNUCKLE * self.plan.size
        rest, _ = stage.rig.hands[self.side]
        n = len(t)
        return np.broadcast_to(wrist, (n, 3)).copy(), np.broadcast_to(now @ rest.T, (n, 3, 3)).copy(), np.ones(n)


@dataclass
class Hand:
    """What a hand does one after the other: (begin, end of the hand-over, what). Solved after everything else."""

    items: list = field(default_factory=list)

    def copy(self):
        return Hand(list(self.items))

    def to(self, begin, end, item):
        while len(self.items) > 1 and self.items[-1][0] >= begin - 1e-9:
            self.items.pop()
        self.items.append((float(begin), float(end), item))
        return self


def closed(turned, side, fore, firm=1.0, t=None):
    """A closed hand on a handle. Even a firm one gives the forearm a few degrees around the handle."""
    along, edge = turned[:, :, 2], -turned[:, :, 1]
    wish = across(fore, along)
    roll = dot(cross(edge, wish), along), dot(edge, wish)
    if t is not None:
        roll = _calm(roll, t)
    firm = np.broadcast_to(firm, len(along))
    roll = _near_way(np.arctan2(*roll), firm)
    give = GIVE * np.tanh(roll / GIVE)
    now = about(along, give + (1 - firm) * (roll - give)) @ turned
    return hold(now, side, slant(now, fore))


def _around_shaft(rig, turned, side, fore, lower, t):
    """Turn a hand around a round shaft to where its wrist has it easiest, calmly from one moment to the next."""
    rolls, n = np.arange(-180.0, 180.0, 15.0), len(t)
    along = turned[:, :, 2]
    ways = about(along[None], rolls[:, None]) @ turned
    hands = hold(ways, side, slant(ways, fore[None])) @ rig.hands[side][0].T
    bend = wrist_angles(rig, side, np.broadcast_to(lower, ways.shape).reshape(-1, 3, 3), hands.reshape(-1, 3, 3))
    cost = comfort(bend.reshape(len(rolls), n, 3))
    moments, first, back = np.unique(np.round(t, 9), return_index=True, return_inverse=True)  # a stop is one moment
    steps = np.diff(moments)
    if len(moments) > 2 and np.median(steps) < 0.018:
        apart = (rolls[:, None] - rolls[None] + 180) % 360 - 180
        path = cheapest(cost[:, first], lambda i: 0.5 * (apart / 30) ** 2 / (60 * max(steps[i - 1], 1e-3)))
        roll = np.degrees(np.unwrap(np.radians(rolls[path])))
        roll = soften(roll[:, None], moments, 0.025)[back, 0]
    else:  # single moments: the best one, and where between the next ones it really lies
        best = np.argmin(cost, axis=0)
        before, here, after = (cost[(best + k) % len(rolls), np.arange(n)] for k in (-1, 0, 1))
        roll = rolls[best] + 7.5 * (before - after) / np.maximum(before - 2 * here + after, 1e-9)
    return about(along, roll) @ turned


def _calm(parts, t, width=0.03):
    """Even out how a hand turns around a handle over a few hundredths of a second.

    While the forearm points along the handle, it does not say how the hand should lie there, and would let it spin.
    The parts are short then, so that the moments before and after decide.
    """
    moments, first, back = np.unique(np.round(t, 9), return_index=True, return_inverse=True)  # a stop is one moment
    step = np.median(np.diff(moments)) if len(moments) > 2 else np.inf
    if step > 0.6 * width:
        return parts
    here = np.arange(len(moments))
    out = [np.zeros(len(moments)) for _ in parts]
    for k in range(-int(2.5 * width / step), int(2.5 * width / step) + 1):
        other = np.clip(here + k, 0, len(moments) - 1)
        share = np.exp(-0.5 * ((moments[other] - moments) / width) ** 2)
        for smooth, part in zip(out, parts, strict=True):
            smooth += share * part[first][other]
    return [smooth[back] for smooth in out]


def _near_way(roll, firm):
    """Degrees around a handle without jumps, and the near way round where the hand is firmest.

    A hand that lies there as the arm likes does not care about full turns, so each grip is counted for itself.
    """
    out = np.degrees(roll)
    edges = np.flatnonzero(np.diff(np.r_[0, firm > 1e-6, 0]))
    for a, b in edges.reshape(-1, 2):
        part = np.degrees(np.unwrap(roll[a:b]))
        out[a:b] = part - 360 * np.round(part[np.argmax(firm[a:b])] / 360)
    return out


def seen(left, forward, up):
    """A direction as the fighter sees it, in the axes of the neutral body."""
    return np.array([left, -forward, up], float)


def _at(value, t):
    return value(t) if isinstance(value, Curve) else value


def _palm_at(stage, side, point, now):
    rest, palm = stage.rig.hands[side]
    return point - mv(now, palm), now @ rest.T, np.ones(len(point))
