"""Walking and running worked out from the forces on the floor. No recorded motion.

1. A style says when a foot lands and leaves, how it rolls, and the shape of the push on the floor.
2. The push lifts the centre of mass: z'' = g (F - 1), F in body weights. Over a cycle F averages to 1.
3. The place of the push p balances it: c'' = g F / z (c - p) minus what the arms and legs swing around it.
4. Hips, spine and arms turn as the style says. Then the hips are placed so that the centre of mass of the whole body
   follows 2 and 3, and the knees bend as the distance from the hip to the ankle asks.

So nothing has to be tuned for a body to look heavy, and a foot on the floor never slips. The parts between, from
standing to walking, from walking to running and back, follow the same laws. They all join where the left foot lands.

Everything is solved for a figure whose legs are `LEG` metres long and scaled to the real one: lengths by its size,
times by the square root of it. So a small figure takes short, quick steps by itself.

The styles are starting values. They were found by looking at two figures of 1.65 m, and any of them may be changed.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from ..rig import quaternion as Q
from ..rig.skeleton import SIDES, frames
from ..rig.skinning import LEVELS
from .posing import MAIN, SIGN, UP, Poser, turned
from .steps import Shoe, Step, bump, ease, feet

G = 9.81
LEG = 0.83
FAR = np.inf
# shares of the weight of a body and how far along each part its centre lies (de Leva 1996, women)
TRUNK = (
    ("UpperChest", "Neck", 0.1545, 0.5),
    ("Chest", "UpperChest", 0.1465, 0.05),
    ("Hips", "Spine", 0.1247, 0.45),
)
LIMB = (
    ("UpperArm", "Forearm", 0.0255, 0.5754),
    ("Forearm", "Hand", 0.0138, 0.4559),
    ("Thigh", "Shin", 0.1478, 0.3612),
    ("Shin", "Foot", 0.0481, 0.4416),
)
HEAD, HAND, FOOT = 0.0668, 0.0056, 0.0129

# ---------------------------------------------------------------------------------------------------- starting values
# period   seconds for two steps          speed    metres per second     contact  share of the period on the floor
# width    metres between the two tracks  yaw      toes outward          bend     of the knee at landing
# push     how much of sin 3x, sin 2x and sin 5x is added to sin x, for the shape of the push. The first splits it in two
# foot     see `steps`                    hips, spine, arm, chin         see `upper`
WALK: dict[str, Any] = dict(
    period=1.1, speed=1.16, contact=0.62, width=0.082, yaw=4.0, bend=15.0, push=(0.31, -0.02, -0.02),
    foot=dict(
        heel=16.0, slap=70.0, flat=0.14, rise=0.545, heave=[(0.54, 7.0)], tip=0.88,
        off=55.0, off_speed=440.0, off_toe=29.0, draw=-70.0, give=240.0, bow=0.018,
        fold=[(0.26, 61.0), (0.47, 55.0), (0.66, 34.0), (0.84, 11.5)],
        reach=[(0.26, -0.03), (0.47, 0.38), (0.66, 0.84), (0.84, 1.03)],
        swing=[(0.12, 60.0), (0.40, -3.0), (0.72, -9.0), (0.90, -16.4)],
    ),
    hips=dict(yaw=6.0, roll=5.4, late=-0.05, pitch=4.0, nod=1.0),
    spine=dict(yaw=10.5, roll=5.2, pitch=1.0, nod=0.9, lean=1.8),
    arm=dict(
        middle=-3.0, swing=19.0, out=15.5, elbow=20.0, elbow_swing=9.0, late=0.03,
        roll=16.0, roll_swing=0.0, palm=12.0, wrist=4.0, sag=1.0,
    ),
    chin=-1.0,
)  # fmt: skip
RUN = dict(
    period=2 / 3, speed=2.70, contact=0.302, width=0.050, yaw=3.0, bend=17.4, push=(0.18, 0.07, 0.10),
    foot=dict(
        heel=10.0, slap=60.0, flat=0.12, rise=0.52, heave=[(0.52, 16.7)], tip=0.86,
        off=31.0, off_speed=600.0, off_toe=17.0, draw=-90.0, give=60.0, bow=0.045,
        fold=[(0.22, 56.0), (0.47, 101.0), (0.68, 79.0), (0.84, 36.0)],
        reach=[(0.22, -0.05), (0.47, 0.02), (0.68, 0.70), (0.84, 1.06)],
        swing=[(0.16, 82.0), (0.42, 76.0), (0.72, 20.0), (0.90, -3.0)],
    ),
    hips=dict(yaw=7.0, roll=5.0, late=0.35, pitch=5.0, nod=1.5),
    spine=dict(yaw=17.0, roll=4.6, pitch=7.0, nod=1.6, lean=1.2),
    arm=dict(
        middle=-13.0, swing=32.0, out=19.0, elbow=102.0, elbow_swing=12.0, late=0.02,
        roll=-4.0, roll_swing=17.0, palm=10.0, wrist=4.0, sag=1.6,
    ),
    chin=-1.0,
    hand=dict(Index=0.42, Middle=0.52, Ring=0.60, Little=0.62, Thumb=0.60),
)  # fmt: skip
# How much of the air that a figure walks into its hair and cloth feel. With all of it, long hair streams back at an
# easy walk as in a storm
AIR = 0.35
# From standing: seconds until the left foot leaves, that it is in the air, and until the right foot lands. The lengths
# of the first two steps. What is different about the foot that leaves first, and about its first landing
START = dict(
    lead=0.50, lift=0.46, gap=0.57, step=(0.40, 0.55),
    soft=dict(
        heel=11.0, slap=45.0, flat=0.16, rise=0.55, heave=[(0.54, 7.0)], tip=0.88,
        off=50.0, off_speed=380.0, off_toe=27.0, draw=-40.0,
        fold=[(0.26, 56.0), (0.47, 47.0), (0.66, 30.0), (0.84, 13.0)],
        swing=[(0.14, 40.0), (0.42, 2.0), (0.72, -6.0), (0.90, -11.3)],
    ),
    first=dict(long=0.62, rise=0.60, heave=[(0.50, 9.0)], tip=0.86, off=38.0, off_speed=260.0, off_toe=20.0),
    second=dict(long=1.0, rise=0.62, heave=[(0.50, 11.0)], off=48.0, off_speed=360.0, off_toe=25.0),
)  # fmt: skip
# To standing: how far ahead the last landing is, seconds between the last landings, and until the body rests
STOP = dict(
    ahead=0.50, gap=(0.57, 0.60), rest=0.85,
    last=dict(off=48.0, off_speed=340.0, off_toe=25.0),
    land=dict(
        heel=9.0, slap=40.0, flat=0.20, draw=-35.0,
        fold=[(0.26, 56.0), (0.47, 49.0), (0.66, 30.0), (0.84, 11.0)],
    ),
    close=dict(
        heel=2.0, slap=10.0, flat=0.12, draw=0.0, give=10.0, bow=0.0,
        fold=[(0.26, 40.0), (0.47, 36.0), (0.66, 24.0), (0.84, 9.0)],
        reach=[(0.26, 0.06), (0.47, 0.46), (0.66, 0.82), (0.84, 0.99)],
        swing=[(0.14, 36.0), (0.42, 4.0), (0.74, -2.0)],
    ),
)  # fmt: skip
# Between walking and running. mix: for each foot, 0 a walking and 1 a running step. gap, long: seconds until the next
# landing and on the floor, corrected by the solver. lean: of the body while the speed changes, degrees forward.
# fold: the steps in which the left and the right arm bend, while that arm swings to the front
FASTER = dict(
    mix=(0.0, 0.05, 0.40, 0.80, 0.95), gap=(0.53, 0.43, 0.37, 0.35, 0.34), long=(0.64, 0.42, 0.27, 0.23, 0.205),
    lean=5.0, fold=(0, 1),
)  # fmt: skip
SLOWER = dict(
    mix=(1.0, 0.80, 0.60, 0.40, 0.25, 0.10, 0.0), gap=(0.335, 0.34, 0.345, 0.355, 0.38, 0.45, 0.53),
    long=(0.205, 0.22, 0.245, 0.28, 0.35, 0.50, 0.64), lean=-4.0, fold=(4, 5),
)  # fmt: skip
SPOTS = np.array(
    [0, 0.06, 0.12, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0]
)  # of a contact, where the length of a leg is seen
TOO_LONG = np.array([5, 7, 9, 16, 24, 24, 16, 10, 5]) / 1e3  # how far it may miss the length between both gaits
TOO_SHORT = np.array([13, 16, 18, 23, 34, 34, 26, 20, 16]) / 1e3
STRETCH = 0.811  # from the hip to the ankle, where a knee is about to go straight


def merged(table, change, name="gait", also=()):
    """A table with some of its values changed, at any depth."""
    if unknown := set(change) - set(table) - set(also):
        raise ValueError(f"{name} has no {sorted(unknown)}, only {sorted({*table, *also})}")
    also = (*WALK["foot"], "long") if name in ("start", "stop") else ()  # these change the feet of the walk
    deep = {
        k: merged(table[k], v, f"{name}.{k}", also) for k, v in change.items() if isinstance(table.get(k), dict)
    }
    return {**table, **change, **deep}


def between(a, b, w):
    """Values between two tables, w = 0 for a and 1 for b, or one w for each moment."""
    if isinstance(a, dict):
        return {k: between(a[k], b[k], w) if k in a and k in b else a.get(k, b.get(k)) for k in {**a, **b}}
    if isinstance(a, (list, tuple)):
        return type(a)(between(x, y, w) for x, y in zip(a, b, strict=True))
    return a + (b - a) * w


# ---------------------------------------------------------------------------------------------------- the body
def rim(along, high, most=80.0, fine=0.002):
    """What a shoe tips over at its end, one corner after the other: the outline from the last point on the floor."""
    out = [(along[high < 1e-4].max(), 0.0)]
    while (far := along > out[-1][0] + fine).any():
        angle = np.degrees(np.arctan2(high[far] - out[-1][1], along[far] - out[-1][0]))
        k = angle.argmin()
        if angle[k] > most:
            break
        out.append((along[far][k], high[far][k]))
    return np.array(out)


def sole(skeleton, mesh, side, near=0.003):
    """What `Shoe` asks for, from the points of the shoe: back edge and tip of the sole, less than `near` over the
    floor, and the corners behind and before it."""
    ankle, ball = (skeleton.rest[skeleton.index(f"{bone}.{side}")] for bone in ("Foot", "Toe"))
    ahead = (ball - ankle) * [1, 1, 0]
    toes = np.linalg.norm(ahead)
    if mesh is not None:
        own = [i for i, n in enumerate(skeleton.names) if n.split(".")[:2] in (["Foot", side], ["Toe", side])]
        held = np.where(np.isin(mesh["joints"], own), mesh["weights"], 0).sum(1) > LEVELS / 2
        points = mesh["vertices"][held]
        if len(points) > 2 and points[:, 2].min() < near:
            along, high = (points - ankle) @ ahead / toes, points[:, 2] - points[:, 2].min()
            low = along[points[:, 2] < near]
            if low.min() < 0 and low.max() > toes:
                return low.min(), low.max(), rim(-along, high) * [-1, 1], rim(along, high)
    return -0.6 * toes, 1.8 * toes, None, None


class Figure:
    """What a gait has to know of a body: its legs, its soles and where its weight lies, from the joints at rest and
    the soles of the mesh. `size` tells how large it is, and everything else is in the units of a figure of size 1."""

    def __init__(self, skeleton, mesh=None, *, size=None):
        poser = Poser(skeleton)
        long = [np.linalg.norm(leg.thigh) + np.linalg.norm(leg.shin) for leg in poser.legs.values()]
        self.size = float(np.mean(long) / LEG) if size is None else size
        self.poser = Poser({n: p / self.size for n, p in poser.at.items()})
        self.shoes = {}
        for s in SIDES:
            shape = (None if x is None else x / self.size for x in sole(skeleton, mesh, s))
            self.shoes[s] = Shoe(s, self.poser.legs[s], self.poser.at[f"Toe.{s}"], *shape)
        self.weigh(self.masses())

    def masses(self):
        """[(bone, share of the weight, place at rest)]"""
        at, out = self.poser.at, []
        out.append(("Head", HEAD, at["Head"] + UP * 0.05 * at["Head"][2]))
        out += [(a, m, at[a] + (at[b] - at[a]) * k) for a, b, m, k in TRUNK]
        for s, shoe in self.shoes.items():
            out += [(f"{a}.{s}", m, at[f"{a}.{s}"] + (at[f"{b}.{s}"] - at[f"{a}.{s}"]) * k) for a, b, m, k in LIMB]
            hand = at[f"Hand.{s}"]
            palm = at.get(f"Middle1.{s}", hand)
            out.append((f"Hand.{s}", HAND, hand + (palm - hand) * 0.7474))
            out.append((f"Foot.{s}", FOOT, shoe.ankle * [1, 1, 0.4] + shoe.ahead * 0.35 * shoe.toes))
        return out

    def weigh(self, masses):
        whole = sum(m for _, m, _ in masses)
        self.part = np.array([MAIN.index(b) for b, _, _ in masses])
        self.share = np.array([m / whole for _, m, _ in masses])
        self.lies = np.stack([p for _, _, p in masses]) - self.poser.rest[self.part]
        self.rest = self.share @ np.stack([p for _, _, p in masses])  # the centre of mass of the standing figure

    def spots(self, world, place):
        """Where the centres of the parts are."""
        return place[..., self.part, :] + Q.rotate(world[..., self.part, :], self.lies)

    def centre(self, world, place):
        return np.einsum("k,...kj->...j", self.share, self.spots(world, place))

    def joint(self, bone, turn, shift):
        """The way of a joint that the hips carry."""
        at = self.poser.at
        return at["Hips"] + shift + Q.rotate(turn, at[bone] - at["Hips"])


class Clock:
    """Frames of a film in the time of a figure of size 1, and the finer steps that the laws are solved in."""

    def __init__(self, fps, size, rate=240):
        self.frame = fps[1] / fps[0] / np.sqrt(size)
        self.fine = 2 * max(
            1, round(self.frame * rate / 2)
        )  # even, so that half a cycle is a whole number of steps
        self.dt = self.frame / self.fine

    def frames(self, seconds):
        return max(2, round(seconds / self.frame))

    def whole(self, seconds):
        return self.frames(seconds) * self.frame


# ---------------------------------------------------------------------------------------------------- forces
TONES = np.pi * np.arange(1, 6)  # the push of a step is a sum of sines, with one to five half waves in a contact


def tones(shape):
    """How much of each sine is in a push with the area 1."""
    three, two, five = shape
    return np.array([1.0, two, three, 0.0, five]) * np.pi / (2 + 2 * three / 3 + 2 * five / 5)


def push(s, shape):
    """The push of one step on the floor, from landing, s = 0, to leaving, 1. Its area is 1."""
    return np.sin(np.multiply.outer(np.clip(s, 0, 1), TONES)) @ tones(shape)


def lifts(t, step):
    """What the sines in the push of a step have done to height and speed by the time t, for a pull of 1 m/s2.

    Exact, also when the foot lands between two of the times. Their second differences are the mean push around t.
    """
    long = step.leaves - step.lands
    s = np.asarray((t - step.lands) / long)[..., None]
    angle = np.clip(s, 0, 1) * TONES
    after = np.maximum(s - 1, 0) * (1 - np.cos(TONES)) / TONES
    return long**2 * ((angle - np.sin(angle)) / TONES**2 + after), long * (1 - np.cos(angle)) / TONES


def slope(v, dt):
    """The speed along a cycle."""
    return (np.roll(v, -1, 0) - np.roll(v, 1, 0)) / (2 * dt)


def heave(force, dt):
    """The rise and fall of the centre of mass over a cycle, from the push in body weights."""
    k = 2 * np.pi * np.fft.rfftfreq(len(force), dt)
    x = np.fft.rfft(G * (force - force.mean()))
    x[1:] = -x[1:] / k[1:] ** 2
    x[0] = 0
    return np.fft.irfft(x, len(force))


def balance(force, height, p, dt, extra):
    """The way of the centre of mass over a cycle that a push at p keeps up: c'' = g F / z (c - p) + extra."""
    n, k = len(force), G * force / height
    i, a = np.arange(n), np.zeros((n, n))
    a[i, i] = -2 / dt**2 - k
    a[i, (i + 1) % n] += 1 / dt**2
    a[i, (i - 1) % n] += 1 / dt**2
    return np.linalg.solve(a, -k * p + extra)


def balanced(force, height, right, first, last, dt):
    """The same between two ends, for several right sides at once, one in each column.

    The first column is usually -g F / z p + extra. Others may tell what a change of p does, since the law is linear.
    first, last   values of the columns at both ends
    """
    a = np.zeros((3, len(force)))
    a[1], a[0, 1:], a[2, :-1] = -2 / dt**2 - G * force / height, 1 / dt**2, 1 / dt**2
    a[1, 0] = a[1, -1] = 1
    a[0, 1] = a[2, -2] = 0
    right[0], right[-1] = first, last
    return solve_banded((1, 1), a, right, overwrite_ab=True, check_finite=False)


def least(ways, wanted, may):
    """The smallest changes, each measured by how much it may change, that reach what is wanted."""
    m = np.square(may)
    return m * (ways.T @ np.linalg.solve(ways * m @ ways.T, wanted))


def swept(figure, world, place, centre, dt, around):
    """How fast the momentum of arms and legs around the centre of mass changes, across and back, by body weight."""
    away = figure.spots(world, place) - centre[:, None]
    if around:
        speed, pace, mode = slope(away, dt), slope, "wrap"
    else:
        speed, mode = np.gradient(away, dt, axis=0), "nearest"

        def pace(v, dt):
            return np.gradient(v, dt, axis=0)

    whole = (figure.share[None, :, None] * np.cross(away, speed)).sum(1)
    return gaussian_filter1d(pace(whole, dt)[:, :2], 0.012 / dt, axis=0, mode=mode)


def lag(pull, dt, hertz, damping, around):
    """How far a weight on a spring hangs back when its base is pushed up, metres, negative is down."""
    w = 2 * np.pi * hertz
    if around:
        k = 2 * np.pi * np.fft.fftfreq(len(pull), dt)
        return np.real(np.fft.ifft(-np.fft.fft(pull - pull.mean()) / (w * w - k * k + 2j * damping * w * k)))
    u, v, out = -pull[0] / (w * w), 0.0, np.zeros(len(pull))
    for i, a in enumerate(pull):
        v += dt * (-a - 2 * damping * w * v - w * w * u)
        u += dt * v
        out[i] = u
    return out


# ---------------------------------------------------------------------------------------------------- above the legs
def hanging(front, out):
    """An arm that swings to the front and hangs away from the body by two angles, as `raised` and `ahead`."""
    x, y = np.tan(np.radians(out)), np.tan(np.radians(np.clip(front, -80, 80)))
    return np.degrees(np.arccos(1 / np.sqrt(x * x + y * y + 1))), np.degrees(np.arctan2(y, x))


def upper(style, phase, force, dt, much=1.0, around=True):
    """Hips, spine, neck and arms. phase: 0 where the left foot lands and 0.5 where the right one does. The arms sink
    a little after each push of the floor."""
    w, (h, s, a) = 2 * np.pi * phase, (style[k] for k in ("hips", "spine", "arm"))
    hips = (
        -h["yaw"] * np.cos(w + 0.10) * much,  # the side that lands goes ahead
        h["pitch"] + h["nod"] * np.cos(2 * w - 0.6) * much,
        -h["roll"] * np.sin(w + h["late"]) * much,  # the side in the air hangs down
    )
    spine = (
        s["yaw"] * np.cos(w - 0.12) * much,  # the shoulders turn against the hips
        s["pitch"] + s["nod"] * np.cos(2 * w - 1.5) * much,
        (s["roll"] * np.sin(w + 0.35) + s["lean"] * np.sin(w - 0.10)) * much,
    )
    neck = (  # the face looks where it goes
        -0.92 * (hips[0] + spine[0]),
        style["chin"] - 0.85 * (hips[1] + spine[1]),
        -0.80 * (hips[2] + spine[2]),
    )
    sag, v, arms = 100 * a["sag"] * lag(G * (force - 1), dt, 3.2, 0.45, around), w - 2 * np.pi * a["late"], {}
    for side, k in SIGN.items():
        raised, ahead = hanging(a["middle"] - k * a["swing"] * np.cos(v) * much, a["out"])
        arms[side] = dict(
            raised=raised,
            ahead=ahead,
            elbow=a["elbow"] - k * a["elbow_swing"] * np.cos(v - 0.55) * much - 1.2 * sag,
            roll=a["roll"] + k * a["roll_swing"] * np.cos(v) * much,
            palm=a["palm"] - 5 * k * np.cos(v - 0.9) * much,
            wrist=a["wrist"] - 5 * k * np.cos(v - 1.3) * much - 1.5 * sag,
            shrug=1.6 * sag,
        )
    return dict(hips=hips, spine=spine, neck=neck, arm=arms, hand={s: style.get("hand", {}) for s in SIDES})


# ---------------------------------------------------------------------------------------------------- one cycle
@dataclass
class Solved:
    """A stretch of a gait in fine steps of time."""

    t: np.ndarray
    turns: dict  # of the bones, each against the one that carries it
    shift: np.ndarray  # of the hips
    centre: np.ndarray  # of the mass, as the forces ask
    force: np.ndarray  # on the floor, body weights
    world: np.ndarray
    place: np.ndarray
    touch: dict  # which step a foot stands on, -1 in the air
    miss: float  # metres between the centre of mass of the pose and `centre`


@dataclass
class Loop(Solved):
    phase: np.ndarray
    style: dict
    period: float
    skew: np.ndarray  # what was left between both centres when both steps were made alike

    def around(self, v):
        """A value of the cycle as a smooth function of time."""
        return CubicSpline(np.r_[self.t, self.period], np.concatenate([v, v[:1]]), bc_type="periodic")

    def along(self, v, t):
        """A place over many cycles, on a floor that stands still."""
        return self.around(v)(np.mod(t, self.period)) - np.outer(t, [0, self.style["speed"], 0])


def cycle(figure, style, clock, turns=9):
    """Two steps that repeat. The body stays in place and the floor runs back under it."""
    poser, shoes = figure.poser, figure.shoes
    frames_ = clock.frames(style["period"])
    n, period = frames_ * clock.fine, frames_ * clock.frame
    dt, speed, long = period / n, style["speed"], style["contact"] * period
    t = np.arange(n) * dt
    phase, half = t / period, n // 2

    def step(side, k):
        lands = (k + (side == "R") / 2) * period
        stand = SIGN[side] * style["width"] / 2, -speed * lands
        return Step(shoes[side], lands, lands + long, stand, style["yaw"], style["foot"])

    steps = {s: [step(s, k) for k in (-2, -1, 0, 1)] for s in SIDES}
    load, spot = {s: np.zeros(n) for s in SIDES}, {s: np.zeros((n, 2)) for s in SIDES}
    for s, row in steps.items():
        for one in row:
            m = one.on(t)
            load[s][m] = push((t[m] - one.lands) / long, style["push"]) / (2 * style["contact"])
            spot[s][m] = one.pressure(t[m]) + np.outer(speed * t[m], [0, 1])
    force = load["L"] + load["R"]
    p = sum(load[s][:, None] * spot[s] for s in SIDES) / np.maximum(force, 1e-6)[:, None]
    rise = heave(force, dt)
    numbers = upper(style, phase, force, dt)
    hips = turned(*numbers["hips"])
    shift = np.outer(rise - 0.03, UP)
    high, momentum = figure.rest[2] - 0.03, np.zeros((n, 2))
    for turn in range(turns):
        z = high + rise
        across = balance(force, z, p[:, 0], dt, -momentum[:, 1] / z)
        want = np.stack([across, balance(force, z, p[:, 1], dt, momentum[:, 0] / z), z], 1)
        joints = {}
        for s in SIDES:
            way = figure.joint(f"Thigh.{s}", hips, shift)
            way = CubicSpline(np.r_[t, period], np.concatenate([way, way[:1]]), bc_type="periodic")
            joints[s] = lambda x, way=way: way(np.asarray(x) % period) - np.outer(x, [0, speed, 0])
        legs, touch = feet(steps, t, joints)
        for leg in legs.values():
            x, y, up = leg["shift"]
            leg["shift"] = x, y + speed * t, up
        for _ in range(4):
            pose, _ = poser.turns(dict(numbers, leg=legs, shift=tuple(shift.T)))
            world, place = poser.solve(pose, shift)
            miss = want - figure.centre(world, place)
            other = np.roll(miss, half, 0) * [-1, 1, 1]
            miss = (miss + other) / 2  # both steps alike
            shift = shift + miss
        centre = figure.centre(world, place)
        momentum = swept(figure, world, place, centre, dt, True)
        if turn < turns - 2:  # how high the body is: as the knee is bent when the foot lands
            more = []
            for s in SIDES:
                lands = steps[s][2].lands
                hip = place[round(lands / dt), MAIN.index(f"Thigh.{s}")]
                d = steps[s][2].ankle(np.array([lands]))[0] + [0, speed * lands, 0] - hip
                more.append(d[2] + np.sqrt(poser.legs[s].span(style["bend"]) ** 2 - d[0] ** 2 - d[1] ** 2))
            high += 0.9 * float(np.clip(np.mean(more), -0.03, 0.03))
    return Loop(
        t,
        pose,
        shift,
        want,
        force,
        world,
        place,
        touch,
        float(np.abs(miss).max()),
        phase,
        style,
        period,
        centre - want,
    )


def follow(figure, plan, steps, t, force, numbers, shift, skew, touch_up, turns):
    """Place a body so that its centre of mass goes the way of `plan`, on a floor that stands still.

    The legs follow from where the hips are, and what they swing around changes the way of the centre. So both are
    solved in turns. plan(momentum) gives the way and whatever `steps` needs to know to place the feet.
    """
    dt, hips, momentum = t[1] - t[0], turned(*numbers["hips"]), np.zeros((len(t), 2))
    for _ in range(turns):
        want, more = plan(momentum)
        joints = {s: CubicSpline(t, figure.joint(f"Thigh.{s}", hips, shift)) for s in SIDES}
        legs, touch = feet(steps(more), t, joints)
        for _ in range(4):
            pose, _ = figure.poser.turns(dict(numbers, leg=legs, shift=tuple(shift.T)))
            pose = touch_up(pose)
            world, place = figure.poser.solve(pose, shift)
            miss = want + skew - figure.centre(world, place)
            shift = shift + miss
        momentum = swept(figure, world, place, figure.centre(world, place), dt, False)
    solved = Solved(t, pose, shift, want, force, world, place, touch, float(np.abs(miss).max()))
    return solved, more, momentum


# ---------------------------------------------------------------------------------------------------- to and from rest
@dataclass
class Way(Solved):
    first: int  # steps of time of the part that is kept
    last: int
    flow: np.ndarray  # how far the floor has run back under a body that stays in place


def leaving(figure, loop, clock, table):
    """The steps from standing into a cycle. The weight rests on the right foot more, so the left one goes first."""
    style, period, half = loop.style, loop.period, loop.style["speed"] * loop.period / 2
    foot, long, yaw = style["foot"], style["contact"] * period, style["yaw"]
    left, right = (figure.shoes[s] for s in ("L", "R"))
    one, two = table["lead"] + 0.10 + table["lift"], table["gap"]
    end = clock.whole(one + two + period / 2)
    two = end - period / 2
    one = two - table["gap"]
    off = one - table["lift"]
    y1 = left.ankle[1] - table["step"][0]
    y2 = y1 - table["step"][1]
    y3, x = y2 - half, style["width"] / 2
    first = {**foot, **table["first"]}
    rows = dict(
        L=[
            Step(left, -FAR, off, left.ankle[:2], left.out, first),
            Step(left, one, one + long + 0.02, (x, y1), yaw, {**foot, **table["soft"]}),
        ],
        R=[
            Step(
                right,
                -FAR,
                one + long - period / 2 + 0.02,
                right.ankle[:2],
                right.out,
                {**first, **table["second"]},
            ),
            Step(right, two, two + long, (-x, y2), yaw, foot),
        ],
    )
    for k in range(3):
        at = end + k * period
        rows["L"].append(Step(left, at, at + long, (x, y3 - 2 * k * half), yaw, foot))
        at += period / 2
        rows["R"].append(Step(right, at, at + long, (-x, y3 - (2 * k + 1) * half), yaw, foot))
    begin = off - table["lead"]
    return dict(
        steps=rows,
        low=0.0,
        high=end + 1.5 * period,
        end=end,
        joins=(end, y3),  # when and where the cycle begins
        phase=[(-1.0, -2.2), (off, -1.38), (one, -1.0), (two, -0.5), (end, 0.0), (end + 3 * period, 3.0)],
        much=lambda t: ease(t, off - 0.10, two + 0.10),
        blend=lambda t: ease(t, begin, two - 0.10),
        height=lambda t: ease(t, begin - 0.02, one - 0.02),
        bounce=lambda t: ease(t, one - 0.28, two + 0.12),
        still=lambda t: 1 - ease(t, begin, off - 0.02),
        alone=lambda t: t < off,
        free=(begin, end),
        meets=(begin, end),
        place=lambda t: ease(t, one - 0.1, end - 0.02),
        rests=0.0,
    )


def arriving(figure, loop, clock, table):
    """The steps out of a cycle. The right foot takes the weight, then the left one closes up."""
    style, period, speed = loop.style, loop.period, loop.style["speed"]
    foot, long, yaw, x = style["foot"], style["contact"] * period, style["yaw"], style["width"] / 2
    left, right = (figure.shoes[s] for s in ("L", "R"))
    two = table["gap"][0]
    three = two + table["gap"][1]
    end, rests = clock.whole(three + table["rest"]), -table["ahead"] - left.ankle[1]

    def walked(shoe, lands):
        return Step(shoe, lands, lands + long, (shoe.sign * x, -speed * lands), yaw, foot)

    rows = dict(
        L=[
            *(walked(left, k * period) for k in (-2, -1)),
            Step(left, 0.0, two + long - period / 2 + 0.03, (x, 0.0), yaw, {**foot, **table["last"]}),
            Step(left, three, FAR, left.ankle[:2] + [0, rests], left.out, {**foot, **table["close"]}),
        ],
        R=[
            *(walked(right, (k + 0.5) * period) for k in (-3, -2, -1)),
            Step(right, two, FAR, right.ankle[:2] + [0, rests], right.out, {**foot, **table["land"]}),
        ],
    )
    return dict(
        steps=rows,
        low=-1.5 * period,
        high=end + 0.5,
        end=end,
        joins=(0.0, 0.0),
        phase=[
            (-3 * period, -3),
            (0.0, 0.0),
            (two, 0.5),
            (three, 1.0),
            (end + 1, 1 + 0.8 * (end + 1 - three) / period),
        ],
        much=lambda t: 1 - ease(t, 0.25, three + 0.10),
        blend=lambda t: 1 - ease(t, two - 0.15, three + 0.42),
        height=lambda t: 1 - ease(t, two + 0.16, three + 0.56),
        bounce=lambda t: 1 - ease(t, two, three + 0.15),
        still=lambda t: ease(t, three + 0.02, three + 0.34),
        alone=lambda t: t >= three,
        free=(0.0, three + 0.45),
        meets=(end - 0.10, 0.0),
        place=lambda t: 1 - ease(t, 0.02, three + 0.10),
        rests=rests,
    )


def passage(figure, loop, clock, table, starts, turns=9):
    """From standing still into a cycle, or out of it until the body rests.

    Where and when the feet land is given. Then the place of the push is moved, as little as it takes and more while
    both feet stand, so that the centre of mass rests over the feet at one end and joins the cycle at the other.
    """
    plan = (leaving if starts else arriving)(figure, loop, clock, table)
    style, period, dt, rest = loop.style, loop.period, clock.dt, figure.rest
    n = round((plan["high"] - plan["low"]) / dt) + 1
    t = plan["low"] + np.arange(n) * dt
    phase = PchipInterpolator(*np.array(plan["phase"]).T, extrapolate=True)(t)
    # the height of the centre of mass, and the force that takes
    high = loop.centre[:, 2].mean()
    bounce = CubicSpline(
        np.r_[loop.phase, 1], np.r_[loop.centre[:, 2], loop.centre[0, 2]] - high, bc_type="periodic"
    )
    z = rest[2] + (high - rest[2]) * plan["height"](t) + plan["bounce"](t) * bounce(phase % 1)
    force = 1 + np.gradient(np.gradient(z, dt), dt) / G
    load, spot, on = {}, {}, {}
    for s, row in plan["steps"].items():
        load[s], spot[s], on[s] = np.zeros(n), np.zeros((n, 2)), np.zeros(n, bool)
        for one in row:
            m = one.on(t)
            if not m.any():
                continue
            on[s] |= m
            spot[s][m] = one.pressure(t[m])
            if np.isfinite(one.leaves - one.lands):
                load[s][m] = push((t[m] - one.lands) / (one.leaves - one.lands), style["push"])
            else:
                late = 0.20 if starts and s == "R" else 0.30
                up = ease(t[m], one.lands, one.lands + 0.20) if np.isfinite(one.lands) else 1.0
                load[s][m] = up * (
                    1 - ease(t[m], one.leaves - late, one.leaves) if np.isfinite(one.leaves) else 1.0
                )
    # while both feet stand still, the left one carries what puts the push right under the centre of mass
    left, right = (figure.shoes[s].ankle for s in ("L", "R"))
    share = (rest[0] - right[0]) / (left[0] - right[0])
    alone = plan["alone"](t)
    load["L"] = np.where(alone, load["L"] * share, load["L"])
    load["R"] = np.where(alone, 1 - load["L"], load["R"])
    p = sum(load[s][:, None] * spot[s] for s in SIDES) / (load["L"] + load["R"])[:, None]
    under = rest[:2] + [0, plan["rests"]]
    p = p + plan["still"](t)[:, None] * (under - p)
    middles = np.arange(plan["free"][0] + 0.15, plan["free"][1] - 0.10, 0.12)
    ways = np.stack([bump(t, m - 0.15, m + 0.15) for m in middles], 1)
    both = np.interp(middles, t, (on["L"] & on["R"]).astype(float))
    may = np.stack([0.012 + 0.09 * both, 0.045 + 0.045 * both])
    begins, where = plan["joins"]
    cycle_centre, cycle_shift = (loop.along(v, t - begins) + [0, where, 0] for v in (loop.centre, loop.shift))
    meets = [round((x - plan["low"]) / dt) for x in plan["meets"]]

    def centre(momentum):
        out, k, none = [], G * force / z, np.zeros(len(middles))
        for axis, turn in ((0, -momentum[:, 1]), (1, momentum[:, 0])):
            right = np.column_stack([-k * p[:, axis] + turn / z, -k[:, None] * ways])
            ends = [np.r_[under[axis], none], np.r_[cycle_centre[-1 if starts else 0, axis], none]]
            c = balanced(force, z, right, *(ends if starts else ends[::-1]), dt)
            wanted = np.array([under[axis], cycle_centre[meets[1], axis]]) - c[meets, 0]
            out.append(c[:, 0] + c[:, 1:] @ least(c[meets, 1:], wanted, may[axis]))
        return np.stack([*out, z], 1), None

    blend = plan["blend"](t)
    numbers = upper(style, phase, force, dt, plan["much"](t), False)
    for part in ("hips", "spine", "neck"):
        yaw, pitch, roll = numbers[part]
        numbers[part] = yaw, pitch * blend, roll
    shift = np.outer(z - rest[2], UP)
    if not starts:
        shift[:, :2] = cycle_shift[:, :2]
    above = ("Clavicle", "UpperArm", "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")

    def ease_arms(pose):
        return {b: Q.slerp(Q.STILL, q, blend) if b.startswith(above) else q for b, q in pose.items()}

    skew = blend[:, None] * loop.around(loop.skew)(np.mod(t - begins, period))
    done, _, _ = follow(figure, centre, lambda _: plan["steps"], t, force, numbers, shift, skew, ease_arms, turns)
    # back to a body that stays in place: where the cycle has it at one end, and where it stands at the other
    joined = loop.around(loop.centre)(np.mod(t - begins, period))[:, 1] - loop.shift[:, 1].mean()
    k = plan["place"](t)
    flow = k * joined + (1 - k) * rest[1] - done.centre[:, 1]
    first, last = (round((x - plan["low"]) / dt) for x in (0.0, plan["end"]))
    return Way(**vars(done), first=first, last=last, flow=flow)


# ---------------------------------------------------------------------------------------------------- walk and run
class Road:
    """Steps and the way of the centre of mass from the head of one cycle to the head of another one.

    Four things are free for each step in between: when the next foot lands, how long it stands, how hard it pushes and
    how much later in the contact. `solve` turns them into the only way that joins both cycles, with the least change
    of the push, of the length of the steps and of the place of the push. `tune` looks for the choice in which the legs
    stretch and bend like something between a walk and a run.
    """

    def __init__(self, a, b, figure, clock, table, fine=None):
        self.a, self.b, self.figure, self.table = a, b, figure, table
        self.up = a.period > b.period
        walk, run = (a, b) if self.up else (b, a)
        mix = np.array(table["mix"], float)
        self.count = m = len(mix)  # of the steps in between. One more leads to the head of the second cycle
        if not m % 2 or not m == len(table["gap"]) == len(table["long"]):
            raise ValueError(
                "mix, gap and long of a change of gait need one value for each of an odd number of steps"
            )
        self.styles = [a.style] + [between(walk.style, run.style, w) for w in mix[1:]]
        after = (mix + np.r_[mix[1:], 1.0 if self.up else 0.0]) / 2
        gap = np.array(table["gap"], float)
        self.end = clock.whole(gap.sum() + b.period / 2)
        self.gap = gap * (self.end - b.period / 2) / gap.sum()
        self.long = np.array(table["long"], float)
        self.reach = self.gap * between(walk.style["speed"], run.style["speed"], after)
        self.dt = clock.frame / (fine or clock.fine)
        low, high = -1.5 * a.period, self.end + 1.5 * b.period
        self.t = t = low + np.arange(round((high - low) / self.dt) + 1) * self.dt
        self.first, self.last = (round((x - low) / self.dt) for x in (0.0, self.end))
        self.begin, self.finish = a.along(a.centre, t), b.along(b.centre, t - self.end)
        self.rise = [(way(0.0)[2], way(0.0, 1)[2]) for way in (x.around(x.centre) for x in (a, b))]
        middles = np.arange(0.12, self.end - 0.06, 0.12)
        self.ways = np.stack([bump(t, x - 0.15, x + 0.15) for x in middles], 1)
        # the legs of a walk and of a run while a foot stands, and what lies between them
        slow, fast, *ends = (seen(x, figure) for x in (walk, run, a, b))
        self.want = {-1: ends[0]["R"], m: ends[1]["R"]}
        for k, w in enumerate(mix):
            side = "R" if k % 2 else "L"
            self.want[k] = tuple(p + (q - p) * w for p, q in zip(slow[side], fast[side], strict=True))
        # what both cycles push does not depend on the choice
        self.load, self.behind, self.spot = np.zeros(len(t)), np.zeros(len(t)), np.zeros((len(t), 2))
        self.lifted, self.sped = np.zeros(self.last + 1 - self.first), 0.0
        for loop, at, numbers in ((a, 0.0, range(-4, 0)), (b, self.end, range(-1, 5))):
            weights = tones(loop.style["push"]) / (2 * loop.style["contact"])
            for k in numbers:
                s = self.walked(k, loop, at)
                height, load = (v @ weights for v in self.felt(s))
                self.load += load
                self.spot += load[:, None] * s.pressure(t)
                (high, fast), (_, sped) = (([v @ weights for v in lifts(x, s)]) for x in (0.0, self.end))
                self.lifted += height[self.first : self.last + 1] - high - fast * t[self.first : self.last + 1]
                self.sped += sped - fast
                if loop is b:
                    self.behind += load
        # where the ankle of a step in between is, by how long it stands
        self.ankles = []
        for k in range(m):
            longs = np.linspace(0.5, 1.25, 16) * self.long[k]
            rows = [self.step(k, self.styles[k], 0.0, x, 0.0).ankle(SPOTS * x) for x in longs]
            self.ankles.append(CubicSpline(longs, np.stack(rows)))
        self.sides = []  # the last step of the first cycle and the first step of the second one
        for k, loop, begins in ((-1, a, 0.0), (m, b, self.end)):
            s = self.walked(-1, loop, begins)
            at = s.lands + SPOTS * (s.leaves - s.lands)
            self.sides.append((k, at, s.ankle(at)))

    def step(self, k, style, lands, long, y):
        side = "R" if k % 2 else "L"
        stand = SIGN[side] * style["width"] / 2, y
        return Step(self.figure.shoes[side], lands, lands + long, stand, style["yaw"], style["foot"])

    def walked(self, k, loop, begins, y=0.0):
        """A step of a cycle that begins at a time and a place."""
        style, at = loop.style, k * loop.period / 2
        return self.step(k, style, begins + at, style["contact"] * loop.period, y - style["speed"] * at)

    def felt(self, step):
        """`lifts` at the times of the road, and the mean push around each of them."""
        t, dt = self.t, self.dt
        high = lifts(np.r_[t[0] - dt, t, t[-1] + dt], step)[0]
        return high[1:-1], np.diff(high, 2, axis=0) / dt**2

    def read(self, x):
        gaps, longs, hard, late = np.split(x, 4)
        gap = self.gap * gaps
        gap = gap * (self.end - self.b.period / 2) / gap.sum()
        long, lands = self.long * longs, np.r_[0, np.cumsum(gap), self.end]
        beats = np.r_[self.a.period / 2, np.diff(lands)]
        usual = (beats[:-2] + beats[1:-1]) / 2 / long
        return lands, long, usual, usual * hard, usual * late

    def stands(self, reach):
        """How far along every step stands, and where the second cycle begins."""
        return np.r_[0, -np.cumsum([*reach, self.b.style["speed"] * self.b.period / 2])]

    def steps(self, lands, long, reach):
        """[(number, step)], the steps of both cycles included."""
        y = self.stands(reach)
        out = [(k, self.walked(k, self.a, 0.0)) for k in range(-4, 0)]
        out += [(k, self.step(k, self.styles[k], lands[k], long[k], y[k])) for k in range(self.count)]
        return out + [(self.count + 1 + k, self.walked(k, self.b, self.end, y[-1])) for k in range(-1, 5)]

    def solve(self, x, momentum=None):
        t, dt, m, inside = self.t, self.dt, self.count, slice(self.first, self.last + 1)
        lands, long, usual, hard, late = self.read(x)
        y = self.stands(self.reach)
        own = [self.step(k, self.styles[k], lands[k], long[k], y[k]) for k in range(m)]
        high, load, fast = np.zeros((3, len(t), 2 * m))
        for k, s in enumerate(own):
            weights = np.stack([tones(self.styles[k]["push"]), [0, 1, 0, 0, 0]], 1)
            high[:, [k, m + k]], load[:, [k, m + k]] = (v @ weights for v in self.felt(s))
            fast[0, [k, m + k]] = lifts(self.end, s)[1] @ weights
        # up and down: change the pushes in between so that height and speed fit where the second cycle begins
        amount, time, (z, speed) = np.r_[hard, late], t[inside], self.rise[0]
        z = z + speed * time + G * (self.lifted + high[inside] @ amount - time**2 / 2)
        speed = speed + G * (self.sped + fast[0] @ amount - self.end)
        wrong = np.array([self.rise[1][0] - z[-1], (self.rise[1][1] - speed) * 0.1])
        ways = G * np.stack([high[self.last], fast[0] * 0.1])
        change = least(ways, wanted=wrong, may=np.r_[0.12 * hard, 0.08 * hard])
        amount = amount + change
        height = np.where(t < 0, self.begin[:, 2], self.finish[:, 2])
        height[inside] = z + G * high[inside] @ change
        force = self.load + load @ amount
        # across and ahead: move the place of the push, and lengthen the steps
        p = self.spot + np.outer(self.behind, [0, y[-1]])
        longer = -np.repeat(self.behind[:, None], m, 1)  # a longer step moves all that come after it
        for k, s in enumerate(own):
            on = slice(*np.searchsorted(t, [s.lands - dt, s.leaves + dt]))
            mine = (load[on, k] * amount[k] + load[on, m + k] * amount[m + k])[:, None]
            p[on] += mine * s.pressure(t[on])
            longer[on, :k] -= mine
        pull = G / height[:, None]
        right = np.column_stack([-pull * p, -pull * longer, -pull * force[:, None] * self.ways])
        if momentum is not None:
            right[:, :2] += momentum[:, ::-1] * [-1, 1] / height[:, None]
        goal, none = self.finish[:, :2] + [0, y[-1]], np.zeros(self.ways.shape[1])
        first, last = np.r_[self.begin[0, :2], np.zeros(m), none], np.r_[goal[-1], -np.ones(m), none]
        c = balanced(force, height, right, first, last, dt)
        ends, moved, effort = [self.first, self.last], [], []
        for axis, pick, may in ((0, m, 0.006 + none), (1, 0, np.r_[np.full(m, 0.05), 0.012 + none])):
            ways = c[ends, 2 + pick :] - np.stack([0 * may, np.r_[np.full(m - pick, -1.0), none]])
            wanted = np.array([self.begin[ends[0], axis], goal[ends[1], axis]]) - c[ends, axis]
            moved.append(least(ways, wanted, may))
            c[:, axis] += c[:, 2 + pick :] @ moved[axis]
            effort.append(moved[axis] / may)
        centre = np.column_stack([c[:, :2], height])
        reach, effort = self.reach + moved[1][:m], np.concatenate(effort)
        off = np.r_[(amount[:m] / usual - 1) / 0.12, amount[m:] / usual / 0.08]
        return dict(centre=centre, force=force, lands=lands, long=long, reach=reach, off=off, effort=effort)

    def cost(self, x, momentum=None):
        """How far a choice is from the usual, and the legs from what lies between a walk and a run."""
        r, m = self.solve(x, momentum), self.count
        y = self.stands(r["reach"])
        rows = [(k, at, ankle + [0, y[-1] if k > 0 else 0, 0]) for k, at, ankle in self.sides]
        for k in range(m):
            rows.append((k, r["lands"][k] + SPOTS * r["long"][k], self.ankles[k](r["long"][k]) + [0, y[k], 0]))
        numbers, at, ankle = zip(*rows, strict=True)
        hips, legs = zip(*(self.want[k] for k in numbers), strict=True)
        at, legs = np.array(at), np.array(legs)
        inside = (at >= 0) * np.clip((self.end - at) / 0.02 + 0.5, 0, 1)  # no jump, or the search stumbles
        d = np.linalg.norm(ankle - CubicSpline(self.t, r["centre"])(at) - hips, axis=2) - legs
        off = np.where(d > 0, d / TOO_LONG, d / TOO_SHORT)
        straight = np.maximum(d + legs - np.maximum(STRETCH, legs), 0) / 0.0015
        gaps, longs, _, _ = np.split(x, 4)
        return np.concatenate(
            [
                (gaps - 1) / 0.06,
                (longs - 1) / 0.15,
                r["off"],
                (inside * off).ravel(),
                (inside * straight).ravel(),
                r["effort"] * 0.5,
            ]
        )

    def tune(self, momentum=None, x=None):
        m = self.count
        one = np.repeat([0, 0, 0, 1], m)  # around 1 like the others: a step of the search is a share of the value
        start = np.ones(4 * m) if x is None else x + one
        low, high = (np.repeat(v, m) for v in ([0.75, 0.5, 0.6, 0.7], [1.3, 1.25, 1.5, 1.3]))
        found = least_squares(
            lambda u: self.cost(u - one, momentum),
            start,
            bounds=(low, high),
            diff_step=1e-4,
            ftol=1e-5,
            max_nfev=25,
        )
        return found.x - one


def seen(loop, figure):
    """At `SPOTS` of a contact: where the joint of the hip is from the centre of mass, and how long the leg is."""
    out = {}
    for s in SIDES:
        hip, ankle = (loop.place[:, MAIN.index(f"{bone}.{s}")] for bone in ("Thigh", "Foot"))
        v = loop.around(np.column_stack([hip - loop.centre, np.linalg.norm(hip - ankle, axis=1)]))(
            ((s == "R") / 2 + SPOTS * loop.style["contact"]) * loop.period
        )
        out[s] = v[:, :3], v[:, 3]
    return out


def crossing(figure, a, b, clock, table, turns=12):
    """From one cycle into another one, such as from walking to running."""
    rough = Road(a, b, figure, clock, table, 2 * int(np.ceil(30 * clock.frame)))
    road, x = Road(a, b, figure, clock, table), rough.tune()
    for _ in range(2):  # the body leans and swings its arms now, so look again where its hips are
        done, r, momentum = ridden(road, x, 5)
        hips = {s: CubicSpline(done.t, done.place[:, MAIN.index(f"Thigh.{s}")] - done.centre) for s in SIDES}
        for k, s in road.steps(r["lands"], r["long"], r["reach"]):
            if k in rough.want:
                at = s.lands + SPOTS * (s.leaves - s.lands)
                rough.want[k] = hips[s.shoe.side](at), rough.want[k][1]
        momentum = np.stack([np.interp(rough.t, done.t, momentum[:, i]) for i in (0, 1)], 1)
        x = rough.tune(momentum, np.clip(x, -0.99, 9))
    done, _, _ = ridden(road, x, turns)
    t, k = done.t, ease(done.t, 0, road.end)
    centres = [
        loop.around(loop.centre)(np.mod(t - at, loop.period))[:, 1] - loop.shift[:, 1].mean()
        for loop, at in ((a, 0.0), (b, road.end))
    ]
    flow = (1 - k) * centres[0] + k * centres[1] - done.centre[:, 1]
    return Way(**vars(done), first=road.first, last=road.last, flow=flow)


def ridden(road, x, turns):
    """The body on the way of `road`. Hips, spine and arms go from one style to the other, each arm bends in one step."""
    a, b, t, table, figure = road.a, road.b, road.t, road.table, road.figure
    walk, run = (a.style, b.style) if road.up else (b.style, a.style)
    begin, finish, m = *((0.0, 1.0) if road.up else (1.0, 0.0)), road.count
    lands, long = road.read(x)[:2]
    w = np.interp(t, lands, [*table["mix"], finish, finish])
    w = gaussian_filter1d(w, 0.12 / road.dt, mode="nearest")
    w = begin + (w - begin) * ease(t, 0, 0.25)
    w = finish + (w - finish) * (1 - ease(t, road.end - 0.25, road.end))
    style = {k: between(walk[k], run[k], w) for k in ("hips", "spine", "chin")}
    ahead = CubicSpline(lands, np.arange(m + 2) / 2, bc_type=((1, 1 / a.period), (1, 1 / b.period)))
    phase = ahead(np.clip(t, 0, road.end))
    phase = np.where(t <= 0, t / a.period, phase)
    phase = np.where(t >= road.end, (m + 1) / 2 + (t - road.end) / b.period, phase)
    force, folds, arms = road.solve(x)["force"], {}, {}
    for s, k in zip(("L", "R"), table["fold"], strict=True):
        e = ease(
            t, lands[k] + 0.15 * (lands[k + 1] - lands[k]), lands[k + 1] + 0.10 * (lands[k + 2] - lands[k + 1])
        )
        folds[s] = begin + (finish - begin) * e
        arm = between(walk["arm"], run["arm"], folds[s])
        arm["out"] = arm["out"] + 9 * bump(t, lands[k] - 0.05, lands[k + 1] + 0.10)  # clear of the clothes
        numbers = upper(dict(style, arm=arm), phase, force, road.dt, around=False)
        arms[s] = numbers["arm"][s]
    lean = table["lean"] * ease(t, 0, 0.45) * (1 - ease(t, road.end - 0.75, road.end - 0.02))
    (yaw, pitch, roll), (turn, nod, tilt) = numbers["spine"], numbers["neck"]
    numbers |= dict(arm=arms, spine=(yaw, pitch + lean, roll), neck=(turn, nod - 0.8 * lean, tilt))
    fists = {s: figure.poser.hand(s, run.get("hand", {})) if s in figure.poser.palm else {} for s in SIDES}

    def grip(pose):
        return pose | {bone: Q.slerp(Q.STILL, q, folds[s]) for s, hand in fists.items() for bone, q in hand.items()}

    k = ease(t, 0, road.end)[:, None]
    skew = (1 - k) * a.around(a.skew)(np.mod(t, a.period)) + k * b.around(b.skew)(np.mod(t - road.end, b.period))

    def plan(momentum):
        r = road.solve(x, momentum)
        return r["centre"], r

    def steps(r):
        rows = {s: [] for s in SIDES}
        for _, s in sorted(road.steps(lands, long, r["reach"]), key=lambda one: one[1].lands):
            rows[s.shoe.side].append(s)
        return rows

    shift = plan(None)[0] - [0, 0, figure.rest[2]]
    return follow(figure, plan, steps, t, force, numbers, shift, skew, grip, turns)


# ---------------------------------------------------------------------------------------------------- pieces of a film
JOINS = dict(  # how a piece begins and ends. Each begins as the one before it ends
    stand=("still", "still"),
    start=("still", "walk"),
    walk=("walk", "walk"),
    faster=("walk", "run"),
    run=("run", "run"),
    slower=("run", "walk"),
    stop=("walk", "still"),
)
TABLES = dict(walk=WALK, run=RUN, start=START, stop=STOP, faster=FASTER, slower=SLOWER)
QUICKER = dict(walk=0.5, run=0.15)  # how much of a higher speed comes from quicker steps, the rest from longer ones


@dataclass
class Piece:
    """Some frames of a film, in metres of the real figure. The body stays in place, `gone` is how far the floor has
    run back under it, and `end` how far it is when the next piece begins."""

    turns: dict
    shift: np.ndarray
    gone: np.ndarray
    end: float
    report: dict


@dataclass
class Take:
    matrices: np.ndarray  # affine, (frames, bones, 4, 4)
    air: np.ndarray  # metres per second that hair and cloth feel, across and back, (frames, 2)
    way: np.ndarray  # how far the figure has gone through the room, in metres, (frames, 3)
    report: dict


class Gait:
    """Pieces of standing, walking and running for one figure.

    fps     (numerator, denominator)
    stand   seconds of a piece that stands still
    size    see `Figure`
    walk, run, start, stop, faster, slower   changes to the starting values, such as walk={"speed": 1.0}
    """

    def __init__(self, skeleton, mesh=None, fps=(60, 1), *, stand=0.5, size=None, **changes):
        if unknown := set(changes) - set(TABLES):
            raise ValueError(f"unknown part of a gait {sorted(unknown)}, use {sorted(TABLES)}")
        self.skeleton, self.fps, self.stand = skeleton, fps, stand
        self.figure = Figure(skeleton, mesh, size=size)
        self.clock = Clock(fps, self.figure.size)
        self.tables = {k: merged(table, changes.get(k, {}), k) for k, table in TABLES.items()}
        for name, share in QUICKER.items():
            change, table = changes.get(name, {}), self.tables[name]
            if not (table["speed"] > 0 and table["period"] > 0 and 0 < table["contact"] < 1):
                raise ValueError(f"{name} needs a speed and a period above 0 and a contact between 0 and 1")
            if "speed" in change and "period" not in change:
                table["period"] *= (TABLES[name]["speed"] / change["speed"]) ** share
        self.loops, self.pieces = {}, {}

    def loop(self, name):
        if name not in self.loops:
            self.loops[name] = cycle(self.figure, self.tables[name], self.clock)
        return self.loops[name]

    def solve(self, name):
        """One piece in fine steps, `Loop` or `Way`."""
        if name in ("walk", "run"):
            return self.loop(name)
        if name in ("start", "stop"):
            return passage(self.figure, self.loop("walk"), self.clock, self.tables[name], name == "start")
        a, b = (self.loop(k) for k in JOINS[name])
        return crossing(self.figure, a, b, self.clock, self.tables[name])

    def piece(self, name):
        if name not in JOINS:
            raise ValueError(f"unknown piece {name}, use {list(JOINS)}")
        if name not in self.pieces:
            self.pieces[name] = self.still() if name == "stand" else self.sampled(name, self.solve(name))
        return self.pieces[name]

    def still(self):
        n = max(1, round(self.stand * self.fps[0] / self.fps[1]))
        turns, shift = self.figure.poser.turns(dict(shift=(0.0, 0.0, 0.0)))
        turns = {bone: np.broadcast_to(q, (n, 4)) for bone, q in turns.items()}
        return Piece(turns, np.broadcast_to(shift, (n, 3)), np.zeros(n), 0.0, dict(frames=n))

    def sampled(self, name, way):
        size, fine = self.figure.size, self.clock.fine
        if isinstance(way, Loop):
            pick, y = slice(0, None, fine), -way.shift[:, 1].mean() * np.ones(len(way.t))
            gone, end = way.style["speed"] * way.t, way.style["speed"] * way.period
            floor = way.place - np.outer(gone, [0, 1, 0])[:, None]
        else:
            pick = slice(way.first, way.last + (name == "stop"), fine)
            y, gone, end = way.flow, way.flow - way.flow[way.first], way.flow[way.last] - way.flow[way.first]
            floor = way.place
        turns = {bone: np.broadcast_to(q, (len(way.t), 4))[pick] for bone, q in way.turns.items()}
        shift = way.shift + np.outer(y, [0, 1, 0])
        return Piece(turns, size * shift[pick], size * gone[pick], size * float(end), self.look(way, pick, floor))

    def look(self, way, pick, floor):
        """What a pair of eyes would check, measured on the frames of the film."""
        size, poser = self.figure.size, self.figure.poser
        low, slip, knees = FAR, 0.0, []
        for s, shoe in self.figure.shoes.items():
            bones, spots = zip(*shoe.corners(), strict=True)
            i = [MAIN.index(b) for b in bones]
            at = floor[pick][:, i] + Q.rotate(way.world[pick][:, i], np.stack(spots) - poser.rest[i])
            low = min(low, at[..., 2].min())
            stands = (at[..., 2] < 5e-4) & (way.touch[s][pick] >= 0)[:, None]
            moved = np.linalg.norm(np.diff(at[..., :2], axis=0), axis=-1)[stands[1:] & stands[:-1]]
            slip = max(slip, moved.max(initial=0.0))
            hip, ankle = (floor[pick][:, MAIN.index(f"{b}.{s}")] for b in ("Thigh", "Foot"))
            knees.append(poser.legs[s].bend(np.linalg.norm(hip - ankle, axis=1)))
        out = dict(
            frames=len(floor[pick]),
            sole_mm=1000 * size * low,  # the lowest point of the soles, below 0 is in the floor
            slip_mm=1000 * size * slip,  # how far a point that stands on the floor moves in one frame
            knee_deg=[np.min(knees), np.max(knees)],
            push=way.force[pick].max(),  # body weights
            miss_mm=1000 * size * way.miss,  # between the centre of mass and what the forces ask
        )
        if isinstance(way, Loop):
            speed, seconds = way.style["speed"] * np.sqrt(size), way.period * np.sqrt(size)
            out |= dict(speed_m_s=speed, step_m=speed * seconds / 2, steps_per_minute=120 / seconds)
        return {k: np.round(np.asarray(v, float), 3).tolist() for k, v in out.items()} | dict(frames=out["frames"])

    def play(self, order, travel=False):
        """Pieces one after the other. travel: the figure walks away, or else the floor runs back under it."""
        order = list(order)
        if not order:
            raise ValueError("a gait needs at least one piece")
        pieces = [self.piece(name) for name in order]
        for a, b in zip(order, order[1:], strict=False):
            if JOINS[a][1] != JOINS[b][0]:
                raise ValueError(f"{b} cannot follow {a}: {a} ends in {JOINS[a][1]}, {b} begins in {JOINS[b][0]}")
        n = [len(p.gone) for p in pieces]
        before = np.cumsum([0, *(p.end for p in pieces)])
        gone = np.concatenate([p.gone + x for p, x in zip(pieces, before[:-1], strict=True)])
        shift = np.concatenate([p.shift for p in pieces])
        bones = list(dict.fromkeys(b for p in pieces for b in p.turns))
        still = [np.broadcast_to(Q.STILL, (k, 4)) for k in n]
        turns = {
            b: Q.matrix(np.concatenate([p.turns.get(b, q) for p, q in zip(pieces, still, strict=True)]))
            for b in bones
        }
        speed = np.gradient(gone) * self.fps[0] / self.fps[1] if len(gone) > 1 else np.zeros(1)
        air = np.stack([np.zeros(len(gone)), AIR * speed], 1)
        way = np.outer(gone, [0, -float(bool(travel)), 0])
        report = dict(
            order=order,
            size=round(self.figure.size, 4),
            travel=bool(travel),
            way_m=round(float(before[-1]), 3),
            pieces={name: self.pieces[name].report for name in dict.fromkeys(order)},
        )
        return Take(frames(self.skeleton, self.skeleton.rest[0] + shift + way, turns, local=True), air, way, report)


def walking(skeleton, mesh, config, fps):
    """What a specification asks for under `motion.gait`: a list of pieces, or a table with `order`, `travel` and
    what `Gait` takes."""
    if not isinstance(config, (list, dict)):
        raise ValueError("motion.gait must be a list of pieces, or a table with order")
    config = dict(order=config) if isinstance(config, list) else dict(config)
    order, travel = (
        config.pop("order", ["stand", "start", "walk", "walk", "stop", "stand"]),
        config.pop("travel", False),
    )
    return Gait(skeleton, mesh, fps, **config).play(order, travel)
