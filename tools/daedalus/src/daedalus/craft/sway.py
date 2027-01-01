"""Hair, sleeves, hems and pendants that hang and swing: chains of bones, solved in time against the body.

Draw a chain down the middle of a lock or a panel of cloth. At rest no bone is turned, so the standing figure keeps
every point that was drawn. A link aims between two directions: where it would point if it were stiff on the bone it
`follow`s, and where it would point if it hung, turned only by the heading of the bone `hang`. `Feel.stiff` says how
near it stays to the first: close to 1 at a root, close to 0 at the end of long hair.

One tick of time:
    go on with the old speed through still or flowing air, while a damped spring pulls every link to its aim
    then a few rounds of: neighbours in a sheet keep together, points leave the body, hair leaves the cloth, nothing
    sinks below the floor, every link gets its length back, no joint folds further than it may, and what would reach
    through the floor lies down on it

What lies inside the body at rest may stay as deep as it is. So nothing moves until the body does.

    sway = ctx.sway(Frame(ctx.coords))  # before the parts, so that ctx.skeleton knows the new bones
    sway.bar("torso", "Chest", (-20, 2, 130), (20, 2, 130), 24)
    lock = sway.chain("back.0", nodes, "Head", LONG_HAIR, hang="UpperChest", gap=5, avoid=("torso",))
    shares = weights.hang([(lock.bones, 1.0)], weights.rung(lock.rows, rows), weights.Table.one(n, "Head"))
"""

import math
from dataclasses import astuple, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

from ..crew import away
from ..physics.layer_guard import LayerGuard
from ..physics.layer_guard import parse as parse_layers
from ..physics.wind import WindField
from ..rig import quaternion as Q
from ..rig.skeleton import Skeleton

AT = (1.0, 0.5)  # Places on a link that feel the body. The nearest point would jump along the link and tremble
FREE = 9.0  # an angle no joint reaches
TALL = 1.455  # height of the head joint of a figure 1.65 m tall, for which the lengths below hold


@dataclass(frozen=True)
class Limits:
    """Lengths in metres for a figure 1.65 m tall. `Sway` scales them to the height of yours.

    A step that has no limit shows as a jump: a sleeve that overtakes a lock would throw it across the back.
    """

    floor: float = 0.012  # nothing hangs lower
    push: float = 0.0064  # what cloth moves hair in one go
    beside: float = 0.044  # how far to the side of a cloth bone hair still feels it
    below: float = 0.082  # and how far behind the cloth
    apart: float = 0.011  # hair is not pushed further off the cloth than this, or than it hangs at rest
    hold: float = 0.0091  # what an arm moves its own sleeve in one go
    press: float = 0.0127  # what the front or the back of the trunk moves hair in one go
    thin: float = 0.018  # how much thinner than its bar a body may be measured
    thick: float = 0.022  # and how much thicker
    look: float = 0.145  # how far from the middle of a bar the skin is looked for

    def scaled(self, k):
        return Limits(*(k * v for v in astuple(self)))


def fade(root, tip, power=1.0):
    """Values that fall from the first link to the last, for chains with any number of links."""
    return lambda way: tip + (root - tip) * (1 - way) ** power


@dataclass(frozen=True)
class Feel:
    """How a thing hangs. stiff and hz are one number, a number for every link, or a `fade` from the root to the tip.

    stiff    1 goes with the body, 0 hangs
    hz       how fast a link returns to its aim, in swings per second
    damping  0 swings for ever, 1 comes back without swinging over
    carry    the share of a move of the whole body that takes the chain along
    bend     degrees a joint may fold beyond its rest shape: one number, or one for every joint below the root. A
             smaller number near the tips keeps them from curling into hooks
    """

    stiff: object
    hz: object
    damping: float = 0.45
    carry: float = 0.3
    bend: object = None


# Starting points, fitted to the tables of two characters that dance and walk. A long chain has 5 to 8 links. A lock
# that ends at the neck is stiffer than one that ends at the waist. The limit of the skirt is not from them: without
# one, a joint turned over when a knee went up quickly
LONG_HAIR = Feel(fade(0.81, 0.06, 3.7), fade(3.1, 1.1, 2.4), 0.42, 0.35, 24)
FRONT_LOCK = Feel(fade(0.79, 0.10, 2.7), fade(3.3, 1.5, 2.2), 0.60, 0.35, 24)
SIDE_LOCK = Feel(fade(0.94, 0.82), fade(4.8, 3.7), 0.45, 0.5)
FRINGE = Feel(fade(0.95, 0.89), fade(5.1, 4.1), 0.45, 0.5)
SKIRT = Feel(fade(0.84, 0.34, 1.6), fade(3.7, 1.9, 1.4), 0.55, 0.25, 75)
SLEEVE = Feel(fade(0.97, 0.65), fade(6.5, 2.9, 2.6), 0.55, 0.3)
RIBBON = Feel(fade(0.60, 0.23, 2.5), fade(2.8, 1.6, 1.7), 0.38, 0.25, 34)
PENDANT = Feel(fade(0.42, 0.30), fade(2.7, 2.2), 0.25, 0.22)
HAIRPIN = Feel(fade(0.43, 0.30), fade(2.5, 2.0), 0.25, 0.4)


@dataclass
class Chain:
    name: str
    bones: list
    nodes: np.ndarray  # the joints as they were drawn, from the root to the tip

    @property
    def rows(self):
        return self.nodes[:, 2]

    def __iter__(self):
        return iter(self.bones)

    def __len__(self):
        return len(self.bones)

    def __getitem__(self, i):
        return self.bones[i]


@dataclass
class Relief:
    """The front or the back of the trunk as a map of depths (rows from the top down, columns), all in metres."""

    depth: np.ndarray
    left: float
    top: float
    cell: float
    back: bool = False

    def __post_init__(self):
        self.slope = np.gradient(self.depth, self.cell)

    def gap(self, p):
        """How far points lie outside, and the outward directions."""
        rows, columns = self.depth.shape
        u = np.clip((p[:, 0] - self.left) / self.cell, 0, columns - 1.000001)
        w = np.clip((self.top - p[:, 2]) / self.cell, 0, rows - 1.000001)
        j, i = u.astype(int), w.astype(int)
        a, b = u - j, w - i

        def at(t):
            return (t[i, j] * (1 - a) + t[i, j + 1] * a) * (1 - b) + (
                t[i + 1, j] * (1 - a) + t[i + 1, j + 1] * a
            ) * b

        out = 1.0 if self.back else -1.0
        n = np.stack([-at(self.slope[1]), np.ones(len(p)), at(self.slope[0])], axis=1) * out
        k = 1 / np.linalg.norm(n, axis=1)
        return (p[:, 1] - at(self.depth)) * out * k, n * k[:, None]


class Field:
    """How far points are from the skin of a body, all around it: a shape for `Sway.face`, like `Relief`.

    A bar is as thick as the body was where a chain lay at rest. That does for a leg. A lock that slides from the
    temple to the cheek needs the real shape of the head.

    solid      a function of drawing points, below 0 inside the body
    low, high  two corners of the room in which the chains move, (across, back, row)
    """

    def __init__(self, frame, solid, low, high, step=6.0):
        self.frame, self.low, self.step = frame, np.asarray(low, float), step
        axes = [np.arange(a, b + step, step) for a, b in zip(low, high, strict=True)]
        inside = solid(np.stack(np.meshgrid(*axes, indexing="ij"), -1)) < 0
        if not inside.any():
            raise ValueError("the body lies outside the room between low and high")
        o, *ends = frame.metres(np.vstack([np.zeros(3), np.eye(3)]))
        pixel = np.linalg.norm(ends[0] - o)
        self.ways = (np.array(ends) - o) / pixel  # where every axis of the drawing points in the room
        # Counted from node to node, and the skin runs halfway between the last one inside and the first one outside
        far = np.where(inside, 0.5 - distance_transform_edt(inside), distance_transform_edt(~inside) - 0.5)
        self.far = gaussian_filter(far, 1.0) * step * pixel
        self.slope = np.gradient(self.far)

    def gap(self, p):
        """How far points lie outside, and the outward directions."""
        x, forward, row = self.frame.coords.from_xyz(p)
        at = ((self.frame.drawing(np.stack([x, -forward, row], axis=-1)) - self.low) / self.step).T
        far, *n = (map_coordinates(q, at, order=1, mode="nearest") for q in (self.far, *self.slope))
        n = np.stack(n, axis=-1) @ self.ways
        return far, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def relief(points, across, rows, back=False, beside=0.0, reach=0.75, soft=0.8, rounds=3000):
    """Depths of the outermost points of the trunk over a grid of the sheet: (rows, columns), drawing pixels.

    across and rows are evenly spaced. Cells without a point pass smoothly over to `beside`, the depth next to the
    body, so that hair slides off to the side. reach is half the width of a cell's window, in cells.
    """
    p, cell, out = np.asarray(points, float), across[1] - across[0], 1.0 if back else -1.0
    g = np.full((len(rows), len(across)), np.nan)
    for i, y in enumerate(rows):
        line = p[np.abs(p[:, 2] - y) < reach * cell]
        for j, x in enumerate(across):
            t = line[np.abs(line[:, 0] - x) < reach * cell, 1]
            if len(t):
                g[i, j] = (t * out).max() * out
    hole = np.isnan(g)
    g[hole] = beside
    for _ in range(rounds):
        q = np.pad(g, 1, mode="edge")
        q = (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4
        q[:, [0, -1]] = beside
        g[hole] = q[hole]
    return gaussian_filter(g, soft, mode="nearest")


def _each(value, n, what):
    if callable(value):
        return np.asarray(value(np.arange(n) / max(n - 1, 1)), float)
    value = np.asarray(value, float)
    if value.ndim and len(value) != n:
        raise ValueError(f"{what}: {len(value)} values for {n}")
    return np.broadcast_to(value, (n,))


class Sway:
    """The chains of one character, what they keep away from, and the way to solve them. Lengths in drawing pixels."""

    def __init__(
        self,
        frame,
        limits=None,
        *,
        rate=120,
        rounds=3,
        settle=1.0,
        laps=1,
        wind=(0.0, 0.0),
        lookahead=None,
        wind_field=None,
        layers=(),
    ):
        """
        rate    ticks per second, spread evenly over the frames. Where limbs swing fast inside cloth, 240
        rounds  how often the rules are gone through in one tick. Neither of the two makes cloth harder or softer
        settle  seconds in the first pose before the clip begins
        laps    for a clip that loops: go through it this many times and keep the last
        wind    metres per second of air across and backwards, one pair or one for each frame. `motion.gait` adds
                a share of the speed by itself. With your own motion on the spot, give about a third of it here
        wind_field   optional wind-field/0.1 in world coordinates. Added to wind and air on each tick.
        layers   pairs of chains with a shared root driver, an outward direction and a minimum gap in mm
        lookahead   optional dict(limit_mm=0.5, lead_s=1.0, warmup_s=3.0) for one-pass, non-looping clips
                    or dict(solver="shooting", jobs=2) for a continuous clip or several laps
        """
        self.layers = parse_layers(layers)
        self.wind_field = WindField.parse(wind_field) if wind_field is not None else None
        self.lookahead = None
        if lookahead is not None:
            from ..physics.lookahead import Options

            self.lookahead = Options.parse(lookahead, laps)
        self.frame, self.limits, self.rate, self.rounds = frame, limits, rate, rounds
        self.settle, self.laps, self.wind = settle, laps, wind
        self.chains, self.bones, self.links = {}, [], []
        self.bars, self.faces, self.hair, self.cloth = [], [], [], []
        self.sheets = 0
        self._at = {}

    def __bool__(self):
        """Whether anything hangs."""
        return bool(self.bones)

    # ---- Declare

    def chain(self, name, nodes, at, feel, *, follow=None, hang="Hips", gap=0.0, avoid=(), wall=None, frame=None):
        """A chain of bones `name.00`, `name.01`, ... through the nodes, from the root to the tip.

        at      the bone that carries the root
        follow  the bone that a stiff link would go with, one for all links or one for each. Without it: at
        hang    the bone whose heading a hanging link keeps: the chest for long hair, the hips for a skirt
        gap     how far the links keep off the body, one number or one for each link
        avoid   names of bars and faces of the body that this chain feels
        wall    (across, back) of the middle of the head. The chain never comes nearer to it than it was drawn
        """
        frame = frame or self.frame
        nodes = np.asarray(nodes, float)
        n = len(nodes) - 1
        if name in self.chains or nodes.ndim != 2 or nodes.shape[1:] != (3,) or n < 1:
            raise ValueError(f"{name}: a new name and at least two joints (across, back, row) are needed")
        p = frame.metres(nodes)
        if (np.linalg.norm(np.diff(p, axis=0), axis=1) < 1e-6).any():
            raise ValueError(f"{name}: two joints lie on the same spot")
        stiff, hz = (_each(getattr(feel, k), n, f"{name}.{k}") for k in ("stiff", "hz"))
        bend = np.full(n, np.nan) if feel.bend is None else np.r_[np.nan, _each(feel.bend, n - 1, f"{name}.bend")]
        follow = [follow or at] * n if follow is None or isinstance(follow, str) else list(follow)
        if len(follow) != n:
            raise ValueError(f"{name}: {len(follow)} bones to follow for {n} links")
        out = None
        if wall is not None:
            out = np.array([nodes[1, 0] - wall[0], nodes[1, 1] - wall[1], 0.0])
            out = out / np.linalg.norm(out)
        gap = _each(gap, n, f"{name}.gap") * self._pixel(frame)
        first = len(self.bones)
        for i in range(n):
            self.bones.append(
                dict(
                    name=f"{name}.{i:02}",
                    chain=name,
                    above=first + i - 1 if i else -1,
                    level=i,
                    head=p[i],
                    tail=p[i + 1],
                    at=at,
                    follow=follow[i],
                    hang=hang,
                    stiff=float(stiff[i]),
                    hz=float(hz[i]),
                    damping=float(feel.damping),
                    carry=float(feel.carry),
                    bend=float(bend[i]),
                    gap=float(gap[i]),
                    pixel=self._pixel(frame),
                    avoid=(avoid,) if isinstance(avoid, str) else tuple(avoid),
                    wall=out,
                    holds=(),
                    sheet=-1,
                    ring=False,
                    left=-1,
                    right=-1,
                    even=0.0,
                    thick=0.0,
                )
            )
            self._at[f"{name}.{i:02}"] = first + i
        self.chains[name] = Chain(name, [b["name"] for b in self.bones[first:]], nodes)
        return self.chains[name]

    def sheet(self, chains, stretch=1.08, even=0.06, *, ring=False, closed=None, cloth=None, holds=None, thick=0.0):
        """Chains side by side that stay together. For cloth stretch 1.08 and even 0.06, for hair 1.3 and 0.1.

        stretch  how far neighbours may part, as a share of their distance at rest
        even     how much of its own movement a link gives up for that of its neighbours, every round
        ring     the last chain is a neighbour of the first, as in a sleeve or a closed skirt
        closed   for an open sheet: how many links from the root down still join its two ends. Below is a slit
        cloth    (chains, links), true where there is cloth. A link in the open feels neither the body nor its
                 neighbours, it only moves along with them
        holds    bars that stay inside a ring: the arm of a sleeve, the legs of a closed skirt. A chain that only
                 avoids a bar lets it out between itself and its neighbour. Without holds, a ring holds what its
                 chains avoid and what it runs around
        thick    pixels of cloth on the side of the body. `gap` keeps the chains off a bar, this keeps the cloth
                 between two chains of a ring off it
        """
        columns = [[self._at[b] for b in chain] for chain in chains]
        n = len(columns)

        def there(c, k):
            return cloth is None or bool(cloth[c][k])

        for i in range(n if ring or closed else n - 1):
            j = (i + 1) % n
            a, b = columns[i], columns[j]
            m = min(len(a), len(b)) if i < n - 1 or ring else closed or 0
            for k in range(m):
                if there(i, k) and there(j, k):
                    d = np.linalg.norm(self.bones[a[k]]["tail"] - self.bones[b[k]]["tail"])
                    self.links.append((a[k], b[k], float(d * stretch)))
                if there(j, k):
                    self.bones[a[k]]["right"] = b[k]
                if there(i, k):
                    self.bones[b[k]]["left"] = a[k]
        for c, column in enumerate(columns):
            for k, i in enumerate(column):
                self.bones[i].update(
                    sheet=self.sheets,
                    ring=ring,
                    holds=None if ring and holds is None else tuple(holds or ()),
                    even=even if there(c, k) else 1.0,
                    thick=float(thick) * self.bones[i]["pixel"],
                )
                if not there(c, k):
                    self.bones[i].update(avoid=(), holds=())
        self.sheets += 1

    def bar(self, name, bone, a, b, radius, end=None, *, solid=None, frame=None):
        """A round bar of the body from a to b that moves with a bone. Several bars may share a name.

        end    the radius at b, if it differs
        solid  a distance field in drawing pixels, negative inside the body: `solid(points)`. Every point of a chain
               then keeps off the body as thick as it is in its own direction, and not off the plain bar
        """
        frame = frame or self.frame
        px = self._pixel(frame)
        a, b = frame.metres(a), frame.metres(b)
        end = radius if end is None else end
        self.bars.append(
            dict(name=name, bone=bone, a=a, b=b, ra=radius * px, rb=end * px, solid=solid, frame=frame)
        )

    def face(self, name, shape, bands):
        """The skin of a part of the body: a `Relief` of the front or the back of the trunk for hair that lies on it,
        or a `Field` all around the head.

        Between two bars there is a crease in which a tip gets caught. bands = [(bone, top row, bottom row), ...]
        says which bone carries which rows, with None for an open end.
        """
        self.faces.append(dict(name=name, shape=shape, bands=[tuple(b) for b in bands]))

    def relief(self, points, across, rows, back=False, beside=0.0, frame=None, **how):
        """`relief` over points of this drawing, ready for `face`."""
        frame = frame or self.frame
        px = self._pixel(frame)
        x, _, z = frame.metres((across[0], 0.0, rows[0]))
        # Depths are drawn from the origin of the frame
        zero = frame.metres((0.0, 0.0, 0.0))[1]
        return Relief(
            relief(points, across, rows, back, beside, **how) * px + zero, x, z, (across[1] - across[0]) * px, back
        )

    def hair_over_cloth(self, hair, cloth):
        """Keep the links of `hair` outside the panels of `cloth`: chains, or the names of single bones."""
        for things, into in ((hair, self.hair), (cloth, self.cloth)):
            for thing in things:
                into += [self._at[b] for b in ([thing] if isinstance(thing, str) else thing)]

    @staticmethod
    def _pixel(frame):
        return frame.scale * frame.coords.px_to_m

    # ---- Solve

    def grow(self, skeleton):
        """The skeleton with all chains, `skeleton.sway` naming their bones."""
        names, parent = list(skeleton.names), skeleton.parent.tolist()
        for b in self.bones:
            if b["name"] in names:
                raise ValueError(f"bone {b['name']} exists twice")
            for bone in (b["at"], b["follow"], b["hang"]):
                if bone not in skeleton.names:
                    raise ValueError(f"{b['name']}: no bone {bone}")
            parent.append(names.index(b["at"] if b["above"] < 0 else self.bones[b["above"]]["name"]))
            names.append(b["name"])
        rest = np.concatenate([skeleton.rest, [b["head"] for b in self.bones]]) if self.bones else skeleton.rest
        return Skeleton(
            names,
            np.asarray(parent),
            rest,
            skeleton.helpers,
            skeleton.chains,
            {**skeleton.sway, **{c.name: c.bones for c in self.chains.values()}},
        )

    def scale(self, skeleton):
        return skeleton.rest[skeleton.index("Head"), 2] / TALL

    def run(self, skeleton, base, fps, air=0.0, way=None):
        """Matrices of the chain bones for a clip of the body, (frames, bones, 4, 4), and a report.

        base  affine matrices of all bones, as `rig.skeleton.frames` gives them
        fps   (numerator, denominator)
        air   metres per second on top of `wind`
        way   how far the whole figure has gone, (frames, 3). The chains hang as on the spot and are taken along, so
              they only feel the air in wind, air and wind_field. The field samples the full world position.
        """
        if not self.bones:
            raise ValueError("no chain was declared")
        turn, place = body_of(skeleton, base)
        n = len(turn)
        way = np.zeros((n, 1, 3)) if way is None else np.asarray(way, float)[:, None]
        place = place - way
        air = np.broadcast_to(np.asarray(self.wind, float) + air, (n, 2))
        if self.lookahead is not None:
            from ..physics.lookahead import solve

            out, report = solve(self, skeleton, fps, turn, place, air, self.lookahead, way=way)
            out[..., :3, 3] += way
            return out, report
        solver, settle = Solver(self, skeleton, fps), round(self.settle * fps[0] / fps[1])
        job = march, solver, turn, place, air, way, settle, self.laps
        return away(*job) if (settle + n * self.laps) * solver.ticks > LONG else march(*job[1:])


LONG = 2000  # ticks from which a clip is solved in a process of its own, so that others can be solved beside it


def march(solver, turn, place, air, way, settle, laps):
    """What `Sway.run` gives, for a solver and the turns and places of the body's joints."""
    n = len(turn)
    solver.reset(turn[0], place[0])
    order = [None] * settle + [*range(n)] * laps
    out, notes, before = np.empty((n, len(solver.x), 4, 4)), [], (turn[0], place[0])
    origin = way[0]
    for step, i in enumerate(order):
        now = (turn[i or 0], place[i or 0])
        solver.frame(
            before,
            now,
            (0.0, 0.0) if i is None else air[i],
            index=step - settle if i is None else i,
            travel=(origin, way[i or 0]),
        )
        origin = way[i or 0]
        before = now
        if step >= len(order) - n:
            out[i] = solver.matrices(*now)
            notes.append(solver.look(*now))
    out[..., :3, 3] += way
    return out, dict(bones=len(solver.x), ticks=solver.ticks, **{k: worst(k, notes) for k in WORST})


WORST = {"inside_mm": max, "lowest_mm": min, "apart_mm": max, "fold_deg": max, "speed_m_s": max}


def worst(key, notes):
    return round(float(WORST[key](n[key] for n in notes)), 4)


def body_of(skeleton, matrices):
    """Global turns and places of the joints from affine matrices."""
    r = matrices[..., :3, :3]
    turn = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*r.shape[:-2], 4)
    return turn, np.einsum("...ij,...j->...i", r, np.broadcast_to(skeleton.rest, r.shape[:-1])) + matrices[
        ..., :3, 3
    ]


def _segment(p, a, d):
    """The share of the way along a → a + d that lies nearest to p."""
    return np.clip(((p - a) @ d) / max(d @ d, 1e-12), 0, 1)


def _less(share, often):
    """A share that is meant for 120 ticks a second with 3 rounds each, for steps that come `often` times as often.

    Without this, finer steps would turn cloth into a board."""
    return share if often == 1 else 1 - (1 - share) ** (1 / often)


UP = np.array([0.0, 0.0, 1.0])
FOLD_BACK = math.radians(6.0)  # a joint that folds too far opens by this much in one go
SURE = 1.733  # no point is further off than this times its largest coordinate
THICKER = 1.0  # by how many times its own strength the drag of the air grows with every metre per second


class Solver:
    """One tick after the other. `x` are the tips of all links."""

    def __init__(self, sway, skeleton, fps):
        B, self.skeleton, self.rounds = sway.bones, skeleton, sway.rounds
        self.lim = sway.limits or Limits().scaled(sway.scale(skeleton))
        self.wind_field = sway.wind_field
        self.wind_phase = None
        self.action = None
        self.ticks = max(1, round(sway.rate * fps[1] / fps[0]))
        self.dt = dt = fps[1] / fps[0] / self.ticks
        n, index = len(B), {name: i for i, name in enumerate(skeleton.names)}

        def number(key):
            return np.array([b[key] for b in B], float)

        def whole(key):
            return np.array([b[key] for b in B], int)

        self.at, self.follow, self.hang = (np.array([index[b[k]] for b in B]) for k in ("at", "follow", "hang"))
        self.above, self.level, self.left, self.right = (whole(k) for k in ("above", "level", "left", "right"))
        self.head0, self.tail0 = np.stack([b["head"] for b in B]), np.stack([b["tail"] for b in B])
        v = self.tail0 - self.head0
        self.long = np.linalg.norm(v, axis=1)
        self.d0 = v / self.long[:, None]
        self.stiff, self.carry = number("stiff"), number("carry")
        w = 2 * math.pi * number("hz") * dt
        self.pull, self.damp = np.minimum(w * w, 1.0), np.exp(-2 * number("damping") * w)
        self.first = np.arange(n)
        for i in range(n):
            if self.above[i] >= 0:
                self.first[i] = self.first[self.above[i]]
        self.levels = [np.flatnonzero(self.level == k) for k in range(self.level.max() + 1)]
        self.walled = np.flatnonzero([b["wall"] is not None for b in B])
        self.wall = np.stack([B[i]["wall"] for i in self.walled]) if len(self.walled) else np.zeros((0, 3))
        beside = (self.left >= 0).astype(float) + (self.right >= 0)
        fine = self.ticks * fps[0] / fps[1] / 120
        self.even = _less(np.where(beside > 0, number("even"), 0.0), fine**2 * self.rounds / 3)  # a spring
        self.grip = 1 - _less(0.65, fine)
        self.beside = np.maximum(beside, 1.0)[:, None]
        self.bend = np.full(n, FREE)
        for i, b in enumerate(B):
            if self.above[i] >= 0 and np.isfinite(b["bend"]):
                fold = math.acos(np.clip(self.d0[i] @ self.d0[self.above[i]], -1, 1))
                self.bend[i] = math.radians(b["bend"]) + fold
        self._link(sway.links)
        self._body(sway, B, index, v)
        self._layers(sway, B)
        self.guard = LayerGuard(sway, self) if sway.layers else None
        self.x = self.tail0.copy()
        self.old = self.x.copy()
        self.root = None

    def _link(self, links):
        """Links are solved in groups in which no bone appears twice."""
        colour, used = np.zeros(len(links), int), {}
        for i, (a, b, _) in enumerate(links):
            c = 0
            while c in used.get(a, set()) or c in used.get(b, set()):
                c += 1
            colour[i] = c
            used.setdefault(a, set()).add(c)
            used.setdefault(b, set()).add(c)
        a, b, far = (np.array([link[k] for link in links]) for k in range(3))
        groups = [np.flatnonzero(colour == c) for c in range(colour.max() + 1)] if len(links) else []
        self.links = [(a[g], b[g], far[g]) for g in groups]

    def _body(self, sway, B, index, v):
        lim, gap, thick = self.lim, np.array([b["gap"] for b in B]), np.array([b["thick"] for b in B])
        ring = {}  # links of a ring at the same height
        for i, b in enumerate(B):
            if b["ring"] or b["holds"]:
                ring.setdefault((b["sheet"], b["level"]), []).append(i)
        self.bars: list[dict[str, Any]] = []
        for c in sway.bars:
            around = {sheet for (sheet, _), m in ring.items() if self._around(c, B, m)}
            mine = [
                i
                for i, b in enumerate(B)
                if (
                    c["name"] in b["avoid"] and b["sheet"] in around
                    if b["holds"] is None
                    else c["name"] in b["holds"]
                )
            ]
            others = [i for i, b in enumerate(B) if c["name"] in b["avoid"] and i not in set(mine)]
            for inside, bones in ((False, others), (True, mine)):
                for s in AT if bones else ():
                    m = np.array(bones, int)
                    q = self.head0[m] + s * v[m]
                    d = c["b"] - c["a"]
                    t = _segment(q, c["a"], d)
                    w = q - c["a"] - t[:, None] * d
                    dist = np.linalg.norm(w, axis=1)
                    r0, keep = c["ra"] + (c["rb"] - c["ra"]) * t, gap[m]
                    if c["solid"] is not None:
                        ways = w / np.maximum(dist, 1e-9)[:, None]
                        real = self._thickness(c, c["a"] + t[:, None] * d, ways)
                        keep = keep + np.clip(real - r0, -lim.thin, lim.thick)
                    off = keep - np.maximum(r0 + keep - dist, 0)  # what is inside at rest may stay there
                    bar = dict(a=c["a"], d=d, ra=c["ra"], rb=c["rb"], bone=index[c["bone"]], bones=m, at=s, off=off)
                    if inside:  # which way is out, seen from the arm. The arm never leaves its ring
                        middle = np.stack(
                            [
                                np.mean(
                                    [self.head0[j] + s * v[j] for j in ring[B[i]["sheet"], B[i]["level"]]], axis=0
                                )
                                for i in m
                            ]
                        )
                        e = d / np.linalg.norm(d)
                        o = q - middle
                        o = o - (o @ e)[:, None] * e
                        o = o / np.linalg.norm(o, axis=1, keepdims=True)
                        room = ((w - (w @ e)[:, None] * e) * o).sum(1)
                        bar.update(out=o, least=np.maximum(0.15 * (r0 + off), 1e-4 - room))
                        if s == AT[0]:
                            bar.update(self._edges(m, w - (w @ e)[:, None] * e, e, r0 + thick[m]))
                    self.bars.append(bar)
        for c in self.bars:
            c["steep"] = 1 + abs(c["rb"] - c["ra"]) / max(np.linalg.norm(c["d"]), 1e-6)
        bones = [k for k, c in enumerate(self.bars) if "out" not in c and len(c["bones"])]
        many = [len(self.bars[k]["bones"]) for k in bones]
        m = np.concatenate([np.zeros(0, int), *(self.bars[k]["bones"] for k in bones)])
        thick = [
            np.column_stack(
                [self.bars[k]["ra"] + self.bars[k]["off"], np.full(n, self.bars[k]["rb"] - self.bars[k]["ra"])]
            )
            for k, n in zip(bones, many, strict=True)
        ]
        self.apart = (
            np.repeat(bones, many).astype(int),
            m,
            np.repeat([self.bars[k]["at"] for k in bones], many)[:, None],
            (self.above[m] < 0)[:, None],
            np.concatenate([np.zeros((0, 2)), *thick]),
            np.cumsum([0, *many])[:-1],
            bones,
        )
        bone, ways = [c["bone"] for c in self.bars], [c.get("out", np.zeros((0, 3))) for c in self.bars]
        if self.bars:
            a, d = (np.stack([c[k] for c in self.bars]) for k in ("a", "d"))
            self.cuts = np.cumsum([len(w) for w in ways])[:-1]
            each = np.repeat(bone, [len(w) for w in ways])
            self.placing = (bone, each), a - self.skeleton.rest[bone], d, np.concatenate(ways)
        self.faces = []
        for f in sway.faces:
            for bone, top, bottom in f["bands"]:
                high, low = (
                    end if row is None else sway.frame.metres((0.0, 0.0, row))[2]
                    for row, end in ((top, np.inf), (bottom, -np.inf))
                )
                for s in AT:
                    q = self.head0 + s * v
                    m = [i for i, b in enumerate(B) if f["name"] in b["avoid"] and low < q[i, 2] <= high]
                    if m:
                        m = np.array(m, int)
                        off = np.minimum(gap[m], f["shape"].gap(q[m])[0])
                        self.faces.append(dict(shape=f["shape"], bone=index[bone], bones=m, at=s, off=off))

    @staticmethod
    def _around(bar, B, ring):
        """Whether the ends of these links run around a bar."""
        ring, d = [i for i in ring if B[i]["right"] >= 0], bar["b"] - bar["a"]
        if not ring:
            return False
        p, q = (np.stack([B[k]["tail"] for k in m]) - bar["a"] for m in (ring, [B[i]["right"] for i in ring]))
        if not 0 < (p @ d).mean() < d @ d:
            return False
        p, q = (v - np.outer(v @ d, d) / (d @ d) for v in (p, q))
        turn = np.arctan2(np.cross(p, q) @ d / np.linalg.norm(d), (p * q).sum(1)).sum()
        return abs(turn) > math.pi

    def _edges(self, m, w, e, flesh):
        """Neighbours in a ring around a bar, which way is out for them, and how near their edge may come to the core."""
        at = {i: k for k, i in enumerate(m)}
        one = np.array([k for k, i in enumerate(m) if self.right[i] in at], int)
        two = np.array([at[self.right[m[k]]] for k in one], int)
        n = np.cross(w[two] - w[one], e)
        level, side = self.level[m[one]], (n * (w[one] + w[two])).sum(1)
        n *= np.array([math.copysign(1.0, side[level == k].sum()) for k in level])[:, None]
        way = (n * np.cross(w[two] - w[one], e)).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return dict(
            one=m[one], two=m[two], way=np.sign(way), near=np.minimum((w[one] * n).sum(1) - 1e-6, flesh[one])
        )

    def _thickness(self, bar, start, ways, steps=161):
        """How far the real body reaches from points of its bar."""
        frame, r = bar["frame"], np.linspace(0, self.lim.look, steps)
        p = start[:, None] + ways[:, None] * r[None, :, None]
        x, f, row = frame.coords.from_xyz(p)
        out = bar["solid"](frame.drawing(np.stack([x, -f, row], axis=-1))) > 0
        return np.where(out.any(1), r[np.argmax(out, axis=1)], self.lim.look)

    def _layers(self, sway, B):
        lim = self.lim
        self.cloth = np.array(sorted(set(sway.cloth)), int)
        self.hair = np.array(sorted(i for i in set(sway.hair) if self.level[i] >= 1), int)
        if not len(self.cloth) or not len(self.hair):
            self.hair = self.hair[:0]
            return
        left, right = self.left[self.cloth], self.right[self.cloth]
        self.cloth_left, self.cloth_right = (
            np.where(left >= 0, left, self.cloth),
            np.where(right >= 0, right, self.cloth),
        )
        self.outward = np.ones(len(self.cloth))
        self.x = self.tail0.copy()
        _, _, normal = self._panels(self.head0)
        sheet = [B[i]["sheet"] for i in self.cloth]
        middle = {
            k: np.mean([B[i]["head"] for i, s in zip(self.cloth, sheet, strict=True) if s == k], axis=0)
            for k in set(sheet)
        }
        out = np.stack([(B[i]["head"] - middle[s]) * [1, 1, 0] for i, s in zip(self.cloth, sheet, strict=True)])
        self.outward = np.where((normal * out).sum(1) < 0, -1.0, 1.0)
        _, w, normal = self._panels(self.head0)
        h = (w * normal).sum(-1)
        near = (np.sqrt(np.maximum((w * w).sum(-1) - h * h, 0)) < lim.beside) & (h > -lim.below)
        self.hair_gap = np.minimum(lim.apart, np.where(near, h, FREE).min(axis=1))  # never further out than at rest

    def _panels(self, root):
        """For every hair point and every cloth bone: the nearest place, the way from it, the outward direction."""
        c = self.cloth
        a = np.where((self.above[c] < 0)[:, None], root[c], self.x[self.above[c]])
        e = self.x[c] - a
        n = np.cross(e, self.x[self.cloth_right] - self.x[self.cloth_left])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9) * self.outward[:, None]
        p = self.x[self.hair][:, None]
        t = np.clip(((p - a) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0, 1)
        q = a + t[..., None] * e
        return q, p - q, n

    def aims(self, turn, place):
        """The turn each link aims at, and where the roots are."""
        hang = Q.twist(turn[self.hang], np.broadcast_to(UP, (len(self.hang), 3)))
        aim = Q.slerp(hang, turn[self.follow], self.stiff)
        rest = self.skeleton.rest[self.at]
        return aim, place[self.at] + Q.rotate(turn[self.at], self.head0 - rest)

    def _lay(self, x, root, way):
        """Links of full length from the roots down, pointing along `way`."""
        for k, b in enumerate(self.levels):
            x[b] = (root[b] if k == 0 else x[self.above[b]]) + self.long[b][:, None] * way[b]
        return x

    def reset(self, turn, place):
        """Set all chains in this pose, still in the shape they were drawn."""
        aim, root = self.aims(turn, place)
        self.x = self._lay(np.empty_like(self.x), root, Q.rotate(aim, self.d0))
        if self.guard:
            self.guard.check(self.x, self.guard.normals(turn), "reset")
        self.old = self.x.copy()
        self.root = root

    def frame(self, before, now, air, *, drive=None, index=0, travel=None):
        """From one frame of the body to the next. air: metres per second across and backwards."""
        flow = np.asarray(air, float) * self.dt
        for s in range(1, self.ticks + 1):
            if drive is not None:
                drive(s)
            u = s / self.ticks
            turn = Q.slerp(before[0], now[0], np.full(len(now[0]), u)) if s < self.ticks else now[0]
            place = before[1] + (now[1] - before[1]) * u
            if self.wind_field is None:
                self.tick(turn, place, *flow)
            else:
                # The last tick of camera frame T ends at (T - 1) / fps.
                time = ((index - 1) * self.ticks + s) * self.dt
                origin = 0.0 if travel is None else travel[0] + (travel[1] - travel[0]) * u
                self.tick(turn, place, *flow, time=time, origin=origin)

    def tick(self, turn, place, side=0.0, wind=0.0, *, time=0.0, origin=0.0):
        aim, root = self.aims(turn, place)
        way = Q.rotate(aim, self.d0)
        # What the body takes along at once. The rest of its move the chain has to follow
        start = self.x + (root - self.root)[self.first] * self.carry[:, None]
        still = self._lay(np.empty_like(self.x), root, way)
        if self.wind_field is not None:
            if self.wind_phase is None:
                flow = self.wind_field.velocity(start + origin, time) * self.dt
            else:
                flow = self.wind_field.velocity(start + origin, time, response_phase=self.wind_phase) * self.dt
            flow[:, :2] += (side, wind)
            thick = 1 + THICKER * np.linalg.norm(flow, axis=1) / self.dt
            damp = self.damp**thick
            x = start + (self.x - self.old) * damp[:, None]
            x += flow / thick[:, None] * (1 - self.carry[:, None]) * (1 - damp[:, None])
        else:
            blow = math.hypot(wind, side)
            thick = 1 + THICKER * blow / self.dt  # fast air brakes more, but does not push more
            damp = self.damp**thick if blow else self.damp
            x = start + (self.x - self.old) * damp[:, None]
            if blow:  # the speed dies down to that of the air, and not to rest
                x[:, 0] += side / thick * (1 - self.carry) * (1 - damp)
                x[:, 1] += wind / thick * (1 - self.carry) * (1 - damp)
        if self.action is not None:
            bones, acceleration = self.action
            x[bones] += self.dt**2 * acceleration
        self.root = root
        for k, b in enumerate(self.levels):
            h = root[b] if k == 0 else x[self.above[b]]
            x[b] += self.pull[b][:, None] * (h + self.long[b][:, None] * way[b] - x[b])
            v = x[b] - h
            x[b] = h + v * (self.long[b] / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]
        touched = np.zeros(len(x), bool)
        bars = self._placed(turn, place)
        normal = self.guard.normals(turn) if self.guard else None
        for _ in range(self.rounds):
            self._together(x, still)
            free, seen, moved = self._free(x, root, bars), x.copy(), 0.0
            for k, (c, a, d, o) in enumerate(bars):
                if free[k] > moved * c["steep"]:  # nothing has come near it since `free` was measured
                    continue
                self._off_bar(c, x, root, a, d, o, touched)
                moved = SURE * float(np.abs(x - seen).max())
            for c in self.faces:
                self._off_face(c, x, root, turn, place, touched)
            self.x = x
            if len(self.hair):
                self._off_cloth(x, root, touched)
            x[:, 2] = np.maximum(x[:, 2], self.lim.floor)
            if len(self.walled):
                self._off_wall(x, root, turn)
            if self.guard:
                self.guard.push(x, normal, touched)
            self._lengths(x, root)
        if self.guard:
            self.guard.finish(self, x, root, normal, touched, bars)
        self.old = np.where(
            touched[:, None], start + self.grip * (x - start), start
        )  # what touches the body slides slower
        self.x = x

    @staticmethod
    def _close_links(x, links):
        for a, b, far in links:
            v = x[b] - x[a]
            n = np.linalg.norm(v, axis=1)
            c = np.where(n > far, 0.5 * (1 - far / np.maximum(n, 1e-9)), 0.0)[:, None] * v
            x[a] += c
            x[b] -= c

    def _together(self, x, still):
        self._close_links(x, self.links)
        u = x - still
        near = (self.left >= 0)[:, None] * u[self.left] + (self.right >= 0)[:, None] * u[self.right]
        x += self.even[:, None] * (near / self.beside - u)

    def _shift(self, x, bones, s, by, top):
        """Move the place s of links. The root of a chain cannot give way, there the tip moves alone."""
        both = (1 - s) ** 2 + s * s
        x[bones] += by * np.where(top, 1 / s, s / both)[:, None]
        if s < 1:
            np.add.at(x, self.above[bones][~top], by[~top] * ((1 - s) / both))

    def _world_bars(self, turn, place):
        """Body transforms stay fixed over the constraint rounds of a tick.

        Rotate independent vectors together, then visit the contacts in their
        original order. Each contact still sees all earlier corrections to x.
        """
        if not self.bars:
            return ()
        bones = np.array([c["bone"] for c in self.bars])
        q = turn[bones]
        offsets = np.array([c["a"] for c in self.bars]) - self.skeleton.rest[bones]
        origins = place[bones] + Q.rotate(q, offsets)
        directions = Q.rotate(q, np.array([c["d"] for c in self.bars]))
        return tuple(
            (c, origins[i], directions[i], Q.rotate(q[i], c["out"]) if "out" in c else None)
            for i, c in enumerate(self.bars)
        )

    def _placed(self, turn, place):
        """Every bar with its beginning, its way and the outward directions of its links, for this pose of the body."""
        if not self.bars:
            return []
        bone, a, d, ways = self.placing
        ways = np.split(Q.rotate(turn[bone[1]], ways), self.cuts)
        a, d = place[bone[0]] + Q.rotate(turn[bone[0]], a), Q.rotate(turn[bone[0]], d)
        return list(zip(self.bars, a, d, ways, strict=True))

    def _free(self, x, root, bars):
        """How far the nearest link is from every bar, all of them in one go: most bars have nothing to do in most ticks.
        0 for a bar with links around it, which has more to do than to keep them off."""
        out = np.zeros(len(bars))
        if len(self.apart[0]):
            which, m, s, top, off, starts, bones = self.apart
            a, d = (np.stack([bar[i] for bar in bars])[which] for i in (1, 2))
            p = np.where(top, root[m], x[self.above[m]])
            q = p + s * (x[m] - p) - a
            t = np.clip((q * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
            q = q - t[:, None] * d
            far = np.sqrt((q * q).sum(1)) - off[:, 0] - off[:, 1] * t
            out[bones] = np.minimum.reduceat(far, starts) - 1e-9
        return out

    def _off_bar(self, c, x, root, a, d, o, touched):
        m, s = c["bones"], c["at"]
        top = self.above[m] < 0
        p = np.where(top[:, None], root[m], x[self.above[m]])
        q = p + s * (x[m] - p) - a
        t = (q @ d) / max(d @ d, 1e-12)
        u, t = t, np.clip(t, 0, 1)
        q = q - t[:, None] * d
        n = np.linalg.norm(q, axis=1)
        r = c["ra"] + (c["rb"] - c["ra"]) * t + c["off"]
        if "out" in c:  # a point of the sleeve that the arm has passed goes back to its own side
            ends = np.clip(np.minimum(u, 1 - u) / 0.15 + 1, 0, 1)
            home = np.clip(-c["least"] - (q * o).sum(1), 0, self.lim.hold) * ends * (n < 3.2 * r)
            x[m] += home[:, None] * o
            touched[m[home > 0]] = True
            q = q + home[:, None] * o
            n = np.linalg.norm(q, axis=1)
            q = q + 2 * np.maximum(r - n, 0)[:, None] * o
            q = q * (n / np.maximum(np.linalg.norm(q, axis=1), 1e-9))[:, None]
            if "near" in c:
                self._hold(c, x, a, d, touched)
        k = np.flatnonzero((r - n > 0) & (n > 1e-6))
        if len(k):
            self._shift(x, m[k], s, q[k] / n[k][:, None] * (r - n)[k][:, None], top[k])
            touched[m[k]] = True

    def _hold(self, c, x, a, d, touched):
        """The arm does not slip out between two neighbours either: their edge stays as far out as the flesh."""
        one, two, e = c["one"], c["two"], d / np.linalg.norm(d)
        p, q = x[one] - a, x[two] - a
        u = ((p + q) @ e) / (2 * np.linalg.norm(d))
        p, q = p - (p @ e)[:, None] * e, q - (q @ e)[:, None] * e
        v = q - p
        n = np.cross(v, e) * c["way"][:, None]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        t = -(p * v).sum(1) / np.maximum((v * v).sum(1), 1e-12)
        ends = np.clip(np.minimum(u, 1 - u) / 0.15 + 1, 0, 1) * ((t > 0) & (t < 1))
        by = np.clip(c["near"] - (p * n).sum(1), 0, self.lim.hold) * ends / ((1 - t) ** 2 + t * t)
        k = np.flatnonzero(by > 0)
        if len(k):
            np.add.at(x, one[k], ((1 - t) * by)[k][:, None] * n[k])
            np.add.at(x, two[k], (t * by)[k][:, None] * n[k])
            touched[one[k]] = touched[two[k]] = True

    def _off_face(self, c, x, root, turn, place, touched):
        m, s, b = c["bones"], c["at"], c["bone"]
        top = self.above[m] < 0
        p = np.where(top[:, None], root[m], x[self.above[m]])
        at_rest = Q.rotate(Q.back(turn[b]), p + s * (x[m] - p) - place[b]) + self.skeleton.rest[b]
        h, n = c["shape"].gap(at_rest)
        deep = np.minimum(c["off"] - h, self.lim.press)
        k = np.flatnonzero(deep > 0)
        if len(k):
            self._shift(x, m[k], s, Q.rotate(turn[b], n[k]) * deep[k][:, None], top[k])
            touched[m[k]] = True

    def _off_cloth(self, x, root, touched):
        lim = self.lim
        _, w, normal = self._panels(root)
        h = (w * normal).sum(-1)
        near = np.maximum(1 - np.maximum((w * w).sum(-1) - h * h, 0) / (lim.beside * lim.beside), 0) ** 2
        # Panels further to the side or deeper count less
        k = near * np.clip((h + lim.below) / (0.5 * lim.below), 0, 1)
        push = np.maximum(self.hair_gap[:, None] - h, 0) * k
        v = (push[..., None] * normal[None]).sum(1) / np.maximum(k.sum(1), 1.0)[:, None]
        n = np.linalg.norm(v, axis=1)
        x[self.hair] += v * np.minimum(1.0, lim.push / np.maximum(n, 1e-9))[:, None]
        touched[self.hair[n > 1e-5]] = True

    def _off_wall(self, x, root, turn):
        b = self.walled
        h = np.where((self.above[b] < 0)[:, None], root[b], x[self.above[b]])
        w = Q.rotate(turn[self.follow[b]], self.wall)
        low = ((x[b] - h) * w).sum(1) - (self.d0[b] * self.wall).sum(1) * self.long[b]
        x[b] -= np.minimum(low, 0)[:, None] * w

    def _lengths(self, x, root):
        """Every link gets its length back, from the root down, and joints open that fold too far."""
        for k, b in enumerate(self.levels):
            h = root[b] if k == 0 else x[self.above[b]]
            v = x[b] - h
            n = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
            if k:
                p = self.above[b]
                u = (h - (root[p] if k == 1 else x[self.above[p]])) / self.long[p][:, None]
                c = (u * v).sum(1) / n
                a = np.arccos(np.clip(c, -1, 1))
                j = np.flatnonzero(a > self.bend[b])
                if len(j):
                    w = v[j] / n[j][:, None] - c[j][:, None] * u[j]
                    m = np.linalg.norm(w, axis=1)
                    g = m > 1e-6
                    j, w = j[g], w[g] / m[g][:, None]
                    t = np.maximum(self.bend[b[j]], a[j] - FOLD_BACK)[:, None]
                    v[j] = (np.cos(t) * u[j] + np.sin(t) * w) * n[j][:, None]
            x[b] = h + v * (self.long[b] / n)[:, None]
            self._lie(x, b, h, v)

    def _lie(self, x, b, h, v):
        """A link that would reach below the floor tilts until its tip lies on it."""
        k = np.flatnonzero(x[b, 2] < self.lim.floor)
        drop, wide = self.lim.floor - h[k, 2], np.hypot(v[k, 0], v[k, 1])
        k, drop, wide = (part[(np.abs(drop) < self.long[b[k]]) & (wide > 1e-9)] for part in (k, drop, wide))
        if len(k):
            along = np.sqrt(self.long[b[k]] ** 2 - drop * drop) / wide
            x[b[k]] = h[k] + np.column_stack([v[k, :2] * along[:, None], drop])

    def matrices(self, turn, place):
        """Affine matrices of the chain bones, (bones, 4, 4)."""
        aim, root = self.aims(turn, place)
        h = np.where((self.above < 0)[:, None], root, self.x[self.above])
        q = Q.multiply(Q.arc(Q.rotate(aim, self.d0), self.x - h), aim)
        out = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        out[:, :3, :3] = Q.matrix(q)
        out[:, :3, 3] = h - np.einsum("nij,nj->ni", out[:, :3, :3], self.head0)
        return out

    def look(self, turn, place):
        """Numbers to read before you look at pictures: how deep inside a bar, how low, how much further apart than
        neighbours may be, how far folded and how fast."""
        return self.measure(turn, place)

    def measure(self, turn, place, contacts=None):
        """Optionally emit the signed-distance derivatives of active bar samples."""
        _, root = self.aims(turn, place)
        h = np.where((self.above < 0)[:, None], root, self.x[self.above])
        deep = 0.0
        for c in self.bars:
            b, m = c["bone"], c["bones"]
            a = place[b] + Q.rotate(turn[b], c["a"] - self.skeleton.rest[b])
            d = Q.rotate(turn[b], c["d"])
            q = h[m] + c["at"] * (self.x[m] - h[m]) - a
            t = np.clip((q @ d) / max(d @ d, 1e-12), 0, 1)
            r = c["ra"] + (c["rb"] - c["ra"]) * t + c["off"]
            separation = q - t[:, None] * d
            distance = np.linalg.norm(separation, axis=1)
            deficit = r - distance
            deep = max(deep, float(deficit.max()))
            if contacts is not None:
                for j in np.flatnonzero((deficit > 0) & (distance > 1e-12)):
                    bone = int(m[j])
                    normal = separation[j] / distance[j]
                    if 0 < t[j] < 1:
                        normal -= (c["rb"] - c["ra"]) * d / max(d @ d, 1e-12)
                    contacts.append((bone, c["at"], float(deficit[j]), normal))
        apart = [float((np.linalg.norm(self.x[b] - self.x[a], axis=1) - far).max()) for a, b, far in self.links]
        v = (self.x - h) / self.long[:, None]
        low = self.above >= 0
        fold = np.arccos(np.clip((v[low] * v[self.above[low]]).sum(1), -1, 1)).max() if low.any() else 0.0
        return dict(
            inside_mm=1000 * deep,
            lowest_mm=1000 * float(self.x[:, 2].min()),
            apart_mm=1000 * max(apart, default=0.0),
            fold_deg=math.degrees(fold),
            speed_m_s=float(np.linalg.norm(self.x - self.old, axis=1).max() / self.dt),
        )
