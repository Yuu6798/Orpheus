"""A ready place for any figure: a night with a moon over still water, with flowers, petals and sparks.

What a spec may change is in the tables below. Where flowers stand follows from where the figure goes and from what
the cameras see: none stands in its way, and none between it and a camera."""

import math
import re

import numpy as np

from ..contract import number
from . import field, film, light, stage
from .pictures import LINEAR
from .scene import Place


def colour(value, name):
    if not isinstance(value, str) or not re.fullmatch("#[0-9a-fA-F]{6}", value):
        raise ValueError(f"{name} must be a colour like #a0c0ff")
    return value


def linear(value, strength=1.0):
    return LINEAR[[int(value[i : i + 2], 16) for i in (1, 3, 5)]].astype(float) * strength


def _rows(value, name, make=None):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    if make is None:
        return value.copy()
    return [make(row, f"{name}[{i}]") for i, row in enumerate(value)]


def _kind(row, name):
    """A sort of flower: its petals from dark to light, its threads and its stem."""
    if not isinstance(row, list) or len(row) != 4:
        raise ValueError(f"{name} needs four colours")
    return [colour(v, name) for v in row]


def _gust(row, name):
    if not isinstance(row, list) or len(row) != 2:
        raise ValueError(f"{name} needs a second and a strength")
    return [number(row[0], name), number(row[1], name, lower=0, upper=3)]


# (usual value, lowest, highest), a colour, or (function that checks it, usual value)
PLACE = dict(
    seed=(1, 0, 1_000_000),
    moon=dict(
        right_deg=(-9.0, -180.0, 180.0),  # of +Y, which is behind a figure that looks at its first camera
        up_deg=(9.0, -5.0, 85.0),
        size_deg=(5.6, 0.0, 30.0),
        color="#fff1d2",
        shade="#a5937c",
        glow="#6d86d8",
        glow_strength=(1.0, 0.0, 5.0),
    ),
    sky=dict(high="#02050f", low="#16213f", clouds="#5a6fae", ridge="#060a16", stars=(0.9, 0.0, 3.0)),
    water=dict(color="#070c18", shine=(0.40, 0.0, 1.0), haze=(0.036, 0.0, 1.0)),
    flowers=dict(
        density=(1.0, 0.0, 4.0),
        clear_m=(0.75, 0.0, 20.0),  # around the body
        kinds=(
            lambda value, name: _rows(value, name, _kind),
            [["#2c3fb0", "#93b0ff", "#b8c8ff", "#2c4a3c"], ["#c4cce4", "#fbfcff", "#eef2ff", "#3f5a48"]],
        ),
        shares=(
            lambda value, name: _rows(value, name, lambda v, n: number(v, n, lower=0)),
            [0.88, 0.12],
        ),
    ),
    petals=dict(
        count=(130, 0, 5000),
        colors=(lambda value, name: _rows(value, name, colour), ["#7f9cf4", "#ffffff", "#4c66d2"]),
    ),
    sparks=dict(count=(110, 0, 5000), color="#ffcf7a", strength=(2.6, 0.0, 30.0)),
    gusts=(lambda value, name: _rows(value, name, _gust), []),  # (second, strength), from where the figure is
)
LIGHT = dict(
    front="#d1d2da",
    around="#5c6480",
    behind="#a9bcff",
    front_strength=(1.0, 0.0, 5.0),
    around_strength=(1.0, 0.0, 5.0),
    behind_strength=(2.4, 0.0, 20.0),
    follow=(0.7, 0.0, 1.0),  # how far the light from the front goes round with the camera
    turn_deg=(0.0, -180.0, 180.0),
)
FILM = dict(
    samples=(8, 1, 64),
    joint_pivots=False,
    shutter_deg=(180.0, 0.0, 360.0),
    soft=(1.0, 0.0, 10.0),  # what is not as far away as the figure
    glow=(1.0, 0.0, 10.0),
    corner=(0.22, 0.0, 1.0),
)


# Frames from one whole measurement to the next, and from one comparison of past and future to the next. 0: by the
# frame rate, see run.Film
PREDICT = dict(
    every=(0, 0, 48),
    check=(0, 0, 48),
    allowed=(6.0, 0.0, 255.0),
    watch=True,
    capsules=(_rows, []),
    sweep_step=(4, 1, 4),
    transport=(_rows, []),
)


def settled(table, given, label):
    """The values of a table after what a spec changes in it. Nothing that the table does not know is accepted."""
    if not isinstance(given, dict):
        raise ValueError(f"{label} must be an object")
    if extra := sorted(set(given) - set(table)):
        raise ValueError(f"unknown {label} keys: {extra}")
    out = {}
    for key, usual in table.items():
        name, value = f"{label}.{key}", given.get(key)
        if isinstance(usual, dict):
            out[key] = settled(usual, given.get(key, {}), name)
        elif isinstance(usual, tuple) and callable(usual[0]):
            out[key] = usual[0](given.get(key, usual[1]), name)
        elif key not in given:
            out[key] = usual[0] if isinstance(usual, tuple) else usual
        elif isinstance(usual, bool):
            if type(value) is not bool:
                raise ValueError(f"{name} must be true or false")
            out[key] = value
        elif isinstance(usual, str):
            out[key] = colour(value, name)
        else:
            out[key] = number(value, name, lower=usual[1], upper=usual[2])
            if type(usual[0]) is int:
                if type(value) is not int:
                    raise ValueError(f"{name} must be a whole number")
                out[key] = value
    return out


def whereabouts(figure, frames):
    """The middle of the body at some frames (n x 3)."""
    some = np.linspace(0, len(figure.rest) - 1, 400).astype(int)
    p = np.concatenate([figure.rest[some], np.ones((len(some), 1))], 1)
    joints, weights = figure.joints[some], figure.weights[some]
    cloth = getattr(figure, "cloth", None)

    def middle(k):
        xyz = np.einsum("nk,nkij,nj->ni", weights, figure.pose(k)[joints], p)
        if cloth is not None:
            cloth.move(xyz, some, k)
        return np.median(xyz, 0)

    return np.array([middle(k) for k in frames])


class Clearing:
    """Where flowers may stand. views: cameras of some frames. middle: where the figure is in the same frames."""

    def __init__(self, views, middle, body, clear):
        self.views, self.middle, self.body, self.clear = views, middle, body, clear

    def __call__(self, x, y):
        p = np.stack([x, y], 1)
        free, seen = np.ones(len(p), bool), np.zeros(len(p), bool)
        for view, at in zip(self.views, self.middle, strict=True):
            free &= np.hypot(*(p - at[:2]).T) > self.clear * self.body
            way = view.ahead[:2] / max(np.hypot(*view.ahead[:2]), 1e-6)
            side = np.array([way[1], -way[0]])
            d, across = (p - view.eye[:2]) @ way, (p - view.eye[:2]) @ side
            far, here = (at[:2] - view.eye[:2]) @ way, (at[:2] - view.eye[:2]) @ side
            wide = view.centre[0] / view.focal
            near = np.maximum(d, 0.05)
            seen |= (d > 0.2) & (np.abs(across) < near * wide * 1.1 + 0.4 * self.body)
            # Nothing between the camera and the figure, as wide as the figure looks
            free &= ~((d > -0.2) & (d < far) & (np.abs(across / near - here / far) < 0.62 * self.body / far))
            free &= np.hypot(*(p - view.eye[:2]).T) > 0.3 * self.body
        return free & seen


def grow(seed, density, body, clearing, cards, shares):
    """Flowers all around, fewer of them where they are too far away to be told apart."""
    middle = clearing.middle[:, :2]
    low, high = middle.min(0), middle.max(0)
    rng, out, inner = np.random.default_rng(seed), [], 0.0
    for i, (outer, each) in enumerate(((6.0, 19.0), (17.0, 15.5), (38.0, 7.8))):
        a, b = low - outer * body, high + outer * body

        def here(x, y, inner=inner):
            q = np.stack([x, y], 1)
            return clearing(x, y) & (np.max(np.maximum(low - q, q - high), 1) >= inner * body)

        room = float(np.prod(b - a)) / body**2
        share = here(*rng.uniform(a, b, (20000, 2)).T).mean()
        count = int(room * share * each * density)
        if count:
            size = 0.8 * body, 1.15 * body
            out.append(field.Field(seed * 7 + i, count, (*a, *b), here, cards, shares, size))
        inner = outer
    return [field.Field.join(out)] if out else []


def around(sky, way, fill, glow, bed):
    """The light that comes from all sides, as Sitter.surround wants it. bed: from the flowers, along the ground."""
    ways, out = light.sphere(film.WAYS), []
    flat = way[:2] / max(math.hypot(*way[:2]), 1e-6)
    for w in np.concatenate([ways, -ways]):
        u = np.array([w[0], w[1], abs(w[2])])
        c = np.minimum(sky.at([u / np.linalg.norm(u)])[0], 0.9) * 1.2
        c = c + fill * (0.45 + 0.55 * max(w[2], 0)) + 1.8 * glow * max(w[:2] @ flat, 0) ** 2
        c = c + bed * max(1 - abs(w[2]) / 0.35, 0)
        out.append(c * (0.55 if w[2] < 0 else 1.0))
    return np.array(out)


def build(figure, views, frames, given, lamps, *, starts, last):
    """The place, the light from all sides, and the numbers of a moment (see paint). views and frames: some cameras
    of the film and their frames. starts: the first frame of every shot. last: the end of what is shown."""
    body, seed = figure.body, given["seed"]
    plants, petals, sparks = given["flowers"], given["petals"], given["sparks"]
    kinds, shares = plants["kinds"], plants["shares"]
    if len(kinds) != len(shares) or not kinds or sum(shares) <= 0:
        raise ValueError("place.flowers needs as many shares as kinds, and one share above 0")
    if petals["count"] and not petals["colors"]:
        raise ValueError("place.petals needs a colour")
    moon, air, pond = given["moon"], given["sky"], given["water"]
    glow = linear(moon["glow"], 0.55 * moon["glow_strength"])
    sky = stage.Sky(
        (moon["right_deg"], moon["up_deg"]),
        moon["size_deg"],
        bright=linear(moon["color"], 0.95),
        dim=linear(moon["shade"]),
        high=linear(air["high"]),
        low=linear(air["low"]),
        glow=glow,
        veil=linear(air["clouds"], 0.8 * moon["glow_strength"]),
        ridge=linear(air["ridge"]),
        stars=air["stars"],
        seed=seed,
    )
    middle = whereabouts(figure, frames)
    front = linear(lamps["front"], lamps["front_strength"])
    behind = linear(lamps["behind"], lamps["behind_strength"])
    flowers, bed = [], np.zeros(3)
    if plants["density"] > 0:
        lit = [0.5 * (linear(row[0]) + linear(row[1])) for row in kinds]
        bed = np.average(lit, 0, shares) * (front * 0.66 + behind * 0.2) * min(plants["density"], 1.0)
        colours = [[tuple(int(v[i : i + 2], 16) for i in (1, 3, 5)) for v in row] for row in kinds]
        cards = field.Cards([seed + 2 + 5 * i for i in range(len(kinds))], colours)
        clearing = Clearing(views, middle, body, plants["clear_m"])
        flowers = grow(seed, plants["density"], body, clearing, cards, shares)
    low, high = middle.min(0), middle.max(0)
    room = lambda wide, floor, top: (  # noqa: E731
        (low[0] - wide * body, low[1] - wide * body, floor * body),
        (high[0] + wide * body, high[1] + wide * body, top * body),
    )
    tints = np.array([linear(v) for v in petals["colors"]]).reshape(-1, 3)
    falling = [
        field.Petals(seed + 4, petals["count"], room(3.2, 0, 3), tints, np.ones(len(tints)), size=0.019 * body)
    ]
    lights = [
        field.Sparks(
            seed + 8,
            sparks["count"],
            room(4.0, 0.03, 2.6),
            linear(sparks["color"], sparks["strength"]),
            size=0.0042 * body,
        )
    ]
    gusts = [(s, *whereabouts(figure, [s * figure.fps])[0, :2], k, 0.7) for s, k in given["gusts"]]
    water = np.array([*linear(pond["color"]), pond["shine"], pond["haze"]])
    place = Place(
        sky,
        water,
        flowers,
        falling if petals["count"] else [],
        lights if sparks["count"] else [],
        gusts,
        film.touches(figure, starts[0] - round(3.3 * figure.fps), last + 1, starts[1:]),
        front=tuple(front * 0.66),
        through=tuple(behind * 0.2),
        haze=pond["haze"],
        fall=(tuple(front * 0.8), tuple(behind * 0.24)),
        drops=tuple(front * 0.75),
    )
    round_ = around(sky, sky.way, linear(lamps["around"], lamps["around_strength"]), glow, bed)
    now = np.array([*front, 1.0, *behind, *sky.way])
    return place, round_, now
