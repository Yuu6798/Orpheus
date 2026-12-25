"""Expressions, third part: an eye that is painted again wherever its lids and its iris are.

A picture of an eye is true for one expression only. Moved lids stretch its iris, and the painted shadow of the lid
stays behind. Here the plate only says where a point lies on the sheet, (away, row), and the colour follows from
that: the white by its distance from the edge of the upper lid, the iris from a picture around its own centre, the
shadow of the lid over the iris, lights that stay round, and tears along the lower lid.

viewer.html holds the same formula as a shader, `eyeColour`. `Gaze.paint` is its twin for pictures that stand still.
All lengths are sheet pixels at an eye 83 pixels wide and grow with `scale`.
"""

from dataclasses import dataclass

import numpy as np

from .curves import smoothstep

SAMPLES = 48  # along the edge of every lid
LOOK = 10  # numbers for one eye: centre, size, size of the pupil, shift and size of the lights
TEARS = ((7.0, 7.4, 2.0, 1.25), (-6.8, 9.1, 1.2, 0.72))  # two small lights on a wet iris, from its centre
GLINTS = (
    (-9.5, 3.7, 0.78),
    (1.5, 2.1, 0.58),
    (13.0, 4.3, 0.88),
)  # on the lower lid: place, half width, half height
WATER = (-22.5, -13.5, 17.0, 26.0)  # where the water on the lower lid begins and ends, from the same centre


@dataclass
class Tile:
    """A picture, (height, width, 3) from 0 to 255, and the place it shows: (left, top, right, bottom)."""

    picture: np.ndarray
    box: tuple

    @classmethod
    def of(cls, field):
        """From a `pen.Field` that was painted flat, as `Field.over` makes them."""
        (x, y), (dx, dy) = (field.x, field.y), (field.x[0, 1] - field.x[0, 0], field.y[1, 0] - field.y[0, 0])
        box = x[0, 0] - 0.5 * dx, y[0, 0] - 0.5 * dy, x[-1, -1] + 0.5 * dx, y[-1, -1] + 0.5 * dy
        return cls(np.asarray(field.c), tuple(float(v) for v in box))

    def at(self, x, y):
        """Colours at these places, 0..1, mixed between the four nearest pixels. The edge goes on outside."""
        h, w = self.picture.shape[:2]
        x0, y0, x1, y1 = self.box
        u = np.clip((np.asarray(x, float) - x0) / (x1 - x0) * w - 0.5, 0, w - 1)
        v = np.clip((np.asarray(y, float) - y0) / (y1 - y0) * h - 0.5, 0, h - 1)
        i, j = np.minimum(u.astype(int), max(w - 2, 0)), np.minimum(v.astype(int), max(h - 2, 0))
        a, b, right, below = (u - i)[..., None], (v - j)[..., None], min(1, w - 1), min(1, h - 1)

        def read(row, column):
            return self.picture[row, column] / 255

        top = read(j, i) * (1 - a) + read(j, i + right) * a
        return top * (1 - b) + (read(j + below, i) * (1 - a) + read(j + below, i + right) * a) * b


def _cover(place, middle, radii, pixel):
    if min(radii) < 0.02:
        return np.zeros((*np.shape(place[0]), 1))
    x, y = ((place[k] - middle[k]) / radii[k] for k in (0, 1))
    return np.clip((1 - np.hypot(x, y)) * min(radii) / pixel + 0.5, 0, 1)[..., None]


class Gaze:
    """What both eyes of a face look like. Their plates are `eyes.Eye.plate` with addresses from `eyes.on_box`.

    box      the place on the sheet that the plates show, as in `on_box`
    white    `Tile` over (away, distance below the edge of the upper lid). Paint the soft shadow of the lid into it
    iris     `Tile` around the centre of the iris, without the lights and without the shadow of the lid
    centre, radii   of the iris in the standing face. Its picture has to reach a little beyond the edge
    pupil    (away, row, radius, radius) from that centre. The picture widens and narrows around it
    lights   highlights as (away, row, radius, radius) from that centre
    shade    shadows of the lid on the iris as (colour factor, amount, near, far): full up to `near` below the lid,
             gone at `far`
    ends     (first, last) away between which the edges of the lids are known
    reach    where the picture around the pupil stops moving, in radii of the pupil. Left out, it is the edge of the
             iris, whose dark ring then keeps its width
    travel   how far the iris goes for a full look: to the side, up and down. Left out, it is (9, 4, 4.5) times scale
    mirrored   False keeps the lights on the same side of the screen in both eyes
    """

    def __init__(self, box, white, iris, *, centre, radii, pupil, shade, ends, lights=(), scale=1.0, reach=None,
                 travel=None, mirrored=True, water=(1.0, 0.97, 0.96)):  # fmt: skip
        self.box, self.white, self.iris, self.centre, self.radii = box, white, iris, centre, radii
        self.pupil, self.shade, self.ends, self.lights = pupil, tuple(shade), ends, tuple(lights)
        self.k, self.mirrored, self.water = scale, mirrored, water
        self.travel = tuple(v * scale for v in (9.0, 4.0, 4.5)) if travel is None else travel
        self.reach = min((radii[i] - abs(pupil[i])) / pupil[2 + i] for i in (0, 1)) if reach is None else reach
        if len(self.lights) > 4 or len(self.shade) > 2:
            raise ValueError("an eye has at most four lights and two shadows of the lid")

    @classmethod
    def of(cls, record, white, iris):
        """An eye from its `record` and its two pictures again."""
        r, u = record, record["water"][3]
        return cls(
            r["box"], Tile(white, tuple(r["white"])), Tile(iris, tuple(r["iris"])), centre=r["centre"],
            radii=r["radii"], pupil=r["pupil"], reach=r["reach"], ends=r["ends"], travel=r["travel"], scale=u,
            shade=[(q[:3], q[3], a / u, b / u) for q, (a, b) in zip(r["tint"], r["shade"], strict=True) if b > a],
            lights=[q for q in r["lights"] if min(q[2:]) > 0], mirrored=r["mirrored"], water=r["water"][:3],
        )  # fmt: skip

    def look(self, side, *, iris=(0, 0, 0, 1, 1), pupil=(1, 1), lights=(0, 0, 1, 1)):
        """The ten numbers of one eye.

        iris     to the character's left, down, towards the nose, wider, taller
        pupil    wider, taller
        lights   away from the nose, down, wider, taller
        """
        left, down, nose, wide, tall = iris
        place = self.centre[0] + side * left - nose, self.centre[1] + down
        return [float(v) for v in (*place, wide, tall, *pupil, *lights)]

    def sample(self, edge):
        """The row of a lid at `SAMPLES` places. edge is a function of away, such as `lambda a: lids.rims(x, a)[0]`."""
        return np.asarray(edge(np.linspace(*self.ends, SAMPLES)), float)

    def _edge(self, samples, away):
        return np.interp(away, np.linspace(*self.ends, SAMPLES), samples)

    def paint(self, away, row, upper, lower, *, look=None, wet=0.0, side=1, pixel=0.1):
        """Colours at these places, 0..1. upper and lower are the sampled edges of the lids.

        pixel is the size of a picture pixel on the sheet. Edges are that soft.
        """
        p, u = (np.asarray(away, float), np.asarray(row, float)), self.k
        cx, cy, wide, tall, open_x, open_y, shift, down, more_x, more_y = look or self.look(side)
        below, above = p[1] - self._edge(upper, p[0]), self._edge(lower, p[0]) - p[1]
        c = self.white.at(p[0], below)
        q = (p[0] - cx) / wide, (p[1] - cy) / tall
        px, py, rx, ry = self.pupil
        v = q[0] - px, q[1] - py
        near = smoothstep(0, self.reach, np.hypot(v[0] / rx, v[1] / ry))
        i = self.iris.at(
            px + v[0] * (1 / open_x + (1 - 1 / open_x) * near), py + v[1] * (1 / open_y + (1 - 1 / open_y) * near)
        )
        for tint, amount, a, b in self.shade:
            i = i * (1 + (np.array(tint, float) - 1) * (amount * (1 - smoothstep(a * u, b * u, below)))[..., None])
        turn, at = 1 if self.mirrored else side, (p[0] - cx, p[1] - cy)
        for x, y, a, b in self.lights:
            i = i + (1 - i) * _cover(at, (turn * (x + shift), y + down), (a * more_x, b * more_y), pixel)
        if wet:
            for x, y, a, b in TEARS:
                i = i + (1 - i) * wet * _cover(at, (turn * x * u, y * u), (a * u, b * u), pixel)
        rx, ry = self.radii
        edge = (1 - np.hypot(q[0] / rx, q[1] / ry)) * min(rx * wide, ry * tall)
        c = c + (i - c) * np.clip(edge / pixel + 0.5, 0, 1)[..., None]
        if wet:
            x = (p[0] - self.centre[0]) / u
            k = smoothstep(*WATER[:2], x) * (1 - smoothstep(*WATER[2:], x))
            c = (
                c
                + (np.array(self.water) - c)
                * (wet * 0.48 * k * (1 - smoothstep(0.1 * u, 3.4 * u, above)))[..., None]
            )
            for s, a, b in GLINTS:
                c = c + (1 - c) * wet * 0.96 * _cover(((x - s) * u, above), (0, 0.98 * u), (a * u, b * u), pixel)
        return c

    def picture(self, density, upper, lower, **more):
        """The eye on its box, 0..255, for the material of the plate: `Assembly.picture`."""
        x0, y0, x1, y1 = self.box
        h, w = round((y1 - y0) * density), round((x1 - x0) * density)
        x, y = np.meshgrid(x0 + (np.arange(w) + 0.5) * (x1 - x0) / w, y0 + (np.arange(h) + 0.5) * (y1 - y0) / h)
        return 255 * np.clip(self.paint(x, y, upper, lower, pixel=1 / density, **more), 0, 1)

    def record(self):
        """The numbers that the shader needs. The pictures go into the sheet of `moods.Cast`."""

        def flat(rows, width, most):
            rows = [[float(v) for v in row] for row in rows]
            return rows + [[0.0] * width] * (most - len(rows))

        u = self.k
        return dict(
            box=[float(v) for v in self.box],
            white=list(self.white.box),
            iris=list(self.iris.box),
            centre=[float(v) for v in self.centre],
            radii=[float(v) for v in self.radii],
            pupil=[float(v) for v in self.pupil],
            reach=float(self.reach),
            ends=[float(v) for v in self.ends],
            travel=[float(v) for v in self.travel],
            mirrored=bool(self.mirrored),
            lights=flat(self.lights, 4, 4),
            shade=flat([(near * u, far * u) for _, _, near, far in self.shade], 2, 2),
            tint=flat([(*tint, amount) for tint, amount, _, _ in self.shade], 4, 2),
            tears=flat([(x * u, y * u, a * u, b * u) for x, y, a, b in TEARS], 4, 2),
            glints=[[float(v * u) for v in row] for row in GLINTS],
            water=[*(float(v) for v in self.water), float(u)],
            shore=[float(v * u) for v in WATER],
        )
