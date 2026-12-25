"""Expressions, last part: the table of faces, how faces are mixed, and how one becomes another.

`lids` and `mouth` build shapes. A part carries them as moves of the standing face, named "channel.shape": "eyeL.joy",
"browR.up", "mouth.a". A face names one shape for every channel, so shapes are shared between faces and two eyes may
differ. What cannot be a move goes along as numbers: the iris, its lights, tears, and marks on the skin.

Three rules keep the face whole. Shapes are differences to the standing face and are added with weights whose sum is
never above 1. A change starts from where the face is now, so it may be broken off at any time. A blink does not add
to an eye, it takes its place: an eye that is half closed already would be pushed through the lower lid.

viewer/faces.js is the twin of `Player`. tests/test_moods.py compares them.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..contract import write
from .gaze import LOOK, SAMPLES, Tile

SCHEMA = "daedalus-faces/0.1"
CHANNELS = ("eyeL", "eyeR", "browL", "browR", "mouth")
REST = "rest"
BLINK = "blink"
VOWELS = ("a", "i", "u", "e", "o")
MARKS = 8  # the viewer has room for so many
# Seconds. Brows start, eyes and mouth follow: (wait, time). `quick` is the time of the eyes in a sudden face
PACE: dict[str, Any] = dict(
    brow=[0.0, 0.20],
    eye=[0.03, 0.20],
    mouth=[0.05, 0.20],
    look=[0.02, 0.24],
    quick=0.15,
    blink=[0.075, 0.12, 0.29],  # closed, opens, open
    say=0.12,
    hold=0.42,  # from one vowel to the next
    hush=0.16,
    follow=0.18,  # how far the lids sink when the eyes look down
)
# VRM 1.0 has fixed names for some expressions, and for the vowels and the blink
PRESETS = ("happy", "angry", "sad", "relaxed", "surprised")


def moves(channel, shapes, make, standing=None):
    """The points of one part in every shape: {"eyeL.joy": points}, for `Frame.part(moves=...)`.

    shapes   {name: lines or lips}. make(lines) builds the part, make(None) its standing form
    standing   the finished standing part, when it has been worked on since. It takes only what the lines change
    """
    first = make(None).points
    base = first if standing is None else np.asarray(standing.points, float)
    return {f"{channel}.{name}": base + (make(lines).points - first) for name, lines in shapes.items()}


@dataclass
class Mark:
    """A piece of picture that comes and goes on a finished skin: blush, the shadow of a frown, a painted mouth line.

    part     name of the part it lies on
    tile     its picture. The box is in picture addresses of that part: (left, top, right, bottom), top at v=1
    multiply   True darkens and tints the finished skin, white leaves it alone. False replaces its colour
    closed   True ties it to the closed mouth instead of the numbers of a face
    """

    name: str
    part: str
    tile: Tile
    multiply: bool = True
    closed: bool = False

    @classmethod
    def cut(cls, name, part, picture, blank=(255, 255, 255), *, margin=2, **more):
        """From a picture laid out like that of the skin (`pen.Field.on`), cut to where it differs from `blank`,
        a colour or another picture."""
        p = np.asarray(picture, float)
        rows, columns = np.nonzero((np.abs(p - np.asarray(blank, float)) > 0.5).any(axis=2))
        if not len(rows):
            raise ValueError(f"the mark {name} is empty")
        h, w = p.shape[:2]
        y0, y1 = max(rows.min() - margin, 0), min(rows.max() + 1 + margin, h)
        x0, x1 = max(columns.min() - margin, 0), min(columns.max() + 1 + margin, w)
        box = x0 / w, 1 - y0 / h, x1 / w, 1 - y1 / h
        return cls(name, part, Tile(p[y0:y1, x0:x1], tuple(float(v) for v in box)), **more)


class Cast:
    """The expressions of one character. Give it to `Assembly.expressions` when all of them are named.

    gaze    `gaze.Gaze` of the eyes, or None for eyes with a fixed picture
    plates  names of the parts that show it: (left eye, right eye) of the character
    shut    shapes of an eye that is closed already. A blink leaves them alone
    marks   up to eight `Mark` pieces, in the order in which they are laid on the skin
    pace    changes to `PACE`
    """

    def __init__(self, *, gaze=None, plates=("eye.L", "eye.R"), shut=(), marks=(), pace=None):
        self.gaze, self.plates, self.marks = gaze, tuple(plates), list(marks)
        self.shut, self.pace = list(dict.fromkeys([*shut, BLINK])), dict(PACE, **(pace or {}))
        self.vowels, self.rims, self.faces = {}, {"L": {}, "R": {}}, {}
        if len(self.marks) > MARKS or len({m.name for m in self.marks}) < len(self.marks):
            raise ValueError(f"at most {MARKS} marks, each with its own name")
        if unknown := set(self.pace) - set(PACE):
            raise ValueError(f"unknown times {sorted(unknown)}")
        self.face(REST, "ふつう")

    def lids(self, side, shapes, edges):
        """The edges of the lids of one eye, "L" or "R", in every shape. edges(lines, away) returns the rows of the
        upper and the lower one, as `Lids.rims` does. The shadow of the lid and the tears follow them."""
        if self.gaze is None:
            raise ValueError("the edges of the lids are only used with a gaze: Cast(gaze=...)")
        for name, lines in {REST: None, **shapes}.items():
            self.rims[side][name] = [self.gaze.sample(lambda a, i=i, x=lines: edges(x, a)[i]) for i in (0, 1)]

    def face(self, name, label="", *, eyes=REST, brows=REST, mouth=REST, look=None, wet=0.0, marks=None, quick=False,
             over=None, over_eye=0.0, slow=1.0, vrm=None):  # fmt: skip
        """One line of the table.

        eyes, brows   one shape, or (left, right) of the character
        look    dict(iris=, pupil=, lights=) for `Gaze.look`, or a pair of them
        wet     tears, 0..1. marks is {name: strength}
        quick   a sudden face: the eyes move faster, and no blink hides the change
        over    how far brows and mouth go beyond their place before they settle. over_eye does it for the lids
        slow    factor for all times
        vrm     name of the VRM preset that this face fills, see `PRESETS`
        """
        if name in self.faces:
            raise ValueError(f"the face {name} is named twice")
        if vrm is not None and vrm not in PRESETS:
            raise ValueError(f"VRM knows the expressions {PRESETS}")
        if vrm is not None and any(f["vrm"] == vrm for f in self.faces.values()):
            raise ValueError(f"two faces fill the VRM expression {vrm}")
        strengths = dict(marks or {})
        if unknown := set(strengths) - {m.name for m in self.marks if not m.closed}:
            raise ValueError(f"unknown marks {sorted(unknown)}")
        both = [look or {}] * 2 if look is None or isinstance(look, dict) else list(look)
        eye = [
            self.gaze.look(side, **q) if self.gaze else [0.0] * LOOK for side, q in zip((1, -1), both, strict=True)
        ]
        self.faces[name] = dict(
            label=label or name,
            eyes=[eyes] * 2 if isinstance(eyes, str) else list(eyes),
            brows=[brows] * 2 if isinstance(brows, str) else list(brows),
            mouth=mouth,
            look=[
                *eye[0],
                *eye[1],
                float(wet),
                *(float(strengths.get(m.name, 0)) for m in self.marks if not m.closed),
            ],
            quick=bool(quick),
            over=float((0.7 if quick else 0.0) if over is None else over),
            over_eye=float(over_eye),
            slow=float(slow),
            vrm=vrm,
        )
        return self

    def speak(self, **shapes):
        """The mouth shapes of the vowels: speak(a="a", i="i", u="u", e="e", o="o")."""
        if set(shapes) - set(VOWELS):
            raise ValueError(f"vowels are {VOWELS}")
        self.vowels = {v: shapes[v] for v in VOWELS if v in shapes}
        return self

    # ---- For the build
    def shapes(self):
        """Every "channel.shape" that the table uses."""
        used = {f"mouth.{v}" for v in self.vowels.values()}
        for f in self.faces.values():
            names = [*f["eyes"], *f["brows"], f["mouth"]]
            used |= {f"{c}.{s}" for c, s in zip(CHANNELS, names, strict=True) if s != REST}
        return used

    def record(self, mesh, paint=None):
        """The table as the viewer and the exporters read it, checked against the finished mesh. Also its tiles.

        paint is the `Atlas` of the build. In it all plain colours share one picture, so an address on a part with a
        plain colour is another one there.
        """
        have = set(mesh["move_names"].tolist()) if "move_names" in mesh else set()
        if missing := sorted(self.shapes() - have):
            raise ValueError(f"no part carries the shapes {missing}")
        if odd := sorted(n for n in have if n.partition(".")[0] not in CHANNELS or not n.partition(".")[2]):
            raise ValueError(f"moves are named channel.shape with the channels {CHANNELS}, not {odd}")
        blinks = [f"eye{s}.{BLINK}" in have for s in "LR"]
        if any(blinks) and not all(blinks):
            raise ValueError("a blink needs its shape in both eyes")
        parts, tiles, boxes, look = mesh["part_names"].tolist(), {}, {}, None
        plain = {}
        if paint is not None:
            used = zip(parts, mesh["materials"].tolist(), strict=True)
            plain = {part: m for part, m in used if "image" not in paint.materials[m]}
        for m in self.marks:
            if m.part not in parts:
                raise ValueError(f"no part {m.part} for the mark {m.name}")
            tiles["mark." + m.name] = m.tile.picture
            boxes[m.name] = list(m.tile.box)
            if m.part in plain:
                boxes[m.name] = paint.map(plain[m.part], np.reshape(m.tile.box, (2, 2))).ravel().tolist()
        if self.gaze:
            if bare := [name for name in self.plates if name in plain]:
                raise ValueError(f"the eyes {bare} need a material with a picture of its own, see Gaze.picture")
            slide = [_slide(mesh, parts, name) for name in self.plates]
            tiles.update({"gaze.white": self.gaze.white.picture, "gaze.iris": self.gaze.iris.picture})
            rims = {}
            for side, eye in self.rims.items():
                need = {REST} | {n.partition(".")[2] for n in have if n.startswith("eye" + side)}
                if lost := sorted(need - set(eye)):
                    raise ValueError(f"the lids of eye{side} have no edges for {lost}: call Cast.lids")
                rims[side] = {n: [*map(float, eye[n][0]), *map(float, eye[n][1])] for n in sorted(need)}
            look = dict(self.gaze.record(), parts=list(self.plates), slide=slide, samples=SAMPLES, rims=rims)
        sheet, rects = _pack(tiles)
        table = dict(
            schema_version=SCHEMA,
            order=list(self.faces),
            faces=self.faces,
            vowels=self.vowels,
            shut=self.shut,
            blink=all(blinks),
            pace=self.pace,
            gaze=look,
            marks=[
                dict(name=m.name, part=m.part, box=boxes[m.name], multiply=m.multiply, closed=m.closed)
                for m in self.marks
            ],
            tiles=rects,
            accepted=False,
        )
        return table, sheet

    def save(self, folder, mesh, paint=None):
        """Write faces.json and faces.png. Returns the table."""
        table, sheet = self.record(mesh, paint)
        write(Path(folder) / "faces.json", table)
        if sheet is not None:
            Image.fromarray(sheet).save(Path(folder) / "faces.png")
        return table


def _slide(mesh, parts, name):
    # How the picture address of an eye plate grows with its place, so that a moved plate reads from its new place
    if name not in parts:
        raise ValueError(f"no part {name} for the eye")
    own = mesh["part"] == parts.index(name)
    p, uv = mesh["vertices"][own], mesh["uv"][own]
    out = []
    for place, at in ((p[:, 0], uv[:, 0]), (p[:, 2], uv[:, 1])):
        k = np.polyfit(place - place.mean(), at, 1)
        if np.abs(np.polyval(k, place - place.mean()) - at).max() > 1e-4:
            raise ValueError(f"{name} needs picture addresses from eyes.on_box, and a picture of its own")
        out.append(float(k[0]))
    return out


def _pack(tiles, most=8192):
    # One picture for all tiles, side by side and in rows, the first row on top
    if not tiles:
        return None, {}
    size = {k: np.shape(p)[:2] for k, p in tiles.items()}
    order = sorted(size, key=lambda k: (-size[k][0], k))
    wide = min(max(max(w for _, w in size.values()), 2048), most)
    x = y = high = 0
    place = {}
    for k in order:
        h, w = size[k]
        if x + w > wide:
            x, y, high = 0, y + high, 0
        place[k] = x, y
        x, high = x + w, max(high, h)
    if max(w for _, w in size.values()) > most or y + high > most:
        raise ValueError(f"the pictures of the expressions do not fit on {most} pixels")
    wide = max(place[k][0] + size[k][1] for k in order)
    sheet = np.zeros((y + high, wide, 3), np.uint8)
    for k, (x, y) in place.items():
        h, w = size[k]
        sheet[y : y + h, x : x + w] = np.clip(np.rint(np.asarray(tiles[k], float)), 0, 255).astype(np.uint8)
    h, w = sheet.shape[:2]
    return sheet, {k: [x / w, y / h, size[k][1] / w, size[k][0] / h] for k, (x, y) in sorted(place.items())}


# ---- Time
def blink(age, times=PACE["blink"]):
    """How far a blink is closed `age` seconds after it began. Closing is quicker than opening."""
    down, stay, up = times
    if not 0 < age < up:
        return 0.0
    k = age / down if age < down else 1 - (age - stay) / (up - stay)
    k = min(max(k, 0.0), 1.0)
    return k * k * (3 - 2 * k)


class Player:
    """Which shapes a face wears at any moment. table is what `Cast.record` returns."""

    def __init__(self, table):
        self.table, self.name, self.closing = table, REST, -9.0
        start = table["faces"][REST]["look"]
        self.tracks = {c: ({}, {}, -9.0, 1.0, 0.0) for c in CHANNELS}
        self.tracks["look"] = start, start, -9.0, 1.0, 0.0

    @staticmethod
    def _share(track, t):
        _, _, start, time, over = track
        k = min(max((t - start) / time, 0.0), 1.0)
        return 1 + (1 + over) * (k - 1) ** 3 + over * (k - 1) ** 2 if over else k * k * (3 - 2 * k)

    def weights(self, channel, t):
        old, new = self.tracks[channel][:2]
        k = self._share(self.tracks[channel], t)
        out = {} if k == 1 else {s: v * (1 - k) for s, v in old.items()}
        for s, v in new.items():
            out[s] = out.get(s, 0.0) + v * k
        return out

    def look(self, t):
        old, new = self.tracks["look"][:2]
        k = self._share(self.tracks["look"], t)
        return [a + (b - a) * k for a, b in zip(old, new, strict=True)]

    def lead(self, channel, to, t, wait, time, over=0.0):
        """Send a channel on its way from wherever it is now."""
        now = self.look(t) if channel == "look" else self.weights(channel, t)
        self.tracks[channel] = now, to, t + wait, time, over

    def show(self, name, t):
        f, pace = self.table["faces"][name], self.table["pace"]

        def one(shape):
            return {} if shape == REST else {shape: 1.0}

        slow, over, self.name = f["slow"], f["over"], name
        for i, side in enumerate("LR"):
            self.lead("brow" + side, one(f["brows"][i]), t, pace["brow"][0], pace["brow"][1] * slow, over)
            time = pace["quick"] if f["quick"] else pace["eye"][1]
            self.lead("eye" + side, one(f["eyes"][i]), t, pace["eye"][0], time * slow, f["over_eye"])
        self.lead("mouth", one(f["mouth"]), t, pace["mouth"][0], pace["mouth"][1] * slow, over * 0.6)
        self.lead("look", f["look"], t, pace["look"][0], pace["look"][1] * slow)
        if not f["quick"]:
            self.closing = t

    def say(self, vowel, t):
        """Only the mouth changes. None gives it back to the face."""
        if vowel is None:
            shape = self.table["faces"][self.name]["mouth"]
            self.lead("mouth", {} if shape == REST else {shape: 1.0}, t, 0.0, self.table["pace"]["hush"])
        else:
            self.lead("mouth", {self.table["vowels"][vowel]: 1.0}, t, 0.0, self.table["pace"]["say"])

    def state(self, t, lid=0.0, gaze=(0.0, 0.0)):
        """Weights of all shapes and the numbers at time t.

        lid closes both eyes, 0..1. gaze looks to the character's left and down, -1..1.
        """
        table = self.table
        w = {c: self.weights(c, t) for c in CHANNELS}
        times = table["pace"]["blink"]
        lid = max(lid, blink(t - self.closing, times), table["pace"]["follow"] * gaze[1]) if table["blink"] else 0.0
        for c in CHANNELS[:2]:
            close = lid * (1 - min(max(sum(w[c].get(s, 0.0) for s in table["shut"]), 0.0), 1.0))
            if close > 0:
                w[c] = {s: v * (1 - close) for s, v in w[c].items()}
                w[c][BLINK] = w[c].get(BLINK, 0.0) + close
        look = self.look(t)
        if table["gaze"]:
            side, up, down = table["gaze"]["travel"]
            for i, sign in ((0, 1), (LOOK, -1)):
                look[i] += sign * gaze[0] * side
                look[i + 1] += gaze[1] * (down if gaze[1] > 0 else up)
        return dict(weights=w, look=look, closed=1 - min(max(sum(w["mouth"].values()), 0.0), 1.0))

    def busy(self, t):
        """True while something still moves."""
        if t < self.closing + self.table["pace"]["blink"][2]:
            return True
        return any(t < start + time for _, _, start, time, _ in self.tracks.values())


def posed(mesh, weights):
    """The mesh with these weights, {"channel.shape": weight} or the `weights` of `Player.state`.

    For still pictures without the viewer. The eye plates keep their picture, which has to be painted again.
    """
    flat = {}
    for key, value in weights.items():
        flat.update({f"{key}.{s}": w for s, w in value.items()} if isinstance(value, dict) else {key: value})
    names = mesh["move_names"].tolist() if "move_names" in mesh else []  # a face may change by its picture alone
    v = mesh["vertices"].copy()
    for name, w in flat.items():
        i = names.index(name)
        rows = slice(mesh["move_index"][i], mesh["move_index"][i + 1])
        v[mesh["move_vertex"][rows]] += w * mesh["move_offset"][rows]
    return dict(mesh, vertices=v)
