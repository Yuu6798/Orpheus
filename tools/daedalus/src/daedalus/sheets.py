"""Pictures of a character straight from its design: lit, in any posture, laid together from sheets of its blocks.

    daedalus look SPEC OUT --ledger LEDGER
    daedalus look SPEC OUT --ledger LEDGER --views front oblique --poses rest tour main:40

For every posture and view OUT holds a picture with light, shadows and outlines, and `.parts.png` with the number of
the part in every pixel. `board.png` shows all of them. `look.json` has the names behind the numbers and the pixels of
every part. Where a view has a registered sheet, it also names the parts that stand out of the drawing and those next
to places that stay empty. All of that is places and pixels. None of it says whether a figure is good.

With a ledger every block has a sheet of its own in every picture: which of its faces is in front, and how near. So it
is for the pictures that the lights take for their shadows. When the fringe changes, the head is neither made nor
drawn again. Only the shadow that falls on it is. Without a ledger the whole figure is drawn at once. The files are
the same, bit for bit.

The light is that of the plain viewer. `look.finish`, `look.chiaroscuro_rim`, expressions, and brows that show through
the hair are left out. A line that lies exactly as near as a surface is drawn over it, as in the viewer. In a part map
a line counts as a pixel of its part.
"""

import functools
import time

import numpy as np
from PIL import Image

from . import films
from .blocks import Ledger, fingerprint
from .build import figure, main_shot
from .contract import Design, destination, write
from .coords import VIEWS, head_displacement
from .craft.curves import smoothstep
from .craft.reading import misfits
from .craft.viewing import shot, tiles
from .crew import CORES, together
from .geometry.mesh import unit
from .look.npr import styles
from .look.paint import GROUPS, batches
from .measure import reference
from .render import centres, drawing, pixels
from .rig.jacobian import deform

TEXELS = 1024  # along one side of the picture that a light takes
BOUND = (
    "vertices",
    "normals",
    "joints",
    "weights",
    "tangent",
    "aU",
    "aV",
    "gradient_range",
)  # what a posture bends


def along(points, way):
    """points @ way. A product of matrices rounds by where a row stands in the array, this one does not."""
    return points[..., 0] * way[0] + points[..., 1] * way[1] + points[..., 2] * way[2]


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def flesh(base, n, sun, hidden, eye, right, options):
    """`softSkin` of the viewer: soft light, red where it ends, and a gleam."""
    depth, red, sheen, edge = options.T
    toward = (n * sun).sum(1)
    facing = (unit(n + [0, 0, 0.30]) * sun).sum(1)
    through = 1 - smoothstep(-0.04, 0.20, toward) * hidden
    form = 0.5 * (smoothstep(-0.30, 0.62, facing) + smoothstep(-0.30, 1.04, facing))
    side = 1 - np.abs(along(n, eye))
    dip = 0.07 * (1 - smoothstep(-1.0, 0.30, n[:, 2])) + 0.11 * smoothstep(0.45, 1.0, side)
    dark = depth * (0.55 * np.maximum(0, 0.95 - form * (0.17 + 0.83 * through)) + dip)
    warm = red * (0.40 * through * (1 - through) + 0.22 * form * (1 - form))
    dyed = base * np.exp(-dark[:, None] * [0.30, 1.0, 0.97]) * (1 - warm[:, None] * [0.0, 1.0, 0.95])
    h = np.maximum(0, (n * unit(sun + eye)).sum(1))
    rear = 0.7796 * right + 0.4145 * np.cross([0, 0, 1.0], right) + [0, 0, 0.4695]
    rim = np.maximum(
        0.42 * smoothstep(0.70, 0.96, side) * smoothstep(-0.1, 0.7, along(n, rear)),
        0.50 * smoothstep(0.58, 0.82, side) * smoothstep(0.12, 0.55, n[:, 2]) * through,
    )
    gleam = sheen * through * (0.26 * h**26 + 0.42 * h**200) + edge * rim
    much = np.clip(gleam * smoothstep(0.5, 0.78, base[:, 1] / np.maximum(base[:, 0], 0.02)), 0, 1)
    return dyed + ([1.0, 0.985, 0.98] - dyed) * much[:, None]


def _area_normals(points, faces):
    if not len(faces):
        return np.zeros((len(points), 3))
    a, b, c = np.moveaxis(points[faces].astype(float), 1, 0)
    normal = np.cross(b - a, c - a)
    total = np.zeros((len(points), 3))
    for column in faces.T:
        np.add.at(total, column, normal)
    return total


def _rotate_normals(normals, before, after, faces):
    area0, area1 = _area_normals(before, faces), _area_normals(after, faces)
    n0, n1 = np.linalg.norm(area0, axis=1), np.linalg.norm(area1, axis=1)
    ok = (n0 > 1e-18) & (n1 > 1e-18) & np.any(area0 != area1, axis=1)
    if not ok.any():
        return normals
    out = normals.copy()
    u, v = area0[ok] / n0[ok, None], area1[ok] / n1[ok, None]
    source = normals[ok].astype(float)
    dot = np.einsum("ni,ni->n", u, v)
    axis = np.cross(u, v)
    sin = np.linalg.norm(axis, axis=1)
    half = (sin < 1e-12) & (dot < 0)
    if half.any():
        basis = np.eye(3)[np.argmin(np.abs(u[half]), axis=1)]
        axis[half] = np.cross(u[half], basis)
    axis /= np.maximum(1e-30, np.linalg.norm(axis, axis=1, keepdims=True))
    around = axis * np.einsum("ni,ni->n", axis, source)[:, None]
    moved = around + (source - around) * dot[:, None] + np.cross(axis, source) * sin[:, None]
    out[ok] = (moved / np.maximum(np.linalg.norm(moved, axis=1, keepdims=True), 1e-30)).astype(normals.dtype)
    return out


class Stage:
    """A `build.Figure` before the camera and in its lights."""

    def __init__(self, doll, book):
        self.doll, self.book, self.mesh, self.coords = doll, book, doll.mesh, doll.assembly.coords
        self.runs = book.runs(doll.mesh, doll.parts)
        self.part = doll.mesh["part"][doll.mesh["faces"][:, 0]]  # of every face
        self.draws, self.maps = drawing(doll.mesh, doll.paint)
        paint, own = doll.paint, (doll.mesh["part_names"], doll.mesh["materials"])
        self.of = styles(*own, paint.materials, doll.look, paint.pixels.shape[1::-1])
        self.height = self.coords.px_to_m * self.coords.floor_row
        group, kind, casts, width = self.of["style"].T
        self.group, self.kind, bare = group.astype(int), kind.astype(int), self.of["ramp"][:, 3] > 0
        self.shaded = (self.kind < 2) & ~bare
        self.casts = casts.astype(int)[:, None] >> np.arange(len(GROUPS)) & 1 > 0
        self.lined = width > 0
        self.pieces = [self._piece(*run) for run in self.runs]

    def _piece(self, name, _, v, faces):
        """The points of a run, what tells them apart, and the bones that they hang on."""
        mesh = self.mesh
        first = int(mesh["gradient_range"][v.start, 0])
        more = slice(first, first + int(mesh["gradient_range"][v, 1].sum()))
        piece = {k: mesh[k][v] for k in BOUND} | dict(gradient_extra=mesh["gradient_extra"][more])
        tri = mesh["faces"][faces] - np.int32(v.start)
        used = np.union1d(piece["joints"], piece["gradient_extra"][:, 0].astype(int)).astype(int)
        return name, v, tri, piece, functools.cache(lambda: fingerprint(piece)), used

    def bent(self, matrices, cloth=None):
        """Points and normals in a posture. Every run is bent on its own."""
        if matrices is None:
            return self.mesh["vertices"], self.mesh["normals"]

        def bend(run):
            name, v, tri, piece, stamp, used = run
            off = None if cloth is None else cloth[v]
            if off is not None and not np.any(off):
                off = None

            def make():
                points, normals = deform(piece, matrices)
                if off is not None:
                    moved = points + off
                    normals = _rotate_normals(normals, points, moved, tri)
                    points = moved
                return dict(points=points, normals=normals)

            return self.book.keep(
                "poses", lambda: [stamp(), used, matrices[used], *(() if off is None else (off,))], make, name
            )

        made = together(bend, self.pieces)
        return tuple(np.concatenate([m[k] for m in made]) for k in ("points", "normals"))

    def front(self, chosen, screen, near, size):
        """The nearest of the chosen faces in every pixel or -1, and how near it is."""
        faces, before = np.flatnonzero(chosen), np.r_[0, np.cumsum(chosen)]
        some = dict(self.mesh, faces=self.mesh["faces"][faces])
        runs = [(name, p, v, slice(int(before[f.start]), int(before[f.stop]))) for name, p, v, f in self.runs]
        draws = list(batches(some, self.doll.paint.materials)) if len(faces) else []
        face, z = self.book.sight(runs)(some, draws, self.maps, screen, near, *size)
        return np.where(face < 0, -1, faces[face]) if len(faces) else face, z

    # ---- Light

    def rays(self, points, group, anchor):
        """Places in the picture of a light, from 0 to 1: across, up, and away from it."""
        way = np.array(self.doll.look["lights"][group])
        x = unit(np.cross([0, 0, 1.0], way))
        span, p = 0.72 * self.height, points - anchor
        return [along(p, w) / span * 0.5 + 0.5 for w in (x, unit(np.cross(way, x)), -way)]

    def lights(self, points, matrices):
        """(the middle of all pictures of the lights, {group: how far from its light the first thing is})"""
        hips = self.doll.skeleton.rest[0]
        anchor = np.array([0, 0, self.height / 2])
        if matrices is not None:
            anchor = anchor + head_displacement(hips, matrices[0])

        def reach(group):
            x, y, away = self.rays(points, group, anchor)
            screen = np.stack((x, y), axis=1) * TEXELS
            return -self.front(self.casts[self.part, group], screen, -away, (TEXELS, TEXELS))[1]

        groups = np.unique(self.group[self.shaded]).tolist()
        return anchor, dict(zip(groups, together(reach, groups), strict=True))

    def hidden(self, points, lit, group, lights):
        """How much of its light does not get to each point, from 0 to 1."""
        anchor, maps = lights
        out = np.zeros(len(points))
        for g in np.unique(group).tolist():
            at = np.flatnonzero(group == g)
            q, own = np.stack(self.rays(points[at], g, anchor), axis=1), np.abs(lit[at])
            slope = np.sqrt(np.maximum(0, 1 - own**2)) / np.maximum(own, 0.18)
            bias = 0.00045 if g == GROUPS.index("face") else 0.00055 + 0.0018 * slope
            hits = np.zeros(len(at))
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    x, y = np.clip(np.floor(q[:, :2] * TEXELS + (i, j)).astype(int), 0, TEXELS - 1).T
                    hits += q[:, 2] >= maps[g][y * TEXELS + x] + bias
            out[at] = np.where(((q >= 0) & (q <= 1)).all(axis=1), hits / 9, 0)
        return out

    def colours(self, face, bary, points, normals, eye, right, lights):
        """The colour of each of these places on the figure, from 0 to 1."""
        tri = self.mesh["faces"][face]
        part = self.part[face]
        n = unit((bary[..., None] * normals[tri]).sum(axis=1))
        place = (bary[..., None] * self.mesh["uv"][tri]).sum(axis=1)
        ball = self.kind[part] == 2  # a matcap is looked up by the way a place faces
        rect, m = self.of["rect"][part[ball]], n[ball]
        place[ball] = rect[:, :2] + rect[:, 2:] * (0.5 + 0.5 * np.stack((along(m, right), m[:, 2]), axis=1))
        base = np.empty((len(face), 3))
        run = np.searchsorted([end for _, end, _, _ in self.draws], face, side="right")
        for i in np.unique(run):
            at, source = run == i, self.maps[self.draws[i][2]]
            h, w = source.shape[:2]
            x, y = pixels(place[at], w, h)
            base[at] = source[h - 1 - y, x, :3]
        pigment = linear(base / 255)

        at = np.flatnonzero(self.shaded[part])
        group, own, m = self.group[part[at]], part[at], n[at]
        sun = np.array(self.doll.look["lights"])[group]
        place = (bary[at][..., None] * points[tri[at]]).sum(axis=1)
        lit = (m * sun).sum(axis=1)
        hidden = self.hidden(place, lit, group, lights)
        low, high, only, _ = self.of["ramp"][own].T
        open_ = (1 - hidden) * np.where(only > 0, 1, np.maximum(lit, 0))
        t = np.clip((open_ - low) / (high - low), 0, 1)
        dark = (1 - t * t * (3 - 2 * t))[:, None]
        cloth = pigment[at] * (1 + (self.of["shade"][own] - 1) * dark)
        soft = self.kind[own] == 1
        cloth[soft] = flesh(
            pigment[at][soft], m[soft], sun[soft], hidden[soft], eye, right, self.of["skin"][own[soft]]
        )
        pigment[at] = cloth
        return srgb(pigment * (bary * self.mesh["ao"][tri]).sum(axis=1)[:, None])

    # ---- Pictures

    def picture(self, points, normals, lights, view, size, origin, scale, shift):
        """(the picture, the number of the part in every pixel or -1)"""
        width, height = size
        c, s = VIEWS[view]
        eye, right = np.array([s, -c, 0.0]), np.array([c, s, 0.0])
        moved = points + shift
        screen = self.coords.project(moved, view, origin, scale)
        face, z = self.front(np.ones(len(self.part), bool), screen, along(moved, eye), size)
        flat = np.flatnonzero(face >= 0)
        out, which = np.zeros((height * width, 4), np.uint8), np.full(height * width, -1, np.int32)
        if len(flat):
            bary = centres(screen, self.mesh["faces"][face[flat]], flat, width)
            rgb = self.colours(face[flat], bary, points, normals, eye, right, lights)
            out[flat] = np.column_stack((np.rint(255 * rgb), np.full(len(flat), 255)))
            which[flat] = self.part[face[flat]]

        own, line = self.mesh["part"], self.mesh["line_width"]
        wide = (line * self.of["style"][own, 3])[:, None]
        moved = moved + normals * wide - eye * self.of["ink"][own, 3:]
        screen = self.coords.project(moved, view, origin, scale)
        a, b, c = screen[self.mesh["faces"]].transpose(1, 0, 2)
        behind = (b - a)[:, 0] * (c - a)[:, 1] > (b - a)[:, 1] * (c - a)[:, 0]  # rows count down
        face, near = self.front(self.lined[self.part] & behind, screen, along(moved, eye), size)
        flat = np.flatnonzero((face >= 0) & (near >= z))
        ink = np.rint(255 * srgb(self.of["ink"][:, :3]))
        which[flat] = self.part[face[flat]]
        out[flat] = np.column_stack((ink[which[flat]], np.full(len(flat), 255)))
        return Image.fromarray(out.reshape(height, width, 4)), which.reshape(height, width)


def postures(words, doll, keep):
    """[(name, the matrices of all bones or None for the figure at rest, whether it walks away)] for --poses.

    rest     as it was built
    tour     every posture of the motion that shows them: {"label": "...", "pose": "tour"} among the motions of the spec
    squat    one of them
    main:40  a frame of the main motion. 0:40 is one of the first of `motions`, 1:40 of the second
    """
    design, coords, chains = doll.assembly.design, doll.assembly.coords, doll.assembly.chains
    config, takes, out = design.data.get("rig", {}), [], {}
    for word in words:
        if word == "rest":
            out[word] = None, None
            continue
        if not takes:
            takes = [films.main(design, doll.skeleton, doll.mesh, keep=keep)]
            takes += films.others(design, doll.skeleton, doll.mesh, keep)
        name, colon, number = word.partition(":")
        if colon:
            i = 0 if name == "main" else int(name) + 1 if name.isdecimal() else len(takes)
            found = [(f"{name}-{int(number)}", i, int(number))] if number.isdecimal() and i < len(takes) else []
        else:
            found = [
                (m["name"], i, m["frame"])
                for i, take in enumerate(takes)
                for m in take.marks
                if word in ("tour", m["name"])
            ]
        if not found:
            known = [m["name"] for take in takes for m in take.marks]
            raise ValueError(f"unknown posture {word!r}. This spec has rest, main:FRAME, {known or 'and no tour'}")
        for label, i, frame in found:
            if not 0 <= frame < len(takes[i].base):
                raise ValueError(f"{word}: there are only {len(takes[i].base)} frames")
            out[label] = i, frame
    how = (doll.skeleton, coords, config, chains, keep)
    used = sorted({found[0] for found in out.values() if found[0] is not None})

    def solve(i):
        if i:
            return films.beside(takes[i], *how), None
        return main_shot(doll.assembly, takes[0], doll.skeleton, doll.mesh, coords, config, keep)

    solved = dict(zip(used, together(solve, used), strict=True))
    size = len(doll.mesh["vertices"])

    def frame_cloth(cloth, frame):
        if cloth is None:
            return None
        ids, offsets = cloth
        delta = offsets[frame]
        if not np.any(delta):
            return None
        dense = np.zeros((size, 3), delta.dtype)
        dense[ids] = delta
        return dense

    return [
        (label, None, False, None)
        if i is None
        else (
            label,
            solved[i][0][frame],
            bool((takes[i].report or {}).get("travel")),
            frame_cloth(solved[i][1], frame),
        )
        for label, (i, frame) in out.items()
    ]


def look(spec, target, ledger=None, views=None, poses=None, height=720, agent_sheet=False):
    """The pictures of a design. views: names, all those of the spec if left out. poses: see `postures`. height: pixels
    of the picture of a whole posture. agent_sheet: also write `agent_sheet.png` + `agent_sheet.json` with top/oblique/XOR views."""
    start, book = time.perf_counter(), Ledger(ledger)
    design = Design.load(spec)
    context = design.context()
    with destination(target) as folder:
        doll = figure(design, book)
        stage, bones = Stage(doll, book), doll.skeleton
        made = round(time.perf_counter() - start, 2)
        names, pictures, rows = doll.mesh["part_names"].tolist(), [], []
        frames = stage.coords.cameras(design.data)

        def light(stand):
            points, normals = stage.bent(stand[1], stand[3])
            return points, normals, stage.lights(points, stand[1])

        def draw(job):
            (pose, matrices, away, _), lit, view = job
            place = shot(stage.coords, design.data, view, bones.names, bones.rest, matrices, away, height)
            image, which = stage.picture(*lit, view, *place)
            file = f"{pose}_{view}"
            book.picture(np.asarray(image), folder / f"{file}.png")
            book.picture((which + 1).astype(np.uint16), folder / f"{file}.parts.png")
            numbers, counts = np.unique(which[which >= 0], return_counts=True)
            pixels = {names[i]: int(n) for i, n in zip(numbers, counts, strict=True)}
            told = dict(file=f"{file}.png", map=f"{file}.parts.png", pose=pose, view=view, parts=pixels)
            if pose == "rest" and "sheet" in frames.get(view, {}):
                sheet = reference(design, frames[view])
                paper = sheet.getextrema()[3][0] >= 128
                told.update({"sheet": "on paper: name its mask"} if paper else misfits(sheet, which, names))
            return told, image

        stands, sides = postures(poses or ["rest"], doll, book.keep), list(views or frames)
        for i in range(0, len(stands), CORES):  # no more postures at once, each of them takes room
            some = stands[i : i + CORES]
            jobs = [(s, lit, v) for s, lit in zip(some, together(light, some), strict=True) for v in sides]
            drawn = together(draw, jobs)
            pictures += [told for told, _ in drawn]
            named = [(f"{told['pose']}  {told['view']}", image) for told, image in drawn]
            rows += [named[k : k + len(sides)] for k in range(0, len(named), len(sides))]
        tiles(rows).save(folder / "board.png")
        agent_report = None
        if agent_sheet:
            from .agent_sheet import write_daedalus_agent_sheet

            agent_report = write_daedalus_agent_sheet(design, doll, folder, pictures)
        book.close(doll.look)
        blocks = {name: block["parts"] for name, block in book.blocks.items()}
        record = dict(schema_version="daedalus-look/0.1", accepted=False, parts=names, blocks=blocks)
        write(folder / "look.json", record | dict(edges=book.edges, pictures=pictures))
        if context != design.context():
            raise ValueError("recipe, engine or inputs changed while the pictures were made")
    seconds = dict(figure=made, all=round(time.perf_counter() - start, 2))
    out = dict(
        accepted=False, pictures=len(pictures), misfits=short(pictures), seconds=seconds, ledger=book.told()
    )
    if agent_report is not None:
        out["agent_sheet"] = agent_report
    return out


def short(pictures, most=5):
    """The parts with the most pixels beside the drawing, for every picture that has one."""
    return {
        p["file"]: {k: dict(pixels=p[k]["pixels"], parts=p[k]["parts"][:most]) for k in ("spill", "gap")}
        for p in pictures
        if "spill" in p
    }
