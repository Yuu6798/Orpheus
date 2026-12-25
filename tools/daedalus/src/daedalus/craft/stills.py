"""Expressions without a viewer: still pictures of every face side by side, also half way to it.

    python -m daedalus.craft.stills TAKE OUT.png --view oblique --shares 0.2 0.5 1 --box 150 180 370 300 --zoom 3

A shape that is right at its end can still break on the way: look at 0.2 and 0.5 too. Colours are flat, as in the
review pictures of a build, so holes and streaks show, but neither light nor outlines. The viewer has those. Parts
of the kind "over", such as brows, show through the hair as they do there.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..contract import Design, read
from ..coords import VIEWS, Coords
from ..look.paint import Atlas
from ..render import render
from .gaze import LOOK, SAMPLES, Gaze, Tile
from .moods import BLINK, CHANNELS, REST, VOWELS, posed


def reached(table, name, share=1.0):
    """Weights and numbers on the way from the standing face to a face, a vowel or the blink, like `Player.state`."""
    start = table["faces"][REST]["look"]
    if name in table["faces"]:
        f = table["faces"][name]
        shapes, end = [*f["eyes"], *f["brows"], f["mouth"]], f["look"]
    elif name in table["vowels"]:
        shapes, end = [REST] * 4 + [table["vowels"][name]], start
    elif name == BLINK and table["blink"]:
        shapes, end = [BLINK] * 2 + [REST] * 3, start
    else:
        raise ValueError(f"no face, vowel or blink {name!r}")
    weights = {c: {} if s == REST else {s: float(share)} for c, s in zip(CHANNELS, shapes, strict=True)}
    look = [a + (b - a) * share for a, b in zip(start, end, strict=True)]
    return dict(weights=weights, look=look, closed=1 - sum(weights["mouth"].values()))


class Stills:
    """A finished build whose face can be changed. Eyes and marks are painted again for every state."""

    def __init__(self, take):
        take = Path(take)
        self.table, design = read(take / "faces.json"), Design.load(take / "source" / "spec.json")
        self.look = read(take / "look.json")
        self.coords = Coords(**design.data["coords"])
        self.views = self.coords.cameras(design.data)
        with np.load(take / "model.npz") as file:
            self.mesh = {k: file[k] for k in file.files}
        self.parts = self.mesh["part_names"].tolist()
        materials = read(take / "materials.json")
        images = {
            name: np.asarray(Image.open(take / name))
            for name in sorted({"paint.png", *(m["image"] for m in materials.values() if "image" in m)})
        }
        self.paint = Atlas(images.pop("paint.png"), materials, images)
        sheet, self.gaze = None, None
        if self.table["tiles"]:
            sheet = np.asarray(Image.open(take / "faces.png").convert("RGB"))
        self.tiles = {k: self._cut(sheet, r) for k, r in self.table["tiles"].items()}
        if self.table["gaze"]:
            self.gaze = Gaze.of(self.table["gaze"], self.tiles["gaze.white"], self.tiles["gaze.iris"])

    @staticmethod
    def _cut(sheet, rect):
        h, w = sheet.shape[:2]
        x, y, wide, high = (round(v * n) for v, n in zip(rect, (w, h, w, h), strict=True))
        return sheet[y : y + high, x : x + wide]

    def state(self, state, *, density=None):
        """The mesh and the paint of one state, see `reached` and `moods.Player.state`.

        density is the number of picture pixels per sheet pixel in the eyes. Left out, it is that of the build.
        """
        mesh = posed(self.mesh, state["weights"])
        names, materials, images = list(mesh["materials"]), dict(self.paint.materials), dict(self.paint.images)
        mesh["uv"] = mesh["uv"].copy()

        def own(part, picture):
            # This part alone gets another picture
            i, key = self.parts.index(part), f"still.{part}.png"
            images[key], materials[key] = picture, dict(materials[names[i]], image=key)
            names[i] = key

        if gaze := self.gaze:
            g = self.table["gaze"]
            for i, side in enumerate("LR"):
                part = g["parts"][i]
                rims = {k: np.reshape(v, (2, SAMPLES)) for k, v in g["rims"][side].items()}
                edges = rims[REST] + sum(
                    (w * (rims[s] - rims[REST]) for s, w in state["weights"]["eye" + side].items()), 0.0
                )
                old = materials[names[self.parts.index(part)]]
                most = images[old["image"]].shape[0] / (g["box"][3] - g["box"][1]) if "image" in old else 6.0
                look, wet = state["look"][i * LOOK : (i + 1) * LOOK], state["look"][2 * LOOK]
                eye = gaze.picture(min(density or most, most), *edges, look=look, wet=wet, side=1 - 2 * i)
                own(part, np.rint(eye).astype(np.uint8))
                at = mesh["part"] == self.parts.index(part)
                for k, axis in ((0, 0), (1, 2)):
                    mesh["uv"][at, k] += g["slide"][i][k] * (mesh["vertices"] - self.mesh["vertices"])[at, axis]
        strengths = iter(state["look"][2 * LOOK + 1 :])
        for mark in self.table["marks"]:
            k = min(max(state["closed"] if mark["closed"] else next(strengths), 0.0), 1.0)
            i = self.parts.index(mark["part"])
            old = materials[names[i]].get("image", "paint.png")
            picture = images.get(old, self.paint.pixels).copy()
            h, w = picture.shape[:2]
            x0, y0, x1, y1 = mark["box"]
            c0, c1 = max(int(np.floor(x0 * w)), 0), min(int(np.ceil(x1 * w)), w)
            r0, r1 = max(int(np.floor((1 - y0) * h)), 0), min(int(np.ceil((1 - y1) * h)), h)
            x, y = np.meshgrid((np.arange(c0, c1) + 0.5) / w, 1 - (np.arange(r0, r1) + 0.5) / h)
            new = Tile(self.tiles["mark." + mark["name"]], (x0, y0, x1, y1)).at(x, y)
            here = picture[r0:r1, c0:c1, :3].astype(float)
            here = here * (1 + (new - 1) * k) if mark["multiply"] else here + (255 * new - here) * k
            picture[r0:r1, c0:c1, :3] = np.rint(np.clip(here, 0, 255))
            own(mark["part"], picture)
        mesh["materials"] = np.array(names)
        return mesh, Atlas(self.paint.pixels, materials, images)

    def draw(self, state, view="portrait", *, box=None, zoom=1.0):
        """One picture. box = (left, top, right, bottom) in pixels of the view, as in its picture of the build."""
        frame = self.views[view]
        x0, y0, x1, y1 = box or (0, 0, *frame["size"])
        origin = [(o - a) * zoom for o, a in zip(frame["origin"], (x0, y0), strict=True)]
        size, scale = (round((x1 - x0) * zoom), round((y1 - y0) * zoom)), frame.get("scale", 1) * zoom
        fine = None
        if self.gaze:
            box, slide = self.table["gaze"]["box"], self.table["gaze"]["slide"][0]
            fine = max(2 * scale / self.coords.px_to_m / (abs(slide[1]) * (box[3] - box[1])), 1.0)
        mesh, paint = self.state(state, density=fine)
        picture = render(mesh, paint, self.coords, view, size, origin, scale)
        return self._through(picture, mesh, paint, view, origin, scale)

    def _through(self, picture, mesh, paint, view, origin, scale):
        # The second pass of the viewer: brows come forward through the hair, and fade as the head turns
        brow, (c, s) = self.look["brow"], VIEWS[view]
        full, gone = brow["cosines"]
        t = float(np.clip((c - gone) / (full - gone), 0, 1))
        alpha = brow["alpha"] * t * t * (3 - 2 * t)
        mine = np.isin(mesh["part"], [self.parts.index(n) for n in self.look["lit"].get("over", {})])
        if not (alpha and mine.any()):
            return picture
        at = self.coords.project(mesh["vertices"][mine], view, origin, scale)
        low = np.maximum(np.floor(at.min(axis=0)).astype(int), 0)
        size = np.minimum(np.ceil(at.max(axis=0)).astype(int), picture.size) - low
        if size.min() < 1:
            return picture
        ahead = mesh["vertices"] + mine[:, None] * brow["distance_m"] * np.array([s, -c, 0.0])
        front = render(
            dict(mesh, vertices=ahead), paint, self.coords, view, size.tolist(), np.subtract(origin, low), scale
        )
        corner = tuple(low.tolist())
        picture.paste(Image.blend(picture.crop((*corner, *(low + size).tolist())), front, alpha), corner)
        return picture

    def names(self):
        """Every face, then the vowels and the blink."""
        table = self.table
        names = [*table["order"], *(v for v in VOWELS if v in table["vowels"])]
        return [*names, BLINK] if table["blink"] and BLINK not in names else names

    def board(self, names=None, shares=(1.0,), view="portrait", *, box=None, zoom=1.0, columns=5):
        """Faces side by side. With several shares every face is a column, from its first share down to the last."""
        names, gap = list(names or self.names()), 18
        if len(shares) > 1:
            cells = [(n, s) for s in shares for n in names]
            columns = len(names)
        else:
            cells = [(n, shares[0]) for n in names]
        tiles = [self.draw(reached(self.table, n, s), view, box=box, zoom=zoom) for n, s in cells]
        w, h = tiles[0].size
        rows = -(-len(cells) // columns)
        out = Image.new("RGB", (columns * w, rows * (h + gap)), (236, 236, 240))
        pen, font = ImageDraw.Draw(out), ImageFont.load_default(13)
        for i, ((name, share), tile) in enumerate(zip(cells, tiles, strict=True)):
            x, y = i % columns * w, i // columns * (h + gap)
            out.paste(tile, (x, y + gap), tile)
            pen.text((x + 4, y + 1), name if share == 1 else f"{name} {share:g}", (40, 40, 60), font=font)
        return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m daedalus.craft.stills", description=(__doc__ or "").split("\n")[0]
    )
    parser.add_argument("take", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--view", default="portrait")
    parser.add_argument(
        "--faces", nargs="+", metavar="NAME", help="faces, vowels or blink. All of them if left out"
    )
    parser.add_argument("--shares", type=float, nargs="+", default=[1.0], help="how far on the way, 0 to 1")
    parser.add_argument("--box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--columns", type=int, default=5)
    args = parser.parse_args(argv)
    board = Stills(args.take).board(
        args.faces, args.shares, args.view, box=args.box, zoom=args.zoom, columns=args.columns
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    board.save(args.out)


if __name__ == "__main__":
    main()
