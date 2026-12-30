"""Look at a finished build without a browser: from any side, in any posture, a part hidden, every part in its colour.

    python -m daedalus.craft.viewing TAKE OUT.png --views front oblique back --poses all
    python -m daedalus.craft.viewing TAKE OUT.png --views portrait --turn 20 --tilt -15 --zoom 2
    python -m daedalus.craft.viewing TAKE OUT.png --views oblique --paint parts --hide "hair.front*"
    python -m daedalus.craft.viewing TAKE --views oblique --at 212 148
    python -m daedalus.craft.viewing TAKE --jumps 12

--at names everything that lies under one pixel of the picture, from the front to the back. --jumps lists the bones
that jerk for a single frame, which no still picture shows. Colours are flat, as in the review pictures of a build:
light, shadows, outlines and gloss are only in the viewer.
"""

import argparse
import colorsys
from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..contract import Design, read
from ..coords import VIEWS, Coords, head_displacement
from ..crew import together
from ..look.paint import Atlas, batches
from ..render import fragments, render, solid
from ..rig.skinning import LEVELS, blend

PAINTS = ("colour", "clay", "parts")
ROOM = 1.32  # heights of the figure that a picture of a whole posture covers, with 0.04 of them under the floor


def colours(n):
    """One colour for every part, always the same one, far from those of its neighbours in the list."""
    return np.array(
        [
            [
                round(255 * v)
                for v in colorsys.hsv_to_rgb(i * 0.618034 % 1, 0.45 + 0.2 * (i % 3), 1 - 0.18 * (i % 2))
            ]
            for i in range(n)
        ]
    )


def shot(coords, spec, view, bones, joints, matrices=None, away=False, height=720):
    """Size, origin and scale of a picture, and how far the figure is carried back into it.

    A posture gets a picture of its own with room around it, unless the frame of the view follows the head.
    joints: where the bones lie at rest. away: the figure walks through the room.
    """
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}, use {list(VIEWS)}")
    frames, shift, tall = coords.cameras(spec), np.zeros(3), coords.floor_row
    if view in frames and (matrices is None or frames[view]["follow_head"]):
        frame = frames[view]
        if matrices is not None:
            head = list(bones).index("Head")
            shift = -head_displacement(joints[head], matrices[head])
        return frame["size"], frame["origin"], frame.get("scale", 1), shift
    scale = height / (ROOM * tall)
    if away and matrices is not None:
        shift = -head_displacement(joints[0], matrices[0]) * (1, 1, 0)
    return [height, height], [height / 2, height - 1.04 * tall * scale], scale, shift


def tiles(rows, gap=18):
    """One picture of rows of (label, picture)."""
    wide = [max(row[k][1].width for row in rows if k < len(row)) for k in range(max(map(len, rows)))]
    high = [max(im.height for _, im in row) + gap for row in rows]
    out = Image.new("RGB", (sum(wide), sum(high)), (236, 236, 240))
    pen, font = ImageDraw.Draw(out), ImageFont.load_default(13)
    for j, row in enumerate(rows):
        for k, (label, tile) in enumerate(row):
            x, y = sum(wide[:k]), sum(high[:j])
            out.paste(tile, (x, y + gap), tile)
            pen.text((x + 4, y + 1), label, (40, 40, 60), font=font)
    return out


class Viewing:
    def __init__(self, take):
        take = Path(take)
        self.spec = Design.load(take / "source" / "spec.json").data
        self.coords = Coords(**self.spec["coords"])
        self.paint = Atlas.load(take)
        with np.load(take / "model.npz") as file:
            self.mesh = {k: file[k] for k in file.files}
        with np.load(take / "poses.npz") as file:
            self.matrices = file["matrices"]
        self.parts = self.mesh["part_names"].tolist()
        self.colours = colours(len(self.parts))
        self.marks = {m["name"]: m["frame"] for m in read(take / "playback.json").get("marks", [])}
        bones = read(take / "skeleton.json")
        self.bones, self.joints = bones["names"], np.array(bones["rest"], float)
        self.above = np.array(bones["parent"])
        gait = take / "gait.json"
        self.away = gait.is_file() and read(gait)["travel"]  # walks through the room, and out of a fixed picture

    # -------------------------------------------------------------------------------------------- what to draw
    def frame(self, pose):
        """The number of a frame from the name of a posture, or None for the figure as it was built."""
        if pose is None or isinstance(pose, (int, np.integer)):
            count = len(self.matrices)
            if pose is not None and not -count <= pose < count:
                raise ValueError(f"there are only {count} frames")
            return pose
        if pose not in self.marks:
            raise ValueError(f"unknown posture {pose!r}, this build has {list(self.marks) or 'none'}")
        return self.marks[pose]

    def chosen(self, only=(), hide=()):
        """Which parts to draw. Names may hold * and ?."""
        for pattern in (*only, *hide):
            if not any(fnmatch(n, pattern) for n in self.parts):
                raise ValueError(f"no part is called {pattern!r}")
        return np.array(
            [
                (not only or any(fnmatch(n, p) for p in only)) and not any(fnmatch(n, p) for p in hide)
                for n in self.parts
            ]
        )

    def shaped(self, pose=None, only=(), hide=()):
        """The mesh of one posture with some of its parts."""
        mesh, frame = dict(self.mesh), self.frame(pose)
        if only or hide:
            keep = self.chosen(only, hide)[mesh["part"][mesh["faces"][:, 0]]]
            if not keep.any():
                raise ValueError("nothing is left to draw")
            mesh["faces"] = mesh["faces"][keep]
        if frame is not None:
            m, points, normals = self.matrices[frame], [], []
            for i in range(0, len(mesh["vertices"]), 65536):
                at = slice(i, i + 65536)
                joints, shares = mesh["joints"][at], mesh["weights"][at] / LEVELS
                points.append(blend(mesh["vertices"][at], joints, shares, m))
                normals.append(np.einsum("nk,nkij,nj->ni", shares, m[joints, :3, :3], mesh["normals"][at]))
            mesh["vertices"], normals = np.concatenate(points), np.concatenate(normals)
            mesh["normals"] = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return mesh

    def camera(self, view, pose=None, *, turn=0.0, tilt=0.0, box=None, zoom=1.0, height=720):
        """Size, origin and scale of a picture, and the turn of the figure that brings this side to the front."""
        frame = self.frame(pose)
        matrices = None if frame is None else self.matrices[frame]
        size, origin, scale, shift = shot(
            self.coords, self.spec, view, self.bones, self.joints, matrices, self.away, height
        )
        x0, y0, x1, y1 = box or (0, 0, *size)
        # The figure turns about the middle of the picture
        middle = self.coords.floor_row - ((y0 + y1) / 2 - origin[1]) / scale
        centre = np.array([0, 0, middle * self.coords.px_to_m])
        origin = [(o - a) * zoom for o, a in zip(origin, (x0, y0), strict=True)]
        size = [max(1, round((x1 - x0) * zoom)), max(1, round((y1 - y0) * zoom))]
        a, b = np.arctan2(*VIEWS[view][::-1]) + np.radians(turn), np.radians(tilt)
        around = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        over = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        return dict(size=size, origin=origin, scale=scale * zoom), (over @ around, centre, shift)

    @staticmethod
    def faced(mesh, way):
        turn, centre, shift = way
        return dict(
            mesh, vertices=(mesh["vertices"] + shift - centre) @ turn.T + centre, normals=mesh["normals"] @ turn.T
        )

    # -------------------------------------------------------------------------------------------- pictures
    def draw(self, view="front", pose=None, *, paint="colour", only=(), hide=(), **camera):
        """One picture. turn, tilt: degrees, to the figure's left and up. box: in pixels of the picture without it."""
        if paint not in PAINTS:
            raise ValueError(f"unknown paint {paint!r}, use {PAINTS}")
        shot, way = self.camera(view, pose, **camera)
        mesh = self.faced(self.shaped(pose, only, hide), way)
        if paint != "parts":
            return render(mesh, self.paint, self.coords, "front", **shot, clay={} if paint == "clay" else None)
        which, clay = self.which(mesh, shot)
        shade = clay[..., :1] / 241.0
        out = np.zeros_like(clay)
        out[..., :3] = np.rint(np.clip(self.colours[which] * (0.35 + 0.65 * shade), 0, 255))
        out[..., 3] = np.where(which < 0, 0, 255)
        return Image.fromarray(out)

    def which(self, mesh, shot):
        """The number of the part in every pixel, -1 where there is none, and the picture in clay."""
        face = np.empty(shot["size"][::-1], int)
        clay = np.asarray(render(mesh, self.paint, self.coords, "front", **shot, clay={}, which=face))
        return np.where(face < 0, -1, mesh["part"][mesh["faces"][face, 0]]), clay

    def seen(self, view="front", pose=None, *, only=(), hide=(), **camera):
        """[(part, its colour in a picture with `paint="parts"`, pixels)], the largest first."""
        shot, way = self.camera(view, pose, **camera)
        which, _ = self.which(self.faced(self.shaped(pose, only, hide), way), shot)
        parts, counts = np.unique(which[which >= 0], return_counts=True)
        rows = [
            (self.parts[i], "#%02x%02x%02x" % tuple(self.colours[i]), int(n))
            for i, n in zip(parts, counts, strict=True)
        ]
        return sorted(rows, key=lambda row: -row[2])

    def under(self, x, y, view="front", pose=None, *, only=(), hide=(), **camera):
        """[(part, millimetres behind the first one, whether its front shows)] for everything under one pixel."""
        shot, way = self.camera(view, pose, **camera)
        mesh = self.faced(self.shaped(pose, only, hide), way)
        points, faces = mesh["vertices"], mesh["faces"]
        screen = self.coords.project(points, "front", shot["origin"], shot["scale"]) - [x, y]
        found, maps = [], {"paint.png": self.paint.pixels, **self.paint.images}
        for first, end, key, cutoff in batches(mesh, self.paint.materials):
            for _, i, w in fragments(screen, faces[first:end], 1, 1):
                keep = solid(mesh, maps[key], cutoff, faces[first + i], w) if cutoff else slice(None)
                i, w = first + i[keep], w[keep]
                tri = points[faces[i]]
                normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                deep = np.einsum("nk,nk->n", w, tri[..., 1])
                found += zip(deep, mesh["part"][faces[i, 0]], normal[:, 1] < 0, strict=True)
        found.sort(key=lambda hit: hit[0])
        first = found[0][0] if found else 0.0
        return [(self.parts[p], round(1000 * float(d - first), 2), bool(front)) for d, p, front in found]

    def board(self, poses=(None,), views=("front",), **options):
        """Pictures side by side: a row for every posture and a column for every view."""
        made = iter(together(lambda one: self.draw(*one, **options), [(v, p) for p in poses for v in views]))
        return tiles([[(v if p is None else f"{p}  {v}", next(made)) for v in views] for p in poses])

    # -------------------------------------------------------------------------------------------- motion
    def jumps(self, most=12, *, beyond=0.05):
        """[(bone, frame, mm)]: the frame where each bone is furthest from where the frames around it put it.

        It is the distance from the curve through the two frames before and the two after, for a point `beyond`
        metres past the joint, less the largest such distance three to five frames away: a quick movement bends
        there as well, a jump does not. A sudden stop counts too, with a third of its speed. A large one is not
        always a fault: go and look at that frame.
        """
        up = np.where(self.above < 0, 0, self.above)
        way = self.joints - self.joints[up]
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        tips = np.column_stack((self.joints + beyond * way, np.ones(len(way))))
        at = np.einsum("tnij,nj->tni", self.matrices[:, :, :3], tips)
        if len(at) < 5:
            raise ValueError("the motion is too short to look for jumps")
        off = at[2:-2] - (4 * (at[1:-3] + at[3:-1]) - at[:-4] - at[4:]) / 6
        off = 1000 * np.linalg.norm(off, axis=2)
        wide = np.pad(off, ((5, 5), (0, 0)))
        over = off - np.max([wide[5 + k : 5 + k + len(off)] for k in (-5, -4, -3, 3, 4, 5)], axis=0)
        worst = over.argmax(axis=0)
        rows = [
            (n, int(t) + 2, round(float(over[t, i]), 2))
            for i, (n, t) in enumerate(zip(self.bones, worst, strict=True))
        ]
        return sorted(rows, key=lambda row: -row[2])[:most]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m daedalus.craft.viewing", description=(__doc__ or "").split("\n")[0]
    )
    parser.add_argument("take", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--views", nargs="+", default=["front"], metavar="VIEW")
    parser.add_argument("--turn", type=float, default=0.0, help="degrees further round, to the figure's left")
    parser.add_argument("--tilt", type=float, default=0.0, help="degrees from above, or from below if negative")
    parser.add_argument("--poses", nargs="+", metavar="NAME", help="all, or some of a build with the pose tour")
    parser.add_argument("--frames", type=int, nargs="+", metavar="N", help="frames of the motion, from 0")
    parser.add_argument("--paint", choices=PAINTS, default="colour")
    parser.add_argument("--only", nargs="+", default=(), metavar="PART")
    parser.add_argument("--hide", nargs="+", default=(), metavar="PART")
    parser.add_argument("--box", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--height", type=int, default=720, help="pixels of a picture of a whole posture")
    parser.add_argument("--at", type=float, nargs=2, metavar=("X", "Y"), help="name what lies under this pixel")
    parser.add_argument("--jumps", type=int, metavar="N")
    args = parser.parse_args(argv)
    if args.out is None and args.at is None and args.jumps is None:
        parser.error("give a picture to write, --at or --jumps")
    look = Viewing(args.take)
    poses = [None] if not (args.poses or args.frames) else [*(args.poses or []), *(args.frames or [])]
    if args.poses == ["all"]:
        poses = [*look.marks, *(args.frames or [])]
        if not look.marks:
            parser.error('this build has no named postures: write "pose": "tour" in its design')
    camera = dict(turn=args.turn, tilt=args.tilt, box=args.box, zoom=args.zoom, height=args.height)
    parts = dict(only=args.only, hide=args.hide)
    if args.jumps:
        for bone, frame, mm in look.jumps(args.jumps):
            print(f"{bone}  frame {frame}  {mm} mm")
    if args.at:
        for pose in poses:
            for view in args.views:
                print(view if pose is None else f"{pose} {view}")
                for part, mm, front in look.under(*args.at, view, pose, **parts, **camera):
                    print(f"  {mm:8.2f} mm  {part}{'' if front else '  (seen from behind)'}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        look.board(poses, args.views, paint=args.paint, **parts, **camera).save(args.out)
        if args.paint == "parts":
            for pose in poses:
                for view in args.views:
                    print(view if pose is None else f"{pose} {view}")
                    for part, colour, pixels in look.seen(view, pose, **parts, **camera)[:40]:
                        print(f"  {colour}  {pixels:7d} px  {part}")


if __name__ == "__main__":
    main()
