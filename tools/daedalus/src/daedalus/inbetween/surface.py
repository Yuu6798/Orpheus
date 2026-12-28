"""Look every visible point up in the drawings that show it, instead of bending a drawing.

The take supplies the pose of every frame and only the drawings are scarce. So a turn has no limit,
and what no drawing shows is counted, not guessed silently.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree

from ..coords import VIEWS, Coords
from ..look.paint import colour as rgb
from ..render import render
from ..rig.skinning import LEVELS, blend

SHOWN = 0.25  # of the four neighbouring pixels
FAR = 3.0  # enlarged more than this counts as stretched


@dataclass(frozen=True)
class Camera:
    """The fixed orthographic window of the plan."""

    coords: Coords
    view: str
    size: tuple[int, int]
    origin: tuple[float, float]
    scale: float

    @property
    def pixel(self):
        """The width of a pixel in metres."""
        return self.coords.px_to_m / self.scale

    def smaller(self, factor):
        width, height = (-(-n // factor) for n in self.size)
        x, y = self.origin
        return Camera(self.coords, self.view, (width, height), (x / factor, y / factor), self.scale / factor)


@dataclass(frozen=True)
class Line:
    """An outline belongs to the view, not to the surface. It is left out of the drawings and drawn anew."""

    width: float
    ink: str

    @property
    def reach(self):
        return self.width / 2 + 1

    def draw(self, pixels, distance):
        """Along every contour of a frame, half the width on either side."""
        share = np.clip(self.width / 2 + 0.5 - distance, 0, 1)[..., None]
        ink = np.array(rgb(self.ink), float)
        under = np.where(pixels[..., 3:] > 0, pixels[..., :3], ink)
        colour = under + (ink - under) * share
        alpha = np.maximum(pixels[..., 3:] / 255, share)
        return np.rint(np.concatenate((colour, alpha * 255), axis=-1)).astype(np.uint8)


def kinds(mesh):
    """The number of the material of every part."""
    return np.unique(mesh["materials"], return_inverse=True)[1]


@dataclass
class Pose:
    """One frame on the sheet: where the vertices fall, and which face is in front at every pixel."""

    screen: np.ndarray
    depth: np.ndarray
    which: np.ndarray
    front: np.ndarray
    area: np.ndarray
    slope: np.ndarray
    pixels: np.ndarray

    def slack(self, faces, pixel):
        """The depth that may differ within a neighbourhood of a pixel. A steep face needs more."""
        return pixel * (1.5 + np.minimum(self.slope[faces], 8))

    def contour(self, mesh, pixel):
        """The distance in pixels to the nearest outline: the silhouette, or a step in depth inside it.

        Near its own edge a smooth surface falls away steeply. Faces that touch are never a step.
        """
        ink = self.which >= 0
        front, slope = np.where(ink, self.front, 0), np.where(ink, self.slope[self.which], 0)
        corners = mesh.get("seam", np.arange(len(mesh["vertices"])))[mesh["faces"]]
        jump = np.zeros(ink.shape, bool)
        for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            cut = ink[a] != ink[b]
            step = abs(front[a] - front[b]) > pixel * (1.5 + 2 * np.minimum(slope[a], slope[b]))
            y, x = np.nonzero(step & ~cut)
            one, other = corners[self.which[a][y, x]], corners[self.which[b][y, x]]
            cut[y, x] = ~(one[:, :, None] == other[:, None, :]).any((1, 2))
            jump[a] |= cut
            jump[b] |= cut
        return ndimage.distance_transform_edt(~jump) + 0.5 if jump.any() else np.full(ink.shape, np.inf)

    def painted(self, mesh, distance, line):
        """The pixels whose paint counts. Beside a line it is not to be trusted, for a hand is never exact.

        A material that is nowhere wider than that has only its middle, like a ribbon. Paint that the
        line covers entirely is not needed.
        """
        ink = self.which >= 0
        if line is None:
            return ink
        kind = kinds(mesh)[mesh["part"][mesh["faces"][np.where(ink, self.which, 0), 0]]]
        middle = np.zeros(kind.max() + 1)
        np.maximum.at(middle, kind[ink], distance[ink])
        return ink & (distance > np.clip(middle - 0.5, line.width / 2 - 0.5, line.reach)[kind])


@dataclass
class Drawing(Pose):
    """A pose with its paint. cover: the share of the surface a pixel shows. trust: less near an outline."""

    cover: np.ndarray
    trust: np.ndarray


def pose(mesh, paint, matrices, camera):
    posed = blend(mesh["vertices"], mesh["joints"], mesh["weights"] / LEVELS, matrices)
    which = np.empty(camera.size[::-1], np.int32)
    front = np.empty(camera.size[::-1])
    window = camera.coords, camera.view, camera.size, camera.origin, camera.scale
    picture = render(dict(mesh, vertices=posed), paint, *window, which=which, depth=front)
    c, s = VIEWS[camera.view]
    screen = camera.coords.project(posed, camera.view, camera.origin, camera.scale)
    depth = posed @ np.array([s, -c, 0.0])
    corners = np.column_stack((screen, depth / camera.pixel))[mesh["faces"]]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    slope = np.hypot(normal[:, 0], normal[:, 1]) / np.maximum(abs(normal[:, 2]), 1e-9)
    return Pose(screen, depth, which, front, normal[:, 2], slope, np.asarray(picture))


def drawn(mesh, now, pixel, line=None, pixels=None):
    """Take a frame as a drawing, with its own paint or a supplied picture of the same size.

    A picture by hand does not follow the mesh to the pixel, so the paint close to an outline comes last.
    """
    pixels = now.pixels if pixels is None else pixels
    distance = now.contour(mesh, pixel)
    cover = pixels[..., 3] / 255 * now.painted(mesh, distance, line)
    return Drawing(**vars(replace(now, pixels=pixels)), cover=cover, trust=cover * np.clip(distance / 3, 0.1, 1))


@dataclass
class Points:
    """Places on the mesh: a face, the shares of its corners and the side it turns to the camera."""

    faces: np.ndarray
    shares: np.ndarray
    area: np.ndarray

    def __getitem__(self, chosen):
        return Points(self.faces[chosen], self.shares[chosen], self.area[chosen])


def visible(mesh, now, limit=None):
    """What the camera sees in a frame: the pixels, and one point for each. A limit takes an even sample."""
    flat = np.flatnonzero(now.which >= 0)
    if limit and len(flat) > limit:
        flat = flat[np.arange(limit) * len(flat) // limit]
    faces = now.which.reshape(-1)[flat]
    a, b, c = now.screen[mesh["faces"][faces]].transpose(1, 0, 2)
    y, x = np.divmod(flat, now.which.shape[1])
    (bx, by), (cx, cy), (px, py) = (b - a).T, (c - a).T, (np.column_stack((x, y)) + 0.5 - a).T
    area = now.area[faces]
    u, v = (px * cy - py * cx) / area, (py * bx - px * by) / area
    return flat, Points(faces, np.column_stack((1 - u - v, u, v)), area)


def neighbours(mesh, points, drawing, pixel):
    """The four pixels of a drawing around each point, how much they show, and how far they are enlarged.

    A pixel only counts if the same part lies there at the same depth. So nothing leaks from whatever
    hides the point, and the inside of a sleeve never takes the paint of the outside.
    """
    corners = mesh["faces"][points.faces]
    xy = np.einsum("ij,ijk->ik", points.shares, drawing.screen[corners]) - 0.5
    depth = np.einsum("ij,ij->i", points.shares, drawing.depth[corners])
    part, slack = mesh["part"][corners[:, 0]], drawing.slack(points.faces, pixel)
    height, width = drawing.which.shape
    base = np.floor(xy).astype(int)
    there = drawing.area[points.faces]
    facing = there * points.area > 0
    flat, shares = np.zeros((4, len(xy)), int), np.zeros((4, len(xy)))
    for i, step in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        x, y = (base + step).T
        inside = facing & (x >= 0) & (y >= 0) & (x < width) & (y < height)
        flat[i] = np.where(inside, y * width + x, 0)
        face = drawing.which.reshape(-1)[flat[i]]
        same = inside & (face >= 0) & (mesh["part"][mesh["faces"][face, 0]] == part)
        same &= abs(drawing.front.reshape(-1)[flat[i]] - depth) < slack
        shares[i] = same * np.prod(1 - abs(xy - base - step), axis=1)
    return flat, shares, np.sqrt(abs(points.area) / np.maximum(abs(there), 1e-9))


def sight(mesh, points, drawing, pixel):
    """How far a drawing enlarges each point that it shows. The rest is infinitely far."""
    flat, shares, enlarged = neighbours(mesh, points, drawing, pixel)
    return np.where((shares * drawing.cover.reshape(-1)[flat]).sum(0) > SHOWN, enlarged, np.inf)


def fill(mesh, xy, faces, colour, shown):
    """Paint what no drawing shows like the nearest place that is shown: of its part, of its material, or any."""
    part, kind = mesh["part"][mesh["faces"][faces, 0]], kinds(mesh)
    for name in np.unique(part[~shown]):
        here = ~shown & (part == name)
        pools = (shown & (part == name), shown & (kind[part] == kind[name]), shown)
        pool = np.flatnonzero(next(p for p in pools if p.any()))
        colour[here] = colour[pool[KDTree(xy[pool]).query(xy[here])[1]]]


def compose(mesh, now, drawings, frame, pixel, line=None):
    """Mix the drawings on both sides by time and by how squarely they show a point.

    The others are asked for what these two do not show, or show at too steep an angle. Returns the picture,
    and how far each point was enlarged, for the points whose paint counts.
    """
    flat, points = visible(mesh, now)
    before = max((k for k in drawings if k <= frame), default=None)
    after = min((k for k in drawings if k > frame), default=None)
    near = {k: 1.0 for k in (before, after) if k is not None}
    if before is not None and after is not None:
        near = {before: (after - frame) / (after - before), after: (frame - before) / (after - before)}
        near = {k: weight for k, weight in near.items() if weight}  # its own frame needs no other drawing
    best, total, colour = np.full(len(flat), np.inf), np.zeros(len(flat)), np.zeros((len(flat), 3))
    for k in [*near, *sorted(drawings.keys() - near, key=lambda k: (abs(k - frame), k))]:
        drawing = drawings[k]
        part = np.arange(len(flat)) if k in near else np.flatnonzero(best > FAR)
        around, shares, enlarged = neighbours(mesh, points[part], drawing, pixel)
        shown = (shares * drawing.cover.reshape(-1)[around]).sum(0) > SHOWN
        weight = near.get(k, 1.0) * shown / np.maximum(enlarged, 1) ** 2
        shares = shares * drawing.trust.reshape(-1)[around] * weight
        colour[part] += np.einsum("kn,knc->nc", shares, drawing.pixels.reshape(-1, 4)[around, :3])
        total[part] += shares.sum(0)
        best[part] = np.where(shown, np.minimum(best[part], enlarged), best[part])
    distance = np.empty(0) if line is None else now.contour(mesh, pixel)
    free = now.painted(mesh, distance, line).reshape(-1)[flat]
    shown = total > 0
    if shown.any():
        colour[shown] /= total[shown, None]
        fill(mesh, np.column_stack(np.divmod(flat, now.which.shape[1])), points.faces, colour, shown)
    elif free.any():
        # A sliver at the edge of the window, which the planner missed. It still counts as unseen.
        known = np.concatenate([d.pixels[d.cover > 0, :3] for d in drawings.values()])
        if not len(known):
            raise ValueError(f"no drawing shows anything of frame {frame}")
        colour[:] = known.mean(0)
    pixels = np.zeros((now.which.size, 4), np.uint8)
    pixels[flat, :3] = np.clip(np.rint(colour), 0, 255)
    pixels[flat, 3] = 255
    pixels = pixels.reshape(*now.which.shape, 4)
    return (pixels if line is None else line.draw(pixels, distance)), best[free], points[free]
