"""Drawings with light on them.

The take tells where every place of the figure was in every drawing. So the light can be found from how the
same places differ between the drawings, taken off, and put back the way it falls in the wanted frame.
Only the take and the drawings are read.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse

from ..coords import VIEWS
from ..geometry.mesh import area_vectors, normals, unit
from ..render import drawing as runs_of
from ..render import fragments, solid
from ..rig.skinning import LEVELS
from .surface import FAR, SHOWN, Points, kinds, neighbours, visible

CELLS = 25  # along each side of the table of the directions that a surface can face
FLOOR = 0.004  # keeps the logarithm of black finite
FEATHER = 16  # pixels over which a drawing fades out towards its own contours
NEAR = 8  # drawings that are always asked, the closest poses first
SOFT = 2  # pixels of the shadow map around a place
# A drawing has lost most of its say when the pose is this far off (on average, in units of the size of the figure),
# the surface faces this many degrees elsewhere, or the light on it differs by a third (SHADED is its inverse square).
CLOSE, TURNED, SHADED = 0.3, 16, 10


def tones(colour):
    """The logarithm of the light that a colour of 0 to 255 stands for."""
    c = np.asarray(colour, float) / 255
    return np.log(np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4) + FLOOR)


def colours(tone):
    c = np.maximum(np.exp(tone) - FLOOR, 0)
    return 255 * np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def way(turn, height):
    """Towards the light: right, up and towards the camera. A turn of 0 is the camera's side, 90 its right."""
    t, h = np.deg2rad([turn, height])
    return np.array([np.sin(t) * np.cos(h), np.sin(h), np.cos(t) * np.cos(h)])


class Body:
    """The figure in metres, in the space where its light stands still: that of the camera, or of a bone."""

    def __init__(self, mesh, camera, bone=None):
        c, s = VIEWS[camera.view]
        self.mesh, self.pixel, self.bone = mesh, camera.pixel, bone
        self.axes = np.array([[c, s, 0], [0, 0, 1], [s, -c, 0]], float)
        rest, faces = mesh["vertices"], mesh["faces"]
        self.rest = mesh["normals"] if "normals" in mesh else normals(rest, faces, mesh.get("seam"))
        across = area_vectors(rest, faces)
        self.flip = np.where(np.einsum("ij,ij->i", across, self.rest[faces].sum(1)) < 0, -1.0, 1.0)
        self.area = np.linalg.norm(across, axis=1) / 2

    def still(self, matrices):
        """Turns rows from the space of the camera to that of the light."""
        if self.bone is None:
            return np.eye(3)
        u, _, v = np.linalg.svd(self.axes @ matrices[self.bone, :3, :3] @ self.axes.T)
        return u @ v

    def places(self, now, matrices, pixel=None):
        pixel = pixel or self.pixel
        return np.column_stack((now.screen * [pixel, -pixel], now.depth)) @ self.still(matrices)

    def turned(self, matrices):
        joints, weights = self.mesh["joints"], self.mesh["weights"] / LEVELS
        bent = np.zeros_like(self.rest)
        for bone, weight in zip(joints.T, weights.T, strict=True):
            bent += weight[:, None] * np.einsum("nij,nj->ni", matrices[bone, :3, :3], self.rest)
        return (unit(bent) @ self.axes.T @ self.still(matrices)).astype(np.float32)

    def on(self, values, points):
        return np.einsum("ij,ijk->ik", points.shares, values[self.mesh["faces"][points.faces]])

    def facing(self, turned, points):
        """The normal of the side that the points turn to the camera."""
        side = np.where(points.area < 0, 1.0, -1.0) * self.flip[points.faces]
        return unit(self.on(turned, points)) * side[:, None]

    def scatter(self, count):
        """About so many places, spread evenly over the surface at rest."""
        ends = np.cumsum(self.area)
        faces = np.searchsorted(ends, (np.arange(count) + 0.5) * ends[-1] / count).clip(0, len(ends) - 1)
        u, v = (np.arange(count) * np.array([[0.7548776662466927], [0.5698402909980532]])) % 1
        u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
        return Points(faces, np.column_stack((1 - u - v, u, v)), np.ones(count))


def there(mesh, paint):
    """A test for places on faces: False where a texture has a hole. None if no texture has any."""
    draws, maps = runs_of(mesh, paint)
    if not any(cutoff for *_, cutoff in draws):
        return None
    ends = [end for _, end, _, _ in draws]

    def whole(faces, shares):
        runs, keep = np.searchsorted(ends, faces, side="right"), np.ones(len(faces), bool)
        for run in np.unique(runs):
            _, _, key, cutoff = draws[run]
            if cutoff:
                at = runs == run
                keep[at] = solid(mesh, maps[key], cutoff, mesh["faces"][faces[at]], shares[at])
        return keep

    return whole


class Shadow:
    """How far the figure rises towards the light, on a grid across it. What lies deeper gets none."""

    def __init__(self, towards, places, texel, faces=None, whole=None):
        side = unit(np.cross([0.0, 1.0, 0.0] if abs(towards[1]) < 0.99 else [0.0, 0.0, 1.0], towards))
        self.axes = np.stack((side, np.cross(towards, side), towards))
        spot = places @ self.axes.T
        self.low = np.array([column.min() for column in spot[:, :2].T])
        reach = np.array([column.max() for column in spot[:, :2].T]) - self.low
        self.texel = max(texel, reach.max() / 4000)
        self.size = np.ceil(reach / self.texel).astype(int) + 1
        self.top = np.full(self.size.prod(), -np.inf, np.float32)
        flat = (spot[:, :2] - self.low) / self.texel
        if faces is None:
            x, y = flat.astype(int).T
            rise = spot[:, 2].astype(np.float32)  # the type of the grid: with another one, `at` is far slower
            np.maximum.at(self.top, y * self.size[0] + x, rise)
        else:
            for at, face, shares in fragments(flat, faces, *self.size.tolist()):
                rise = (spot[faces[face], 2] * shares).sum(1).astype(np.float32)
                np.maximum.at(self.top, at, rise if whole is None else np.where(whole(face, shares), rise, -np.inf))

    def open(self, places, normal):
        """1 where the light arrives, 0 in the shadow of something else, and between them at its edge."""
        spot = (places + 1.3 * self.texel * normal) @ self.axes.T
        x, y = np.floor((spot[:, :2] - self.low) / self.texel).astype(int).T
        free = np.zeros(len(spot))
        for dy in range(-SOFT, SOFT + 1):
            for dx in range(-SOFT, SOFT + 1):
                at = np.clip(y + dy, 0, self.size[1] - 1) * self.size[0] + np.clip(x + dx, 0, self.size[0] - 1)
                free += self.top[at] <= spot[:, 2] + self.texel * (1.3 + 0.7 * max(abs(dx), abs(dy)))
        return free / (2 * SOFT + 1) ** 2


def cells(normal, lit, kind=None, tables=1):
    """Which cells of the table light each row: four around its normal, in the light and in the shadow.

    All directions lie on a square like an unfolded octahedron, with the far side at its corners.
    """
    spread = normal / np.maximum(abs(normal).sum(1, keepdims=True), 1e-9)
    folded = (1 - abs(spread[:, 1::-1])) * np.where(spread[:, :2] < 0, -1, 1)
    x, y = (np.where(spread[:, 2:] < 0, folded, spread[:, :2]).T + 1) / 2 * (CELLS - 1)
    i, j = np.minimum(x.astype(int), CELLS - 2), np.minimum(y.astype(int), CELLS - 2)
    u, v = x - i, y - j
    flat = i * CELLS + j + np.array([[0], [1], [CELLS], [CELLS + 1]])
    flat = np.concatenate((flat, flat + CELLS**2))
    if kind is not None:
        flat += kind * 2 * CELLS**2
    share = np.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v))
    share = np.concatenate((share * lit, share * (1 - lit)))
    rows = np.arange(0, flat.size + 1, 8)
    return sparse.csr_array((share.T.ravel(), flat.T.ravel(), rows), shape=(len(lit), tables * 2 * CELLS**2))


@dataclass
class Seen:
    """The same places in several drawings, one row for each place in each drawing that shows it."""

    drawing: np.ndarray
    place: np.ndarray
    kind: np.ndarray
    tone: np.ndarray
    weight: np.ndarray
    normal: np.ndarray
    where: np.ndarray

    def thin(self, step):
        keep = self.place % step == 0
        return Seen(*(column[keep] for column in vars(self).values()))


def gather(body, drawings, places, turned, kind, limit):
    """Look up what each drawing shows in all of them."""
    rows, count = [], 0
    for drawing in drawings.values():
        _, points = visible(body.mesh, drawing, limit)
        for k, other in drawings.items():
            around, shares, enlarged = neighbours(body.mesh, points, other, body.pixel)
            weight = shares * other.trust.reshape(-1)[around]
            total = weight.sum(0)
            at = np.flatnonzero(total / np.maximum(enlarged, 1) ** 2 > 0.02)
            some = points[at]
            colour = np.einsum("kn,knc->nc", weight[:, at], other.pixels.reshape(-1, 4)[around[:, at], :3])
            rows.append(
                (
                    np.full(len(at), k),
                    count + at,
                    kind[some.faces],
                    tones(colour / total[at, None]),
                    total[at] / np.maximum(enlarged[at], 1) ** 2,
                    body.facing(turned[k], some),
                    body.on(places[k], some),
                )
            )
        count += len(points.faces)
    seen = Seen(*(np.concatenate(column) for column in zip(*rows, strict=True)))
    often = np.bincount(seen.place, minlength=count)[seen.place] > 1
    order = np.flatnonzero(often)[np.argsort(seen.drawing[often], kind="stable")]
    return Seen(*(column[order] for column in vars(seen).values()))


def smooth(table, total, count, prior, rounds=12):
    """Fill the thin cells from the cells around them, and what is thin altogether from the prior."""
    shape = -1, 2, CELLS, CELLS, 3
    count = count.reshape(*shape[:-1], 1)
    pull = 0.6 * max(float(np.median(count[count > 0])) if count.any() else 0.0, 1e-6)
    hold = 0.0 if prior is None else 0.3 * pull
    prior = 0.0 if prior is None else prior.reshape(shape)
    total, table = total.reshape(shape), table.reshape(shape)
    for _ in range(rounds):
        padded = np.pad(table, ((0, 0), (0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        around = (
            padded[:, :, 2:, 1:-1] + padded[:, :, :-2, 1:-1] + padded[:, :, 1:-1, 2:] + padded[:, :, 1:-1, :-2]
        ) / 4
        table = (total + pull * around + hold * prior) / (count + pull + hold)
    return table.reshape(-1, 3)


def settle(seen, lit, rounds, tables=1, prior=None):
    """Split every tone into the paint of its place and the light on it. Returns the light by the way a surface
    faces, and how far the drawings are still apart."""
    grid = cells(seen.normal, lit, seen.kind if tables > 1 else None, tables)
    given = None if prior is None else np.tile(prior, (tables, 1))
    table = np.zeros((grid.shape[1], 3)) if given is None else given
    _, place = np.unique(seen.place, return_inverse=True)
    mass = np.bincount(place, seen.weight)
    whose = sparse.csr_array((np.ones(len(place)), place, np.arange(len(place) + 1)), shape=(len(place), len(mass)))
    for step in range(rounds + 1):
        shade = grid @ table
        paint = whose.T @ (seen.weight[:, None] * (seen.tone - shade)) / mass[:, None]
        light = seen.tone - paint[place]
        miss = np.maximum.reduce(abs(light - shade).T)
        if step == rounds:
            break
        weight = seen.weight / (1 + (miss / 0.25) ** 2)
        count = grid.T @ weight
        table = smooth(table, grid.T @ (weight[:, None] * light), count, given)
        if given is None:
            table = table - (table * count[:, None]).sum(0) / max(count.sum(), 1e-9)
    return table, float((seen.weight * np.minimum(miss, 0.5)).sum() / max(seen.weight.sum(), 1e-9))


def find(seen, bodies, finest):
    """The direction whose shades and shadows leave the drawings least apart. bodies: places over the figure.

    With fewer rounds, or with one table for all materials, a light on the other side of the figure can win.
    """
    known, tables = {}, int(seen.kind.max()) + 1
    cuts = {k: np.flatnonzero(seen.drawing == k) for k in bodies}
    texel = {k: max(np.ptp(body, axis=0).max() / 220, finest) for k, body in bodies.items()}

    def at(turn, height):
        return round((turn + 180) % 360 - 180, 1), round(float(np.clip(height, -88, 88)), 1)

    def apart(light):
        if light not in known:
            lit = np.empty(len(seen.place))
            for k, body in bodies.items():
                shadow = Shadow(way(*light), body, texel[k])
                lit[cuts[k]] = shadow.open(seen.where[cuts[k]], seen.normal[cuts[k]])
            known[light] = settle(seen, lit, 15, tables)[1]
        return known[light]

    def climb(light, steps):
        for step in steps:
            better = None
            while better != light:
                light = better or light
                turn, height = light
                wide = step / max(np.cos(np.deg2rad(height)), 0.3)
                around = (
                    at(turn + wide, height),
                    at(turn - wide, height),
                    at(turn, height + step),
                    at(turn, height - step),
                )
                better = min((light, *around), key=apart)
        return light

    around, few = range(-150, 151, 50), (-120, 0, 120)
    rows = (10, around), (40, around), (70, few), (-20, around), (-50, few)
    first = sorted((at(turn, height) for height, turns in rows for turn in turns), key=apart)
    best = climb(min((climb(light, (20, 10)) for light in first[:3]), key=apart), (5, 2.5))
    # The scores are rough. The bottom of a bowl through all of them within 10 degrees is closer than the lowest.
    narrow = np.cos(np.deg2rad(best[1]))
    near = [((turn - best[0] + 180) % 360 - 180, height - best[1], known[turn, height]) for turn, height in known]
    u, v, score = np.array(near).T * [[narrow], [1], [1]]
    weight = np.sqrt(np.clip(1 - (u**2 + v**2) / 100, 0, 1))
    bowl = np.column_stack((np.ones(len(u)), u, v, u**2, u * v, v**2))
    _, *slope, uu, uv, vv = np.linalg.lstsq(bowl * weight[:, None], score * weight, rcond=None)[0]
    bend = np.array([[2 * uu, uv], [uv, 2 * vv]])
    if np.linalg.eigvalsh(bend).min() <= 0:
        return best
    down = -np.linalg.solve(bend, slope)
    down *= min(1, 5 / max(np.hypot(*down), 1e-9))
    return at(best[0] + down[0] / narrow, best[1] + down[1])


class Light:
    """The light of the drawings: its direction, what it does to each material, and the drawings without it."""

    def __init__(self, mesh, paint, camera, drawings, matrices, given=None, bone=None):
        """bone: the number of the bone that carries the light. Without one it stays with the camera."""
        self.mesh, self.drawings, self.whole = mesh, drawings, there(mesh, paint)
        self.body = body = Body(mesh, camera, bone)
        self.kind = kinds(mesh)[mesh["part"][mesh["faces"][:, 0]]]
        turned = {k: body.turned(matrices[k]) for k in drawings}
        self.texel = 1.5 * camera.pixel
        cloud = body.scatter(int(np.clip(4 * body.area.sum() / self.texel**2, 20000, 300000)))
        if self.whole is not None:
            cloud = cloud[self.whole(cloud.faces, cloud.shares)]
        places = {k: body.places(d, matrices[k]) for k, d in drawings.items()}
        figures = {k: body.on(p, cloud) for k, p in places.items()}
        seen = gather(body, drawings, places, turned, self.kind, 100000 // len(drawings))
        if not len(seen.place):
            raise ValueError("the light needs two drawings that show the same places")
        self.before = settle(seen, np.ones(len(seen.place)), 0)[1]
        self.turn, self.height = given or find(seen.thin(1 + len(seen.place) // 90000), figures, self.texel)
        lit, shown = np.empty(len(seen.place)), {}
        for k, drawing in drawings.items():
            shadow = self.shadow(places[k])
            at = seen.drawing == k
            lit[at] = shadow.open(seen.where[at], seen.normal[at])
            flat, points = visible(mesh, drawing)
            normal = body.facing(turned[k], points)
            shown[k] = flat, points.faces, normal, shadow.open(body.on(places[k], points), normal)
        pooled = settle(seen, lit, 20)[0]
        self.table, self.after = settle(seen, lit, 12, int(self.kind.max()) + 1, pooled)
        few = np.arange(0, len(cloud.faces), max(1, len(cloud.faces) // 1500))
        self.cloud = cloud[few]
        self.shapes = {k: self.shape(figure[few]) for k, figure in figures.items()}
        self.bare = {k: self.strip(drawing, *shown.pop(k)) for k, drawing in drawings.items()}

    def found(self):
        """Its direction, and how far the drawings are apart without it and with it."""
        apart = dict(before=round(self.before, 4), after=round(self.after, 4))
        return dict(turn_deg=float(self.turn), height_deg=float(self.height), apart=apart)

    def shadow(self, places):
        return Shadow(way(self.turn, self.height), places, self.texel, self.mesh["faces"], self.whole)

    @staticmethod
    def shape(figure):
        """The same size and the same middle for every pose, so that only the pose counts."""
        q = figure - figure.mean(0)
        return q / np.sqrt((q**2).sum(1).mean())

    def shade(self, faces, normal, lit):
        return cells(normal, lit, self.kind[faces], int(self.kind.max()) + 1) @ self.table

    def strip(self, drawing, flat, faces, normal, lit):
        """The paint of a drawing without its light, and how each of its pixels faced and was lit."""
        size = drawing.which.size
        paint, faced = np.zeros((size, 3), np.float16), np.zeros((size, 3), np.int8)
        bright = np.zeros(size, np.uint8)
        tone = tones(drawing.pixels.reshape(-1, 4)[flat, :3]) - self.shade(faces, normal, lit)
        paint[flat], faced[flat], bright[flat] = colours(tone), np.rint(normal * 127), np.rint(lit * 255)
        far = drawing.contour(self.mesh, self.body.pixel).reshape(-1)
        trust = drawing.cover.reshape(-1) * np.clip(far / FEATHER, 0.02, 1)
        return paint, faced, bright, trust.astype(np.float32)

    def mix(self, now, pixel, matrices, points, flat, frame, skip=None):
        """The colours of the points in a frame, whether a drawing knows them, and how far they were enlarged.

        A drawing counts more the closer its pose, the way the surface faced and the light on it are to the frame.
        """
        mesh, body = self.mesh, self.body
        places = body.places(now, matrices, pixel)
        normal = body.facing(body.turned(matrices), points)
        lit = self.shadow(places).open(body.on(places, points), normal)
        shape = self.shape(body.on(places, self.cloud))
        apart = {k: np.linalg.norm(q - shape, axis=1).mean() for k, q in self.shapes.items() if k != skip}
        first = 1 if frame in apart else NEAR  # its own frame needs no other drawing
        n = len(points.faces)
        total, paint, firm, best = np.zeros(n), np.zeros((n, 3)), np.zeros(n), np.full(n, np.inf)
        for rank, k in enumerate(sorted(apart, key=lambda k: (k != frame, apart[k], k))):
            part = np.arange(n) if rank < first else np.flatnonzero((firm < 0.5) | (best > FAR))
            drawing, (bare, faced, bright, trust) = self.drawings[k], self.bare[k]
            around, shares, enlarged = neighbours(mesh, points[part], drawing, body.pixel)
            cover = (shares * drawing.cover.reshape(-1)[around]).sum(0)
            ok = cover > SHOWN
            part, around, shares, enlarged = part[ok], around[:, ok], shares[:, ok], np.maximum(enlarged[ok], 1)
            weight = shares * trust[around]
            mass = weight.sum(0)
            faced = unit(np.einsum("kn,knc->nc", weight, faced[around].astype(np.float32)))
            turn = np.degrees(np.arccos(np.clip((faced * normal[part]).sum(1), -1, 1)))
            dark = (weight * bright[around]).sum(0) / np.maximum(mass, 1e-12) / 255 - lit[part]
            unlike = (turn / TURNED) ** 2 + (apart[k] / CLOSE) ** 2 + SHADED * dark**2
            count = (unlike + 0.01) ** -1.5 / enlarged**2
            total[part] += count * mass
            paint[part] += np.einsum("kn,knc->nc", weight * count, bare[around].astype(np.float32))
            solid = (shares * drawing.trust.reshape(-1)[around]).sum(0) / cover[ok] / np.sqrt(enlarged)
            firm[part], best[part] = np.maximum(firm[part], solid), np.minimum(best[part], enlarged)
        shown = total > 0
        paint[shown] /= total[shown, None]
        known = self.mend(points.faces, flat, now.which.shape[1], paint, firm, shown)
        return colours(tones(paint) + self.shade(points.faces, normal, lit)), known, best

    def mend(self, faces, flat, width, paint, firm, shown):
        """What the drawings show only at a rim, or not at all, goes on with the paint of the same part around it."""
        part = self.mesh["part"][self.mesh["faces"][faces, 0]]
        y, x = np.divmod(flat, width)
        share = np.where(shown, np.clip((firm - 0.1) / 0.4, 0, 1), 0)
        known = shown.copy()
        for name in np.unique(part[share < 1]):
            here = np.flatnonzero(part == name)
            solid, weak = here[share[here] >= 1], here[share[here] < 1]
            if len(solid) < 12:
                continue
            row, column = y - y[here].min(), x - x[here].min()
            ink = np.zeros((row[here].max() + 1, column[here].max() + 1, 4), np.float32)
            ink[row[solid], column[solid], :3], ink[row[solid], column[solid], 3] = paint[solid], 1
            guess, got = np.zeros((len(weak), 3)), np.zeros(len(weak))
            at = np.stack((row[weak], column[weak])).astype(float)
            for _ in range(6):  # ever wider, on ever smaller pictures
                soft = ndimage.gaussian_filter(ink, (1.5, 1.5, 0), mode="constant")
                soft = np.stack(
                    [ndimage.map_coordinates(c, at, order=1, mode="nearest") for c in soft.transpose(2, 0, 1)]
                )
                more = np.clip(soft[3] / 0.08, 0, 1) * (1 - got)
                guess += (soft[:3] / np.maximum(soft[3], 1e-6) * more).T
                got += more
                if got.min() > 0.99 or min(ink.shape[:2]) < 3:
                    break
                ink = np.pad(ink, ((0, ink.shape[0] % 2), (0, ink.shape[1] % 2), (0, 0)))
                ink = (ink[::2, ::2] + ink[1::2, ::2] + ink[::2, 1::2] + ink[1::2, 1::2]) / 4
                at = (at - 0.5) / 2
            weak, guess = weak[got > 0.5], guess[got > 0.5] / got[got > 0.5, None]
            keep = share[weak, None]
            paint[weak] = paint[weak] * keep + guess * (1 - keep)
            known[weak] = True
        return known
