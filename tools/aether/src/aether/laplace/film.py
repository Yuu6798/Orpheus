"""One moment of a figure: where everything is while the shutter is open, how the light falls, and the picture."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from scipy import ndimage

from . import kernels, light, paint
from .paint import tone

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange

NONE = np.empty(0, np.uint8)
THIN = 1.0  # pixels: no line is drawn thinner, it is drawn fainter instead
SIDES = (2048, 4096, 4096, 2048, 2048)  # texels of the shadow maps: face, hair, body, legs, light from behind
ROUGH = (512, 1024, 1024, 512, 512)  # the same for a quick look at the simple shape
WAYS, ROUND_SIDE = 32, 384
REAR = 0.010  # metres (for a figure of 1.6): how soft the edge of the light from behind is


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@dataclass(frozen=True)
class View:
    """A camera at one moment. focal and centre in pixels, y of the centre from the top."""

    eye: np.ndarray
    right: np.ndarray
    up: np.ndarray
    ahead: np.ndarray
    focal: float
    centre: tuple

    @classmethod
    def look(cls, eye, target, focal, size, roll=0.0, shift=(0.0, 0.0)):
        ahead = unit(np.subtract(target, eye))
        right = unit(np.cross(ahead, [0, 0, 1]))
        up = np.cross(right, ahead)
        c, s = math.cos(roll), math.sin(roll)
        right, up = right * c + up * s, up * c - right * s
        return cls(
            np.asarray(eye, float), right, up, ahead, focal, (size[0] / 2 + shift[0], size[1] / 2 + shift[1])
        )

    def row(self, move=(0.0, 0.0), mirror=False, scale=1.0):
        """For the kernels. mirror: the same camera under a mirror at the height 0. scale: of the picture."""
        m = np.array([1, 1, -1.0]) if mirror else np.ones(3)
        f = self.focal * scale
        x, y = (self.centre[0] + move[0]) * scale, (self.centre[1] + move[1]) * scale
        return np.array([*self.eye * m, *self.right * m, *self.up * m, *self.ahead * m, f, f, x, y])


def halton(i, base):
    f, r = 1.0, 0.0
    while i:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def nudges(n, spread=0.36):
    """Places inside and around a pixel, as the Daedalus viewer moves a standing picture."""
    out = np.zeros((n, 2))
    for i in range(1, n):
        r, a = spread * math.sqrt(-2 * math.log(1 - 0.985 * halton(i, 2))), 2 * math.pi * halton(i, 3)
        out[i] = r * math.cos(a), r * math.sin(a)
    return out


def moments(n):
    """When in the open shutter (0..1) each sample is taken. Not in order, so that place and time do not go together."""
    return (np.argsort(np.argsort([halton(i + 1, 2) for i in range(n)], kind="stable")) + 0.5) / n


class Sitter:
    """The figure at one moment, with the light on its points."""

    def __init__(self, figure, sides=SIDES, rough=ROUGH):
        f, n, k = figure, len(figure.rest), len(figure.few)
        self.f = f
        self.open, self.shut, self.middle, self.N, self.trash = (np.empty((n, 3), np.float32) for _ in range(5))
        self.sample = np.empty_like(self.middle) if f.joint_pivots else None
        self.exposure = None
        self.S, self.T, self.E = (np.empty((n, 3), np.float32) for _ in range(3))
        self.nothing, self.every = np.zeros(n, np.float32), np.arange(n)
        self.fewP, self.fewN, self.fewE = (np.empty((k, w), np.float32) for w in (3, 3, 12))
        self.ways = light.sphere(WAYS)
        self.near, self.far = (np.empty((WAYS, ROUND_SIDE**2), np.float32) for _ in range(2))
        self.hull = f.hull.copy()
        self.rooms = np.empty((kernels.bundles(len(f.faces)), 6), np.float32)
        self.flat = np.zeros(len(self.rooms), np.float32)
        self.all_coarse = np.arange(len(f.coarse), dtype=np.int32)
        solid = f.over == 0
        stops = np.stack([*((f.casts >> g & 1).astype(bool) & solid for g in range(light.GROUPS)), solid])
        kinds = np.where(stops, 0, 3).astype(np.uint8)
        self.stops = stops[:, f.part[f.few]]
        self.fine = light.Lamps(f.faces, kinds[:, f.face_part], f.group, f.soft, f.body, sides, REAR)
        self.rough = light.Lamps(
            f.small, kinds[:, f.coarse_part], f.group[f.few], f.soft[f.few], f.body, rough, REAR
        )

    def skin(self, rest, bones, P, N, which=None):
        """Places and directions of all points or of some, one row for each of which."""
        f, which = self.f, self.every if which is None else which
        args = f.normal, f.tangent, f.joints, f.weights, f.slope, f.extra_at, f.extra
        kernels.skin(which, rest, *args, bones, P, N)

    def stand(self, at, shutter, face=None, shot=None):
        """Set the centre and both ends of an exposure for painting and choosing the sample count."""
        f = self.f
        rest = f.shape(face or {})
        self.exposure = (at, shutter, rest, shot) if shutter and f.joint_pivots else None
        cloth = getattr(f, "cloth", None)
        self.bones = f.pose(at, shot)
        self.skin(rest, self.bones, self.middle, self.N)
        if cloth is not None:
            cloth.place(self.middle, at, shot, self.N)
        if shutter:
            self.skin(rest, f.pose(at - shutter / 2, shot), self.open, self.trash)
            self.skin(rest, f.pose(at + shutter / 2, shot), self.shut, self.trash)
            if cloth is not None:
                cloth.place(self.open, at - shutter / 2, shot)
                cloth.place(self.shut, at + shutter / 2, shot)
        else:
            self.open[:], self.shut[:] = self.middle, self.middle
        kernels.rooms(self.open, self.shut, f.faces, self.rooms)
        kernels.folded(self.middle, self.N, f.faces, f.hull, self.hull)

    def positions(self, share):
        """Sample the bones before skinning. A chord between two skinned ends would shorten a rotating limb."""
        if self.exposure is None:
            return self.open, self.shut, share, self.N
        if share == 0.5:
            return self.middle, self.middle, 0.0, self.N
        at, shutter, rest, shot = self.exposure
        f, p, n = self.f, self.sample, self.trash
        t = at + (share - 0.5) * shutter
        self.skin(rest, f.pose(t, shot), p, n)
        if f.cloth is not None:
            f.cloth.place(p, t, shot, n)
        return p, p, 0.0, n

    def lamps(self, ways):
        """Where the lights are now. ways: for face, hair, body, legs and from behind the direction to the light."""
        np.take(self.middle, self.f.few, 0, out=self.fewP)
        np.take(self.N, self.f.few, 0, out=self.fewN)
        lights, views = light.aim(ways, self.fewP, self.rough.group, self.stops, self.f.body)
        self.fine.point(lights, views)
        self.rough.point(lights, views)
        self.lights = self.fine.lights

    def shine(self, out, which=None):
        """The main light and the one from behind, measured at all points or at some: one row for each."""
        self.fine.shine(self.middle, self.N, self.T, out, which)

    def gather(self, colours, few):
        """The light of everything around, measured at a few points: one row of few for each."""
        f = self.f
        views, start, wide = light.around(self.fewP, f.small, self.ways, ROUND_SIDE, f.body, self.near, self.far)
        light.gather(self.fewP, views, self.near, self.far, ROUND_SIDE, start, wide, self.ways, colours, few)

    def surround(self, colours, out):
        """The same, spread to all points."""
        self.gather(colours, self.fewE)
        light.spread(self.f.near, self.f.share, self.fewE, out)


class Screen:
    """Reused memory for pictures of one size."""

    def __init__(self, size):
        self.W, self.H = size
        self.Z = np.empty((self.H, self.W), np.float32)
        self.Zt = np.empty((self.H, self.W), np.float32)
        self.seen = np.empty((self.H, self.W), np.int32)
        self.top = np.empty((self.H, self.W), np.int32)
        self.Ze = np.empty((self.H, self.W), np.float32)
        self.edge = np.empty((self.H, self.W), np.int32)
        self.one = np.empty((self.H, self.W, 3), np.float32)
        blocks = [(v + kernels.BLOCK - 1) // kernels.BLOCK for v in (self.H, self.W)]
        self.low = np.empty(blocks, np.float32)
        self.last = None  # the bundles of faces that were in view in the last picture

    def clear(self):
        self.Z.fill(0)
        self.seen.fill(-1)


def see(sitter, screen, cam, share, line, hand=1, coarse=False):
    """Which face of the figure is seen in each pixel, and which line around it."""
    f, W, H = sitter.f, screen.W, screen.H
    args = sitter.positions(share)
    faces, side = (f.coarse, f.coarse_side) if coarse else (f.faces, f.side)

    def fill(S, which, side, Z, seen):
        start, items = kernels.bins(S, faces, which, side, hand, True, W, H, NONE)
        kernels.fill(S, faces, start, items, W, H, Z, seen)

    kernels.project(*args, sitter.nothing, sitter.nothing, cam, sitter.S)
    if coarse:
        fill(sitter.S, sitter.all_coarse, side, screen.Z, screen.seen)
        return args
    if sitter.exposure is not None:
        # A joint arc can leave the box spanned by its two ends. The mirror above
        # uses all coarse faces, so only the main view needs fresh bounds.
        kernels.rooms(args[0], args[0], faces, sitter.rooms)
        if line:
            kernels.folded(args[0], args[3], faces, f.hull, sitter.hull)
    if screen.last is None:
        screen.last = np.ones(len(sitter.rooms), np.uint8)
    last, more = screen.last, np.empty(len(sitter.rooms), np.uint8)
    fill(sitter.S, kernels.members(last, len(faces)), side, screen.Z, screen.seen)
    kernels.lowest(screen.Z, screen.low)
    looks = cam, W, H, screen.low
    kernels.in_view(sitter.rooms, sitter.flat, sitter.flat, 0.0, *looks, more)
    more &= last ^ 1
    if more.any():
        fill(sitter.S, kernels.members(more, len(faces)), side, screen.Z, screen.seen)
        kernels.lowest(screen.Z, screen.low)
    kernels.in_view(sitter.rooms, sitter.flat, sitter.flat, 0.0, *looks, last)
    if line:
        sitter.width = f.line * np.float32(line)
        kernels.project(*args, sitter.width, f.sink, cam, sitter.E, THIN)
        kernels.in_view(sitter.rooms, f.swell * line, f.back, THIN, *looks, more)
        more &= f.outlined
        screen.Ze[:] = screen.Z
        screen.edge.fill(-1)
        fill(sitter.E, kernels.members(more, len(faces)), sitter.hull, screen.Ze, screen.edge)
    return args


def enough(sitter, cams, least=8, most=32, gap=1.5, centre=None):
    """How many moments a frame needs, so that what moves fast does not fall apart into copies of itself: from one to
    the next, only the fastest hundredth of the points may jump more than gap pixels. cams: the camera when the
    shutter opens and when it closes. For joint arcs use the faster half of the exposure,
    since motion can reverse direction at the middle frame."""
    k, seen = slice(None, None, max(len(sitter.f.rest) // 20000, 1)), []
    poses = sitter.open, sitter.shut
    if centre is not None:
        poses = sitter.open, sitter.middle, sitter.shut
        cams = cams[0], centre, cams[1]
    for p, cam in zip(poses, cams, strict=True):
        q = (p[k] - cam[:3]) @ cam[3:12].reshape(3, 3).T
        seen.append(q[:, :2] / np.maximum(q[:, 2:], 0.05) * cam[12:14] + cam[14:16] * [1, -1])
    steps = np.linalg.norm(np.diff(seen, axis=0), axis=2)
    travel = steps.max(axis=0) * len(steps)
    return int(np.clip(math.ceil(np.percentile(travel, 99) / gap), least, most))


def lines(share):
    """Lines keep their width for a figure that fills the picture, become finer in a close view, and broader when the
    figure is far away. share: how many times the figure fits into the height of the picture."""
    return min(1.45, max(0.65, share**0.22))


def strength(figure, view, bones):
    """How strongly brows show through a fringe: only while the camera looks at the face."""
    if figure.face_bone is None or not figure.over.any():
        return None
    k = light.smooth(0.50, 0.80, float(view.ahead @ unit(bones[figure.face_bone, :3, 1])))
    return (figure.over * k).astype(np.float32) if k > 0 else None


def draw(sitter, screen, cam, share, light_at, now, plain, line, hand=1, brows=None, coarse=False):
    """One sample over what screen.one holds. coarse: the simple shape without lines, for a mirror. The lines come
    later, with ink, because they also lie over what is painted behind the figure after this."""
    f = sitter.f
    screen.clear()
    positions = see(sitter, screen, cam, share, line, hand, coarse)
    normals = positions[3]
    paint.shade(
        screen.seen,
        sitter.S,
        normals,
        f.uv,
        f.ao,
        f.coarse if coarse else f.faces,
        f.coarse_part if coarse else f.face_part,
        f.whole,
        f.other,
        f.album.data,
        f.album.places,
        sitter.lights,
        light_at,
        cam,
        now,
        hand,
        plain,
        (0, screen.H),
        screen.one,
    )
    if brows is not None:
        kernels.project(
            *positions,
            sitter.nothing,
            f.rise,
            cam,
            sitter.T,
        )
        screen.Zt.fill(0)
        screen.top.fill(-1)
        start, items = kernels.bins(sitter.T, f.faces, f.tops, f.top, hand, True, screen.W, screen.H, NONE)
        kernels.fill(sitter.T, f.faces, start, items, screen.W, screen.H, screen.Zt, screen.top)
        paint.through(
            screen.top,
            screen.Zt,
            screen.Z,
            sitter.S,
            normals,
            f.uv,
            f.faces,
            f.face_part,
            f.whole,
            f.album.data,
            f.album.places,
            light_at,
            cam,
            now,
            plain,
            brows,
            screen.one,
        )


def ink(sitter, screen, cam, light_at, now, plain):
    """The lines of the last draw, over what is painted by now. What comes after them may stand before them."""
    f = sitter.f
    paint.ink(
        screen.edge,
        screen.Ze,
        screen.Z,
        sitter.E,
        f.faces,
        f.face_part,
        f.other,
        sitter.width,
        THIN,
        light_at,
        cam,
        now,
        plain,
        screen.one,
    )


def touches(figure, first, last, cuts=(), ground=0.0, near=0.012):
    """When and where the lowest points come down on the ground: rows of (second, x, y, strength). A foot that slides
    touches again and again. Read from the shape itself, so it needs no names of bones. cuts: frames in which the
    figure may suddenly be somewhere else, so that nothing comes down there."""
    low = np.nonzero(figure.rest[:, 2] < figure.rest[:, 2].min() + 0.03 * figure.body)[0]
    low = low[:: max(len(low) // 1500, 1)]
    p = np.concatenate([figure.rest[low], np.ones((len(low), 1))], 1)
    across = np.sort(p[:, 0])
    left = p[:, 0] <= across[np.diff(across, append=across[-1]).argmax()]  # the widest gap lies between the feet
    feet = [foot for foot in (left, ~left) if foot.any()]
    cloth = getattr(figure, "cloth", None)
    rows, was = [], {}
    for k in range(max(first, 0), min(last, len(figure.bones))):
        if k in cuts:
            was.clear()
        m = np.asarray(figure.bones[k])[figure.joints[low]]
        at = np.einsum("nk,nkij,nj->ni", figure.weights[low], m, p)
        if cloth is not None:
            cloth.move(at, low, k)
        for i, foot in enumerate(feet):
            q = at[foot]
            z = q[:, 2].min() - ground
            down = q[q[:, 2] < z + ground + 0.006]
            x, y = down[:, 0].mean(), down[:, 1].mean()
            if i in was:
                z0, x0, y0, since = was[i]
                speed, slide = (z0 - z) * figure.fps, math.hypot(x - x0, y - y0) * figure.fps
                if z <= near < z0:
                    rows.append((k / figure.fps, x, y, min(0.03 + 0.07 * max(speed, 0), 0.12)))
                    since = 0.0
                elif z <= near and slide > 0.35 and since > 0.09:
                    rows.append((k / figure.fps, x, y, min(0.016 * slide, 0.035)))
                    since = 0.0
                was[i] = z, x, y, since + 1 / figure.fps
            else:
                was[i] = z, x, y, 0.0
    return np.array(rows).reshape(-1, 4)


@njit(parallel=True, cache=True)
def _develop(c, halo, n, seed, corner, warm, out):
    H, W = c.shape[:2]
    h, w = halo.shape[:2]
    for y in prange(H):
        gy = min(max((y + 0.5) / n - 0.5, 0.0), h - 1.001)
        j = int(gy)
        fy = gy - j
        vy = ((y + 0.5) / H * 2 - 1) ** 2 * 0.75
        for x in range(W):
            gx = min(max((x + 0.5) / n - 0.5, 0.0), w - 1.001)
            i = int(gx)
            fx = gx - i
            dim = 1 - corner * min(vy + ((x + 0.5) / W * 2 - 1) ** 2 * 0.35, 1.0) ** 1.5
            # A pattern that breaks up steps in dark, smooth areas: the same for the same number
            q = (x * 374761393 + y * 668265263 + seed * 2147483647) & 0xFFFFFFFF
            q = ((q ^ (q >> 13)) * 1274126177) & 0xFFFFFFFF
            grain = ((q & 0xFFFF) + (q >> 16)) / 65536 - 1
            for k in range(3):
                v = (halo[j, i, k] * (1 - fx) + halo[j, i + 1, k] * fx) * (1 - fy)
                v += (halo[j + 1, i, k] * (1 - fx) + halo[j + 1, i + 1, k] * fx) * fy
                v = (max(c[y, x, k], 0.0) + v) * dim * warm[k]
                out[y, x, k] = int(min(max(tone(v) + grain * 0.7 + 0.5, 0.0), 255.0))


def develop(light_sum, seed=0, glow=(0.10, 0.08, 0.06), above=0.75, corner=0.22, warm=(1.0, 1.0, 1.0)):
    """From light to a picture: bright things glow into their surroundings, and the corners are a little darker."""
    c = np.ascontiguousarray(light_sum, np.float32)
    H, W = c.shape[:2]
    n = 4 if min(H, W) >= 64 else 1
    full = np.pad(c, ((0, -H % n), (0, -W % n), (0, 0)), "edge") if H % n or W % n else c
    small = np.maximum(full.reshape(-(-H // n), n, -(-W // n), n, 3).mean((1, 3)), 0)
    peak = small.max(-1, keepdims=True)
    small = small * np.clip((peak - above * 0.5) / (above * 0.5), 0, 1)
    halo = np.zeros_like(small)
    for share, wide in zip(glow, (4, 14, 42), strict=True):
        s = wide * H / 1920 * 4 / n
        halo += np.float32(share) * ndimage.gaussian_filter(small, (s, s, 0), mode="nearest")
    out = np.empty((H, W, 3), np.uint8)
    _develop(c, halo, n, seed, corner, np.array(warm, float), out)
    return out
