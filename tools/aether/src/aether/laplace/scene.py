"""A figure in a place, frame by frame.

What costs most is painted only as often as it needs. The figure is painted many times while the shutter is open,
because it moves fast and has fine edges. What is behind it is painted twice, whole, without the figure, and so is the
mirrored world under the water. How far a camera moves in between is known exactly, and so is how far each thing is
away: for every moment of the figure the nearer one of the two is moved to where it is seen then."""

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from . import field as things
from . import film, stage
from .between import Between
from .lens import Lens

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange


@dataclass
class Place:
    """Everything around a figure. Where each thing is follows from the time alone."""

    sky: stage.Sky
    water: np.ndarray  # see stage; the direction of its glint is filled in for every frame
    flowers: list = field(default_factory=list)  # of Field
    petals: list = field(default_factory=list)
    sparks: list = field(default_factory=list)
    gusts: list = field(default_factory=list)  # rows of (second, x, y, strength, turn)
    touches: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))  # see film.touches
    front: tuple = (0.50, 0.48, 0.62)  # the light that falls on flowers
    through: tuple = (0.62, 0.24, 0.18)  # and that shines through them from behind
    haze: float = 0.036
    wind: tuple = (0.012, 0.004)
    fall: tuple = ((0.62, 0.58, 0.64), (0.75, 0.22, 0.13))  # the same two lights on petals
    drops: tuple = (0.60, 0.50, 0.55)
    crisp: float = 0.35  # how soft the sky is, 1 for as soft as other things that are very far away


class Layer(film.Screen):
    """What is behind the figure at one moment."""

    def __init__(self, size):
        super().__init__(size)
        self.seen.fill(-1)
        self.deep = np.empty_like(self.Z)  # one over the depth of what a pixel shows, or of what is mirrored there
        self.cam = np.empty(16)


@njit(parallel=True, cache=True)
def _lay(seen, Z, out, cam, from_, layer_Z, layer_deep, layer, shown):
    """Puts what is behind where no figure is seen, and notes where one is. The camera from_ painted it a moment
    earlier or later: every pixel looks where its thing stood in that picture."""
    H, W = seen.shape
    e, r, u, f = cam[0:3], cam[3:6], cam[6:9], cam[9:12]
    lr, lu, lf = from_[3:6], from_[6:9], from_[9:12]
    m0, m1, m2 = e[0] - from_[0], e[1] - from_[1], e[2] - from_[2]
    for y in prange(H):
        b = (cam[15] - y - 0.5) / cam[13]
        for x in range(W):
            if seen[y, x] >= 0:
                shown[y, x] = True
                continue
            a = (x + 0.5 - cam[14]) / cam[12]
            d0, d1, d2 = f[0] + a * r[0] + b * u[0], f[1] + a * r[1] + b * u[1], f[2] + a * r[2] + b * u[2]
            i, j = np.int64(x), np.int64(y)
            p = q = 0.0
            for _ in range(2):  # how far away the thing is, is known only after looking, so look twice
                k = layer_deep[j, i]
                x0, x1, x2 = d0 + m0 * k, d1 + m1 * k, d2 + m2 * k
                s = 1 / (x0 * lf[0] + x1 * lf[1] + x2 * lf[2])
                p = (x0 * lr[0] + x1 * lr[1] + x2 * lr[2]) * s * from_[12] + from_[14]
                q = from_[15] - (x0 * lu[0] + x1 * lu[1] + x2 * lu[2]) * s * from_[13]
                i, j = min(max(int(p), 0), W - 1), min(max(int(q), 0), H - 1)
            Z[y, x] = layer_Z[j, i]
            p, q = min(max(p - 0.5, 0.0), W - 1.001), min(max(q - 0.5, 0.0), H - 1.001)
            i, j = int(p), int(q)
            p, q = p - i, q - j
            for c in range(3):
                out[y, x, c] = (layer[j, i, c] * (1 - p) + layer[j, i + 1, c] * p) * (1 - q) + (
                    layer[j + 1, i, c] * (1 - p) + layer[j + 1, i + 1, c] * p
                ) * q


@njit(parallel=True, cache=True)
def _nearer(before, Z, deep):
    """Where something was painted over the ground."""
    for y in prange(Z.shape[0]):
        for x in range(Z.shape[1]):
            if Z[y, x] > before[y, x]:
                deep[y, x] = Z[y, x]


@njit(parallel=True, cache=True)
def _add(total, one):
    for y in prange(one.shape[0]):
        for x in range(one.shape[1]):
            for q in range(3):
                total[y, x, q] += one[y, x, q]


class Scene:
    """view: frame (any number) -> View. moment: frame -> Moment, asked again right before a frame is painted, so it
    may also change the pictures of the figure. samples: how often the figure is painted per frame at least, and up to
    four times as often where it moves fast. shutter: how much of the time from one frame to the next the picture is
    exposed. line: (view, distance, height) -> how wide lines are. soft: how soft things are that are nearer or
    farther than the figure. The other options are those of Between."""

    def __init__(self, sitter, place, size, view, moment, samples=8, shutter=0.5, line=None, soft=1.0, **options):
        self.sitter, self.place, self.size, self.view, self.moment = sitter, place, size, view, moment
        self.samples, self.shutter, self.line = samples, shutter, line
        self.soft, self.shown = soft, np.zeros((size[1], size[0]), bool)  # where the figure is in the last picture
        self.screen, self.half = film.Screen(size), film.Screen((size[0] // 2, size[1] // 2))
        self.layers, self.fps, self.lens = [Layer(size), Layer(size)], sitter.f.fps, Lens(size)
        self.none = np.zeros((1, 1, 4), np.float32)
        self.between = Between(sitter, moment, **options)
        self.total = np.empty((size[1], size[0], 3), np.float32)
        self.spent = {}

    def _lap(self, name=None):
        now = time.perf_counter()
        if name:
            self.spent[name] = self.spent.get(name, 0) + now - self._since
        self._since = now

    def _blur(self, view):
        """What is sharp, and how fast other things lose their sharpness: a lens that looks at the figure."""
        focus = float(np.linalg.norm(view.eye[:2] - np.median(self.sitter.fewP[:, :2], 0)))
        return focus, 5.5 * self.soft * self.size[1] / 1920 * (4.4 / max(focus, 0.5)) ** 1.2

    def _flowers(self, cam, at, blur, Z, out, sample, only=None):
        p = self.place
        for g in p.flowers:
            g.paint(
                cam,
                at,
                p.front,
                (p.sky.way, p.through),
                p.sky.mist,
                p.haze,
                p.wind,
                p.gusts,
                blur,
                Z,
                out,
                sample,
                only,
            )

    def _mirrored(self, view, move, share, at, blur, look, light):
        """The world upside down, at half the size, with one over the depth in the last place."""
        p, half = self.place, self.half
        down, soft = view.row(move, True, 0.5), (blur[0], 0.0)
        film.draw(self.sitter, half, down, share, light, look.now, 0, 0, hand=-1, coarse=True)
        stage.behind(
            down,
            at,
            half.seen,
            half.Z,
            half.Zt,
            self.none,
            down,
            *p.sky.args,
            p.water,
            p.touches[:0],
            True,
            half.one,
        )
        self._flowers(down, at, soft, half.Z, half.one, 0)
        for g in p.sparks:
            g.paint(down, at, p.gusts, soft, half.Z, half.one)
        return np.concatenate([half.one, half.Z[..., None]], 2)

    def _behind(self, k, look, light, blur):
        """The place without the figure, at two moments of the open shutter."""
        p = self.place
        for i, layer in enumerate(self.layers):
            share = (i + 0.5) / len(self.layers)
            at = k + (share - 0.5) * self.shutter
            view, second = self.view(at), at / self.fps
            mirror = self._mirrored(view, (0.0, 0.0), share, second, blur, look, light), view.row()
            self._lap("mirror")
            cam = layer.cam = view.row((0.25 - 0.5 * i, 0.25 - 0.5 * i))
            layer.Z.fill(0)
            layer.deep.fill((1 - p.crisp) / blur[0])
            near = p.touches[(p.touches[:, 0] > second - 3.3) & (p.touches[:, 0] < second)]
            args = p.sky.args
            stage.behind(
                cam, second, layer.seen, layer.Z, layer.deep, *mirror, *args, p.water, near, False, layer.one
            )
            self._lap("sky and water")
            layer.Zt[:] = layer.Z
            sharp = blur[0], 0.0
            self._flowers(cam, second, sharp, layer.Z, layer.one, i, lambda at, d: ~self._among(at, d))
            _nearer(layer.Zt, layer.Z, layer.deep)
            self._lap("flowers")
            self.lens(layer.one, layer.deep, *blur)
            layer.deep[layer.Z == 0] = 0  # the sky, which was only painted less soft than its distance asks for
            self._lap("lens")

    def _reach(self, cam):
        """The room that the figure takes on the picture and in depth, a little more than exactly."""
        s = self.sitter
        few = s.f.few
        p = np.concatenate([s.open[few], s.shut[few]]) - cam[:3]
        d = np.maximum(p @ cam[9:12], 0.1)
        x = (p @ cam[3:6]) / d * cam[12] + cam[14]
        wide = 0.03 * self.size[0] + float(np.ptp(x)) * 0.05
        self.room = x.min() - wide, x.max() + wide, d.max() + 0.05 * s.f.body, cam

    def _among(self, at, d):
        """Flowers that may stand in front of some part of the figure: they are painted again for every moment."""
        left, right, far, cam = self.room
        x = ((at - cam[:3]) @ cam[3:6]) / np.maximum(d, 0.1) * cam[12] + cam[14]
        wide = 0.35 * cam[12] / np.maximum(d, 0.1)
        return (d < far) & (x + wide > left) & (x - wide < right)

    def paint(self, k, look, light):
        """The light that falls into the camera during frame k. The figure must stand there, see Sitter.stand."""
        s, p, H, one = self.sitter, self.place, self.size[1], self.screen
        self._lap()
        view = self.view(k)
        cam, blur = view.row(), self._blur(view)
        p.water[stage.FROM : stage.FROM + 3] = look.ways[2]
        self._reach(cam)
        n = film.enough(s, cam, self.samples, self.samples * 4, 1.5 * H / 1920)
        self._behind(k, look, light, blur)
        brows = film.strength(s.f, view, s.bones) if look.over is None else look.over
        body = np.median(s.fewP, 0)
        self.total.fill(0)
        self.shown.fill(False)
        for i, (move, share) in enumerate(zip(film.nudges(n), film.moments(n), strict=True)):
            at = k + (share - 0.5) * self.shutter
            view, second = self.view(at), at / self.fps
            cam = view.row(move)
            width = self.line(view, float(np.linalg.norm(view.eye - body)), H) if self.line else 1.0
            film.draw(s, one, cam, share, light, look.now, 0, width, brows=brows)
            self._lap("figure")
            layer = self.layers[min(int(share * len(self.layers)), len(self.layers) - 1)]
            _lay(one.seen, one.Z, one.one, cam, layer.cam, layer.Z, layer.deep, layer.one, self.shown)
            self._flowers(cam, second, blur, one.Z, one.one, i, self._among)
            film.ink(s, one, cam, light, look.now, 0)
            for g in p.petals:
                g.paint(cam, second, p.gusts, p.sky.way, *p.fall, blur, one.Z, one.one)
            for g in p.sparks:
                g.paint(cam, second, p.gusts, blur, one.Z, one.one)
            q = things.drops(second, p.touches[p.touches[:, 3] > 0.05])
            if len(q):
                q = q[things.order(cam, q)]
                size = q[:, 3:]
                tint, glow = np.tile(p.drops, (len(q), 1)).astype(float), np.full(len(q), 0.3)
                args = np.array(blur, float), one.Z, one.one
                things.fly(cam, q[:, :3], size * cam[3:6], size * cam[6:9], tint, glow, *args)
            _add(self.total, one.one)
            self._lap("in front")
        return self.total / n

    def frames(self, first, last, wanted=None):
        """The frames of one shot from first to last, or the wanted ones of them. Yields (frame, light in the camera,
        what was measured)."""
        self._lap()
        for k, asked in self.between.frames(first, last, wanted):
            look = self.moment(k)
            self.sitter.stand(k, self.shutter, look.face)
            self.sitter.lamps(look.ways)
            self._lap("light")
            yield k, self.paint(k, look, self.between.light), asked
            self._lap()
