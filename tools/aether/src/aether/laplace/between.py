"""The light between two moments, worked out from the past and from the future.

Where a figure is at any moment follows from its bones, quickly and exactly, and so does the soft light that reaches
it from all sides. How the main light falls on every point, and what stops it, takes far longer, and this is what is
worked out for a few moments only. For a moment in between, every point asks what its light was in the past and what
it will be in the future, and how it would look in each of the two. Where both agree, the truth lies between them.
Where they do not, the shadow of something went by: the moment itself is then measured, at these points alone, and
what it says is known from then on, so that both halves are compared again.

There is one thing that neither end can know: what comes and goes between them. So a rough picture of the shadows is
drawn as well. Where it is not what the rough pictures of the past and the future let one expect, the points are
measured too.

Between two moments that were looked at in this way, and that lie so close together that the eye takes them for one,
the light goes straight from the one to the other."""

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from . import light, paint
from . import transport as illumination
from .sweep import Sweeps

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange


@njit(cache=True, inline="always")
def _around(where, v, j):
    """The nearest moments before and after j at which the light of this point is known."""
    a = b = j
    while where[a, v] < 0:
        a -= 1
    while where[b, v] < 0:
        b += 1
    return a, b


@njit(parallel=True, cache=True)
def mix(where, known, j, out):
    """The main light on every point at the moment j."""
    for v in prange(where.shape[1]):
        a, b = _around(where, v, j)
        A, B = known[where[a, v]], known[where[b, v]]
        u = np.float32((j - a) / (b - a)) if b > a else np.float32(0)
        for i in range(light.ROUND):
            out[v, i] = A[i] + (B[i] - A[i]) * u


@njit(cache=True, inline="always")
def _apart(p, n, own, w, o, lights, one, two, around, cam, now):
    """How differently a point looks in one main light and in another, 0..255."""
    x = paint.appears(p, n, own, w, o, lights, one, around, cam, now)
    y = paint.appears(p, n, own, w, o, lights, two, around, cam, now)
    return max(abs(x[0] - y[0]), abs(x[1] - y[1]), abs(x[2] - y[2]))


@njit(cache=True, inline="always")
def _shown(p, n, cam):
    """Whether the camera, or its mirror image under the water, may see this side of a surface."""
    x, y, z = cam[0] - p[0], cam[1] - p[1], cam[2] - p[2]
    near = -0.15 * math.sqrt(x * x + y * y + z * z)
    low = -cam[2] - p[2]
    side = n[0] * x + n[1] * y
    return side + n[2] * z > near or side + n[2] * low > near


@njit(parallel=True, cache=True)
def unlike(where, known, j, around, P, N, own, part, whole, other, lights, cam, now, allowed, flags):
    """Points that would look different in the light of their past and in that of their future."""
    for v in prange(where.shape[1]):
        a, b = _around(where, v, j)
        flags[v] = 0
        if a == b:
            continue
        A, B = known[where[a, v]], known[where[b, v]]
        same = True
        for i in range(light.ROUND):
            same = same and A[i] == B[i]
        if not same and _shown(P[v], N[v], cam):
            q, e = part[v], around[v, light.ROUND :]
            flags[v] = _apart(P[v], N[v], own[v], whole[q], other[q], lights, A, B, e, cam, now) > allowed


@njit(parallel=True, cache=True)
def surprised(where, few, rough, j, around, P, N, own, part, whole, other, lights, cam, now, allowed, flags):
    """The watch. rough: per moment the rough shadows at a few points. The picture of this moment is compared with
    what those of the known moments before and after let one expect."""
    for k in prange(len(few)):
        v = few[k]
        a, b = _around(where, v, j)
        flags[k] = 0
        if a == b:
            continue
        u = np.float32((j - a) / (b - a))
        one, two = np.empty(light.ROUND, np.float32), rough[j, k]
        for i in range(light.ROUND):
            one[i] = rough[a, k, i] + (rough[b, k, i] - rough[a, k, i]) * u
        if _shown(P[v], N[v], cam):
            q, e = part[v], around[v, light.ROUND :]
            flags[k] = _apart(P[v], N[v], own[v], whole[q], other[q], lights, one, two, e, cam, now) > allowed


@njit(parallel=True, cache=True)
def pass_on(near, few, flags):
    """A point is measured when one of the three few points next to it is."""
    for v in prange(len(near)):
        if few[near[v, 0]] or few[near[v, 1]] or few[near[v, 2]]:
            flags[v] = 1


@dataclass(frozen=True)
class Moment:
    """What one frame shows, besides the pose. face: how much of each move of the figure. ways: directions to the
    lights, see Sitter.lamps. round: the light that comes from all sides. now: see paint. cam: a row of a View. over: how
    strongly each part shows through what lies over it, when it is not to be worked out, see film.strength."""

    face: dict
    ways: np.ndarray
    round: np.ndarray
    now: np.ndarray
    cam: np.ndarray
    over: np.ndarray | None = None


def halves(first, last):
    """All moments between two, each one in the middle of two that come before it in the list."""
    out, todo = [], [(first, last)]
    while todo:
        a, b = todo.pop(0)
        if b - a > 1:
            m = (a + b) // 2
            out.append(m)
            todo += [(a, m), (m, b)]
    return out


class Between:
    """The light on a figure, frame by frame. moment: frame -> Moment. every: from one fully measured frame to the
    next, 1 for all. check: from one frame whose past and future are compared to the next. allowed: how far, of 255,
    they may differ in what they show. much: when more than this share of the points has to be measured, all of them
    are. watch: also draw rough shadows wherever the past and the future are compared."""

    def __init__(
        self,
        sitter,
        moment,
        every=8,
        check=2,
        allowed=6.0,
        much=0.35,
        watch=True,
        *,
        capsules=(),
        sweep_step=4,
        transport=(),
    ):
        self.sitter, self.moment, self.every, self.check = sitter, moment, every, check
        self.allowed, self.much, self.watch = allowed, much, watch
        f = sitter.f
        self.sweeps = Sweeps(f, capsules, sweep_step) if capsules else None
        self.strips = illumination.strips(f, transport)
        n = len(f.rest)
        self.n, self.light, self.flags = n, np.empty((n, light.WIDTH), np.float32), np.empty(n, np.uint8)
        self.own = np.empty((n, 3), np.float32)
        paint.plain_colours(f.uv, f.part, f.whole, f.album.data, f.album.places, 7.0, self.own)
        self.known = np.empty((2 * n, light.ROUND), np.float32)
        self.few, self.end = np.empty(len(f.few), np.uint8), None

    def _stand(self, k):
        m = self.moment(k)
        self.sitter.stand(k, 0, m.face)
        self.sitter.lamps(m.ways)
        return m

    def _whole(self, k, row):
        """Everything about one frame: its main light goes into the rows of known from this one on."""
        m = self._stand(k)
        self.sitter.shine(self.known[row : row + self.n])
        self.sitter.surround(m.round, self.light)

    def _glance(self, j):
        s = self.sitter
        if self.watch:
            s.rough.shine(s.fewP, s.fewN, s.T, self.rough[j])

    def _show(self, j):
        """The whole light of a moment between two whole frames that have been compared."""
        mix(self.where, self.known, j, self.light)
        light.spread(self.sitter.f.near, self.sitter.f.share, self.around[j], self.light)

    def _measure(self, j, rows, flags, report):
        """Record the selected measurements once, regardless of which check requested them."""
        which = np.flatnonzero(flags)
        if len(which) > self.much * self.n:
            which = np.arange(self.n)
        report["asked"] = len(which) / self.n
        if not len(which):
            return rows
        stop = rows + len(which)
        if stop > len(self.known):
            more = np.empty((max(stop - len(self.known), self.n // 2), light.ROUND), np.float32)
            self.known = np.concatenate([self.known, more])
        self.sitter.shine(self.known[rows:stop], None if len(which) == self.n else which)
        self.where[j, which] = np.arange(rows, stop)
        return stop

    def _span(self, a, b, at):
        """Everything between two whole frames. at: the row where the light of the first one begins."""
        s, f, n = self.sitter, self.sitter.f, self.n
        guards = self.sweeps.guards(s, self._stand, self.moment, a, b) if self.sweeps and b - a > 1 else None
        self.where = np.full((b - a + 1, n), -1, np.int32)
        self.rough = np.empty((b - a + 1, len(f.few), light.ROUND), np.float32)
        self.around = np.empty((b - a + 1, len(f.few), light.WIDTH - light.ROUND), np.float32)
        self.where[0] = np.arange(at, at + n)
        if self.end == a:  # the span before this one ended here
            self.around[0], self.rough[0] = self.kept
        else:
            s.gather(self._stand(a).round, self.around[0])
            self._glance(0)
        self._whole(b, n - at)
        self.around[b - a] = s.fewE
        self._glance(b - a)
        self.end, self.kept = b, (s.fewE.copy(), self.rough[b - a].copy())
        self.where[b - a] = np.arange(n - at, 2 * n - at)
        rows, asked, ticks = 2 * n, {}, [*range(0, b - a, self.check), b - a]
        for j in (ticks[q] for q in halves(0, len(ticks) - 1)):
            m = self._stand(a + j)
            s.gather(m.round, self.around[j])
            self._show(j)
            looks = s.middle, s.N, self.own, f.part, f.whole, f.other, s.lights, m.cam, m.now, self.allowed
            unlike(self.where, self.known, j, self.light, *looks, self.flags)
            both = int(self.flags.sum())
            if self.watch:
                self._glance(j)
                known = self.where, f.few, self.rough, j, self.light
                surprised(*known, *looks, self.few)
                pass_on(f.near, self.few, self.flags)
            asked[a + j] = {"differ": both / n}
            if guards is not None:
                self.flags |= guards[j]
                asked[a + j]["swept"] = float(guards[j].mean())
            rows = self._measure(j, rows, self.flags, asked[a + j])
        for p, q in pairwise(ticks):
            for j in range(p + 1, q):
                u = np.float32((j - p) / (q - p))
                self.around[j] = self.around[p] + (self.around[q] - self.around[p]) * u
                asked[a + j] = {"asked": 0.0}
                if guards is not None:
                    asked[a + j]["swept"] = float(guards[j].mean())
                    if guards[j].any():
                        self._stand(a + j)
                        rows = self._measure(j, rows, guards[j], asked[a + j])
        return asked

    def frames(self, first, last, wanted=None):
        """One shot, from its first frame to its last, or only the wanted ones. Yields (frame, what was measured) with
        the light of that frame in self.light, which is the same no matter what else is wanted."""
        show = range(first, last + 1) if wanted is None else sorted(k for k in wanted if first <= k <= last)
        if self.every == 1 or last == first:
            for k in show:
                self._whole(k, 0)
                self.light[:, : light.ROUND] = self.known[: self.n]
                yield k, {"asked": 1.0}
            return
        at, whole = 0, None  # the light of the frame whole begins at the row at
        for a in range(first, last, self.every):
            b = min(a + self.every, last)
            mine = [k for k in show if a <= k < b or k == b == last]
            if mine and whole != a:
                self._whole(a, at)
                whole = a
            if mine == [a]:
                self.sitter.surround(self._stand(a).round, self.light)
                self.light[:, : light.ROUND] = self.known[at : at + self.n]
                yield a, {"asked": 1.0}
            elif mine:
                asked = self._span(a, b, at)
                for k in mine:
                    self._show(k - a)
                    report = asked.get(k, {"asked": 1.0})
                    if self.strips and a < k < b:
                        report["transported"] = illumination.apply(
                            self.strips, self.where, self.known, k - a, self.light
                        )
                    yield k, report
                at, whole = self.n - at, b
