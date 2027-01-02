"""Curves through authored keys, hand-overs between moving things, and the clock that stops at a hit."""

import math
from bisect import bisect_right
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from operator import itemgetter
from typing import Any

import numpy as np

from .geometry import arc, ease, matrix, mv, norm, rotvec, unit


class Curve:
    """Quintic pieces through (time, value, slope). Position, speed and acceleration stay continuous.

    Before the first key the curve rests, after the last one it goes on with the speed of that key. An action that
    starts at t calls ``cut(t)``: what earlier actions wanted later than that is dropped, and the curve goes on from
    the place and speed it has. What lies before t is not touched, so feet that were planned along it stay right.
    """

    def __init__(self, value):
        self.start = np.asarray(value, float)
        self.pieces = []  # (begin, end, six coefficients of the powers of t - begin)
        self.head = None  # (time, value, slope, acceleration) of the newest key

    def copy(self):
        other = Curve(self.start)
        other.pieces, other.head = list(self.pieces), self.head
        return other

    def _sample(self, t, order):
        t = np.asarray(t, float)
        size = self.start.shape
        flat = t.reshape(-1)
        out = np.zeros((len(flat), *size))
        if self.head is None:
            return np.reshape(out + (0 if order else self.start), (*t.shape, *size))
        begin, value, slope, _ = self.head
        late = flat >= begin
        if order == 1:
            out[late] = slope
        elif not order:
            out[:] = self.pieces[0][2][0] if self.pieces else value
            out[late] = value + np.reshape(flat[late] - begin, (-1, *([1] * len(size)))) * slope
        if not len(flat):
            return out.reshape(*t.shape, *size)
        # A search asks for a few moments of a long take. Only the pieces around them are looked at.
        near = bisect_right(self.pieces, flat.min(), key=itemgetter(1))
        past = bisect_right(self.pieces, flat.max(), key=itemgetter(0))
        for begin, end, powers in self.pieces[near:past]:
            on = (flat >= begin) & (flat < end)
            if on.any():
                h = np.reshape(flat[on] - begin, (-1, *([1] * len(size))))
                value = np.zeros((int(on.sum()), *size))
                for k in range(5, order - 1, -1):
                    value = value * h + math.perm(k, order) * powers[k]
                out[on] = value
        return np.reshape(out, (*t.shape, *size))

    def __call__(self, t):
        return self._sample(t, 0)

    def slope(self, t):
        return self._sample(t, 1)

    def bend(self, t):
        """The acceleration."""
        return self._sample(t, 2)

    def to(self, t, value, slope=0.0, bend=0.0):
        t = float(t)
        value, slope, bend = (
            np.broadcast_to(np.asarray(v, float), self.start.shape).copy() for v in (value, slope, bend)
        )
        if self.head is not None:
            begin, p, v, a = self.head
            h = t - begin
            if h <= 1e-9:
                raise ValueError(f"keys must move forward in time: {t:.4f} s comes after {begin:.4f} s")
            way = value - p
            powers = (
                p, v, a / 2,
                (20 * way - (8 * slope + 12 * v) * h - (3 * a - bend) * h * h) / (2 * h**3),
                (-30 * way + (14 * slope + 16 * v) * h + (3 * a - 2 * bend) * h * h) / (2 * h**4),
                (12 * way - 6 * (slope + v) * h - (a - bend) * h * h) / (2 * h**5),
            )  # fmt: skip
            self.pieces.append((begin, t, powers))
        self.head = (t, value, slope, bend)
        return self

    def cut(self, t):
        """Take over at t, with the value and the speed of that moment."""
        t = float(t)
        if self.head is not None and abs(t - self.head[0]) < 1e-9:
            return self
        now = (t, self(t), self.slope(t), self.bend(t))
        if self.head is not None and t > self.head[0]:
            return self.to(t, now[1], now[2])
        self.pieces = [(b, min(e, t), c) for b, e, c in self.pieces if b < t - 1e-9]
        if not self.pieces:
            self.start = now[1]
        self.head = now
        return self

    def halt(self):
        """Something stops the motion at once: what comes after the last key starts from rest."""
        if self.head is not None:
            begin, value, _, _ = self.head
            self.head = (begin, value, np.zeros_like(value), np.zeros_like(value))
        return self


def owned(item, plan):
    """The same thing as part of another plan, if it belongs to a plan at all."""
    if getattr(item, "plan", None) is None:
        return item
    item = copy(item)
    item.plan = plan
    return item


WIDE = 1.2  # a turn of more than this (in radians) may get longer than half a turn on the way


@dataclass
class Relay:
    """A sequence of moving things. Each one takes over from the one before within its own window.

    An item is called with the times and gives a tuple of arrays. Positions hand over in a straight line, or
    around a centre when there is one, rotations along the shorter way, or the longer one where `far` says so. Once
    a window is over, the newer item alone decides, to the last bit.
    """

    first: Any
    later: list = field(default_factory=list)  # (begin, end, item, bump, around, far)

    def copy(self):
        return Relay(self.first, list(self.later))

    def move(self, plan):
        """Let everything that belongs to a plan belong to another one."""
        self.first = owned(self.first, plan)
        self.later = [
            (b, e, owned(item, plan), bump, owned(around, plan), far)
            for b, e, item, bump, around, far in self.later
        ]

    def _during(self, t):
        rows = [(-np.inf, -np.inf, None), *((row[0], row[1], i) for i, row in enumerate(self.later))]
        return [(i, needed) for (_, _, i), needed in in_turn(rows, t)]

    def hand(self, begin, end, item, bump=None, around=None, far=False):
        if end < begin:
            raise ValueError("a hand-over cannot end before it begins")
        while self.later and self.later[-1][0] >= begin - 1e-9:
            self.later.pop()
        self.later.append((float(begin), float(end), item, bump, around, far))
        return self

    def __call__(self, t):
        value = None
        for i, needed in self._during(t):
            if value is None:
                value = (self.first if i is None else self.later[i][2])(t)
                continue
            begin, end, item, bump, around, far = self.later[i]
            on = (t > begin) & (t <= needed)
            if not on.any():
                continue
            now = t[on]
            new = item(now)
            u = (now - begin) / (end - begin) if end > begin else np.ones_like(now)
            w = ease(u)
            done = w >= 1
            centre = around(now) if around and not done.all() else None
            merged = []
            for k, (old, target) in enumerate(zip(value, new, strict=True)):
                out = old.copy()
                if done.all():
                    out[on] = target
                else:
                    if target.ndim == 3:
                        mixed = part_of(old[on], target, w, far, partial(self._half, i, k))
                    else:
                        mixed = _mix(old[on], target, w, centre)
                    out[on] = np.where(done.reshape(-1, *([1] * (target.ndim - 1))), target, mixed)
                merged.append(out)
            value = tuple(bump(now, np.clip(u, 0, 1), merged, on) if bump else merged)
        return value

    def _half(self, i, k):
        """The whole turn of a hand-over, as it is when half of its time is over."""
        begin, end, item = self.later[i][:3]
        t = np.array([(begin + end) / 2])
        return rotvec(np.swapaxes(Relay(self.first, self.later[:i])(t)[k], -1, -2) @ item(t)[k])


def part_of(old, new, w, far, half):
    """Part of the turn from one rotation to another, the same way around for every moment of a hand-over.

    What counts is which way is shorter in the middle of it, or longer where it is to go `far`.
    """
    way = rotvec(np.swapaxes(old, -1, -2) @ new)
    if far or (norm(way) > WIDE).any():
        middle = half()
        middle = middle - 2 * np.pi * unit(middle) if far else middle
        other = way - 2 * np.pi * unit(way)
        way = np.where((norm(other - middle) < norm(way - middle))[:, None], other, way)
    return old @ matrix(way * w[:, None])


def in_turn(items, t):
    """Of things that take over one after the other, those that count at these moments: (item, needed until).

    Each item begins with the start and the end of its hand-over. Once the next one has taken over, it is done.
    """
    out = []
    for i, item in enumerate(items):
        needed = items[i + 1][1] if i + 1 < len(items) else np.inf
        if needed < t.min() - 1e-9 and i + 1 < len(items):
            continue
        out.append((item, needed))
    return out


def _mix(old, new, w, centre):
    if centre is not None and new.ndim == 2:
        a, b = old - centre, new - centre
        far = norm(a) * (1 - w) + norm(b) * w
        return centre + far[:, None] * mv(matrix(rotvec(arc(a, b)) * w[:, None]), unit(a))
    w = w.reshape(-1, *([1] * (new.ndim - 1)))
    return old + (new - old) * w


class Clock:
    """Turns the time of a frame into the time of the performance. At a hit everything stands still together.

    The clock holds for some frames and then runs a little faster until the lost time is made up, so that whatever
    comes later stays where the score put it.
    """

    def __init__(self, fps):
        self.fps = fps
        self.stops = []  # (frame, frames held, seconds to catch up)

    def stop(self, second, frames, free):
        """Hold at the frame nearest to `second`. `free` is the second from which the clock must be right again."""
        k = round(second * self.fps)
        if frames <= 0:
            return k
        if any(j == k and n >= frames for j, n, _ in self.stops):
            return k
        self.stops = [s for s in self.stops if s[0] != k]
        room = free - (k + frames) / self.fps
        catch = min(0.36, room)
        if catch < 0.75 * frames / self.fps:
            raise ValueError(
                f"the stop of {frames} frames at {second:.3f} s leaves only {room:.3f} s before the next action"
            )
        self.stops.append((k, frames, catch))
        self.stops.sort()
        return k

    def __call__(self, count):
        t = np.arange(count) / self.fps
        out = t.copy()
        for k, frames, catch in self.stops:
            hold, at = frames / self.fps, k / self.fps
            inside = (np.arange(count) >= k) & (np.arange(count) <= k + frames)
            out[inside] = at
            after = t - at - hold
            late = (after > 0) & (after < catch)
            out[late] = at + after[late] + hold * ease(after[late] / catch)
        return out
