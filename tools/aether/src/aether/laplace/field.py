"""Things that stand or fly around the figure: flowers, petals, sparks and drops of water.

Where each of them is follows from the time alone, so any moment can be asked for in any order.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from . import flower
from .light import smooth

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange

BAND = 32  # rows that one thread paints, from the farthest thing to the nearest
ROWS = 64


@njit(parallel=True, cache=True)
def plant(cam, rows, which, colour, data, sizes, spans, blur, Z, out):
    """Flowers as upright pictures, from the nearest to the farthest: what lies behind full cover is not looked at.

    rows: x, y, size, and how far the top leans to +X and +Y in metres. colour: three factors and three amounts of
    haze. sizes: per copy its first texel, height and width. spans: where a row of a picture is not empty. blur: the distance that is sharp, and how fast others
    lose their sharpness, in pixels.
    """
    H, W = Z.shape
    e, r, u, f = cam[0:3], cam[3:6], cam[6:9], cam[9:12]
    s = 1 / math.sqrt(r[0] * r[0] + r[1] * r[1])
    rx, ry = r[0] * s, r[1] * s
    for band in prange((H + BAND - 1) // BAND):
        Y0, Y1 = band * BAND, min(band * BAND + BAND, H)
        free, here = np.ones((Y1 - Y0, W), np.float32), np.zeros((Y1 - Y0, W, 3), np.float32)
        depth = np.zeros((Y1 - Y0, W), np.float32)
        for n in range(len(rows)):
            x, y, big = rows[n, 0] - e[0], rows[n, 1] - e[1], rows[n, 2]
            d = x * f[0] + y * f[1] - e[2] * f[2]
            if d < 0.25:
                continue
            z = 1 / d
            cx = (x * r[0] + y * r[1] - e[2] * r[2]) * z * cam[12] + cam[14]
            cy = cam[15] - (x * u[0] + y * u[1] - e[2] * u[2]) * z * cam[13]
            unit = cam[12] * z * big  # pixels per metre of the picture
            high = unit * flower.TALL * u[2]  # in a mirror, u points down
            lean = (rows[n, 3] * rx + rows[n, 4] * ry) * cam[12] * z
            wide = unit * flower.WIDE
            top, low = min(cy, cy - high), max(cy, cy - high)
            if low < Y0 or top > Y1 or cx + wide / 2 + abs(lean) < 0 or cx - wide / 2 - abs(lean) > W:
                continue
            if low - top < 0.5:
                continue
            dense = flower.DENSITY / unit  # texels per pixel
            soft = abs(z * blur[0] - 1) * blur[1] * dense
            level = min(
                max(0.5 * math.log2(max(dense * dense + soft * soft, 1e-9)) - 0.15, 0.0), len(sizes) - 1.001
            )
            l0 = int(level)
            fl = level - l0
            edge = 1.5 / sizes[l0 + 1, 2]
            for py in range(max(Y0, int(math.ceil(top - 0.5))), min(Y1, int(math.floor(low - 0.5)) + 1)):
                v = (cy - py - 0.5) / high  # 0 at the root, 1 at the top
                left = cx + lean * v * v - wide / 2
                x0, x1 = 0.0, 1.0
                if l0 < 3:
                    m = min(max(int((1 - v) * ROWS), 0), ROWS - 1)
                    x0, x1 = 2.0, -1.0
                    for j in range(max(m - 1, 0), min(m + 2, ROWS)):
                        x0, x1 = min(x0, spans[which[n], j, 0]), max(x1, spans[which[n], j, 1])
                    x0, x1 = max(x0 - edge, 0.0), min(x1 + edge, 1.0)
                first_x = max(0, int(math.ceil(left + x0 * wide - 0.5)))
                for px in range(first_x, min(W, int(math.floor(left + x1 * wide - 0.5)) + 1)):
                    if Z[py, px] >= z or free[py - Y0, px] < 0.004:
                        continue
                    h = (px + 0.5 - left) / wide
                    a = p0 = p1 = p2 = 0.0
                    for q, share in ((l0, 1 - fl), (l0 + 1, fl)):
                        first, th, tw = sizes[q, 0], sizes[q, 1], sizes[q, 2]
                        tx = min(max(h * tw - 0.5, 0.0), tw - 1.001)
                        ty = min(max((1 - v) * th - 0.5, 0.0), th - 1.001)
                        i, j = int(tx), int(ty)
                        fx, fy = tx - i, ty - j
                        at = first + (which[n] * th + j) * tw + i
                        for o, w in (
                            (0, (1 - fx) * (1 - fy)),
                            (1, fx * (1 - fy)),
                            (tw, (1 - fx) * fy),
                            (tw + 1, fx * fy),
                        ):
                            w *= share
                            p0 += data[at + o, 0] * w * flower.UNIT
                            p1 += data[at + o, 1] * w * flower.UNIT
                            p2 += data[at + o, 2] * w * flower.UNIT
                            a += data[at + o, 3] * w * flower.UNIT
                    if a <= 0:
                        continue
                    k = free[py - Y0, px]
                    here[py - Y0, px, 0] += k * (p0 * colour[n, 0] + a * colour[n, 3])
                    here[py - Y0, px, 1] += k * (p1 * colour[n, 1] + a * colour[n, 4])
                    here[py - Y0, px, 2] += k * (p2 * colour[n, 2] + a * colour[n, 5])
                    free[py - Y0, px] = k * (1 - a)
                    if k > 0.5 and k * (1 - a) <= 0.5:
                        depth[py - Y0, px] = z
        for py in range(Y0, Y1):
            for px in range(W):
                k = free[py - Y0, px]
                if k < 1:
                    for q in range(3):
                        out[py, px, q] = out[py, px, q] * k + here[py - Y0, px, q]
                    Z[py, px] = max(Z[py, px], depth[py - Y0, px])


@njit(parallel=True, cache=True)
def fly(cam, at, long, broad, colour, glow, blur, Z, out):
    """Small things in the air, from the farthest to the nearest. long and broad: two half axes of a petal in metres.

    glow 0: a petal that covers what is behind it. More than 0: a light, whose halo is so many times its size.
    """
    H, W = Z.shape
    e, r, u, f = cam[0:3], cam[3:6], cam[6:9], cam[9:12]
    for band in prange((H + BAND - 1) // BAND):
        Y0, Y1 = band * BAND, min(band * BAND + BAND, H)
        for n in range(len(at)):
            x, y, z = at[n, 0] - e[0], at[n, 1] - e[1], at[n, 2] - e[2]
            d = x * f[0] + y * f[1] + z * f[2]
            if d < 0.15:
                continue
            i = 1 / d
            k = cam[12] * i
            cx, cy = (x * r[0] + y * r[1] + z * r[2]) * k + cam[14], cam[15] - (x * u[0] + y * u[1] + z * u[2]) * k
            a0 = (long[n, 0] * r[0] + long[n, 1] * r[1] + long[n, 2] * r[2]) * k
            a1 = -(long[n, 0] * u[0] + long[n, 1] * u[1] + long[n, 2] * u[2]) * k
            b0 = (broad[n, 0] * r[0] + broad[n, 1] * r[1] + broad[n, 2] * r[2]) * k
            b1 = -(broad[n, 0] * u[0] + broad[n, 1] * u[1] + broad[n, 2] * u[2]) * k
            c = abs(i * blur[0] - 1) * blur[1]
            c = c * c + 0.36
            xx, xy, yy = a0 * a0 + b0 * b0, a0 * a1 + b0 * b1, a1 * a1 + b1 * b1
            thin = xx * yy - xy * xy + 0.02 * (xx + yy)
            xx, yy = xx + c, yy + c
            full = xx * yy - xy * xy
            share = math.sqrt(thin / full)
            reach = 1.0 + 2.2 * glow[n] if glow[n] > 0 else 2.15  # a petal is broader at one end, see below
            hx, hy = math.sqrt(xx) * reach + 1, math.sqrt(yy) * reach + 1
            if cy + hy < Y0 or cy - hy > Y1 or cx + hx < 0 or cx - hx > W:
                continue
            soft = min(0.35 + 1.0 * math.sqrt(c * (xx + yy) / full), 1.0)
            for py in range(max(Y0, int(cy - hy)), min(Y1, int(cy + hy) + 2)):
                dy = py + 0.5 - cy
                for px in range(max(0, int(cx - hx)), min(W, int(cx + hx) + 2)):
                    if Z[py, px] >= i:
                        continue
                    dx = px + 0.5 - cx
                    q = (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / full
                    if glow[n] > 0:
                        s = share * (math.exp(-2.2 * q) + 0.10 * math.exp(-q * 5.0 / (reach * reach)))
                        for m in range(3):
                            out[py, px, m] += colour[n, m] * s
                        continue
                    if q > reach * reach:
                        continue
                    # Where on the petal this is, along its two half axes. They may look askew, or fall into one line
                    t = min(max((a0 * (yy * dx - xy * dy) + a1 * (xx * dy - xy * dx)) / full, -1.2), 1.2)
                    bend = 0.55 * (t * t - 0.4)  # a petal is not flat: its middle line is an arc
                    x0, y0 = dx - bend * b0, dy - bend * b1
                    u0, u1 = (yy * x0 - xy * y0) / full, (xx * y0 - xy * x0) / full
                    far = math.sqrt(max(u0 * x0 + u1 * y0, 0.0)) * (1.02 + 0.34 * t)
                    s = share * (1 - smooth(1 - soft, 1.0 + 0.25 * soft, far))
                    k = 0.84 - 0.22 * t + 0.16 * min(max(b0 * u0 + b1 * u1, -1.0), 1.0)
                    for m in range(3):
                        out[py, px, m] += (colour[n, m] * k - out[py, px, m]) * s


def order(cam, at):
    """Numbers of things from the farthest to the nearest. Equal ones keep their order."""
    return np.argsort(-(at[:, :3] - cam[:3]) @ cam[9:12], kind="stable")


def push(at, time, gusts):
    """How far a gust has moved things by now (n x 2, metres) and how strongly it still blows. gusts: rows of
    (time, x, y, strength, turn). The air leaves the place in a ring, turned to one side."""
    out, blow = np.zeros((len(at), 2)), np.zeros(len(at))
    for t0, x, y, strength, turn in gusts:
        d = at[:, :2] - [x, y]
        r = np.linalg.norm(d, axis=1)
        age = time - t0 - r / 5.5  # it needs time to get there
        on = np.maximum(age, 0)
        way = d / np.maximum(r, 1e-6)[:, None]
        way = way + turn * np.stack([-way[:, 1], way[:, 0]], 1)
        far = strength * np.exp(-((r / 2.6) ** 2))
        out += (far * (1 - np.exp(-on / 0.55)))[:, None] * way
        blow += far * np.exp(-on / 0.7) * np.sin(2 * math.pi * 0.95 * on) * (age > 0)
    return out, blow


class Cards:
    """Pictures of flowers from all around, for as many fields as like."""

    def __init__(self, seeds, colours, gain=None):
        levels = flower.cards(seeds, colours)
        self.kinds, self.gain = len(seeds), np.ones(len(seeds)) if gain is None else np.array(gain, float)
        self.data = np.concatenate(
            [np.minimum(np.rint(v / flower.UNIT), 65535).astype(np.uint16).reshape(-1, 4) for v in levels]
        )
        ends = np.cumsum([0, *(v.shape[0] * v.shape[1] * v.shape[2] for v in levels)])
        self.sizes = np.array([[a, v.shape[1], v.shape[2]] for a, v in zip(ends, levels, strict=False)], np.int64)
        n, h, w = levels[0].shape[:3]
        full = levels[0][..., 3] > 0
        self.spans = np.tile(np.array([2.0, -1.0]), (n, ROWS, 1))
        for k in range(n):
            for j, rows in enumerate(np.array_split(full[k], ROWS)):
                at = np.nonzero(rows.any(0))[0]
                if len(at):
                    self.spans[k, j] = at[0] / w, (at[-1] + 1) / w


class Field:
    """Flowers on a surface. keep: (x, y) -> bool says where one may stand. share: of each kind."""

    def __init__(self, seed, count, area, keep, cards, share, size=(0.8, 1.15)):
        rng = np.random.default_rng(seed)
        x0, y0, x1, y1 = area
        at = np.empty((0, 2))
        while len(at) < count:
            more = rng.uniform([x0, y0], [x1, y1], (count, 2))
            at = np.concatenate([at, more[keep(more[:, 0], more[:, 1])]])
        self.at, self.cards = at[:count], cards
        self.size = rng.uniform(*size, count)
        self.kind = rng.choice(cards.kinds, count, p=np.array(share) / np.sum(share))
        self.turn = rng.uniform(0, flower.TURNS, count)
        self.phase, self.tone = rng.uniform(0, 2 * math.pi, count), rng.uniform(0.75, 1.15, count)
        self.tone *= cards.gain[self.kind]

    @classmethod
    def join(cls, fields):
        """Several fields with the same pictures as one, so that they are painted in one go."""
        new = cls.__new__(cls)
        new.cards = fields[0].cards
        for key in ("at", "size", "kind", "turn", "phase", "tone"):
            setattr(new, key, np.concatenate([getattr(f, key) for f in fields]))
        return new

    def paint(self, cam, time, light, back, mist, haze, wind, gusts, blur, Z, out, sample=0, only=None):
        """light: colour that falls on them. back: (direction, colour) of a light behind them, which shines through
        those that stand between it and the camera. mist: (x, y) -> colour into which far ones fade, haze: share per metre.
        wind: metres at the top, to +X, +Y. sample: between two pictures of a flower, some samples take one and some
        the other, so that it turns smoothly when the camera goes round it. only: (places, depths) -> bool, which
        flowers to paint."""
        at = np.concatenate([self.at, np.zeros((len(self.at), 1))], 1)
        rank = order(cam, at)[::-1]
        at = at[rank]
        d = (at - cam[:3]) @ cam[9:12]
        near = (d > 0.25) & (d < 60)
        if only is not None:
            near &= only(at, d)
        if not near.any():
            return
        rank, at, d = rank[near], at[near], d[near]
        _, blow = push(at, time, gusts)
        x, y = at[:, 0], at[:, 1]
        sway = 0.6 * np.sin(1.25 * time - 0.9 * x - 0.5 * y) + 0.4 * np.sin(2.9 * time + self.phase[rank])
        lean = np.outer(1 + 0.8 * sway, wind)
        mid = np.array([g[1:3] for g in gusts]).mean(0) if len(gusts) else np.zeros(2)
        out_way = at[:, :2] - mid
        out_way /= np.maximum(np.linalg.norm(out_way, axis=1), 1e-6)[:, None]
        lean += blow[:, None] * 0.35 * out_way
        rows = np.concatenate([at[:, :2], self.size[rank, None], lean], 1)
        k = np.exp(-((d * haze) ** 2))[:, None]
        ways = np.stack([x - cam[0], y - cam[1]], 1)
        toward = (ways @ back[0][:2]) / np.maximum(np.linalg.norm(ways, axis=1) * np.linalg.norm(back[0][:2]), 1e-9)
        lit = np.array(light) + np.exp((toward - 1) / 0.045)[:, None] * np.array(back[1])
        colour = np.concatenate([self.tone[rank, None] * lit * k, (1 - k) * mist(x - cam[0], y - cam[1])], 1)
        seen = np.arctan2(x - cam[0], y - cam[1]) * flower.TURNS / (2 * math.pi) + self.turn[rank]
        some = (self.phase[rank] + sample * 0.6180339887) % 1.0
        which = (self.kind[rank] * flower.TURNS + np.floor(seen + some).astype(np.int64) % flower.TURNS).astype(
            np.int64
        )
        c = self.cards
        plant(cam, rows, which, colour, c.data, c.sizes, c.spans, np.array(blur, float), Z, out)


def _inside(at, edge=0.03):
    """1 in the room, down to 0 at its walls, where things go out on one side and come in on the other."""
    k = np.clip(np.minimum(at, 1 - at).min(1) / edge, 0, 1)
    return k * k * (3 - 2 * k)


class Petals:
    """Petals that fall, turn over and are carried by the wind. A petal that leaves the room comes back opposite."""

    def __init__(self, seed, count, room, colours, share, size=0.030, fall=0.42, wind=(0.25, 0.05)):
        rng = np.random.default_rng(seed)
        self.low, self.span = np.array(room[0], float), np.array(room[1], float) - room[0]
        self.start, self.phase = rng.random((count, 3)), rng.uniform(0, 2 * math.pi, (count, 4))
        self.rate, self.turn = (
            rng.uniform(0.75, 1.3, count),
            rng.uniform(1.6, 4.2, (count, 2)) * rng.choice([-1, 1], (count, 2)),
        )
        self.size, self.fall, self.wind = size * rng.uniform(0.7, 1.25, count), fall, np.array(wind)
        self.narrow = rng.uniform(0.36, 0.56, count)
        self.colour = np.array(colours, float)[rng.choice(len(colours), count, p=np.array(share) / np.sum(share))]

    def at(self, time, gusts):
        p = self.start * self.span
        p[:, :2] += self.wind * time
        p[:, 0] += 0.10 * np.sin(1.7 * self.rate * time + self.phase[:, 0])
        p[:, 1] += 0.08 * np.sin(1.3 * self.rate * time + self.phase[:, 1])
        p[:, 2] -= self.fall * self.rate * time + 0.05 * np.sin(3.1 * self.rate * time + self.phase[:, 2])
        p %= self.span
        size = self.size * _inside(p / self.span)
        p += self.low
        moved, _ = push(p, time, gusts)
        p[:, :2] += moved
        a, b = self.turn[:, 0] * time + self.phase[:, 2], self.turn[:, 1] * 0.6 * time + self.phase[:, 3]
        long = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], 1)
        side = np.stack([-np.sin(a), np.cos(a), np.zeros(len(a))], 1)
        up = np.cross(long, side)
        c = self.turn[:, 1] * time + self.phase[:, 1]
        broad = side * np.cos(c)[:, None] + up * np.sin(c)[:, None]
        return p, long * size[:, None], broad * (size * self.narrow)[:, None]

    def paint(self, cam, time, gusts, moon, light, back, blur, Z, out):
        """moon: the direction from which they are lit through. light, back: from the front and through them."""
        p, long, broad = self.at(time, gusts)
        rank = order(cam, p)
        n = np.cross(long, broad)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        through = np.abs(n @ moon)[:, None]
        colour = self.colour * (
            np.array(light) * (0.45 + 0.55 * np.abs(n @ cam[9:12]))[:, None] + np.array(back) * through
        )
        zero = np.zeros(len(p))
        fly(cam, p[rank], long[rank], broad[rank], colour[rank], zero, np.array(blur, float), Z, out)


class Sparks:
    """Little lights that drift, rise and flicker."""

    def __init__(self, seed, count, room, colour, size=0.004, rise=0.10):
        rng = np.random.default_rng(seed)
        self.low, self.span = np.array(room[0], float), np.array(room[1], float) - room[0]
        self.start, self.phase = rng.random((count, 3)), rng.uniform(0, 2 * math.pi, (count, 5))
        self.rate, self.size = rng.uniform(0.5, 1.5, count), size * rng.uniform(0.5, 1.5, count)
        self.colour, self.rise = np.array(colour, float), rise

    def paint(self, cam, time, gusts, blur, Z, out):
        p = self.start * self.span
        p[:, 2] += self.rise * self.rate * time
        for i in range(3):
            p[:, i] += 0.16 * np.sin(0.8 * self.rate * time + self.phase[:, i])
            p[:, i] += 0.05 * np.sin(2.3 * self.rate * time + self.phase[:, (i + 2) % 5])
        p %= self.span
        near = _inside(p / self.span)
        p += self.low
        p[:, :2] += push(p, time, gusts)[0]
        life = np.sin(math.pi * np.clip((p[:, 2] - self.low[2]) / self.span[2], 0, 1)) ** 0.5
        bright = near * life * (0.55 + 0.45 * np.sin(2.1 * self.rate * time + self.phase[:, 3])) ** 1.5
        rank = order(cam, p)
        axis = self.size[:, None] * cam[3:6], self.size[:, None] * cam[6:9]
        colour = np.outer(bright, self.colour)
        halo = np.full(len(p), 2.6)
        fly(cam, p[rank], axis[0][rank], axis[1][rank], colour[rank], halo, np.array(blur, float), Z, out)


def drops(time, touches, seed=5, each=12, rate=1.0):
    """Drops that jump from the water where something touches it: thrown up, pulled down, gone at the surface."""
    rng, rows = np.random.default_rng(seed), []
    for t0, x, y, strength in touches:
        way, up = rng.uniform(0, 2 * math.pi, each), rng.uniform(0.5, 1.7, each) * rate
        out, size = rng.uniform(0.25, 1.0, each) * rate, rng.uniform(0.0018, 0.0042, each)
        age = time - t0
        if age <= 0 or age > 0.6:
            continue
        up, out = up * min(strength * 14, 1.3), out * min(strength * 14, 1.3)
        z = up * age - 4.905 * age * age
        p = np.stack([x + (0.05 + out * age) * np.cos(way), y + (0.05 + out * age) * np.sin(way), z, size], 1)
        rows.append(p[z > 0])
    return np.concatenate(rows) if rows else np.empty((0, 4))
