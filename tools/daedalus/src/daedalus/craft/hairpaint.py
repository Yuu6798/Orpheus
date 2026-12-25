"""Painters for one unrolled lock. A lock is never a tube: it is a flat strip with a few drawn strands on it.

Colours are RGB from 0 to 255. Rows of a palette are sheet rows, so a colour can change from crown to tip.
Every painter is a plain object with its colours, called as painter(canvas, cover) by `locks.dress`.
"""

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .curves import F, lerp, noise, smoothstep

OUT = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 11))  # across the painted side, closer together towards the edges


def rgb(colour):
    return np.array(colour, F)


class Canvas:
    """The unrolled picture of one lock: rows follow its length, columns run from the left edge to the right."""

    def __init__(self, lock):
        self.lock = lock
        g = np.linspace(0, lock.s[-1], 600)
        y = np.interp(g, lock.s, 0.5 * (lock.L + lock.R)[:, 2])
        d = np.where(y < lock.far[0], 1.0, lock.far[1]) * lock.k * 0.85
        r = np.r_[0, np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(g))]
        self.h = int(np.ceil(r[-1])) + 1
        self.wide = max(int(np.ceil(min(lock.w.max(), 60.0) * lock.k)) + 2, 10)
        self.s = np.interp(np.arange(self.h) + 0.5, r, g).astype(F)  # length from the root at every row
        self.rows = (g, r / self.h)
        # Sheet row, half width and the grids that all painters share
        self.y = np.interp(self.s, lock.s, 0.5 * (lock.L + lock.R)[:, 2]).astype(F)
        self.half = (0.5 * np.interp(self.s, lock.s, lock.w)).astype(F)
        self.widest, self.length = float(lock.w.max()), lock.s[-1]
        self.u = ((np.arange(self.wide) + 0.5) / self.wide * 2 - 1).astype(F)

    def v(self, s):
        """The height in the tile, 0 at the root, for a length along the lock."""
        return np.interp(s, *self.rows)

    def spread(self, cover):
        """Bring values on the lock's points (rows, 11) to the pixels."""
        q = np.stack([np.interp(self.u, OUT, r) for r in cover]).astype(F)
        return np.stack([np.interp(self.s, self.lock.s, q[:, j]) for j in range(self.wide)], axis=1)

    def ink(self):
        """The strength of the outline on whichever edge is closer."""
        right = (np.broadcast_to(self.u, (self.h, self.wide)) > 0).astype(int)
        return np.stack([self.lock.edge_ink(self.s, e) for e in (0, 1)], axis=1)[np.arange(self.h)[:, None], right]

    def path(self, q0, q1, s0, s1, bow, power):
        """A strand from (q0, s0) to (q1, s1): its place across in pixels, and a thickness that ends at zero."""
        t = np.clip((self.s - s0) / max(s1 - s0, 1e-3), 0, 1)
        x = (q0 + (q1 - q0) * t + bow * np.sin(np.pi * t)) * self.half
        return x, np.clip(np.sin(np.pi * t), 0, 1) ** power * ((self.s > s0) & (self.s < s1))


@dataclass(frozen=True)
class Dark:
    """Dark hair: long soft folds, ink lines with a shadow on one side, and a band of gloss with torn edges.

    rows: (sheet row, line, dark, middle, light). sheen: the band's shade, body and brightest strands.
    Settings per lock: lines, folds, fine (line width), edge, rim, and sheen=[(place, half height, strength)...]
    with the place measured from the root.
    """

    SETTINGS: ClassVar[tuple] = ("lines", "folds", "fine", "edge", "rim", "sheen")

    rows: tuple
    sheen: tuple
    rim: tuple = (142, 108, 142)
    cover: tuple = (0.40, 0.45, 0.38)  # how much of each channel a lock above takes away

    def colours(self, y):
        """Four colours for every row, as (rows, 1, 4 colours, 3)."""
        ys = [r[0] for r in self.rows]
        four = [
            np.stack([np.interp(y, ys, [r[i][c] for r in self.rows]) for c in range(3)], axis=-1)
            for i in range(1, 5)
        ]
        return np.stack(four, axis=1).astype(F)[:, None]

    def __call__(self, canvas, cover=None):
        lock, s, half = canvas.lock, canvas.s, canvas.half
        o, k, widest, length = lock.options, lock.k, canvas.widest, canvas.length
        rg = np.random.default_rng(lock.seed)
        u, along = np.meshgrid(canvas.u, s)
        x = u * half[:, None]  # sheet pixels from the middle
        q = u * widest * 0.5  # follows the strands, which gather where the lock narrows
        pal = self.colours(canvas.y)
        shade, body, bright = (rgb(c) for c in self.sheen)
        lines = o.get("lines", 1.0)
        many = max(1.0, length / 330)

        def count(n):
            return int(n) + int(rg.random() < n - int(n))

        # Broad, soft tone that runs with the hair
        a = noise(q, along, 12.0, 230, lock.seed + 1) - 0.5
        b = noise(q, along, 4.8, 260, lock.seed + 2) - 0.5
        c = noise(q, along, 1.7, 180, lock.seed + 3) - 0.5
        v = (
            0.46
            + 0.50 * a
            + 0.30 * b
            + 0.09 * c
            + 0.12 * (1 - 2 * u**2)
            - 0.12 * u * (1 if lock.seed % 2 else -1)
            + lock.tone
        )
        v = np.clip(v, 0, 1)
        low = lerp(pal[:, :, 1], pal[:, :, 2], np.clip(v * 2, 0, 1))
        im = np.where((v < 0.5)[..., None], low, lerp(pal[:, :, 2], pal[:, :, 3], np.clip(v * 2 - 1, 0, 1)))

        def soft(im, line, width, amount, side):
            """The shadow under a strand: hard along the strand, fading away on one side."""
            x0, t = line
            d = (x - x0[:, None]) * side
            on = np.exp(-((np.maximum(d, 0) / (width * np.clip(half / 7, 0.25, 1))[:, None]) ** 1.5))
            on = on * np.clip(d * k * 0.9 + 0.5, 0, 1) * t[:, None]
            return lerp(im, np.broadcast_to(pal[:, :, 0], im.shape), (on * amount).astype(F))

        def stroke(im, line, width, colour, amount):
            """An ink line, widest in the middle."""
            x0, t = line
            w = width * t * np.clip(half / 5.0, 0.15, 1)
            on = np.clip((w[:, None] - np.abs(x - x0[:, None])) * k * 0.9 + 0.5, 0, 1) * np.clip(
                w[:, None] * k * 1.6, 0, 1
            )
            return lerp(im, np.broadcast_to(colour[:, None], im.shape), (on * amount).astype(F))

        def path(q0, q1, s0, s1, bow=0.0):
            return canvas.path(q0, q1, s0, s1, bow, 0.7)

        for _ in range(count(o.get("folds", lines) * widest / 17.0 * many)):
            q0, s0 = rg.uniform(-0.7, 0.7), rg.uniform(-0.15, 0.55) * length
            q1, s1 = q0 + rg.uniform(-0.12, 0.12), s0 + rg.uniform(0.35, 0.8) * min(length, 420)
            width, amount, side = rg.uniform(1.8, 4.6), rg.uniform(0.28, 0.6), rg.choice([-1, 1])
            im = soft(im, path(q0, q1, s0, s1, rg.uniform(-0.08, 0.08)), width, amount, side)
        for place, tall, amount in o.get("sheen", ()):
            im = self.gloss(im, canvas, rg, count, (u, along, q), (place, tall, amount), (shade, body, bright))
        for _ in range(count(lines * widest / 21.0 * many)):
            q0, s0 = rg.uniform(-0.62, 0.62), rg.uniform(-0.12, 0.5) * length
            s1 = s0 + rg.uniform(0.4, 0.9) * min(length, 440)
            q1, bow = np.clip(q0 + rg.uniform(-0.16, 0.16), -0.85, 0.85), rg.uniform(-0.12, 0.12)
            side = rg.choice([-1, 1])
            width = (0.32 + 0.62 * rg.random() ** 1.6) * o.get("fine", 1.0)
            line = path(q0, q1, s0, s1, bow)
            im = soft(im, line, rg.uniform(1.6, 3.8), rg.uniform(0.45, 0.8), side)
            im = stroke(im, line, width, pal[:, 0, 0] * F(0.86), rg.uniform(0.85, 1.0))
            if rg.random() < 0.55:  # a pale strand on the lit side
                e = -side * 1.5 / widest * 2
                line = path(q0 + e, q1 + e, s0 + 0.15 * (s1 - s0), s1 - 0.25 * (s1 - s0), bow)
                im = stroke(im, line, 0.30, pal[:, 0, 3] * F(1.16), rg.uniform(0.35, 0.7))
        for _ in range(count(lines * widest / 26.0 * many)):
            q0, s0 = rg.uniform(-0.8, 0.8), rg.uniform(0.0, 0.75) * length
            lit = rg.random() < 0.5
            line = path(
                q0,
                np.clip(q0 + rg.uniform(-0.14, 0.14), -0.9, 0.9),
                s0,
                s0 + rg.uniform(0.12, 0.3) * min(length, 420),
            )
            width = rg.uniform(0.18, 0.32)
            im = stroke(im, line, width, pal[:, 0, 3] * F(1.12) if lit else pal[:, 0, 0], rg.uniform(0.3, 0.65))
        if cover is not None:
            im = im * (1 - canvas.spread(cover)[..., None] * rgb(self.cover))
        # Edges: a faint blur, a pale line inside one of them, and the broken outline
        d = (1 - np.abs(u)) * half[:, None]
        im = im * (1 - 0.20 * np.clip(1 - d / 4.0, 0, 1) ** 1.6)[..., None]
        rim = o.get("rim", 0.0)
        if rim:
            side = 1 if rg.random() < 0.5 else -1
            r0 = rg.uniform(0.1, 0.5) * length
            run = smoothstep(r0, r0 + 40, s) * (1 - smoothstep(r0 + 0.25 * length, r0 + 0.25 * length + 50, s))
            on = np.clip(0.5 + (0.42 - np.abs(d - 1.9)) * k * 0.8, 0, 1) * (u * side > 0) * run[:, None]
            im = lerp(im, np.broadcast_to(rgb(self.rim), im.shape), (on * rim * 0.8).astype(F))
        width = o.get("edge", 0.42) * np.clip(half / 5.0, 0.25, 1)
        ink = canvas.ink()
        on = np.clip((width[:, None] * (0.4 + 0.6 * ink) - d) * k * 0.8 + 0.5, 0, 1) * ink
        on = on * smoothstep(0, lock.fade, s)[:, None]
        im = lerp(im, np.broadcast_to(pal[:, :, 0], im.shape), (on * 0.95).astype(F))
        im = im * (1 - 0.35 * (1 - smoothstep(0, lock.root * 1.6, s)))[:, None, None]
        return np.clip(im, 0, 255)

    @staticmethod
    def gloss(im, canvas, rg, count, grids, band, colours):
        """One band of light. Its upper edge is a row of rounded lobes, its lower edge uneven fine teeth."""
        (u, along, q), (place, tall, amount), (shade, body, bright) = grids, band, colours
        seed, widest, line = canvas.lock.seed, canvas.widest, q[0]
        place = place + tall * rg.uniform(-0.16, 0.16)
        haze = np.exp(-0.5 * ((along - place) / (tall * 1.7)) ** 2) * (1 - 0.5 * np.abs(u))
        im = lerp(im, im * F(0.88) + shade * F(0.20), (haze * amount).astype(F))
        lobes = max(1, round(widest / 23.0))
        z = (u * 0.5 + 0.5) * lobes + 0.13 * np.sin(seed)
        zz = 2 * (z - np.floor(z)) - 1
        jitter = np.array([rg.uniform(-1, 1) for _ in range(lobes + 3)], F)[np.floor(z).astype(int) % (lobes + 3)]
        round_top = np.sqrt(np.clip(1 - np.abs(zz) ** 2.4, 0, 1))
        top = place - 0.95 * tall + tall * (0.62 + 0.25 * jitter) * round_top + 0.10 * tall * jitter
        low = np.full(canvas.wide, place + 0.30 * tall, F) + 0.30 * tall * (
            noise(line, line * 0, 5.0, 1, seed + 8) - 0.5
        )
        for _ in range(max(3, int(round(widest / 2.6)))):
            x0, w, h = (
                rg.uniform(-0.5, 0.5) * widest,
                rg.uniform(0.7, 2.3),
                tall * (0.25 + 1.15 * rg.random() ** 1.8),
            )
            low = np.maximum(low, place + 0.30 * tall + h * np.clip(1 - np.abs(line - x0) / w, 0, 1))
        for _ in range(count(widest / 13.0)):  # notches between the teeth
            x0, w = rg.uniform(-0.45, 0.45) * widest, rg.uniform(0.35, 0.9)
            low = low - (tall * rg.uniform(0.6, 1.5)) * np.clip(1 - np.abs(line - x0) / w, 0, 1)
        on = smoothstep(top - 0.8, top + 0.8, along) * (1 - smoothstep(low - 1.3, low + 1.3, along)) * amount
        tone = np.clip(0.42 + 1.1 * (noise(q, along, 3.0, 90, seed + 10) - 0.5), 0, 1)
        mixed = lerp(np.broadcast_to(shade, im.shape), np.broadcast_to(body, im.shape), tone)
        im = lerp(im, mixed, (on * 0.92).astype(F))
        for _ in range(count(widest / 16.0)):
            x0, w = rg.uniform(-0.42, 0.42) * widest, rg.uniform(0.3, 0.8)
            g = np.clip(1 - np.abs(q - x0) / w, 0, 1) ** 0.6
            g = g * np.clip(1 - np.abs(along - place + 0.1 * tall) / (0.75 * tall), 0, 1) ** 0.5
            im = lerp(im, np.broadcast_to(bright, im.shape), (g * on * 0.75).astype(F))
        return im


@dataclass(frozen=True)
class Pale:
    """White or very light hair. Nothing is darkened at the sides, or every lock turns into a tube.

    A strand is three marks at once: a thin line, a pure white hair right beside it, and a soft shadow on the
    other side. bands of white and pale grey cross the locks at the same height, torn into teeth.

    line, shade, grey and white are colours. band lists (sheet row, 0 grey .. 1 white). teeth is how far the band
    is torn, gloss (area per highlight, half lengths, half widths) and parting (length from the root, brightness)
    replaces the band near the root of locks with part=True.
    Settings per lock are the names in SETTINGS.
    """

    SETTINGS: ClassVar[tuple] = (
        *("folds", "lines", "hairs", "gloss", "fine", "edge", "rim", "teeth"),
        *("base", "grade", "under", "dark", "skin", "part"),
    )

    line: tuple
    shade: tuple
    grey: tuple
    white: tuple
    band: tuple
    teeth: float = 18.0
    gloss: tuple = (900, (14, 46), (1.8, 4.8))
    parting: tuple = ((0, 0.02), (10, 0.10), (24, 0.62), (38, 1.0), (64, 1.0), (88, 0.58), (120, 0.34), (180, 0.42))
    parting_light: tuple = (52, 20)  # where the crown catches light, and how widely
    parting_ends: tuple = (105, 200)
    pure: tuple = (255, 255, 255)
    spark: tuple = (255, 254, 254)
    cover: tuple = (0.21, 0.25, 0.225)
    root: tuple = field(default=(0.9, 1.1, 1.0))  # the root's darkness per channel
    skin: tuple = (0.0, 0.032, 0.027)  # skin showing through tips that lie on the face
    base: float = 0.66
    folds_scale: float = 1.0
    lines_scale: float = 1.0
    hairs_scale: float = 1.0
    edge_width: float = 0.30
    edge_alpha: float = 0.75

    def __call__(self, canvas, cover=None):
        lock, h, wide, s, half = canvas.lock, canvas.h, canvas.wide, canvas.s, canvas.half
        o, k, widest, length = lock.options, lock.k, canvas.widest, float(canvas.length)
        rg = np.random.default_rng(lock.seed)
        u, along = np.meshgrid(canvas.u, s)
        x, qx = u * half[:, None], canvas.u * widest * 0.5
        line, shade, grey, white = (rgb(c) for c in (self.line, self.shade, self.grey, self.white))
        pure = rgb(self.pure)

        def torn(grain, seed):
            return 2 * noise(qx, qx * 0, grain, 1, lock.seed + seed) - 1

        # Every hair reads the band a little earlier or later, which tears its edge
        a = self.teeth * o.get("teeth", 1.0)
        jag = a * (0.55 * torn(0.9, 41) + 0.70 * torn(2.2, 42) + 0.95 * torn(7.0, 43)) + a * 0.9 * rg.uniform(-1, 1)
        ty, tv = np.array(self.band, float).T
        v = np.interp(canvas.y[:, None] + jag[None], ty, tv).astype(F)
        if o.get("part"):
            ps, pv = np.array(self.parting, float).T
            on = (1 - smoothstep(*self.parting_ends, s))[:, None]
            v = (v * (1 - on) + np.interp(s[:, None] + 0.42 * jag[None], ps, pv) * on).astype(F)
        v = v + o.get("grade", 0.12) * u * (1 if lock.seed % 2 else -1)
        v = v + 0.16 * (2 * noise(x + 0 * along, along, 6.0, 120, lock.seed + 1) - 1)
        v = v + 0.10 * (2 * noise(u * widest * 0.5, along, 1.3, 90, lock.seed + 2) - 1) + lock.tone
        v = np.clip(v, 0, 1)
        v = (v * v * (3 - 2 * v) * 0.6 + v * 0.4) * o.get("base", self.base)
        im = lerp(np.broadcast_to(grey, (h, wide, 3)), np.broadcast_to(white, (h, wide, 3)), v).astype(F)

        def soft(im, x0, t, width, amount, side):
            d = (x - x0[:, None]) * side
            on = np.exp(-((np.maximum(d, 0) / (width * np.clip(half / 8, 0.25, 1))[:, None]) ** 1.4))
            on = on * np.clip(d * k * 0.8 + 0.5, 0, 1) * t[:, None]
            return lerp(im, np.broadcast_to(shade, im.shape), (on * amount).astype(F))

        def hair(im, x0, t, width, colour, amount):
            w = width * t * np.clip(half / 4.0, 0.2, 1)
            on = np.clip((w[:, None] - np.abs(x - x0[:, None])) * k * 0.8 + 0.5, 0, 1) * np.clip(
                w[:, None] * k * 1.5, 0, 1
            )
            return lerp(im, np.broadcast_to(colour, im.shape), (on * amount).astype(F))

        def path(q0, q1, s0, s1, bow=0.0):
            return canvas.path(q0, q1, s0, s1, bow, 0.6)

        many = max(1.0, length / 380)

        def count(n):
            return int(n) + int(rg.random() < n - int(n))

        for _ in range(count(o.get("folds", self.folds_scale) * widest / 15.0 * many)):
            q0, s0 = rg.uniform(-0.8, 0.8), rg.uniform(-0.1, 0.6) * length
            q1, s1 = q0 + rg.uniform(-0.1, 0.1), s0 + rg.uniform(0.3, 0.8) * min(length, 480)
            x0, t = path(q0, q1, s0, s1, rg.uniform(-0.08, 0.08))
            im = soft(im, x0, t, rg.uniform(1.6, 4.5), rg.uniform(0.18, 0.42), rg.choice([-1, 1]))
        im = self.sparks(im, canvas, rg, count, x)
        for _ in range(count(o.get("lines", self.lines_scale) * widest / 12.0 * many)):
            q0, s0 = rg.uniform(-0.85, 0.85), rg.uniform(-0.15, 0.55) * length
            s1, side = s0 + rg.uniform(0.45, 1.0) * min(length, 520), rg.choice([-1, 1])
            q1, bow = np.clip(q0 + rg.uniform(-0.18, 0.18), -0.92, 0.92), rg.uniform(-0.10, 0.10)
            x0, t = path(q0, q1, s0, s1, bow)
            im = soft(im, x0, t, rg.uniform(2.0, 5.0), rg.uniform(0.30, 0.62), side)
            im = hair(im, x0, t, rg.uniform(0.24, 0.52) * o.get("fine", 1.0), line, rg.uniform(0.45, 0.85))
            width = rg.uniform(0.6, 1.5)
            im = hair(
                im, x0 - side * (width + 0.35) * np.clip(half / 6, 0.3, 1), t, width, pure, rg.uniform(0.7, 1.0)
            )
        for _ in range(count(o.get("hairs", self.hairs_scale) * widest / 9.0 * many)):
            q0, s0 = rg.uniform(-0.9, 0.9), rg.uniform(-0.05, 0.75) * length
            x0, t = path(q0, q0 + rg.uniform(-0.12, 0.12), s0, s0 + rg.uniform(0.15, 0.45) * min(length, 480))
            width = rg.uniform(0.18, 0.45)
            im = hair(im, x0, t, width, pure if rg.random() < 0.6 else shade, rg.uniform(0.35, 0.8))
        if cover is not None:
            dim = np.clip(canvas.spread(cover), 0, 1)[..., None] * rgb(self.cover)
            im = im * (1 - dim * o.get("under", 1.0))
        # Edges: a white hair just inside, then the outline, both coming and going
        d = (1 - np.abs(u)) * half[:, None]
        ink = canvas.ink()
        on = np.clip((0.75 - np.abs(d - 1.35)) * k * 0.7 + 0.5, 0, 1) * np.clip(half / 4, 0, 1)[:, None] * ink**2
        im = lerp(im, np.broadcast_to(pure, im.shape), (on * o.get("rim", 0.9)).astype(F))
        width = o.get("edge", self.edge_width) * np.clip(half / 4.0, 0.3, 1)
        on = np.clip((width[:, None] * (0.4 + 0.6 * ink) - d) * k * 0.8 + 0.5, 0, 1) * ink
        on = on * smoothstep(0, lock.fade, s)[:, None]
        im = lerp(im, np.broadcast_to(line, im.shape), (on * self.edge_alpha).astype(F))
        im = im * (1 - o.get("dark", 0.22) * (1 - smoothstep(0, lock.root * 1.6, s)))[:, None, None] ** rgb(
            self.root
        )
        if o.get("skin"):
            im = im * (1 - (o["skin"] * smoothstep(0.80, 1.0, s / length))[:, None, None] * rgb(self.skin))
        return np.clip(im, 0, 255)

    def sparks(self, im, canvas, rg, count, x):
        """Long white highlights that gather where the band is bright."""
        lock, s, half, length = canvas.lock, canvas.s, canvas.half, float(canvas.length)
        area, (short, long), (thin, thick) = self.gloss
        at = np.linspace(0, length, 240)
        bright = np.interp(np.interp(at, lock.s, 0.5 * (lock.L + lock.R)[:, 2]), *np.array(self.band, float).T)
        chance = bright**3 * (0.15 + np.interp(at, lock.s, lock.w) / max(canvas.widest, 1e-6))
        if lock.options.get("part"):
            chance = chance + 2.2 * np.exp(-(((at - self.parting_light[0]) / self.parting_light[1]) ** 2))
        n = count(lock.options.get("gloss", 1.0) * float(np.trapezoid(lock.w, lock.s)) / area)
        if not chance.any():  # the whole lock lies in the grey of the band
            return im
        for s0 in rg.choice(at, n, p=chance / chance.sum()):
            reach, q0 = rg.uniform(short, long), rg.uniform(-0.8, 0.8)
            i, j = np.searchsorted(s, [s0 - reach, s0 + reach])
            if j - i < 3:
                continue
            ds = (s[i:j] - s0) / reach
            b = (
                rg.uniform(thin, thick)
                * np.clip(half[i:j] / 9, 0.3, 1.3)
                * np.sqrt(np.clip(1 - np.abs(ds) ** 1.7, 0, 1))
                + 0.02
            )
            middle = ((q0 + rg.uniform(-0.08, 0.08) * ds) * half[i:j])[:, None]
            on = (
                np.exp(-(((x[i:j] - middle) / b[:, None]) ** 2) * 1.5)
                * (1 - np.abs(ds) ** 3)[:, None]
                * rg.uniform(0.55, 1.0)
            )
            im[i:j] = lerp(im[i:j], np.broadcast_to(rgb(self.spark), im[i:j].shape), on.astype(F))
        return im


def silky_pale(
    row_crown,
    row_eye,
    row_chin,
    *,
    role="bangs",
    line=(124, 108, 120),
    shade=(180, 170, 179),
    grey=(212, 204, 212),
    white=(254, 252, 254),
):
    """Multi-band silky pale/white hair `Pale` painter calibrated to any head's `(row_crown, row_eye, row_chin)`.

    Produces luminous sculpted cel-silk contrast (clean satin strands, alternating pearl-lavender shadow troughs
    all the way down through the brow/bang tips, crisp edge ink, scale-calibrated parting halo, warm skin-tip
    translucency, and rich inter-lock overlap shadows). `role` is `"bangs"`, `"side"`, `"back"`, or `"inner"`.
    The colours and the rows of the bands were tuned on one white-haired head and only scale with yours.
    """
    if role not in ("bangs", "side", "back", "inner"):
        raise ValueError("silky_pale role must be 'bangs', 'side', 'back', or 'inner'")
    span = max(float(row_chin) - float(row_eye), 8.0)
    sc = span / 132.5

    def to_r(yh):
        return float(row_chin) + (yh - 573.0) * sc

    if role == "bangs":
        raw = [
            (160, 0.58),
            (196, 0.56),
            (214, 0.38),
            (232, 0.12),
            (252, 0.14),
            (272, 0.56),
            (290, 0.96),
            (310, 0.90),
            (330, 0.22),
            (350, 0.12),
            (368, 0.54),
            (386, 0.80),
            (404, 0.34),
            (422, 0.22),
            (446, 0.72),
            (470, 0.82),
            (496, 0.36),
            (528, 0.26),
            (566, 0.68),
            (640, 0.76),
        ]
        gloss = (
            max(24.0, 260.0 * sc * sc),
            (max(3.0, 12.0 * sc), max(8.0, 34.0 * sc)),
            (max(0.5, 1.8 * sc), max(1.2, 4.4 * sc)),
        )
        teeth = max(3.0, 15.0 * sc)
    elif role == "side":
        raw = [
            (160, 0.70),
            (300, 0.76),
            (360, 0.26),
            (400, 0.72),
            (440, 0.38),
            (480, 0.86),
            (520, 0.42),
            (570, 0.80),
            (640, 0.48),
            (720, 0.86),
            (960, 0.86),
        ]
        gloss = (
            max(40.0, 420.0 * sc * sc),
            (max(4.0, 16.0 * sc), max(10.0, 46.0 * sc)),
            (max(0.5, 1.9 * sc), max(1.3, 4.8 * sc)),
        )
        teeth = max(3.5, 17.0 * sc)
    elif role == "back":
        raw = [
            (160, 0.78),
            (204, 0.28),
            (236, 0.14),
            (294, 0.94),
            (346, 0.98),
            (408, 0.12),
            (540, 0.10),
            (646, 0.86),
            (706, 0.82),
            (764, 0.30),
            (880, 0.16),
            (968, 0.72),
            (1070, 0.80),
            (1180, 0.28),
            (1310, 0.82),
            (1460, 0.96),
        ]
        gloss = (
            max(90.0, 820.0 * sc * sc),
            (max(7.0, 24.0 * sc), max(18.0, 72.0 * sc)),
            (max(0.8, 2.5 * sc), max(1.8, 6.2 * sc)),
        )
        teeth = max(5.0, 22.0 * sc)
    else:
        raw = [(160, 0.22), (440, 0.38), (760, 0.60), (1040, 0.78), (1360, 0.84)]
        gloss = (
            max(120.0, 1000.0 * sc * sc),
            (max(8.0, 26.0 * sc), max(20.0, 76.0 * sc)),
            (max(0.8, 2.5 * sc), max(1.8, 6.2 * sc)),
        )
        teeth = max(5.0, 22.0 * sc)
    band = tuple(
        (round(min(float(row_crown), to_r(160)) if i == 0 else to_r(y), 2), float(v))
        for i, (y, v) in enumerate(raw)
    )
    parting = tuple(
        (round(d * sc, 2), v)
        for d, v in ((0, 0.04), (10, 0.12), (24, 0.64), (38, 1.0), (64, 1.0), (88, 0.56), (120, 0.32), (180, 0.42))
    )
    return Pale(
        line=line,
        shade=shade,
        grey=grey,
        white=white,
        band=band,
        teeth=teeth,
        gloss=gloss,
        parting=parting,
        parting_light=(round(52.0 * sc, 2), round(20.0 * sc, 2)),
        parting_ends=(round(105.0 * sc, 2), round(200.0 * sc, 2)),
        cover=(0.30, 0.35, 0.32),
        skin=(0.0, 0.088, 0.076),
        base=0.78,
        folds_scale=0.92,
        lines_scale=0.46,
        hairs_scale=0.40,
        edge_width=0.56,
        edge_alpha=0.92,
    )
