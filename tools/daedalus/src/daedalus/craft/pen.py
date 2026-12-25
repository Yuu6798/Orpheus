"""Painting by formula on float RGB pictures from 0 to 255: ramps, soft shapes, brush strokes, stamps, matcaps.

Nothing here copies pixels from a sheet. Read positions and colours by eye, write them down, and paint them.
"""

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline
from scipy.spatial import KDTree

from . import raster
from .curves import F, noise, resample, smoothstep, tidy


def cover(edge, width=0.20):
    """The painted share for a signed distance to an outline, positive inside."""
    return np.clip(np.asarray(edge, F) / width + 0.5, 0, 1)


def blend(a, b, k):
    """Paint a colour or picture b over a. The weight k is held to 0..1."""
    k = np.clip(np.asarray(k, F), 0, 1)
    return a + (np.asarray(b, F) - a) * (k[..., None] if k.ndim == np.ndim(a) - 1 else k)


def ramp(v, stops):
    """Colours between (position, colour) stops."""
    x = [q[0] for q in stops]
    return np.stack([np.interp(v, x, [q[1][i] for q in stops]) for i in range(3)], axis=-1).astype(F)


class Pen:
    """Paints in place on a picture, or on a single layer of strengths where the larger value wins.

    to maps the coordinates of a drawing to (column, row) pixels. wrap repeats marks over the side edges of a
    surface that closes into a ring.
    """

    def __init__(self, picture, *, wrap=False, to=None):
        self.c, self.wrap, self.to = picture, wrap, to

    def place(self, points):
        p = np.asarray(points, float)
        return p if self.to is None else self.to(p)

    def _mask(self, p, alpha, soft, before=2):
        """The part of the picture under a shape, and how strongly the shape covers it."""
        h, w = self.c.shape[:2]
        m = int(np.ceil(3 * soft))
        x0, y0 = np.maximum(np.floor(p.min(axis=0)).astype(int) - before - m, 0)
        x1, y1 = np.minimum(np.ceil(p.max(axis=0)).astype(int) + 3 + m, [w, h])
        if x1 <= x0 or y1 <= y0:
            return None
        k = raster.polygon(p - [x0, y0], (y1 - y0, x1 - x0), alpha)
        return (x0, y0, x1, y1), raster.blur(k, soft) if soft else k

    def _marks(self, points, alpha, soft, before=2):
        """The masks of a shape of the drawing and its copies over the side edges, with the columns each was moved by."""
        p, w = self.place(points), self.c.shape[1]
        if np.isfinite(p).all():
            for dx in (0, w - 1, 1 - w) if self.wrap else (0,):
                if (hit := self._mask(p + [dx, 0], alpha, soft, before)) is not None:
                    yield *hit, dx

    def poly(self, points, colour, alpha=1.0, soft=0.0):
        for (x0, y0, x1, y1), k, _ in self._marks(points, alpha, soft):
            q = self.c[y0:y1, x0:x1]
            if self.c.ndim == 2:
                np.maximum(q, k * F(colour), out=q)
            else:
                q += k[..., None] * (np.asarray(colour, F) - q)

    def gradient(self, points, stops, start, end, alpha=1.0, soft=0.0):
        """A shape whose colour runs from start to end."""
        a, b = self.place([start, end])
        if not np.isfinite([a, b]).all():
            return
        for (x0, y0, x1, y1), k, dx in self._marks(points, alpha, soft, 3):
            x, y = np.meshgrid(np.arange(x0, x1) - dx, np.arange(y0, y1))
            v = ((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / max(((b - a) ** 2).sum(), 1e-6)
            q = self.c[y0:y1, x0:x1]
            q += k[..., None] * (ramp(np.clip(v, 0, 1), stops) - q)

    def stroke(self, points, width, colour, alpha=1.0, n=48, one=False, soft=0.0, smooth=True):
        """A line of changing half width. one=True swells to one side only, which reads as a fold."""
        c = tidy(points, n) if smooth else np.asarray(points, float)
        t = np.gradient(c, axis=0)
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
        e = np.stack([-t[:, 1], t[:, 0]], axis=1)
        w = np.atleast_1d(width)
        w = np.interp(np.linspace(0, 1, len(c)), np.linspace(0, 1, len(w)), w)[:, None]
        self.poly(np.vstack([c + e * w, (c if one else c - e * w)[::-1]]), colour, alpha, soft)

    def leaf(self, at, turn, length, width, colour, alpha=1.0, belly=0.8):
        """A pointed oval from its foot. belly below 1 moves the widest place towards the foot."""
        k = np.linspace(0, 1, 16)
        e = width * np.sin(np.pi * k**belly)
        x, y = np.r_[k, k[::-1]] * length, np.r_[e, -e[::-1]]
        c, s = np.cos(turn), np.sin(turn)
        self.poly(np.stack([at[0] + x * c - y * s, at[1] + x * s + y * c], axis=1), colour, alpha)

    def dot(self, at, radius, colour, alpha=1.0, tall=1.0):
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        self.poly(np.stack([at[0] + radius * np.cos(a), at[1] + radius * tall * np.sin(a)], axis=1), colour, alpha)


class OnView:
    """Sheet positions of one view to pixels of an unrolled surface, for use as `Pen(to=...)`.

    A line drawn this way looks exactly as drawn from the front, back, left or right, whatever the surface does.
    Positions are (across, row) for front and back and (back, row) for the sides. half keeps the far end of a
    ring that starts at the back out of the side views, or lines run across the whole picture there.
    A ring is cut where it starts. A line across that cut needs `Pen(wrap=True)`.
    """

    def __init__(self, texels, view="front", *, step=None, half=False):
        h, w = texels["s"].shape
        st = step or max(int(np.sqrt(h * w / 9000)), 1)
        i, j = np.unique(np.r_[np.arange(0, h, st), h - 1]), np.unique(np.r_[np.arange(0, w, st), w - 1])
        p, n = texels["p"][np.ix_(i, j)], texels["n"][np.ix_(i, j)]
        facing = {"front": -n[..., 1], "back": n[..., 1], "left": n[..., 0], "right": -n[..., 0]}[view]
        column, row = np.meshgrid(j, i)
        m = facing > -0.02
        if half and view in ("left", "right"):
            u = texels["u"][np.ix_(i, j)]
            m &= (u > 0.5) if view == "left" else (u < 0.5)
        a = p[..., 0] if view in ("front", "back") else p[..., 1]
        self.at = np.stack([a[m], p[..., 2][m]], axis=1).astype(float)
        self.pixel = np.stack([column[m], row[m]], axis=1).astype(float)
        # Where the cut of a ring lies in this view, the columns count on past it instead of running back
        ring = np.abs(texels["p"][:, 0] - texels["p"][:, -1]).max() < 1e-3
        self.round = w - 1 if ring and np.median(facing[:, 0]) > 0.3 else 0
        self.pixel[self.pixel[:, 0] > self.round / 2, 0] -= self.round
        self.f = LinearNDInterpolator(self.at, self.pixel)

    def __call__(self, points):
        points = np.asarray(points, float)
        q = self.f(points)
        for i in np.flatnonzero(np.isnan(q[:, 0])):  # just outside: extend the slope of the nearest 24 points
            d = np.hypot(*(self.at - points[i]).T)
            k = np.argsort(d)[:24]
            m = np.c_[self.at[k] - points[i], np.ones(24)]
            q[i] = np.linalg.lstsq(m, self.pixel[k], rcond=None)[0][2] if d[k[0]] < 12 else np.nan
        if self.round and len(q) and np.nanmax(q[:, 0], initial=-np.inf) < 0:  # all on the far side of the cut
            q[:, 0] += self.round
        return q


class Stamp:
    """A drawing thrown onto a surface from one direction. Folds break it, its outline stays as drawn.

    draw(pen) paints in its own units inside box = (left, top, right, bottom). tremble shakes the outline a
    little, which keeps formulas from looking like cut paper.
    """

    def __init__(self, draw, box, *, density=8, tremble=0.75, soft=0.07):
        x0, y0, x1, y1 = box
        h, w = int((y1 - y0) * density), int((x1 - x0) * density)
        both = []
        for ground in (0.0, 255.0):  # painted on black and on white, the difference tells what shows through
            q = np.full((h, w, 3), ground, F)
            draw(Pen(q, to=lambda p: (np.asarray(p, float) - [x0, y0]) * density))
            both.append(q)
        solid = 1 - (both[1] - both[0]).mean(axis=-1) / 255
        g = np.dstack([both[0], solid[..., None] * 255])
        y, x = np.mgrid[0:h, 0:w].astype(F)

        def shake(seed):
            fine = noise(x / density, y / density, 1.1, 1.1, seed + 1) - 0.5
            return (noise(x / density, y / density, 3.0, 3.0, seed) - 0.5) + 0.6 * fine

        if tremble:
            k = F(tremble * density)
            g = raster.sample(g, x + k * shake(3).astype(F), y + k * shake(13).astype(F), outside=0)
        self.box, self.density = box, density
        self.picture = raster.blur(g, soft * density) if soft else g

    def on(self, texels, colour, at, angle=0.0, *, scale=1.0, per_px=1.0, flip=1):
        """Paint over colour. at is the (across, row) seen from angle, 0 in front and +90 at the character's left.

        per_px counts drawing units per sheet pixel.
        """
        r = np.radians(angle)
        p, n = texels["p"], texels["n"]
        x = p[..., 0] * np.cos(r) + p[..., 1] * np.sin(r)
        facing = n[..., 0] * np.sin(r) - n[..., 1] * np.cos(r)
        u, v = (x - at[0]) * per_px / scale * flip, (p[..., 2] - at[1]) * per_px / scale
        u, v = ((a - b) * self.density for a, b in ((u, self.box[0]), (v, self.box[1])))
        g = raster.sample(self.picture, u.astype(F), v.astype(F), outside=0)
        k = smoothstep(0.02, 0.20, facing)
        return g[..., :3] * k[..., None] + colour * (1 - g[..., 3:] / 255 * k[..., None])


class Field:
    """A picture whose pixels know where on the sheet they are. Faces are painted as a list of soft marks."""

    def __init__(self, x, y, colour, back=None):
        self.x, self.y, self.back = np.asarray(x, F), np.asarray(y, F), back
        self.c = np.empty(self.x.shape + (3,), F)
        self.c[:] = colour

    @classmethod
    def over(cls, box, density, colour):
        """box = (left, top, right, bottom) of the sheet at density pixels per sheet pixel."""
        x0, y0, x1, y1 = box
        h, w = int((y1 - y0) * density), int((x1 - x0) * density)
        return cls(*np.meshgrid(x0 + (np.arange(w) + 0.5) / density, y0 + (np.arange(h) + 0.5) / density), colour)

    @classmethod
    def on(cls, grid, cell, colour):
        """The picture of a ring-shaped (rows, columns, 3) grid, cell pixels for every quad, laid out like
        `pieces.quad_uv`. `back` holds the forward-back position, so marks can be kept to the front."""
        rows, columns = grid.shape[:2]
        q = np.concatenate([grid, grid[:, :1]], axis=1)
        v, u = (np.arange((rows - 1) * cell) + 0.5) / cell, (np.arange(columns * cell) + 0.5) / cell
        at = np.arange(rows), np.arange(columns + 1)
        x, back, y = (RectBivariateSpline(*at, q[..., i], kx=1, ky=1)(v, u).astype(F) for i in range(3))
        return cls(x, y, colour, back)

    def mix(self, amount, colour):
        self.c = self.c + (np.clip(amount, 0, 1)[..., None] * (np.asarray(colour, F) - self.c)).astype(F)

    def dim(self, amount, factor):
        """Multiply by a colour factor. The amount says how much of it."""
        self.c = self.c * (1 + (np.clip(amount, 0, 1)[..., None] * (np.asarray(factor, F) - 1)).astype(F))

    def spot(self, at, radii, turn=None, *, both=False):
        """A round soft weight: 1 in the middle, 0.37 on the ellipse. turn is in radians.

        both=True puts it on both sides of the middle line x=0.
        """
        x, y = (np.abs(self.x) if both else self.x) - at[0], self.y - at[1]
        if turn is not None:
            x, y = x * np.cos(turn) + y * np.sin(turn), -x * np.sin(turn) + y * np.cos(turn)
        return np.exp(-((x / radii[0]) ** 2) - (y / radii[1]) ** 2)

    def disc(self, at, radii, hard):
        """A filled ellipse with a clean edge. hard counts picture pixels per sheet pixel."""
        d = (1 - np.hypot((self.x - at[0]) / radii[0], (self.y - at[1]) / radii[1])) * min(radii)
        return np.clip(d * hard + 0.5, 0, 1)

    def line(self, points, width, soft=0.35, n=160):
        """A curve through points as weights. width is one number, or one for every point. It is a chain of n dots:
        a long thin line on a fine picture needs more of them, about four for every sheet pixel."""
        p = np.asarray(points, float)
        reach = max(3, 0.5 * np.max(width) + soft)
        lo, hi = p.min(axis=0) - reach, p.max(axis=0) + reach
        near = (self.x > lo[0]) & (self.x < hi[0]) & (self.y > lo[1]) & (self.y < hi[1])
        out = np.zeros(self.x.shape, F)
        if not near.any():
            return out
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        q = resample(p, n) if len(p) > 2 else np.linspace(p[0], p[1], n)
        w = np.interp(np.linspace(0, d[-1], n), d, np.broadcast_to(width, d.shape))
        dist, i = KDTree(q, leafsize=16).query(np.stack([self.x[near], self.y[near]], 1))
        out[near] = 1 - smoothstep(0.5 * w[i] - soft, 0.5 * w[i] + soft, dist)
        return out


# Metal, pearls and stones are looked up by the direction of the surface, so that lights move when the head turns


def disc(n=256):
    """Normal directions of a matcap: right, up, and the distance from the middle."""
    a = ((np.arange(n) + 0.5) / n) * 2 - 1
    x, y = np.meshgrid(a, -a)
    return x, y, np.hypot(x, y)


def matcap(stops, tilt=-0.25, spot=None, rim=None, n=256):
    """Colour bands from below (-1) to above (+1), leaning by tilt. Metal needs a dark band next to a white one.

    spot = (right, up, radius, colour) and rim = (colour, strength).
    """
    x, y, r = disc(n)
    c = ramp(0.94 * y + tilt * x, stops)
    if spot:
        a, b, radius, colour = spot
        c = blend(c, colour, 1 - smoothstep(0.6 * radius, 1.25 * radius, np.hypot(x - a, y - b)))
    if rim:
        c = blend(c, rim[0], rim[1] * smoothstep(0.86, 0.99, r))
    return c


def metal(dark, mid, light, highlight, *, band=0.55, up=0.0, n=256):
    """Polished metal: a light top with a white glint, a hard border, a dark band and light thrown back from below.

    band is the depth of the dark band. up raises the border, which leaves thin wires darker.
    """

    def part(a, b, k):
        return tuple(p + k * (q - p) for p, q in zip(a, b, strict=True))

    x, y, r = disc(n)
    deep = part(mid, dark, band)
    lower = [(-1, part(mid, light, 0.45)), (-0.80, mid), (-0.62, part(mid, deep, 0.7)), (-0.40, deep)]
    border = [(-0.20, part(mid, deep, 0.8)), (-0.10, mid), (0.02, light)]
    upper = [(0.30, highlight), (0.62, highlight), (0.86, light), (1, part(mid, light, 0.6))]
    c = ramp(0.92 * y - 0.30 * x - up, lower + border + upper)
    glint = (0.27 - np.hypot((x + 0.20) * 0.9, (y - 0.44) * 1.25)) / 0.06 + 0.5
    c = blend(c, (255, 252, 248), 0.97 * np.clip(glint, 0, 1))
    return blend(c, part(dark, mid, 0.5), 0.40 * np.exp(-(((r - 0.96) / 0.05) ** 2)))


def leather(
    base,
    dark,
    highlight,
    *,
    arc=(0.47, 0.24, 1.4),
    band_strength=0.72,
    gloss=(0.14, 0.68),
    rim=(0.18, 0.88),
    glints=(),
    n=256,
):
    """Glossy patent leather / lacquer matcap with a curved upper specular band and crisp Fresnel rim.

    Pass base=dark=(0, 0, 0) for an additive/screen gloss overlay, or full colours for a standalone matcap.
    arc = (y_centre, curvature, power) shapes the reflection arc across upward-facing curved surfaces:
    y - (y_centre + curvature * |x|**power). Fades cleanly near the north pole (y > 0.74) so vertical boot
    cuff top bevels never get a bright white horizontal collar band.
    """
    x, y, r = disc(n)
    c = ramp(0.88 * y - 0.14 * x, [(-1.0, dark), (-0.15, base), (0.55, base), (1.0, dark)])
    pole_fade = 1.0 - smoothstep(0.74, 0.92, y)
    arc_y, arc_k, arc_p = arc
    band = (
        np.exp(-(((y - (arc_y + arc_k * np.abs(x) ** arc_p)) / 0.085) ** 2))
        * (1.0 - smoothstep(0.68, 0.92, np.abs(x)))
        * pole_fade
    )
    c = blend(c, highlight, float(band_strength) * band)
    dome = np.exp(-(((y - gloss[1]) / 0.24) ** 2 + (x / 0.48) ** 2)) * pole_fade
    c = blend(c, highlight, gloss[0] * dome)
    c = blend(
        c, highlight, rim[0] * smoothstep(rim[1] - 0.14, rim[1], r) * (1.0 - smoothstep(0.96, 1.02, r)) * pole_fade
    )
    for gx, gy, gr, gs in glints:
        dot = 1.0 - smoothstep(0.45 * gr, 1.05 * gr, np.hypot(x - gx, y - gy))
        c = blend(c, highlight, gs * dot)
    return np.clip(c, 0, 255)


def sheer(centre, edge, *, power=2.2, rim=0.92, tint=None, n=256):
    """Translucent sheer fabric / nylon stocking radial matcap: bright centre darkening towards grazing edges.

    Designed for multiply blending over skin or lace textures so silhouettes stay rich without flat muddy shading.
    """
    if power <= 0 or rim <= 0:
        raise ValueError("sheer requires positive power and rim")
    _, _, r = disc(n)
    k = np.clip(r / rim, 0.0, 1.0) ** power
    c = blend(np.broadcast_to(np.asarray(centre, F), (n, n, 3)), edge, k)
    if tint is not None:
        mid_k = np.sin(np.pi * np.clip(r / rim, 0.0, 1.0)) ** 1.4
        c = blend(c, tint[0], float(tint[1]) * mid_k)
    return np.clip(c, 0, 255)
