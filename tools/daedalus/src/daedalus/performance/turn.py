"""Match adjacent registered views with a cylindrical prior and local image residuals."""

import numpy as np
from PIL import Image, ImageChops
from scipy import ndimage

from ..inbetween.warp import edge_guided_smooth, resolve
from .acting import smooth
from .body import inverse, lattice, transform
from .plates import bounds, cutout


def sign_area(points):
    dx = points[:-1, 1:] - points[:-1, :-1]
    dy = points[1:, :-1] - points[:-1, :-1]
    return dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]


def unfold(flow):
    """Bound the local derivative so every partial step stays orientation preserving."""
    flow = np.asarray(flow, float).copy()
    for _ in range(18):
        dx = np.linalg.norm(np.diff(flow, axis=1), axis=2)
        dy = np.linalg.norm(np.diff(flow, axis=0), axis=2)
        bad = np.hypot(np.maximum(dx[1:], dx[:-1]), np.maximum(dy[:, 1:], dy[:, :-1])) >= 0.87
        if not np.any(bad):
            return flow
        adjust = np.zeros(flow.shape[:-1], bool)
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            adjust[i : i + len(bad), j : j + bad.shape[1]] |= bad
        weight = ndimage.gaussian_filter(adjust.astype(float), 1.2)[..., None]
        mean = ndimage.gaussian_filter(flow, (1.5, 1.5, 0))
        flow = flow * (1 - weight) + mean * weight
    # The spectral norm of the Jacobian is bounded by this Frobenius norm.
    limit = np.hypot(*(np.linalg.norm(np.diff(flow, axis=a), axis=2).max() for a in (0, 1)))
    return flow * min(1, 0.86 / max(limit, 1e-9))


def align(source, target, initial, confidence=None):
    """A deterministic small Lucas–Kanade correction. Flow units are grid cells."""
    h, w = source.shape[:2]
    y, x = np.mgrid[:h, :w]
    src = source.astype(float) / 255
    dst = target.astype(float) / 255
    flow = np.asarray(initial, float).copy()
    for width in (3.0, 1.7, 0.8):
        a = ndimage.gaussian_filter(src, (width, width, 0))
        b = ndimage.gaussian_filter(dst, (width, width, 0))
        for _ in range(3):
            uv = [y + flow[..., 1], x + flow[..., 0]]
            warped = np.stack([ndimage.map_coordinates(v, uv, order=1) for v in b.transpose(2, 0, 1)], axis=2)
            gy, gx = np.gradient((a + warped) * 0.5, axis=(0, 1))
            diff = a - warped

            def product(u, v, width=width):
                return ndimage.gaussian_filter(np.sum(u * v, axis=2), width * 1.75)

            xx, yy, xy = product(gx, gx) + 0.001, product(gy, gy) + 0.001, product(gx, gy)
            bx, by = product(gx, diff), product(gy, diff)
            det = xx * yy - xy**2
            step = np.stack((yy * bx - xy * by, xx * by - xy * bx), axis=-1) / det[..., None]
            flow += np.clip(step, -1, 1)
    trust = np.clip((det - 1e-6) * 800, 0, 1)
    if confidence is not None:
        trust *= confidence
    residual = edge_guided_smooth(source, flow - initial, trust)
    return unfold(initial + residual)


def rotation_prior(grid, centre, height, turn):
    """Rotate points on the visible half of horizontal rings around the spine."""
    x, y = (grid - centre).transpose(2, 0, 1)
    ratio = y / height
    radius = height * np.interp(
        ratio, [0, 0.1, 0.24, 0.37, 0.54, 0.85, 1], [0.04, 0.065, 0.11, 0.082, 0.10, 0.05, 0.05]
    )
    depth = np.sqrt(np.maximum(0, radius**2 - x**2))
    dx = (np.cos(turn) - 1) * x - np.sin(turn) * depth
    # Hair and the two legs must not collapse onto the cylinder.
    weight = 1 - smooth((np.abs(x) / radius - 0.45) / 1.25)
    dx *= weight * (1 - 0.85 * smooth((ratio - 0.52) / 0.15))
    return np.stack((dx, np.zeros_like(x)), axis=2)


def register(cell, size, top, height):
    a, b, pivot = bounds(cell)
    ratio = height / (b - a)
    offset = (int(round(size[0] / 2 - pivot * ratio)), int(round(top - a * ratio)))
    result = Image.new("RGBA", size)
    result.alpha_composite(
        cell.resize(tuple(round(k * ratio) for k in cell.size), Image.Resampling.LANCZOS), offset
    )
    return result


def premultiply(image):
    data = np.asarray(image).astype(np.float32)
    data[..., :3] *= data[..., 3:] / 255
    return data


class Turn:
    step = 4
    top = 16
    bottom = 480
    height = bottom - top
    pivot = 184

    def __init__(self, image, spec):
        boxes = spec["boxes"]
        if len(boxes) != 8:
            raise ValueError("expected eight 45 degree cells")
        size = (2 * self.pivot, self.bottom + 16)
        self.views = [register(cutout(image.crop(box)), size, self.top, self.height) for box in boxes]
        self.grid = lattice(size, self.step)
        self.guide = [
            np.asarray(im.convert("RGBa").resize(self.grid.shape[1::-1], Image.Resampling.BILINEAR))
            for im in self.views
        ]
        self.maps = {}
        self.guard = Image.new("L", size)
        # The head band is conservative for every view, including the back.
        self.guard.paste(
            255,
            (
                int(self.pivot - 0.12 * self.height),
                self.top,
                int(self.pivot + 0.12 * self.height),
                int(self.top + 0.2 * self.height),
            ),
        )

    def warp(self, first, sign, t, speed, scale, origin, size):
        pair = (first, sign)
        d = self.step
        if pair not in self.maps:
            prior = rotation_prior(self.grid, [self.pivot, self.top], self.height, sign * np.pi / 4) / d
            other = (first + sign) % 8
            silhouettes = silhouette_prior(self.guide[first], self.guide[other])
            y = (self.grid[..., 1] - self.top) / self.height
            fraction = 0.5 + 0.45 * smooth((y - 0.35) / 0.36)
            prior[..., 0] += fraction * (silhouettes - prior[..., 0])
            field = align(self.guide[first], self.guide[other], prior)
            field[..., 1] *= smooth((1 - y) / 0.14) * smooth(y / 0.08)
            self.maps[pair] = unfold(field) * d
        flow = self.maps[pair] * t
        x, y = ((self.grid - [self.pivot, self.top]) / self.height).transpose(2, 0, 1)
        flare = smooth((abs(x) - 0.045) / 0.1) * smooth((y - 0.16) / 0.37) * smooth((0.72 - y) / 0.16)
        strength = np.clip(abs(speed) / 15.0, 0, 1)
        flow[..., 0] += strength * flare * np.sign(x) * self.height * 0.036
        flow[..., 1] -= strength * flare * self.height * 0.026
        image = self.views[first]
        cells = inverse(flow, d, scale, origin, size, np.asarray(image.getbbox()))
        return transform(image, cells, size), transform(self.guard, cells, size)

    def draw(self, actor, frame, scale, origin, size, blink, smile):
        sector = (actor.yaw[frame] % 360) / 45
        index = int(sector) % 8
        t = sector - int(sector)
        speed = actor.yaw[frame] - actor.yaw[max(0, frame - 1)]
        a, ga = self.warp(index, 1, t, speed, scale, origin, size)
        if not t:
            return a, ga
        b, gb = self.warp((index + 1) % 8, -1, 1 - t, speed, scale, origin, size)
        box = ImageChops.lighter(a.getchannel("A"), b.getchannel("A")).getbbox()
        if not box:
            raise ValueError("rotation outside camera")
        left, right = premultiply(a.crop(box)), premultiply(b.crop(box))
        result = Image.new("RGBA", size)
        result.paste(Image.fromarray(resolve(handover(left, right, t))), box[:2])
        return result, ImageChops.lighter(ga, gb)


def silhouette_prior(source, target):
    """Match the torso and two boots without pulling the axis towards the hair."""

    def spans(image):
        occupied = image[..., 3] > 64
        active = np.nonzero(occupied.any(axis=1))[0]
        if not len(active):
            raise ValueError("empty turn guide")
        lo = occupied.argmax(axis=1)
        hi = image.shape[1] - 1 - occupied[:, ::-1].argmax(axis=1)
        centres = (lo + hi) / 2
        widths = np.maximum(hi - lo, 3)
        return [
            ndimage.gaussian_filter1d(np.interp(np.arange(len(lo)), active, a[active]), 3)
            for a in (centres, widths)
        ]

    (x, w), (t, v) = spans(source), spans(target)
    axis = np.arange(source.shape[1])[None, :]
    offset = axis - x[:, None]
    factor = np.clip(v / w, 0.54, 1.8) - 1
    drift = np.clip(t - x, -16, 16)
    return drift[:, None] + np.clip(offset, -w[:, None] / 2, w[:, None] / 2) * factor[:, None]


def handover(left, right, t):
    """Keep two different silhouettes from becoming two translucent bodies."""
    gap = ndimage.gaussian_filter(np.max(np.abs(left - right), axis=-1), 2.25)
    # At exactly half a sector use one well-defined priority for incompatible ink.
    hard = smooth((gap - 8) / 48)
    width = 0.85 * (1 - hard) + 0.036 * hard
    weight = smooth((t - 0.5) / width + 0.5)
    weight = np.where((hard > 0.88) & (abs(t - 0.5) < 0.02), float(t >= 0.5), weight)
    return left + (right - left) * weight[..., None]
