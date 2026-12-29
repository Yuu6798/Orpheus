"""Occlude a painted iris without translating the iris, glints or corners."""

import numpy as np

from .eyes import curve
from .sample import cubic


def _light(image):
    """Gaussian of sigma 7 px. Round once per horizontal tap and vertical pair."""
    n = 28
    x = np.arange(-n, n + 1) / 7
    w = np.exp(-0.5 * x * x)
    w = (w / w.sum()).astype(np.float32)
    cols = np.pad(image, ((0, 0), (n, n), (0, 0)), mode="reflect")
    first = np.zeros_like(image)
    for j, a in enumerate(w):
        first += cols[:, j : j + image.shape[1]].astype(np.float64) * a
    rows = np.pad(first, ((n, n), (0, 0), (0, 0)), mode="reflect")
    final = first * w[n]
    h = len(image)
    for i in range(1, n + 1):
        sides = rows[n - i : n - i + h] + rows[n + i : n + i + h]
        final += sides.astype(np.float64) * w[n + i]
    return final


class Patch:
    """A moving lash on a bright, warm face with dark line work."""

    def __init__(self, rgb, trace):
        self.trace = trace
        self.source = rgb[trace.patch]
        self.x, self.y, self.q = trace.grid()
        self.span = span = np.float64(trace.separation)
        self.edge = edge = np.polynomial.polynomial.polyval(self.q, trace.coefficients)
        s = np.clip((self.q + 0.224) / 0.486, 0, 1)
        self.arch = arch = np.maximum(0.0, 1.0 - np.abs(2 * s - 1.0) ** 2)
        self.closed = edge + (trace.bottom - edge - 0.031 * span) * arch**0.78
        self.border = edge - span * (0.052 + 0.027 * curve((self.q + 0.14) / 0.24))
        self.low = edge + (trace.bottom - edge + 0.029 * span) * arch**0.70
        self.gate = curve((self.q + 0.247) / 0.052) * curve((0.281 - self.q) / 0.049)
        y = trace.centre[1]
        light = self._sample(y + 0.18 * span + (self.y - y) * 0.07)
        skin = _light(light)
        self.skin = np.clip(skin, [237, 178, 169], [255, 232, 230])

    def _sample(self, height):
        y = np.broadcast_to(height, self.x.shape).astype(np.float32)
        return cubic(self.source, self.x, y)

    def _warped(self, t):
        x, y = self.x, self.y
        span = self.span
        ids = np.flatnonzero((self.q >= -0.255) & (self.q <= 0.29))
        if len(ids) < 2:
            raise ValueError("not enough lid samples")
        width = 0.045 * span
        upper = np.interp(x, ids, self.edge[ids] - width)
        lower = np.interp(x, ids, np.maximum(self.closed, self.edge)[ids])
        tip = np.clip((x - ids[0]) / 14, 0, 1) * np.clip((ids[-1] - x) / 14, 0, 1)
        lash = width * tip
        drop = t * np.maximum(lower - (upper + lash), 0) * tip
        top = upper - 46
        pull = top + (y - top) * (upper - top) / np.maximum(upper + drop - top, 1)
        inside = np.where(y >= upper + drop, y - drop, np.where(y >= top, pull, y))
        map_y = np.where(y >= upper + drop + lash, y, inside)
        active = (tip > 0) & (np.abs(y - self.trace.centre[1]) < 130)
        shift = np.where(active, map_y - y, 0).astype(np.float32)
        return self._sample(y + shift)

    def _cover(self, t, height, centre, fade):
        y = self.y
        hot = curve((y - self.border + 7) / 19) * self.gate
        upper = hot * curve((height - y + 3) / 7)
        lower = (
            curve((y - self.low + curve((t - 0.52) / 0.46) * (self.low - height) + 4) / 8)
            * hot
            * curve((self.low - y + 12) / 22)
        )
        mask = (np.maximum(upper, lower) * fade)[..., None]
        z = (y - centre) / self.span
        shadow = np.exp(-((z / 0.058) ** 2)) * 0.10
        blush = np.exp(-((z / 0.102) ** 2)) * 0.034
        light = (
            1.0 - shadow[..., None] * np.array([0.28, 1.0, 1.1]) - blush[..., None] * np.array([0.28, 1.0, 0.84])
        )
        tint = self.skin * light
        crease = 1 - curve((abs(y - centre + 0.082 * self.span) - 0.4) / 3.0)
        tint *= 1.0 - (0.135 * crease * self.arch)[..., None]
        return self.source * (1 - mask) + tint * mask

    def close(self, target, closure):
        if not 0 <= closure <= 1:
            raise ValueError("invalid eye closure")
        if not closure:
            return
        span = self.span
        q = self.q
        height = self.edge + closure * (self.closed - self.edge)
        centre = height - 0.017 * span
        fade = curve(closure / 0.24)
        skin = self._cover(closure, height, centre, fade)
        thick = span * (0.008 + 0.013 * curve((q + 0.132) / 0.303)) * self.arch**0.56
        shift = self.y - centre
        relative = shift / np.maximum(2.0, thick)
        line = 1.0 - curve((np.abs(shift) - thick + 2.0) / 4.0)
        texture = self._sample(self.edge - 0.021 * span + relative * 0.018 * span)
        lash = np.clip(texture, [24.0, 3.0, 16.0], [88.0, 35.0, 55.0])
        ink = lash * 0.82 + np.minimum(self._warped(closure), [91.0, 41.0, 62.0]) * 0.18
        mask = (fade * line * curve((q + 0.238) / 0.046) * curve((0.279 - q) / 0.055))[..., None]
        target[self.trace.patch] = np.clip(np.rint(skin * (1 - mask) + ink * mask), 0, 255).astype(np.uint8)
