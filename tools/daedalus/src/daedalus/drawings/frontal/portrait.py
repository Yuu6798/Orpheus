"""Paint a short frontal lead-in from one source plate and projected skeletal markers."""

from dataclasses import dataclass

import numpy as np

from .blink import Patch
from .eyes import curve, find_lids
from .sample import expand, plate
from .tween import register, xy


@dataclass(frozen=True)
class Exposure:
    frame: int
    rgb: np.ndarray
    eyes: np.ndarray
    closure: float
    scale: float
    angle_deg: float
    lag: np.ndarray
    hair_px: float


def _draw(src, field, centre, ratio, size, scale, fill, kernel):
    h, w = src.shape[:2]
    gh, gw = field.shape
    rw, rh = size
    rgb = np.empty((rh, rw, 3), np.uint8)
    coarse = xy(field).astype(np.float32)
    for j in range(0, rh, 96):
        rows = slice(j, min(rh, j + 96))
        y, x = np.mgrid[rows, :rw].astype(np.float32)
        pos = (x + 0.5 - rw / 2) + 1j * (y + 0.5 - rh * 0.618)
        origin, move = centre
        p = (pos / np.float64(scale) - move) / ratio + origin
        u, v = p.real.astype(np.float32), p.imag.astype(np.float32)
        shift = expand(coarse, (u + 0.5) * gw / w - 0.5, (v + 0.5) * gh / h - 0.5)
        rgb[rows] = plate(src, u - shift[..., 0], v - shift[..., 1], background=fill, kernel=kernel)
    return rgb


def insert(pic, mask, face, hair, torso, *, fps, size, closure, zoom=0.074, fill=(255, 255, 255), kernel=None):
    """Yield RGB8 frames and landmarks. The frame before the clip registers the drawing.

    Suitable for dark lashes, a light warm complexion and a frontal, nearly
    level eye pair. Pass per-frame lid closure, from zero (open) to one. The
    input projections are in camera pixels, with a single registration row.
    """
    rw, rh = size
    if (
        any(type(n) is not int or not 1 <= n <= 8192 for n in (rw, rh))
        or not -0.8 < zoom <= 4
        or len(fill) != 3
        or any(type(v) is not int or not 0 <= v <= 255 for v in fill)
    ):
        raise ValueError("invalid view, zoom or background colour")
    values = np.asarray(closure, float)
    if values.shape != (len(face) - 1,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("expected one lid closure in [0,1] per frame")
    image = np.asarray(pic)
    eyes, traces = find_lids(image, mask)
    motion = register(eyes, face, hair, torso, fps=fps)
    lids = [Patch(image, trace) for trace in traces]
    h, w = image.shape[:2]
    crop = min(w * 0.751, h * 0.915 * rw / rh)
    opening = eyes[:, 0] + 1j * eyes[:, 1] - motion.origin
    for i, field in enumerate(motion.grid((w, h))):
        t = float(values[i])
        src = image
        if t > 0:
            src = image.copy()
            for eyelid in lids:
                eyelid.close(src, 1.0 - (1.0 - t))
        scale = rw / crop * (1.0 + zoom * curve(i / (len(values) - 1)))
        move = motion.centre[i] - motion.origin
        rgb = _draw(src, field, (motion.origin, move), motion.ratio[i], size, scale, fill, kernel)
        target = (opening * motion.ratio[i] + move) * scale + rw / 2 + 1j * rh * 0.618 - 0.5 * (1 + 1j)
        yield Exposure(
            i,
            rgb,
            xy(target),
            t,
            float(scale),
            float(np.degrees(motion.angle[i])),
            xy(motion.lag[i]),
            float(np.max(abs(field)) * scale),
        )
