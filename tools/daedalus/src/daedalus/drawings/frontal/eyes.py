"""Locate a pair of open eyes and fit the upper ink trace on the original plate."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


def curve(x):
    u = np.clip(x, 0, 1)
    return u**2 * (3 - 2 * u)


def _rgb(pic):
    rgb = np.asarray(pic)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 32:
        raise ValueError("expected a colour plate as RGB8")
    return rgb


def hue_mask(pic, interval, *, saturation=55, brightness=149):
    """Hue units are two degrees. The upper endpoint is excluded."""
    rgb = _rgb(pic)
    first, last = interval
    if not 0 <= first < last <= 180 or not 0 <= saturation <= 255 or not 0 <= brightness <= 255:
        raise ValueError("invalid HSV range")
    result = np.zeros(rgb.shape[:2], bool)
    axis = np.arange(256, dtype=np.float64)
    sat = np.rint((255 * 4096) / np.maximum(axis, 1)).astype(np.int32)
    hue = np.rint((30 * 4096) / np.maximum(axis, 1)).astype(np.int32)
    for j in range(0, len(result), 96):
        band = slice(j, j + 96)
        r, g, b = np.moveaxis(rgb[band].astype(np.int32), -1, 0)
        v = np.maximum(np.maximum(r, g), b)
        d = v - np.minimum(np.minimum(r, g), b)
        s = (d * sat[v] + 2048) >> 12
        q = np.where(v == r, g - b, np.where(v == g, b - r + 2 * d, r - g + 4 * d))
        h = ((q * hue[d] + 2048) >> 12) % 180
        result[band] = (s >= saturation) & (v >= brightness) & (h >= first) & (h < last)
    return result


def components(mask):
    """Return boxes in left-to-right order as (x,y,width,height,count)."""
    m = np.asarray(mask)
    if m.ndim != 2 or m.dtype.kind != "b" or min(m.shape) < 32:
        raise ValueError("expected a binary mask")
    h, w = m.shape
    size = round(w * 0.0045) // 2 * 2 + 1
    joined = ndimage.minimum_filter(ndimage.maximum_filter(m, size), size)
    labels, _ = ndimage.label(joined, np.ones((3, 3), bool))
    totals = np.bincount(labels.ravel())
    boxes = []
    for i, slices in enumerate(ndimage.find_objects(labels), 1):
        y, x = slices
        a, b = x.stop - x.start, y.stop - y.start
        if (
            0.038 * w < a < 0.142 * w
            and 0.022 * h < b < 0.08 * h
            and 1.23 < a / b < 2.6
            and totals[i] > h * w * 0.0006
        ):
            boxes.append((x.start, y.start, a, b, int(totals[i])))
    ranked = []
    for left in boxes:
        for right in boxes:
            shift = abs(right[1] - left[1]) / h
            if 0.15 * w < right[0] - left[0] < 0.37 * w and shift < 0.04:
                score = min(left[4], right[4]) / (1 + abs(left[2] / right[2] - 1) + shift)
                ranked.append((score, (left, right)))
    if not ranked:
        raise ValueError("no matching pair of irises")
    return np.array(max(ranked, key=lambda r: r[0])[1])


@dataclass(frozen=True)
class Trace:
    origin: tuple[int, int]
    centre: np.ndarray
    size: tuple[int, int]
    coefficients: np.ndarray
    bottom: float
    samples: int
    separation: float
    side: int

    def grid(self):
        w, h = self.size
        ly, lx = np.indices((h, w), np.float32)
        q = (lx[0] - self.centre[0]) / self.separation * self.side
        return lx, ly, q

    @property
    def patch(self):
        x, y = self.origin
        w, h = self.size
        return slice(y, y + h), slice(x, x + w)


def _trace(pic, eyes, side):
    d = float(np.linalg.norm(eyes[1] - eyes[0]))
    x, y = eyes[side]
    rx = round(0.36 * d)
    ry = round(0.31 * d)
    x0, y0 = int(x) - rx, int(y) - ry
    if rx < 6 or ry < 6 or x0 < 0 or y0 < 0 or x0 + 2 * rx > pic.shape[1] or y0 + 2 * ry > pic.shape[0]:
        raise ValueError("eye too small or too close to the edge")
    patch = pic[y0 : y0 + 2 * ry, x0 : x0 + 2 * rx]
    cx, cy = x - x0, y - y0
    ly, lx = np.indices(patch.shape[:2], dtype=np.float32)
    outside = -1 if side == 0 else 1
    q = (lx[0] - cx) / np.float64(d) * outside
    r, g, b = np.moveaxis(patch.astype(float), -1, 0)
    dark = (g < 56) & (r < 124) & (b < 111) & (b - r < 6) & (ly > cy - 0.187 * d) & (ly < cy + 0.026 * d)
    edge = np.max(np.where(dark, ly, -1.0), axis=0)
    mask = (q > -0.20) & (q < 0.23) & (edge > 0.0)
    for i in range(3):
        if np.count_nonzero(mask) < 3:
            raise ValueError("insufficient dark upper lid")
        coeff = np.polynomial.polynomial.polyfit(q[mask], edge[mask], 2)
        pred = np.polynomial.polynomial.polyval(q, coeff)
        mask &= abs(pred - edge) < (0.025 - i * 0.004) * d
    colour = (
        (((r - g > 39) & (b - g > 10)) | ((r - g > 48) & (g < 165))) & (ly > cy + 0.012 * d) & (ly < cy + 0.139 * d)
    )
    lower = np.max(np.where(colour, ly, -1.0), axis=0)
    ok = (q > -0.14) & (q < 0.18) & (lower > cy + 0.044 * d)
    if not np.any(ok) or np.count_nonzero(mask) < 3:
        raise ValueError("incomplete lid edges")
    return Trace(
        (x0, y0),
        np.array([cx, cy]),
        (2 * rx, 2 * ry),
        coeff,
        float(np.median(lower[ok])),
        int(mask.sum()),
        d,
        outside,
    )


def find_lids(pic, mask):
    """A pair of coloured rims under dark line work, on a frontal drawing."""
    rgb = _rgb(pic)
    if np.shape(mask) != rgb.shape[:2]:
        raise ValueError("the eye mask must match the source size")
    boxes = components(mask)
    centres = boxes[:, :2] + boxes[:, 2:4] * 0.5
    return centres, tuple(_trace(rgb, centres, i) for i in range(2))
