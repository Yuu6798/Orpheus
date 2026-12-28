"""Analytical upper lids and mouth corners, in unwarped drawing space."""

import numpy as np
from PIL import Image
from scipy import ndimage


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def expression(plan, shot, frame):
    duration = plan.get("opening", 0)
    blink = 1 - smooth(frame / duration) if duration else 0
    for centre, width in plan.get("blinks", []):
        if width <= 0:
            raise ValueError("blink needs a positive duration")
        if abs(frame - centre) < width:
            blink = max(blink, 0.5 + 0.5 * np.cos(np.pi * (frame - centre) / width))
    smile = shot.get("smile", 0)
    if isinstance(smile, list):
        smile = np.interp(frame, *np.asarray(smile, float).T)
    return float(blink), float(smile)


def _shift(image, centre, radii, transform):
    cx, cy = centre
    rx, ry = radii
    if min(rx, ry) <= 0:
        raise ValueError("invalid face region")
    left, top = max(0, int(cx - rx * 1.6)), max(0, int(cy - ry * 2.6))
    right, bottom = min(image.width, int(cx + rx * 1.6 + 1)), min(image.height, int(cy + ry * 2.6 + 1))
    if left >= right or top >= bottom:
        raise ValueError("region outside image")
    tile = np.asarray(image.crop((left, top, right, bottom)))
    y, x = np.mgrid[top:bottom, left:right].astype(float)
    source = transform(x, y, tile)
    patch = np.stack(
        [
            ndimage.map_coordinates(channel, [source - top, x - left], order=1, mode="nearest")
            for channel in tile.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    image.paste(Image.fromarray(patch), (left, top))


def act(image, spec, blink, smile):
    if blink < 0.001 and (smile < 0.001 or "mouth" not in spec):
        return image
    result = image.copy()
    if blink > 0.001:
        for eye in spec.get("eyes", []):
            _close(result, eye, blink)
    if "mouth" in spec and smile > 0.001:
        cx, cy, width = spec["mouth"]

        def raise_corners(x, y, tile):
            delta = (np.abs(x - cx) - width) / width
            return y + smile * 0.29 * width * np.exp(-3 * delta**2 - ((y - cy) / (0.58 * width)) ** 2)

        _shift(result, (cx, cy), (width * 1.7, width), raise_corners)
    return result


def _close(image, eye, amount):
    cx, cy, rx, ry = eye

    def lower_lid(x, y, tile):
        pos = (x - cx) / rx
        cover = smooth((1.08 - np.abs(pos)) / 0.24)
        shape = np.sqrt(np.maximum(0, 1 - pos**2))
        # Follow the actual dark upper lash. Preserve a narrow strip of its ink.
        luma = tile[..., :3].mean(2)
        top = np.where((y < cy) & (y > cy - 1.42 * ry), luma, 300).argmin(0) + y[0]
        top = ndimage.gaussian_filter1d(top, max(0.5, rx * 0.075))
        bottom = cy + (0.23 + 0.92 * shape) * ry
        end = cy + (0.68 * shape - 0.16) * ry
        lash = top + (end - top) * amount
        lower = bottom + (end - bottom) * amount
        slit = np.maximum(0.01, lower - lash)
        above = y - (lash - top) * smooth((y - (cy - 2.4 * ry)) / np.maximum(0.01, lash - (cy - 2.4 * ry)))
        below = y + (bottom - lower) * (1 - smooth((y - lower) / np.maximum(0.01, cy + 2.45 * ry - lower)))
        between = top + (y - lash) * (bottom - top) / slit
        mapped = np.where(y < lash, above, np.where(y >= lower, below, between))
        line = smooth((amount - 0.68) / 0.32) * smooth((0.19 * ry + 1 - abs(y - lash)) / (0.12 * ry + 1))
        return y + cover * (mapped + line * (top - mapped) - y)

    _shift(image, (cx, cy), (rx, ry), lower_lid)
