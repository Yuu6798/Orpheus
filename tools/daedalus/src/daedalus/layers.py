"""Turn a monochrome or RGBA blueprint into geometry. RGB is discarded at the boundary."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def grey(picture):
    """Brightness from 0 to 255. Pillow cuts 16 bits off there instead of scaling them."""
    if picture.mode.startswith("I;16"):
        return Image.fromarray((np.asarray(picture) >> 8).astype(np.uint8))
    return picture.convert("L")


def alpha(picture):
    """The alpha of a picture, or None. A picture with a palette can have it as a transparent colour."""
    if "A" in picture.getbands() or "transparency" in picture.info:
        return picture.convert("RGBA").getchannel("A")
    return None


def coverage(source, threshold=128):
    """Where a layer or a mask is filled: its alpha, or the brightness of a greyscale picture or an array.

    The threshold counts from 0 to 255. Pictures and arrays with 16 bits are scaled to that.
    """
    if isinstance(source, Image.Image):
        cut = alpha(source)
        if cut is None and source.mode not in ("1", "L", "I", "I;16", "I;16B"):
            raise ValueError("use an alpha layer or a greyscale mask")
        source = grey(source) if cut is None else cut
    m = np.asarray(source)
    if m.ndim != 2:
        raise ValueError(f"a mask has rows and columns only, not {m.shape}")
    return m if m.dtype == bool else (m >> 8 if m.dtype == np.uint16 else m) >= threshold


def contours(mask):
    """Directed half-pixel boundaries, including holes. A right turn separates diagonal contacts."""
    h, w = mask.shape
    padded = np.pad(mask, 1)
    edges = {}
    for side, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
        exterior = ~padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        for y, x in np.argwhere(mask & exterior):
            a, b, c, d = (int(x), int(y)), (int(x) + 1, int(y)), (int(x) + 1, int(y) + 1), (int(x), int(y) + 1)
            p, q = ((a, b), (b, c), (c, d), (d, a))[side]
            edges.setdefault(p, {})[side] = q
    paths = []
    while edges:
        p = next(iter(edges))
        start = p
        direction = min(edges[p])
        path = [p]
        while True:
            choices = edges[p]
            direction = next(
                k % 4 for k in (direction + 1, direction, direction - 1, direction + 2) if k % 4 in choices
            )
            if len(choices) == 1:
                del edges[p]
            p = choices.pop(direction)
            path.append(p)
            if p == start:
                break
        paths.append(np.array(path, float))
    return paths


@dataclass(frozen=True)
class Layer:
    sdf: np.ndarray
    boundaries: list[np.ndarray]
    features: dict

    @classmethod
    def load(cls, path: Path, threshold=128):
        with Image.open(path) as image:
            mask = coverage(image, threshold)
        if not mask.any() or not 1 <= threshold <= 255:
            raise ValueError("empty layer or invalid threshold")
        filled = np.pad(mask, 1)
        sdf = ndimage.distance_transform_edt(~filled) - ndimage.distance_transform_edt(filled)
        y, x = np.nonzero(mask)
        return cls(
            sdf[1:-1, 1:-1],
            contours(mask),
            {
                "center": [float(x.mean() + 0.5), float(y.mean() + 0.5)],
                "bounds": [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
                "area": int(mask.sum()),
            },
        )
