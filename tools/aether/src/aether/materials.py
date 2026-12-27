"""UV paint is static. Opaque MatCaps travel with the bake and follow the current view normal."""

import numpy as np
from PIL import Image

from .contract import number
from .skin import array, names


def bilinear(pixels, uv):
    """Daedalus UVs have their origin at bottom left. The first texel centre is half a pixel in."""
    h, w = pixels.shape[:2]
    x = np.clip(uv[:, 0] * w - 0.5, 0, w - 1)
    y = np.clip((1 - uv[:, 1]) * h - 0.5, 0, h - 1)
    left, top = x.astype(int), y.astype(int)
    right, bottom = np.minimum(w - 1, left + 1), np.minimum(h - 1, top + 1)
    u, v = (x - left)[:, None], (y - top)[:, None]
    upper = (1 - u) * pixels[top, left] + u * pixels[top, right]
    lower = (1 - u) * pixels[bottom, left] + u * pixels[bottom, right]
    return ((1 - v) * upper + v * lower) / 255


def _rect(style, pixels):
    """The atlas uses top-left, half-open pixel rectangles. Dedicated images use the full range."""
    if "image" in style or "rect" not in style:
        return None
    rect = style["rect"]
    if not isinstance(rect, list) or len(rect) != 4 or not all(type(x) is int for x in rect):
        raise ValueError("expected a MatCap rect of four integers")
    x, y, right, bottom = rect
    h, w = pixels.shape[:2]
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("MatCap rect outside paint image")
    return x, y, right, bottom


def paint(design, mesh, table, config, part, uv):
    rgba = np.zeros((len(part), 4))
    cutoff = np.zeros(len(part))
    materials = mesh["materials"][part]
    by_image = {}
    minimum = number(config.get("alpha_cutoff", 0), "bake.alpha_cutoff", lower=0, upper=1)
    for name in np.unique(materials):
        style = table[name]
        by_image.setdefault(style.get("image", "paint.png"), []).append(name)
        cutoff[materials == name] = max(
            number(style.get("alpha_cutoff", 0), "alpha_cutoff", lower=0, upper=1), minimum
        )

    index = np.full(len(part), -1, np.int32)
    maps, atlas = {}, []
    for image, entries in by_image.items():
        with Image.open(design.files[f"{design.data['take']}/{image}"], formats=["PNG"]) as texture:
            if getattr(texture, "n_frames", 1) != 1:
                raise ValueError("expected a single paint image")
            pixels = np.asarray(texture.convert("RGBA"))
        ordinary, regions = [], {}
        for name in entries:
            style = table[name]
            if style.get("kind") != "matcap":
                ordinary.append(name)
                continue
            rect = _rect(style, pixels)
            if rect not in regions:
                tile = pixels
                if rect is not None:
                    x, y, right, bottom = rect
                    tile = pixels[y:bottom, x:right]
                if np.any(tile[..., 3] != 255):
                    raise ValueError("MatCap needs an opaque map")
                regions[rect] = len(atlas)
                maps[f"matcap_{len(atlas)}"] = np.ascontiguousarray(tile[..., :3])
                atlas.append(rect is not None)
            select = materials == name
            index[select] = regions[rect]
            rgba[select] = 1  # Neutral gain, modulated by vertex AO before the per-frame lookup.
        if ordinary:
            select = np.isin(materials, ordinary)
            rgba[select] = bilinear(pixels, uv[select])
    keep = (rgba[:, 3] > 0) & (rgba[:, 3] >= cutoff)
    if not keep.any():
        raise ValueError("no samples remain after alpha cutoff")
    if maps:
        maps.update(matcap_index=index[keep], matcap_atlas=np.array(atlas))
    return rgba[keep], keep, maps


def validate_matcaps(data, n):
    if not any(k.startswith("matcap_") for k in data):
        return
    flags = data.get("matcap_atlas")
    if flags is None or flags.ndim != 1 or flags.dtype.kind != "b" or not 1 <= len(flags) <= n:
        raise ValueError("invalid MatCap table")
    if "matcap_index" not in data:
        raise ValueError("missing MatCap indices")
    index = array(data, "matcap_index", (n,), integer=True)
    if np.any((index < -1) | (index >= len(flags))):
        raise ValueError("invalid MatCap index")
    for i in range(len(flags)):
        pixels = data.get(f"matcap_{i}")
        if (
            pixels is None
            or pixels.ndim != 3
            or pixels.shape[2] != 3
            or pixels.size == 0
            or pixels.dtype != np.uint8
        ):
            raise ValueError("invalid MatCap pixels")


def part_ink_table(mesh, table):
    """One colour per material assignment. A missing artist colour uses the lit surface's base colour."""
    ink = np.full((len(mesh["materials"]), 3), -1.0)
    for i, name in enumerate(mesh["materials"]):
        value = table[name].get("ink")
        if not isinstance(value, str):
            continue
        digits = value.strip().removeprefix("#")
        if len(digits) == 3:
            digits = "".join(c * 2 for c in digits)
        if len(digits) == 6 and all(c in "0123456789ABCDEFabcdef" for c in digits):
            ink[i] = np.frombuffer(bytes.fromhex(digits), dtype=np.uint8) / 255.0
    return ink


def validate_ink(data, n):
    if "line_width" in data:
        array(data, "line_width", (n,))
    if "part_ink" not in data:
        return  # Legacy bakes carry the line widths alone.
    count = len(names(data, "part_names"))
    ink = array(data, "part_ink", (count, 3))
    if not (((ink >= 0) & (ink <= 1)).all(axis=1) | (ink == -1).all(axis=1)).all():
        raise ValueError("invalid part_ink colour")
    parts = array(data, "part", (n,), integer=True)
    if np.any((parts < 0) | (parts >= count)):
        raise ValueError("invalid part index for ink")


def base_rgb(data, normal, camera):
    """The camera basis is right/down/forward. MatCap v increases upwards."""
    if "matcap_index" not in data:
        return data["rgb"]
    rgb = data["rgb"].astype(float, copy=True)
    right_up = camera.basis[:, :2] * [1, -1]
    for i, atlas in enumerate(data["matcap_atlas"]):
        mask = data["matcap_index"] == i
        pixels = data[f"matcap_{i}"]
        xy = normal[mask] @ right_up
        if atlas:
            # Tile endpoints are the first and last texel centres, not the adjacent atlas regions.
            h, w = pixels.shape[:2]
            xy *= [(w - 1) / w, (h - 1) / h]
        rgb[mask] *= bilinear(pixels, 0.5 + 0.5 * xy)
    return rgb
