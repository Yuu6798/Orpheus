"""Procedural strips, pictures painted by the recipe, and authored, full-resolution material maps."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageColor

from ..contract import digest, read

KINDS = ("painted", "skin", "matcap", "over")
GROUPS = ("face", "hair", "body", "legs")


def colour(value):
    if not isinstance(value, str):
        raise ValueError("paint colours must be RGB strings")
    return ImageColor.getcolor(value, "RGB")


def batches(mesh, materials):
    """Merge adjacent triangles using the same map without changing draw order."""
    names = mesh["materials"]
    maps = [(materials[n].get("image", "paint.png"), materials[n].get("alpha_cutoff", 0)) for n in names]
    keys = list(dict.fromkeys(maps))
    ids = np.array([keys.index(pair) for pair in maps])[mesh["part"][mesh["faces"][:, 0]]]
    bounds = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    for i, j in zip(bounds[:-1], bounds[1:], strict=True):
        yield int(i), int(j), *keys[ids[i]]


def paint(style, size):
    """Vector primitives evaluated in unit strip coordinates with the origin at upper left."""
    y, x = (np.indices((size, size), dtype=float) + 0.5) / size
    pixels = np.full((size, size, 3), colour(style["color"]), np.uint8)
    for mark in style.get("marks", []):
        kind, params = mark["shape"], mark["at"]
        if kind == "oval":
            u, v, a, b = params
            if a <= 0 or b <= 0:
                raise ValueError("oval radii must be positive")
            mask = ((x - u) / a) ** 2 + ((y - v) / b) ** 2 <= 1
        elif kind == "band":
            lo, hi = params
            t = y - mark.get("curve", 0) * (2 * x - 1) ** 2
            mask = (lo <= t) & (t < hi)
        elif kind == "stripe":
            lo, hi = params
            t = (x * mark.get("repeat", 1) + mark.get("slant", 0) * y) % 1
            mask = (lo <= t) & (t < hi)
        else:
            raise ValueError(f"unknown paint shape {kind}")
        pixels[mask] = colour(mark["color"])
    return pixels


@dataclass
class Atlas:
    pixels: np.ndarray
    materials: dict
    images: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def load(cls, folder):
        """The paint of a finished build."""
        materials = read(folder / "materials.json")
        names = sorted({"paint.png", *(m["image"] for m in materials.values() if "image" in m)})
        images = {name: np.asarray(Image.open(folder / name)) for name in names}
        return cls(images.pop("paint.png"), materials, images)

    def map(self, name, local_uv):
        if "image" in self.materials[name]:
            return np.asarray(local_uv)
        left, top, right, bottom = self.materials[name]["rect"]
        h, w = self.pixels.shape[:2]
        return (np.asarray(local_uv) * [right - left - 1, bottom - top - 1] + [left + 0.5, h - bottom + 0.5]) / [
            w,
            h,
        ]

    def save(self, path, write=lambda pixels, path: Image.fromarray(pixels).save(path)):
        write(self.pixels, path)
        for name, pixels in self.images.items():
            write(pixels, path.parent / name)


def texture_names(styles, resolve):
    """Short deterministic names fit nested Windows runs. Use full hashes for identity."""
    hashes = {}
    for style in styles.values():
        if "texture" not in style:
            continue
        key = style["texture"]
        if not resolve or not isinstance(key, str) or style.get("marks"):
            raise ValueError("texture needs a file or alias and cannot be mixed with marks")
        if key not in hashes:
            hashes[key] = digest(resolve(key))
    names = {h: f"texture-{i:03}.png" for i, h in enumerate(sorted(set(hashes.values())))}
    return {key: names[h] for key, h in hashes.items()}


def picture_names(styles):
    """Names of the pictures painted by the recipe. The materials decide them, so they are known before it runs."""
    keys = dict.fromkeys(style["picture"] for _, style in sorted(styles.items()) if "picture" in style)
    return {key: f"picture-{i:03}.png" for i, key in enumerate(keys)}


def _texture(style, images, resolve, name):
    """Preserve authored texels. Don't propagate file metadata or any filesystem path."""
    path = resolve(style["texture"])
    with Image.open(path) as src:
        if max(src.size) > 16384 or src.width * src.height > 8192**2 or getattr(src, "n_frames", 1) != 1:
            raise ValueError("expected a static texture of at most 64 Mi pixels")
        if src.mode not in ("P", "RGB", "RGBA", "L", "LA"):
            raise ValueError("expected an 8-bit sRGB texture")
        mode = "RGBA" if "A" in src.getbands() or "transparency" in src.info else "RGB"
        pixels = np.asarray(src.convert(mode))
    images.setdefault(name, pixels)
    row = dict(image=name, rect=[0, 0, src.width, src.height])
    if mode == "RGBA":
        cutoff = style.get("alpha_cutoff", 0.5)
        if not 0 < cutoff <= 1:
            raise ValueError("alpha_cutoff must be in (0,1]")
        if style.get("kind") == "matcap":
            if pixels[..., 3].min() < 255:
                raise ValueError("matcaps need an opaque map")
        else:
            row["alpha_cutoff"] = cutoff
    elif "alpha_cutoff" in style:
        raise ValueError("alpha_cutoff needs an alpha channel")
    return row


def painted(pixels):
    """A copy in bytes of a picture that the recipe painted: (height, width, 3) RGB from 0 to 255, first row at v=1."""
    pixels = np.asarray(pixels)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or not np.isfinite(pixels).all():
        raise ValueError("pictures need finite (height, width, 3) RGB values")
    if not 1 <= min(pixels.shape[:2]) or max(pixels.shape[:2]) > 16384 or pixels[..., 0].size > 8192**2:
        raise ValueError("expected a picture of at most 64 Mi pixels")
    return (pixels if pixels.dtype == np.uint8 else np.clip(np.rint(pixels), 0, 255)).astype(np.uint8)


def _picture(key, pictures):
    if key not in pictures:
        raise ValueError(f"the recipe painted no picture {key!r}")
    return painted(pictures[key])


def atlas(styles, *, size=128, margin=4, max_colors=96, resolve=None, pictures=None):
    if not (1 <= len(styles) <= 128 and 8 <= size <= 1024 and 1 <= margin <= size // 2):
        raise ValueError("invalid atlas size")
    images = []
    textures = {}
    loaded = {}
    filenames = texture_names(styles, resolve)
    drawn = picture_names(styles)
    materials = {}
    colours = set()
    if unused := set(pictures or {}) - set(drawn):
        raise ValueError(f"no material uses the pictures {sorted(unused)}")
    for name, style in sorted(styles.items()):
        kind = style.get("kind", "painted")
        group = style.get("group", "body")
        if kind not in KINDS or group not in GROUPS:
            raise ValueError(f"unknown material kind or light group: {name}")
        if "shade" in style and (len(style["shade"]) != 3 or not all(0 <= x <= 1 for x in style["shade"])):
            raise ValueError("shade must be an RGB factor in [0,1]")
        if "image" in style or ("rect" in style and "texture" in style):
            raise ValueError("image and texture rect are written by the packer")
        if "picture" in style:
            if any(k in style for k in ("color", "marks", "texture", "alpha_cutoff")):
                raise ValueError("picture replaces color, marks and texture")
            file = drawn[style["picture"]]
            if file not in textures:
                textures[file] = _picture(style["picture"], pictures or {})
            h, w = textures[file].shape[:2]
            materials[name] = dict(style, kind=kind, group=group, image=file, rect=[0, 0, w, h])
            continue
        if "texture" in style:
            file = filenames[style["texture"]]
            key = (file, style.get("alpha_cutoff"), kind)
            if key not in loaded:
                loaded[key] = _texture(style, textures, resolve, file)
            materials[name] = dict(style, kind=kind, group=group, **loaded[key])
            continue
        if "alpha_cutoff" in style:
            raise ValueError("alpha_cutoff needs a texture")
        for item in [style, *style.get("marks", [])]:
            colours.add(colour(item["color"]))
        if len(colours) > max_colors:
            raise ValueError("paint exceeds palette limit")
        pitch = size + 2 * margin
        col, row = divmod(len(images), 8192 // pitch)
        left, top = col * pitch + margin, row * pitch + margin
        materials[name] = dict(style, kind=kind, group=group, rect=[left, top, left + size, top + size])
        images.append(np.pad(paint(style, size), ((margin, margin), (margin, margin), (0, 0)), mode="edge"))
    pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    if images:
        rows = min(len(images), 8192 // pitch)
        cols = (len(images) + rows - 1) // rows
        if cols * pitch > 8192:
            raise ValueError("procedural atlas exceeds 8192 pixels, use individual texture maps")
        pixels = np.zeros((rows * pitch, cols * pitch, 3), dtype=np.uint8)
        for index, tile in enumerate(images):
            x, y = divmod(index, rows)
            pixels[y * pitch : (y + 1) * pitch, x * pitch : (x + 1) * pitch] = tile
    return Atlas(pixels, materials, textures)
