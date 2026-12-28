"""Cut out sheet cells and separate drawings into opaque and moving layers."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def cutout(image):
    """Remove connected paper, not enclosed white highlights or specular marks."""
    rgba = np.asarray(image.convert("RGBA"))
    if np.any(rgba[..., 3] < 255):
        return image.convert("RGBA")
    rgb = rgba[..., :3].astype(float)
    high = rgb.max(2)
    paper = (high > 255 * 0.62) & ((high - rgb.min(2)) < 0.085 * high)
    # A pale cheek can connect to the outside through a single antialiased
    # contour pixel. Retain its warm pigment and bridge narrow breaks first.
    red, green, blue = rgb.transpose(2, 0, 1)
    pigment = (red >= green) & (red - blue > 6) & (red - green > 3)
    paper &= ~pigment
    paper &= ~ndimage.binary_closing(~paper, structure=np.ones((3, 3)))
    edge = np.zeros_like(paper)
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    outside = ndimage.binary_propagation(edge & paper, mask=paper, structure=np.ones((3, 3)))
    labels, _ = ndimage.label(~outside, np.ones((3, 3)))
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    ink = counts[labels] >= max(4, counts.max() * 0.006)
    if not np.any(ink):
        raise ValueError("empty model sheet cell")
    # Estimate coverage of the light edge against the first opaque interior.
    boundary = ndimage.distance_transform_edt(ink)
    inner = boundary > 1.5
    alpha = ink.astype(float)
    if np.any(inner):
        y, x = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
        edge = ink & ~inner
        pigment = 255 - rgb[y[edge], x[edge]]
        white = 255 - rgb[edge]
        amount = np.sum(white * pigment, 1) / np.maximum(1, np.sum(pigment**2, 1))
        amount = np.where(np.max(pigment, axis=1) < 20, 1, np.clip(amount, 0.08, 1))
        alpha[edge] = amount
        rgb[edge] = np.clip(255 - white / amount[:, None], 0, 255)
    rgb[~ink] = 0
    return Image.fromarray(np.rint(np.dstack((rgb, alpha * 255))).astype(np.uint8))


def polygon(size, points):
    if len(points) < 3 or np.asarray(points).shape != (len(points), 2):
        raise ValueError("expected a polygon of x,y points")
    layer = Image.new("L", size)
    ImageDraw.Draw(layer).polygon([tuple(p) for p in points], fill=255)
    return np.asarray(layer) > 0


def separate(image, spec):
    """Sleeve mattes include cropped fingers. Optional backing patches cover hidden hair."""
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[..., 3].astype(float)
    body = rgba.copy()
    arms = {}
    removed = np.zeros_like(alpha, dtype=bool)
    for side in ("R", "L"):
        sleeve = polygon(image.size, spec["sleeves"][side])
        if np.any(removed & sleeve & (alpha > 0)) or not np.any(sleeve & (alpha > 0)):
            raise ValueError("overlapping or empty sleeves")
        arms[side] = Image.fromarray(np.where(sleeve[..., None], rgba, 0))
        removed |= sleeve
    # Leave a little overlap at the shoulder. Remove the outer contours and nails.
    erase = ndimage.binary_dilation(removed, iterations=5)
    shoulders = [spec["joints"]["UpperArm." + side][1] for side in ("R", "L")]
    overlap = np.arange(image.height)[:, None] < max(shoulders) + image.height * 0.02
    erase = np.where(overlap, removed, erase)
    for contour in spec.get("trim", []):
        erase |= polygon(image.size, contour)
    body[erase] = 0
    for patch in spec.get("backing", []):
        fill = polygon(image.size, patch["polygon"])
        inner = ndimage.distance_transform_edt(fill)
        mask = fill & ndimage.binary_dilation(erase, iterations=16)
        y, x = np.nonzero(mask)
        # Sample the actual hair palette, using vertical bands of different widths.
        left, top, right, bottom = patch["swatch"]
        sample = rgba[top:bottom, left:right]
        swatches = sample[sample[..., 3] > 192, :3]
        if not len(swatches):
            raise ValueError("backing requires an opaque swatch")
        base = np.median(swatches, axis=0)
        dist = inner[y, x]
        rows = np.where(fill.any(1))[0]
        lo = fill.argmax(1)[y]
        hi = image.width - fill[:, ::-1].argmax(1)[y]
        u = (x - lo) / np.maximum(1, hi - lo)
        v = (y - rows[0]) / max(1, np.ptp(rows))
        t = 120 * u + 3 * np.sin(0.015 * y + 3 * u)
        light = 0.92 + 0.11 * np.sin(t * 0.47) + 0.07 * np.cos(t * 1.8) + 0.09 * np.cos(t * 0.17)
        border = dist + np.sin(90 * u + 4 * v) + 3 * np.cos(78 * u + 5 * v)
        taper = np.clip(border / 2, 0, 1)
        texture = sample[
            ((0.5 + 0.48 * np.cos(6 * v)) * sample.shape[0]).astype(int),
            ((0.5 + 0.48 * np.sin(t * 0.09)) * sample.shape[1]).astype(int),
            :3,
        ]
        strands = (base * 0.52 + texture * 0.48) * light[:, None]
        fade = np.clip(1 - ndimage.distance_transform_edt(~erase)[y, x] / 16, 0, 1) * taper
        old = body[y, x, 3] / 255
        tone = fade[:, None]
        alpha = np.maximum(fade, old)
        rgb = (1 - tone) * body[y, x, :3] + tone * strands
        body[y, x, :3] = np.clip(np.rint(rgb), 0, 255)
        body[y, x, 3] = np.rint(255 * alpha)
    # Extend the shoulder just behind the moving cuff without leaving its edge on the body.
    for region in spec.get("shoulders", []):
        y, x = np.nonzero(polygon(image.size, region["box"]) & erase)
        line = region["row"]
        body[y, x] = rgba[line, x]
    return Image.fromarray(body), arms


def bounds(image):
    alpha = np.asarray(image.getchannel("A"))
    y, x = np.nonzero(alpha > 96)
    if not len(x):
        raise ValueError("empty character")
    top, bottom = int(y.min()), int(y.max()) + 1
    rel = (y - top) / (bottom - top)
    centres = []
    for a, b in ((0.07, 0.18), (0.86, 0.99)):
        band = x[(rel >= a) & (rel <= b)]
        if not len(band):
            raise ValueError("missing crown or feet")
        centres.append((float(band.min()) + float(band.max()) + 1) * 0.5)
    return top, bottom, sum(centres) * 0.5


def eye_mask(size, regions):
    result = Image.new("L", size)
    draw = ImageDraw.Draw(result)
    for x, y, rx, ry in regions:
        draw.ellipse((x - rx, y - ry, x + rx, y + ry), fill=255)
    return result
