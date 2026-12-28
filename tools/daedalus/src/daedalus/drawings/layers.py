"""Fixed mattes for the passing hand, a single moving lid and unwarped titles."""

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.fft import dstn, idstn

from ..inbetween.warp import Surface, blank, meshgrid, resolve
from ..performance.acting import act, smooth
from ..performance.plates import polygon
from .motion import map_points, points


def read_at(image, coords):
    return np.stack(
        [
            ndimage.map_coordinates(band, (coords - 0.5).T[::-1], order=1, mode="nearest")
            for band in np.moveaxis(np.asarray(image), -1, 0)
        ],
        axis=1,
    )


def replace(image, mask, donor, here, there):
    """Pull a clean exposure and feather around the occlusion, keeping its entire core covered."""
    feather = max(2, 0.038 * min(image.size))
    edge = ndimage.distance_transform_edt(~mask)
    y, x = np.nonzero(edge < feather)
    if not len(x):
        raise ValueError("empty removal mask")
    coords = map_points(np.stack((x, y), axis=1) + 0.5, here, there)
    dest = np.array(image)
    amount = 1 - smooth(edge[y, x, None] / feather)
    dest[y, x] = np.rint(amount * read_at(donor, coords) + (1 - amount) * dest[y, x]).astype(np.uint8)
    return Image.fromarray(dest)


def seam_shift(edge, guide, radius):
    """Register a clean perimeter along its tangent. No pixels under the title enter this fit."""
    n = len(edge)
    shifts = np.arange(-radius, radius + 1)
    index = np.arange(n)
    lookup = np.clip(index[:, None] + shifts, 0, n - 1)
    loss = np.mean(np.abs(guide[lookup] - edge[:, None]), axis=2)
    sigma = max(1.0, radius * 0.7)
    error = ndimage.gaussian_filter1d(loss, sigma, axis=0) + 0.03 * shifts**2
    offsets = shifts[np.argmin(error, axis=1)].astype(float)
    # Smooth a translation over the length of an edge feature. The two tangents
    # agree on zero at the corners and never reverse the sampling direction.
    taper = smooth(np.minimum(index, n - 1 - index) / (2 * radius))
    result = ndimage.gaussian_filter1d(offsets, sigma) * taper
    slope = np.max(np.abs(np.diff(result)), initial=0)
    return result * min(1, 0.8 / max(1e-8, slope))


def erase(image, box, donor, here, there):
    """Pull a clean plate and extend the boundary colour correction harmonically into the rectangle."""
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    out = np.array(image)
    y, x = np.mgrid[y0 - 1 : y1 + 1, x0 - 1 : x1 + 1]
    samples = np.stack((x.ravel(), y.ravel()), axis=1) + 0.5
    uv = map_points(samples, here, there)
    paint = read_at(donor, uv).reshape(h + 2, w + 2, 3).astype(float)

    def laplace(n):
        return 2 - 2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))

    diagonal = laplace(h)[:, None] + laplace(w)[None, :]

    def extend(boundary):
        transformed = dstn(boundary, type=1, axes=(0, 1), workers=1) / diagonal[..., None]
        return idstn(transformed, type=1, axes=(0, 1), workers=1)

    def perimeter(a):
        return a[0, 1:-1], a[-1, 1:-1], a[1:-1, 0], a[1:-1, -1]

    def boundary(a):
        rhs = np.zeros_like(a[1:-1, 1:-1])
        rhs[0] += a[0, 1:-1]
        rhs[-1] += a[-1, 1:-1]
        rhs[:, 0] += a[1:-1, 0]
        rhs[:, -1] += a[1:-1, -1]
        return rhs

    # Do not sample the text at an edge outside the frame.
    fixed = np.zeros_like(paint)
    valid = (y0 > 0, y1 < image.height, x0 > 0, x1 < image.width)
    if valid[0]:
        fixed[0, 1:-1] = out[y0 - 1, x0:x1]
    if valid[1]:
        fixed[-1, 1:-1] = out[y1, x0:x1]
    if valid[2]:
        fixed[1:-1, 0] = out[y0:y1, x0 - 1]
    if valid[3]:
        fixed[1:-1, -1] = out[y0:y1, x1]
    offset = np.zeros((h + 2, w + 2, 2))
    radius = min(24, max(1, min(h, w) // 4))
    ends = (offset[0, 1:-1, 0], offset[-1, 1:-1, 0], offset[1:-1, 0, 1], offset[1:-1, -1, 1])
    for keep, edge, guide, delta in zip(valid, perimeter(fixed), perimeter(paint), ends, strict=True):
        if keep:
            delta[:] = seam_shift(edge, guide, radius)
    if np.any(offset):
        offset[1:-1, 1:-1] = extend(boundary(offset))
        uv = map_points(samples + offset.reshape(-1, 2), here, there)
        paint = read_at(donor, uv).reshape(h + 2, w + 2, 3).astype(float)
    for keep, target, source in zip(valid, perimeter(fixed), perimeter(paint), strict=True):
        if not keep:
            target[:] = source
    rhs = boundary(fixed - paint)
    fill = extend(rhs)
    # At a poorly aligned contour the donor gradient can run into the cut edge.
    # Match that edge with its own colours, admitting the donor texture gradually.
    ground = extend(boundary(fixed))
    yy, xx = np.ogrid[1 : h + 1, 1 : w + 1]
    distance = np.minimum(np.minimum(yy, h + 1 - yy), np.minimum(xx, w + 1 - xx))
    fade = 1 - smooth(distance[..., None] / max(2, 0.22 * min(w, h)))
    mismatch = smooth(np.linalg.norm(fill, axis=2, keepdims=True) / 45)
    patch = paint[1:-1, 1:-1] + fill
    patch += fade * mismatch * (ground - patch)
    out[y0:y1, x0:x1] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def plates(assets, rows, poses):
    originals = []
    hands = []
    for row in rows:
        picture = assets.image(row["image"], "RGB")
        if min(picture.size) < 32 or max(picture.size) > 4096 or (originals and originals[0].size != picture.size):
            raise ValueError("expected registered drawings on one canvas")
        if "erase" in row:
            if not originals:
                raise ValueError("a title needs an earlier clean plate")
            a, b, c, d = row["erase"]
            if not (
                all(type(u) is int for u in [a, b, c, d])
                and 0 <= a < c <= picture.width
                and 0 <= b < d <= picture.height
            ):
                raise ValueError("invalid title rectangle")
            j = len(originals)
            picture = erase(picture, row["erase"], originals[-1], poses[j].body, poses[j - 1].body)
        originals.append(picture)
        hands.append(hand_layer(row, picture))
    paints = list(originals)
    clear = [i for i, h in enumerate(hands) if h is None]
    if hands and not clear:
        raise ValueError("provide at least one drawing of the body without a hand in front")
    for i, hand in enumerate(hands):
        if hand is not None:
            j = min(clear, key=lambda p: abs(i - p))
            mask = ndimage.binary_dilation(np.asarray(hand.getchannel("A")) > 0, iterations=2)
            paints[i] = replace(originals[i], mask, originals[j], poses[i].body, poses[j].body)
    return originals, paints, hands


def hand_layer(row, image):
    if "hand" not in row:
        return None
    mask = polygon(image.size, points(row["hand"]))
    if not mask.any():
        raise ValueError("the hand is off screen")
    layer = image.convert("RGBA")
    layer.putalpha(Image.fromarray(mask))
    return layer


def local_rotation(xy, controls, goal):
    """Moving least squares with a rigid fit around each point. No scale or shear of a fingertip."""
    result = np.empty_like(xy, dtype=float)
    for start in range(0, len(xy), 4096):
        q = xy[start : start + 4096]
        d2 = np.sum((q[:, None] - controls) ** 2, axis=2)
        radius = 0.04 * np.linalg.norm(np.ptp(controls, axis=0))
        w = 1 / (max(0.025, radius**2) + d2) ** 1.08
        w /= w.sum(axis=1, keepdims=True)
        centre = w @ controls
        dest = w @ goal
        x, y = np.moveaxis(controls - centre[:, None], -1, 0)
        u, v = np.moveaxis(goal - dest[:, None], -1, 0)
        dot = (w * (x * u + y * v)).sum(1)
        cross = (w * (x * v - y * u)).sum(1)
        angle = np.arctan2(cross, dot)
        a, b = np.cos(angle), np.sin(angle)
        px, py = (q - centre).T
        result[start : start + len(q)] = dest + np.column_stack((a * px - b * py, b * px + a * py))
    return result


def bend(first, second, t, fingers):
    """Interpolate link orientation on the short arc so a curling finger keeps its projected length."""
    phase = smooth(t)
    goal = first + (second - first) * phase
    for finger in fingers:
        for i, j in zip(finger[:-1], finger[1:], strict=True):
            a, b = first[j] - first[i], second[j] - second[i]
            r = np.linalg.norm(a)
            radius = r + (np.linalg.norm(b) - r) * phase
            turn = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
            angle = np.arctan2(a[1], a[0]) + phase * turn
            goal[j] = goal[i] + radius * np.array([np.cos(angle), np.sin(angle)])
    return goal


def posed_hand(image, layer, controls, goal):
    """Move the same wrist and fingers before rasterization, with one foreground exposure."""
    source = np.asarray(layer.convert("RGBa"))
    xy, faces = meshgrid(source[..., 3] > 0)
    hand = Surface(xy, faces, np.zeros(len(xy)), source, np.zeros(2))
    destination = local_rotation(xy, controls, goal)
    if source[-1, :, 3].any():
        # Keep a clipped wrist on the lower frame edge. Fade only its normal motion.
        lift = np.maximum(0, xy[:, 1] - destination[:, 1])
        height = image.height
        blend = smooth((height - xy[:, 1]) / (1.5 * lift + 4))
        destination[:, 1] += lift * (1 - blend)
    paint, priority = blank(image.size)
    hand.draw(destination, paint, priority)
    return Image.fromarray(resolve(paint))


def hand_overlay(image, a, b, t, pins_a=None, pins_b=None, fingers=()):
    """Move an entering or leaving cutout through the lower border before blending it."""
    if a is None and b is None:
        return
    if a is not None and b is not None and pins_a is not None and pins_b is not None:
        first, second = points(pins_a), points(pins_b, len(pins_a))
        destination = bend(first, second, t, fingers)

        # Prefer the less cropped view when one wrist is outside its key drawing.
        def coverage(layer):
            _, y, _, z = layer.getchannel("A").getbbox()
            return z - y

        first_weight = (1 - t) * coverage(a) ** 2
        second_weight = t * coverage(b) ** 2
        pic, pins = (a, first) if first_weight > second_weight else (b, second)
        top = posed_hand(image, pic, pins, destination)
        image.paste(top, (0, 0), top)
        return

    def rect(pic):
        x, y, r, d = pic.getchannel("A").getbbox()
        return np.array([(x + r) * 0.5, (y + d) * 0.5, r - x, d - y])

    def outside(box):
        x, _, w, h = box
        return np.array([x, image.height + 0.5 * h, w, h])

    A = rect(a) if a is not None else outside(rect(b))
    B = rect(b) if b is not None else outside(rect(a))
    x, y, w, h = A + (B - A) * smooth(t)

    def place(pic, src):
        if pic is None:
            return None
        sx, sy = src[2:] / [w, h]
        affine = (sx, 0, src[0] - sx * x, 0, sy, src[1] - sy * y)
        return pic.transform(image.size, Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR)

    top = place(a, A) if b is None or (t < 0.5 and a is not None) else place(b, B)
    image.paste(top, (0, 0), top)


def eye_axes(centres):
    vector = centres[1] - centres[0]
    length = np.linalg.norm(vector)
    if length < 3:
        raise ValueError("collapsed eye line")
    x, y = vector / length
    return np.array([[x, y], [-y, x]]), length


def lids(image, open_art, source, target, amount):
    """Both sides of a blink use a single open-eye source. Do not cross-dissolve pupils."""
    axes, size = eye_axes(source)
    goal, span = eye_axes(target)
    margin = round(span * 0.57) + 2
    # An eye outside a close crop is valid. Bound the workspace for its source patch.
    patch_span = min(span, 1024)
    half = round(patch_span * 0.57) + 2
    dest = np.array(image)
    for eye, centre in zip(source[:2], target[:2], strict=True):
        x0, y0 = np.rint(centre).astype(int) - margin
        left, top = max(0, x0), max(0, y0)
        right, bottom = min(image.width, x0 + 2 * margin), min(image.height, y0 + 2 * margin)
        if left >= right or top >= bottom:
            continue
        y, x = np.mgrid[-half:half, -half:half]
        coords = np.column_stack((x.ravel(), y.ravel())) + 0.5
        src = eye + (coords @ axes) * (size / patch_span)
        patch = Image.fromarray(read_at(open_art, src).reshape(2 * half, 2 * half, 3))
        info = dict(eyes=[[half, half, 0.34 * patch_span, 0.18 * patch_span]])
        target_patch = act(patch, info, amount, 0)
        y, x = np.mgrid[top:bottom, left:right]
        delta = (np.column_stack((x.ravel(), y.ravel())) + 0.5 - centre) @ goal.T
        radius = np.linalg.norm(delta / [span * 0.445, span * 0.29], axis=1)
        mix = 1 - smooth((radius - 0.76) / 0.24)
        ref = read_at(target_patch, delta * (patch_span / span) + half)
        region = dest[top:bottom, left:right]
        new = ref.reshape(region.shape).astype(float)
        region[:] = np.rint(region + mix.reshape(*region.shape[:2], 1) * (new - region)).astype(np.uint8)
    return Image.fromarray(dest)


class Finish:
    def __init__(self, assets, plan):
        self.captions = []
        for row in plan.get("captions", []):
            if not isinstance(row, dict) or set(row) - {"image", "xy", "start", "rise"}:
                raise ValueError("invalid caption")
            plate = assets.image(row["image"])
            pos = row["xy"]
            start, rise = row["start"], row.get("rise", 1)
            if (
                type(start) is not int
                or type(rise) is not int
                or rise < 1
                or len(pos) != 2
                or any(type(v) is not int or abs(v) > 16384 for v in pos)
            ):
                raise ValueError("invalid caption timing or position")
            self.captions.append((start, rise, plate, tuple(pos)))
        self.fade = plan.get("fade")
        if self.fade is not None:
            f = self.fade
            if not (
                isinstance(f, dict)
                and set(f) == {"start", "stop", "level", "power"}
                and type(f["start"]) is int
                and type(f["stop"]) is int
                and plan["keys"][0]["frame"] <= f["start"] < f["stop"] <= plan["last"]
                and type(f["level"]) is int
                and 0 <= f["level"] <= 255
                and type(f["power"]) in (float, int)
                and 0 < f["power"] <= 10
            ):
                raise ValueError("invalid fade")

    def apply(self, base, frame):
        image = base.copy()
        for start, rise, glyph, pos in self.captions:
            if frame >= start:
                factor = min(1, (frame - start + 1) / rise)
                m = glyph.getchannel("A").point(lambda v, factor=factor: round(v * factor))
                image.paste(glyph, pos, m)
        f = self.fade
        if f is not None and frame > f["start"]:
            gain = min(1, (frame - f["start"]) / (f["stop"] - f["start"])) ** f["power"]
            colour = Image.new("RGB", image.size, (f["level"],) * 3)
            image = Image.blend(image, colour, gain)
        return image
