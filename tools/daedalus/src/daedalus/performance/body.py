"""Drive rigid facial regions and independently moving hair, shoulders and legs."""

import numpy as np
from PIL import Image, ImageChops
from scipy import ndimage

from ..inbetween.motion import follow_chain
from .acting import act, smooth
from .plates import bounds, eye_mask, separate
from .sleeve import Sleeve, chain


def lattice(size, step):
    x, y = np.meshgrid(*(np.arange(0, v + step, step) for v in size))
    return np.stack((x, y), axis=-1).astype(float)


def inverse(flow, step, scale, origin, size, box):
    """Invert a smooth displacement in drawing coordinates, clip once to the camera."""
    lo = np.maximum(0, np.floor(origin + scale * (box[:2] + flow.min((0, 1)))).astype(int) - 2)
    hi = np.minimum(size, np.ceil(origin + scale * (box[2:] + flow.max((0, 1)))).astype(int) + 2)
    if np.any(lo >= hi):
        return []
    points = lattice(hi - lo, 12) + lo
    points = np.minimum(points, hi)
    coords = (points - origin) / scale
    estimate = coords.copy()
    for _ in range(5):
        grid = estimate[..., [1, 0]].transpose(2, 0, 1) / step
        delta = np.stack(
            [ndimage.map_coordinates(col, grid, order=1, mode="nearest") for col in flow.transpose(2, 0, 1)],
            axis=-1,
        )
        estimate = coords - delta
    cells = np.concatenate((points[:-1, :-1], points[1:, 1:]), axis=-1).reshape(-1, 4)
    source = np.concatenate(
        (estimate[:-1, :-1], estimate[1:, :-1], estimate[1:, 1:], estimate[:-1, 1:]), axis=-1
    ).reshape(-1, 8)
    return [(tuple(a), tuple(b)) for a, b in zip(cells.astype(int).tolist(), source.tolist(), strict=True)]


def transform(layer, cells, size):
    return layer.transform(size, Image.Transform.MESH, cells, Image.Resampling.BICUBIC)


def guard(points, spec):
    x, y, rx, ry = spec["face"]
    if min(rx, ry) <= 0:
        raise ValueError("invalid face ellipse")
    d = np.sum(((points - [x, y]) / [rx, ry]) ** 2, axis=-1)
    return smooth((d - 1) / 0.48)


def relative_angle(a, b):
    return np.arctan2(a[0] * b[1] - a[1] * b[0], np.dot(a, b))


def rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def segment(points, start, end, width):
    d = end - start
    offset = points - start
    u = np.clip((offset @ d) / max(np.dot(d, d), 1e-9), 0, 1)
    dist2 = np.sum((offset - u[..., None] * d) ** 2, axis=-1)
    return np.exp(-dist2 / (2 * width**2))


class Front:
    step = 10

    def __init__(self, image, spec):
        self.spec = spec
        self.rest = {key: np.asarray(xy, float) for key, xy in spec["joints"].items()}
        self.top, self.bottom, self.pivot = spec["top"], spec["sole"], spec["pivot"]
        self.height = self.bottom - self.top
        if self.height <= 0:
            raise ValueError("invalid sole or crown")
        self.body, arms = separate(image, spec)
        self.eyes = eye_mask(image.size, spec.get("eyes", []))
        self.sleeves = {side: Sleeve.bind(arm, chain(self.rest, side)) for side, arm in arms.items()}
        self.grid = lattice(image.size, self.step)
        self.soft = guard(self.grid, spec)
        self.parts = []
        paths = [("Head", "Neck", "UpperChest", "Chest", "Spine", "Hips")]
        for side in ("L", "R"):
            paths.extend(
                [
                    ("UpperChest", "UpperArm." + side),
                    ("Hips", "Thigh." + side, "Shin." + side, "Foot." + side, "Toe." + side),
                ]
            )
        for path in paths:
            for start, end in zip(path[:-1], path[1:], strict=True):
                width = 0.042 * self.height
                weight = segment(self.grid, self.rest[start], self.rest[end], width)
                self.parts.append((start, end, weight[..., None]))
        self.total = np.maximum(1e-30, np.sum([r[2] for r in self.parts], axis=0))
        self.box = np.asarray(self.body.getbbox())

    def displacement(self, pose, swing, tips):
        flow = np.zeros_like(self.grid)
        for start, end, weight in self.parts:
            src = self.rest[end] - self.rest[start]
            dst = pose[end] - pose[start]
            local = self.grid - self.rest[start]
            u = np.clip((local @ src) / max(np.dot(src, src), 1e-9), 0, 1)
            angle = relative_angle(src, dst)
            registered = rotate(local, angle) + pose[start]
            registered += u[..., None] * (dst - rotate(src, angle))
            flow += weight * (registered - self.grid)
        flow /= self.total
        head = self.rest["Head"]
        tilt = relative_angle(head - self.rest["Neck"], pose["Head"] - pose["Neck"])
        rigid = rotate(self.grid - head, tilt) + pose["Head"] - self.grid
        x, y = (self.grid - head).transpose(2, 0, 1) / self.height
        # Clamp the influence of the long locks to avoid pinching the waist.
        band = smooth((y + 0.04) / 0.25) * smooth((0.48 - y) / 0.12) * smooth((abs(x) - 0.05) / 0.1)
        mix = np.clip((x + 0.2) * 10, 0, 4)
        lock = np.stack([np.interp(mix, np.arange(5), v) for v in tips[:5].T], axis=-1)
        flow += band[..., None] * np.clip(swing * 0.6 + lock * 0.2, -0.026 * self.height, 0.026 * self.height)
        for i, row in enumerate(self.spec.get("tassels", [])):
            a, b = np.reshape(row, (2, 2))
            line = np.array([a, (a + b) / 2, b])
            moved = follow_chain(line, tips[5 + i] * 0.15 + swing)
            t = np.clip((self.grid - a) @ (b - a) / max(np.sum((b - a) ** 2), 1e-10), 0, 1)
            offset = np.stack([np.interp(t, [0, 0.5, 1], q) for q in (moved - line).T], axis=-1)
            flow += offset * segment(self.grid, a, b, 0.012 * self.height)[..., None]
        return rigid + (flow - rigid) * self.soft[..., None]

    def draw(self, actor, frame, scale, origin, size, blink, smile):
        pose, factor = actor.pose(frame, self.rest)
        swing = actor.lag[frame] * [factor, -factor]
        tips = actor.tips[frame][:, [0, 2]] * [factor, -factor]
        flow = self.displacement(pose, swing, tips)
        cells = inverse(flow, self.step, scale, origin, size, self.box)
        image = transform(act(self.body, self.spec, blink, smile), cells, size)
        eyes = transform(self.eyes, cells, size)
        order = sorted(self.sleeves, key=lambda side: -actor.joint("Hand." + side)[frame, 1])
        for side in order:
            patch = self.sleeves[side].place(chain(pose, side), scale, origin, size, swing * 0.55)
            if patch:
                layer, position = patch
                image.alpha_composite(layer, position)
                rect = (*position, position[0] + layer.width, position[1] + layer.height)
                if ImageChops.multiply(eyes.crop(rect), layer.getchannel("A")).getbbox():
                    raise ValueError(f"arm obscures protected eye at frame {frame}")
        return image, eyes


class Side:
    step = 8

    def __init__(self, image, spec):
        self.spec = spec
        self.body = image
        self.eyes = eye_mask(image.size, spec.get("eyes", []))
        self.top, self.bottom, self.pivot = bounds(image)
        self.height = self.bottom - self.top
        self.grid = lattice(image.size, self.step)
        self.soft = guard(self.grid, spec)

    def draw(self, actor, frame, scale, origin, size, blink, smile):
        h = self.height
        x, y = ((self.grid - [self.pivot, self.top]) / h).transpose(2, 0, 1)
        d = actor.joint("Hips")[frame] - actor.joint("Hips")[0]
        head = actor.joint("Head")[frame] - actor.joint("Head")[0] - d
        delta = np.array([d[1], -d[2]]) * h * 0.6
        rigid = delta + head[[1, 2]] * [h * 0.6, -h * 0.6]
        flow = delta * smooth((1 - y) / 0.42)[..., None] + (rigid - delta) * smooth((0.57 - y) / 0.43)[..., None]
        trail = smooth((x + 0.03) / 0.07) * smooth((y - 0.09) / 0.4) * smooth((0.74 - y) / 0.22)
        shift = np.mean(actor.tips[frame, :5], axis=0)[[0, 2]] * [0.13, -0.08] * h
        flow += np.clip(shift, -h * 0.065, h * 0.065) * trail[..., None]
        flow = rigid + (flow - rigid) * self.soft[..., None]
        cells = inverse(flow, self.step, scale, origin, size, np.asarray(self.body.getbbox()))
        return transform(act(self.body, self.spec, blink, smile), cells, size), transform(self.eyes, cells, size)
