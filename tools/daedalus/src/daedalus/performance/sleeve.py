"""Preserve transverse sleeve width, even with a tightly folded elbow."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..inbetween.warp import Surface, blank, meshgrid, resolve
from .acting import smooth


def arc(control):
    """Integrate tangent angle along the centreline, pinning the three joints."""
    v = np.diff(control, axis=0)
    lengths = np.linalg.norm(v, axis=1)
    if np.min(lengths) < 1e-5:
        raise ValueError("coincident arm joints")
    knots = np.array([0.0, lengths[0], lengths.sum()])
    a, b = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    s = np.unique(np.r_[np.linspace(0, knots[-1], 257), knots[1]])
    width = 0.24 * lengths.min()
    angle = a + (b - a) * smooth(0.5 + (s - knots[1]) / (2 * width))
    tangent = np.column_stack((np.cos(angle), np.sin(angle)))
    path = np.vstack(
        (np.zeros((1, 2)), np.cumsum((tangent[:-1] + tangent[1:]) * (np.diff(s)[:, None] * 0.5), axis=0))
    )
    for i in (0, 1):
        error = np.asarray(control)[:, i] - np.interp(knots, s, path[:, i])
        path[:, i] += np.interp(s, knots, error)
    return knots, s, path, tangent


def bend(control, position, normal):
    knots, s, path, tangent = arc(control)
    length = np.interp(position, [0, 1, 2], knots)
    centre = np.stack([np.interp(length, s, col) for col in path.T], axis=-1)
    direction = np.stack([np.interp(length, s, col) for col in tangent.T], axis=-1)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    shift = np.minimum(position, 0) * knots[1] + np.maximum(0, position - 2) * (knots[2] - knots[1])
    return centre + shift[..., None] * direction + normal[..., None] * direction[..., ::-1] * [-1, 1]


def chain(joints, side):
    return np.array([joints[f"{name}.{side}"] for name in ("UpperArm", "Forearm", "Hand")], float)


@dataclass
class Sleeve:
    surface: Surface
    position: np.ndarray
    normal: np.ndarray
    weight: np.ndarray
    length: float

    @classmethod
    def bind(cls, image, control, step=4):
        bounds = image.getbbox()
        if bounds is None:
            raise ValueError("empty arm layer")
        ink = np.asarray(image.crop(bounds)).astype(np.float32)
        ink[..., :3] *= ink[..., 3:] / 255
        local, faces = meshgrid(ink[..., 3] > 0, step)
        offset = np.asarray(bounds[:2])
        points = local + offset
        axis = control[2] - control[0]
        size = np.linalg.norm(axis)
        if size < 1e-5:
            raise ValueError("expected extended reference arms")
        axis /= size
        along = (points - control[0]) @ axis
        elbow = (control[1] - control[0]) @ axis
        if not 0 < elbow < size:
            raise ValueError("expected an A-pose")
        position = np.where(along < elbow, along / elbow, 1 + (along - elbow) / (size - elbow))
        width = (points - control[0]) @ (axis[::-1] * [-1, 1])
        weight = np.sin(np.pi * np.clip(position / 1.83, 0, 1)) ** 2
        rank = 0.2 * np.clip(position / 2, 0, 1)
        return cls(Surface(points, faces, rank, ink, offset), position, width, weight, float(size))

    def place(self, joints, scale, origin, size, lag):
        bent = bend(joints, self.position, self.normal)
        reach = abs(joints[2, 0] - joints[0, 0]) / self.length
        drag = np.clip(lag, -0.06 * self.length, 0.06 * self.length)
        bent += self.weight[:, None] * (drag + [0, self.length * 0.032 * min(1, reach)])
        target = bent * scale + origin
        lo = np.maximum(0, np.floor(target.min(0)).astype(int))
        hi = np.minimum(size, np.ceil(target.max(0)).astype(int))
        if min(hi - lo) <= 0:
            return None
        output, depth = blank(hi - lo)
        self.surface.draw(target - lo, output, depth)
        return Image.fromarray(resolve(output)), tuple(lo)
