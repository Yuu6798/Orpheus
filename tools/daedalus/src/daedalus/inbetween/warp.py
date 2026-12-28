"""Subpixel backwards lookup on a moving drawing grid, without a native extension."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..render import fragments


def edge_guided_smooth(guide, flow, confidence, *, scales=(1, 2, 4, 8, 4, 2, 1)):
    """Extend confident vectors without leaking across the guide's contours."""
    guide = np.asarray(guide, float) / 255
    values, strength = np.asarray(flow, float), np.asarray(confidence, float)
    for radius in scales:
        total = strength.copy()
        weighted = values * total[..., None]
        for axis in (0, 1):
            for step in (-radius, radius):
                other = np.roll(guide, step, axis)
                w = np.roll(strength, step, axis) * np.exp(-30 * np.sum((guide - other) ** 2, axis=-1))
                w.swapaxes(0, axis)[slice(0, step) if step > 0 else slice(step, None)] = 0
                weighted += w[..., None] * np.roll(values, step, axis)
                total += w
        estimate = weighted / np.maximum(total[..., None], 1e-12)
        values = values * confidence[..., None] + estimate * (1 - confidence[..., None])
        strength = np.maximum(strength, np.minimum(1, 0.5 * total))
    return values


def sample(image, points):
    """Premultiplied bilinear samples at pixel-centre coordinates, transparent outside."""
    xy = points[:, ::-1].T - 0.5
    return np.column_stack(
        [
            ndimage.map_coordinates(layer, xy, output=float, order=1, mode="grid-constant")
            for layer in np.moveaxis(image, -1, 0)
        ]
    )


def resolve(image):
    straight = image.copy()
    straight[..., :3] *= 255 / np.maximum(straight[..., 3:], 1e-12)
    return np.clip(np.rint(straight), 0, 255).astype(np.uint8)


def mix(left, right, fraction):
    # Shorten a dissolve where the two directions disagree on an occlusion.
    contrast = np.max(abs(left - right), axis=-1, keepdims=True) / 255
    t = np.clip(0.5 + (fraction - 0.5) * (1 + contrast), 0, 1)
    t = t * t * (3 - 2 * t)
    return left + (right - left) * t


def meshgrid(mask, step=4):
    """Allocate only cells near ink. Transparent off-sheet cells use no atlas space."""
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise ValueError("empty drawing")
    x = np.arange(cols.min() - step, cols.max() + step + 1, step)
    y = np.arange(rows.min() - step, rows.max() + step + 1, step)
    points = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2).astype(float) + 0.5
    first = np.arange(len(points)).reshape(len(y), len(x))[:-1, :-1].ravel()
    # Keep both triangles even when a one-pixel strand misses all four corners.
    occupied = np.zeros((len(y) - 1, len(x) - 1), bool)
    occupied[(rows - y[0]) // step, (cols - x[0]) // step] = True
    cells = first[ndimage.binary_dilation(occupied, np.ones((3, 3))).ravel()]
    faces = cells[:, None, None] + np.array([[0, 1, len(x) + 1], [0, len(x) + 1, len(x)]])
    keep, remap = np.unique(faces.reshape(-1), return_inverse=True)
    return points[keep], remap.reshape(-1, 3)


@dataclass
class Surface:
    points: np.ndarray
    faces: np.ndarray
    priority: np.ndarray
    pixels: np.ndarray
    origin: np.ndarray

    def draw(self, target, output, best):
        """Clip at the destination only. Stable first-triangle wins at equal weight."""
        height, width = output.shape[:2]
        a, b, c = target[self.faces].transpose(1, 0, 2)
        dx, dy = (b - a).T
        ex, ey = (c - a).T
        penalty = (dx * ey - dy * ex < 0) * 0.5
        out = output.reshape(-1, 4)
        z = best.reshape(-1)
        for flat, idx, weights in fragments(target, self.faces, width, height):
            if not len(flat):
                continue
            tri = self.faces[idx]
            coords = np.einsum("ij,ijk->ik", weights, self.points[tri])
            rgba = sample(self.pixels, coords - self.origin)
            score = rgba[:, 3] / 255 + np.einsum("ij,ij->i", weights, self.priority[tri]) - penalty[idx]
            keep = (rgba[:, 3] > 0) & (score > z[flat])
            px, score = flat[keep], score[keep]
            np.maximum.at(z, px, score)
            winners = np.flatnonzero(z[px] == score)
            # Shared edges and folds may hit the same pixel multiple times.
            first = winners[np.unique(px[winners], return_index=True)[1]]
            out[px[first]] = rgba[keep][first]


def blank(size):
    w, h = size
    return np.zeros((h, w, 4), np.float32), np.full((h, w), -np.inf)
