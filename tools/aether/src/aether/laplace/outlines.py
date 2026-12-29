"""Warp independent RGBA/depth surfaces and reconstruct two zero level sets.

Distance is signed inside-positive Euclidean distance in pixels, with the
boundary halfway between adjacent samples. Keep a narrow exterior band so
subpixel shifts can transport the negative side of the silhouette too.
"""

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt

from .keyflow import Endpoint, between


def _distance(mask):
    if not mask.any() or mask.all():
        return np.full(mask.shape, 255 if mask.all() else 0, np.uint8)
    signed = distance_transform_edt(mask) - distance_transform_edt(~mask)
    signed -= 0.5 * np.sign(signed)
    return np.clip(np.rint(128 + 16 * signed), 0, 255).astype(np.uint8)


def _extend(rgb, mask):
    if not mask.any():
        return rgb
    indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return rgb[tuple(indices)]


def _pack(key, threshold):
    # Only the support and a two-pixel exterior band can splat. Keep a
    # further background pixel so the inner transform sees the same edge.
    rgba, z = key
    visible = z != 0
    rows = np.flatnonzero(visible.any(1))
    cols = np.flatnonzero(visible.any(0))
    if not len(rows):
        return np.zeros((*z.shape, 12), np.uint8), z
    region = np.s_[max(0, rows[0] - 3) : rows[-1] + 4, max(0, cols[0] - 3) : cols[-1] + 4]
    if z[region].shape == z.shape:
        return _region(rgba, z, threshold)
    packed = np.zeros((*z.shape, 12), np.uint8)
    depth = np.zeros_like(z)
    packed[region], depth[region] = _region(rgba[region], z[region], threshold)
    return packed, depth


def _region(rgba, z, threshold):
    rgb = rgba[:, :, :3]
    solid = (rgba[:, :, 3] >= 128) & (z > 0)
    ink = solid & (rgb @ np.array([299, 587, 114], np.int32) < threshold * 1000)
    packed = np.empty((*z.shape, 12), np.uint8)
    packed[:, :, :4] = rgba
    packed[:, :, 4] = _distance(solid)
    packed[:, :, 5] = _distance(ink)
    packed[:, :, 6:9] = _extend(rgb, ink)
    packed[:, :, 9:] = _extend(rgb, solid & ~ink)
    visible = z > 0
    if not visible.any() or visible.all():
        return packed, z
    depth = z.copy()
    dist, indices = distance_transform_edt(~visible, return_indices=True)
    edge = (~visible) & (dist <= 2.0)
    nearest = tuple(indices[:, edge])
    depth[edge] = z[nearest]
    packed[:, :, :3][edge] = rgb[nearest]
    return packed, depth


@njit(cache=True, fastmath=False)
def _restore(packed, depth, out, z):
    for y in range(z.shape[0]):
        for x in range(z.shape[1]):
            p = packed[y, x]
            # A single pixel of antialiasing, centred on the zero contour.
            coverage = min(1.0, max(0.0, (float(p[4]) - 120.0) / 16.0))
            # Leave genuinely translucent surfaces alone. Only sharpen the
            # transition near an opaque core.
            alpha = round(255 * coverage) if 104 <= p[4] <= 152 else p[3]
            if not depth[y, x]:
                alpha = 0
            out[y, x, 3] = alpha
            z[y, x] = depth[y, x] if alpha else 0
            ink = min(1.0, max(0.0, (float(p[5]) - 122.0) / 12.0))
            for c in range(3):
                if 104 <= p[5] <= 152:
                    value = ink * p[c + 6] + (1 - ink) * p[c + 9]
                    out[y, x, c] = round(value)
                else:
                    out[y, x, c] = p[c]


def _metric(anchors, focal):
    if focal[0] is None or focal[1] is None:
        return 300.0, 0.005
    # Keep XY and depth in comparable pixel units. The warped footprint
    # covers two source pixels. Samples of one slanted surface can differ
    # in depth by that footprint; never relax the ordering BETWEEN passes.
    scale = float(np.median(np.asarray(focal)[:, None] / anchors[[0, -1], :, 2]))
    return scale, min(0.025, max(0.005, 2.0 / scale))


def surface(first, last, anchors, limits, sharp, cutoff, *, focal=(None, None), endpoints=None):
    scale, tolerance = _metric(anchors, focal)
    if not sharp:
        yield from between(
            first, last, anchors, limits, np.zeros(4), depth_scale=scale, tolerance_m=tolerance, endpoints=endpoints
        )
        return
    out, z = (np.empty_like(a) for a in first)
    left, right = endpoints or (Endpoint(), Endpoint())
    if left.packed is None:
        left.packed = _pack(first, cutoff)
    right.packed = _pack(last, cutoff)
    for packed, depth in between(
        left.packed,
        right.packed,
        anchors,
        limits,
        np.zeros(12),
        depth_scale=scale,
        tolerance_m=tolerance,
        endpoints=(left, right),
    ):
        _restore(packed, depth, out, z)
        yield out, z


@njit(cache=True, fastmath=False)
def _over(colors, depths, plate, output, depth):
    # Three-way sorting network. Larger Z16 is nearer. Stable ties keep
    # the explicit back/body/front order. Use straight, not premultiplied, RGBA.
    for y in range(depth.shape[0]):
        for x in range(depth.shape[1]):
            i, j, k = 0, 1, 2
            if depths[i][y, x] > depths[j][y, x]:
                i, j = j, i
            if depths[j][y, x] > depths[k][y, x]:
                j, k = k, j
            if depths[i][y, x] > depths[j][y, x]:
                i, j = j, i
            depth[y, x] = 0
            for c in range(3):
                value = float(plate[y, x, c])
                for layer in (i, j, k):
                    z = depths[layer][y, x]
                    rgba = colors[layer][y, x]
                    if z and rgba[3]:
                        value += (float(rgba[c]) - value) * (float(rgba[3]) / 255)
                        depth[y, x] = z
                output[y, x, c] = round(value)


def composite(streams, plate, shape):
    background = np.broadcast_to(np.asarray(plate, dtype=np.float64), (*shape, 3))
    output = np.empty((*shape, 3), np.uint8)
    z = np.empty(shape, np.uint16)
    for layers in zip(*streams, strict=True):
        colors, depths = zip(*layers, strict=True)
        _over(colors, depths, background, output, z)
        yield output, z


def sharpened(first, last, anchors, limits, plate, cutoff, *, endpoints=None):
    """Single RGB/Z16 track. Recover the stationary plate wherever a key exposes it."""
    rgb, z = first
    end_rgb, end_z = last
    background = np.broadcast_to(np.asarray(plate), rgb.shape).copy()
    background[end_z == 0] = end_rgb[end_z == 0]
    background[z == 0] = rgb[z == 0]

    def opaque(image, depth):
        return np.dstack((image, (depth > 0).astype(np.uint8) * 255)), depth

    for rgba, depth in surface(opaque(*first), opaque(*last), anchors, limits, True, cutoff, endpoints=endpoints):
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255
        yield np.rint(alpha * rgba[:, :, :3] + (1 - alpha) * background).astype(np.uint8), depth
