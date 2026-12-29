"""Bidirectional sparse-key interpolation. Coordinates are pixel centres and camera-space metres.

Bind the four closest anchors once per endpoint. Tiles share the same image coordinates and Z
buffers, including across tile boundaries. All scratch storage belongs to a single interval.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

TILE = 64


@njit(cache=True, fastmath=False)
def _bind(z, points, cell, starts, order, far, unit, depth_scale, ids, weights, best):
    h, w = z.shape
    rows, cols = starts.shape[0], starts.shape[1] - 1
    for top in range(0, h, TILE):
        for left in range(0, w, TILE):
            for y in range(top, min(top + TILE, h)):
                for x in range(left, min(left + TILE, w)):
                    if not z[y, x]:
                        continue
                    px, py, depth = x + 0.5, y + 0.5, far - unit * z[y, x]
                    cy, cx = y // cell, x // cell
                    rx, ry = px - cx * cell, py - cy * cell
                    edge = min(rx, cell - rx, ry, cell - ry)
                    best[:] = math.inf
                    for ring in range(max(rows, cols)):
                        for j in range(max(0, cy - ring), min(rows, cy + ring + 1)):
                            for i in range(max(0, cx - ring), min(cols, cx + ring + 1)):
                                if max(abs(cy - j), abs(cx - i)) != ring:
                                    continue
                                start, end = starts[j, i], starts[j, i + 1]
                                if start == end:
                                    continue
                                # Only the near sides bound off-screen anchors in the
                                # outer bins. Tiny bins cost less to scan than to cull.
                                if end - start > 6:
                                    bx = max(i * cell - px, px - (i + 1) * cell, 0.0)
                                    by = max(j * cell - py, py - (j + 1) * cell, 0.0)
                                    if bx * bx + by * by >= best[3]:
                                        continue
                                for n in range(start, end):
                                    k = order[n]
                                    dx, dy = points[k, 0] - px, points[k, 1] - py
                                    dz = (points[k, 2] - depth) * depth_scale
                                    score = dx * dx + dy * dy + dz * dz
                                    if score >= best[3]:
                                        continue
                                    slot = 3
                                    while slot > 0 and score < best[slot - 1]:
                                        best[slot] = best[slot - 1]
                                        ids[y, x, slot] = ids[y, x, slot - 1]
                                        slot -= 1
                                    best[slot] = score
                                    ids[y, x, slot] = k
                        # No point outside this ring can improve the fourth distance.
                        if best[min(3, len(points) - 1)] <= (ring * cell + edge) ** 2:
                            break
                    total = 0.0
                    for i in range(4):
                        v = 1.0 / (1.0 + best[i])
                        weights[y, x, i] = v
                        total += v
                    for i in range(4):
                        weights[y, x, i] /= total


def bind(z, points, far, unit, depth_scale):
    height, width = z.shape
    cell = max(16, int(math.sqrt(height * width / len(points)) * 2))
    cols = (width + cell - 1) // cell
    rows = (height + cell - 1) // cell
    cells = np.clip(points[:, :2] // cell, 0, [cols - 1, rows - 1]).astype(np.int64)
    index = cells[:, 1] * cols + cells[:, 0]
    order = np.argsort(index, kind="stable")
    starts = np.searchsorted(index[order], np.arange(rows)[:, None] * cols + np.arange(cols + 1))
    ids = np.zeros((height, width, 4), np.int32)
    weights = np.zeros(ids.shape, np.float64)
    _bind(z, points, cell, starts, order, far, unit, depth_scale, ids, weights, np.empty(4))
    return ids, weights


@njit(cache=True, fastmath=False)
def _warp(rgb, z, ids, weights, delta, unit, tolerance, out):
    # Splat to four neighbours. A larger Z16 value is nearer. The strongest surface wins,
    # while samples within a small metric tolerance share subpixel coverage.
    h, w = z.shape
    out.fill(0.0)
    for top in range(0, h, TILE):
        for left in range(0, w, TILE):
            for y in range(top, min(top + TILE, h)):
                for x in range(left, min(left + TILE, w)):
                    if z[y, x] == 0:
                        continue
                    u, v, d = float(x), float(y), float(z[y, x])
                    for k in range(4):
                        n, a = ids[y, x, k], weights[y, x, k]
                        u += delta[n, 0] * a
                        v += delta[n, 1] * a
                        d -= delta[n, 2] * a / unit
                    if d < 0.5 or u <= -1 or u >= w or v <= -1 or v >= h:
                        continue
                    front = min(65535, round(d))
                    i, j = math.floor(u), math.floor(v)
                    for yy in range(max(0, j), min(j + 2, h)):
                        for xx in range(max(0, i), min(i + 2, w)):
                            coverage = (1.0 - abs(u - xx)) * (1.0 - abs(v - yy))
                            if coverage < 1e-6:
                                continue
                            old = out[yy, xx, 0]
                            if front < old - tolerance:
                                continue
                            if front > old + tolerance:
                                for c in range(1, out.shape[2]):
                                    out[yy, xx, c] = 0.0
                            out[yy, xx, 0] = max(front, old)
                            out[yy, xx, 1] += coverage
                            for c in range(rgb.shape[2]):
                                out[yy, xx, 2 + c] += rgb[y, x, c] * coverage


@njit(cache=True, fastmath=False)
def _resolve(a, b, t, tolerance, source, target, z0, z1, plate, rgb, z):
    h, w = z.shape
    for top in range(0, h, TILE):
        for left in range(0, w, TILE):
            for y in range(top, min(top + TILE, h)):
                for x in range(left, min(left + TILE, w)):
                    za, zb = a[y, x, 0], b[y, x, 0]
                    z[y, x] = max(za, zb)
                    if not (za or zb):
                        # A plate visible at either key beats the displaced silhouette.
                        for c in range(rgb.shape[2]):
                            if not z0[y, x] and not z1[y, x]:
                                v = (1 - t) * source[y, x, c] + t * target[y, x, c]
                            elif not z0[y, x]:
                                v = source[y, x, c]
                            elif not z1[y, x]:
                                v = target[y, x, c]
                            else:
                                v = plate[c]
                            rgb[y, x, c] = round(v)
                        continue
                    aa, bb = a[y, x, 1], b[y, x, 1]
                    wa = (1 - t) * min(1.0, aa) if za >= zb - tolerance else 0.0
                    wb = t * min(1.0, bb) if zb >= za - tolerance else 0.0
                    sa = wa / aa if aa else 0.0
                    sb = wb / bb if bb else 0.0
                    for c in range(rgb.shape[2]):
                        v = (sa * a[y, x, c + 2] + sb * b[y, x, c + 2]) / (wa + wb)
                        rgb[y, x, c] = min(255, max(0, round(v)))


@njit(cache=True, fastmath=False)
def _holes(rgb, z, tolerance, filled):
    # A one-pixel crack needs consistent opposing neighbours in two dimensions.
    # Read the unmodified depth map throughout, so a fill can never propagate.
    h, w = z.shape
    filled[:] = z
    for top in range(1, h - 1, TILE):
        for left in range(1, w - 1, TILE):
            for y in range(top, min(top + TILE, h - 1)):
                for x in range(left, min(left + TILE, w - 1)):
                    if z[y, x]:
                        continue
                    lo = min(z[y - 1, x], z[y + 1, x], z[y, x - 1], z[y, x + 1])
                    hi = max(z[y - 1, x], z[y + 1, x], z[y, x - 1], z[y, x + 1])
                    if not lo or hi - lo > tolerance:
                        continue
                    filled[y, x] = (lo + hi) // 2
                    for c in range(rgb.shape[2]):
                        rgb[y, x, c] = (
                            rgb[y - 1, x, c] + rgb[y + 1, x, c] + rgb[y, x - 1, c] + rgb[y, x + 1, c] + 2
                        ) // 4


@dataclass
class Endpoint:
    """Scratch for exactly one key and one layer, local to an interval batch."""

    packed: tuple | None = None
    binding: tuple | None = None
    scale: float | None = None

    def field(self, z, points, far, unit, scale):
        # Focal length and the opposite endpoint affect the depth metric.
        if self.binding is None or self.scale != scale:
            self.binding = bind(z, points, far, unit, scale)
            self.scale = scale
        return self.binding


def between(first, last, anchors, limits, plate, *, depth_scale=300.0, tolerance_m=0.005, endpoints=None):
    """Yield borrowed RGB and Z16 buffers for the open interval. Consume before advancing."""
    near, far = limits
    unit = (far - near) / 65535
    tolerance = tolerance_m / unit
    left, right = endpoints or (Endpoint(), Endpoint())
    bindings = (
        left.field(first[1], anchors[0], far, unit, depth_scale),
        right.field(last[1], anchors[-1], far, unit, depth_scale),
    )
    rgb, z = (np.empty_like(v) for v in first)
    filled = np.empty_like(z)
    delta = np.empty_like(anchors[0])
    buffers = [np.empty((*z.shape, rgb.shape[2] + 2), np.float32) for _ in range(2)]
    for f in range(1, len(anchors) - 1):
        for i, key in enumerate((first, last)):
            np.subtract(anchors[f], anchors[0 if i == 0 else -1], out=delta)
            _warp(*key, *bindings[i], delta, unit, tolerance, buffers[i])
        _resolve(*buffers, f / (len(anchors) - 1), tolerance, first[0], last[0], first[1], last[1], plate, rgb, z)
        _holes(rgb, z, tolerance, filled)
        yield rgb, filled
