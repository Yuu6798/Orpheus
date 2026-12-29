"""One-pass lookups on finite bone grids and posed attachment points.

One spatial permutation is built in the rest pose. Its boxes are refitted in
world space at every frame. They only select the nearest local transform:
contact is still measured against the signed grid, never against a box.
"""

import math

import numpy as np
from numba import njit
from scipy.spatial import KDTree


def support(vertices, joints, weights):
    return vertices, joints, weights, KDTree(vertices, leafsize=8).indices.astype(np.int64, copy=False)


@njit(cache=True, fastmath=False)
def _pose(vertices, joints, weights, pose):
    rotations = np.empty((len(vertices), 3, 3))
    shifts = np.empty((len(vertices), 3))
    for i in range(len(vertices)):
        for a in range(3):
            x = y = z = shift = 0.0
            for k in range(joints.shape[1]):
                w = weights[i, k]
                if w:
                    m = pose[joints[i, k], a]
                    x += w * m[0]
                    y += w * m[1]
                    z += w * m[2]
                    shift += w * m[3]
            rotations[i, a, 0] = x
            rotations[i, a, 1] = y
            rotations[i, a, 2] = z
            shifts[i, a] = shift
    return rotations, shifts


@njit(cache=True, fastmath=False)
def _boxes(points, order):
    # Heap order: root 1, children 2i and 2i+1. Keep at most eight
    # attachments per leaf. Balance does not depend on the pose.
    leaves = 1
    while 8 * leaves < len(order):
        leaves *= 2
    boxes = np.empty((2 * leaves, 2, 3))
    for j in range(leaves):
        start = j * len(order) // leaves
        stop = (j + 1) * len(order) // leaves
        for a in range(3):
            lo = hi = points[order[start], a]
            for k in range(start + 1, stop):
                v = points[order[k], a]
                lo = min(lo, v)
                hi = max(hi, v)
            boxes[leaves + j, 0, a] = lo
            boxes[leaves + j, 1, a] = hi
    for j in range(leaves - 1, 0, -1):
        for a in range(3):
            boxes[j, 0, a] = min(boxes[2 * j, 0, a], boxes[2 * j + 1, 0, a])
            boxes[j, 1, a] = max(boxes[2 * j, 1, a], boxes[2 * j + 1, 1, a])
    return boxes


@njit(cache=True, fastmath=False, inline="always")
def _lower(world, boxes, node):
    d = 0.0
    for a in range(3):
        delta = max(0.0, boxes[node, 0, a] - world[a], world[a] - boxes[node, 1, a])
        d += delta * delta
    return d


@njit(cache=True, fastmath=False)
def _closest(world, points, order, boxes, stack, bounds, seed):
    leaves = len(boxes) // 2
    best = seed
    distance = 0.0
    for a in range(3):
        delta = points[best, a] - world[a]
        distance += delta * delta
    stack[0] = 1
    bounds[0] = 0.0
    head = 1
    while head:
        head -= 1
        if bounds[head] > distance:
            continue
        node = stack[head]
        if node >= leaves:
            j = node - leaves
            for k in range(j * len(order) // leaves, (j + 1) * len(order) // leaves):
                index = order[k]
                d = 0.0
                for a in range(3):
                    delta = points[index, a] - world[a]
                    d += delta * delta
                if d < distance or (d == distance and index < best):
                    best, distance = index, d
        else:
            i, j = node * 2, node * 2 + 1
            a0 = _lower(world, boxes, i)
            a1 = _lower(world, boxes, j)
            if a0 > a1:
                i, j, a0, a1 = j, i, a1, a0
            if a1 <= distance:
                stack[head], bounds[head] = j, a1
                head += 1
            if a0 <= distance:
                stack[head], bounds[head] = i, a0
                head += 1
    return best


@njit(cache=True, fastmath=False, inline="always")
def _unit(x, y, z):
    size = math.sqrt(x * x + y * y + z * z)
    if size <= 1e-10:
        return 1.0, 0.0, 0.0
    return x / size, y / size, z / size


@njit(cache=True, fastmath=False)
def _accumulate(
    world,
    rotation,
    pivot,
    local,
    order,
    boxes,
    lo,
    hi,
    origin,
    pitch,
    field,
    gradient,
    clearance,
    join,
    dist,
    normals,
):
    # One stack slot per level is sufficient for any indexable array.
    stack = np.empty(64, np.int64)
    bounds = np.empty(64, np.float64)
    uvw = np.empty(3)
    corner = np.empty(3, np.int64)
    near = np.empty(3)
    grad = np.empty(3)
    support_id = 0
    band = clearance + join
    pad = (band + 4 * pitch) * 0.001
    for row in range(len(world)):
        point = world[row]
        if len(order):
            outside = False
            for a in range(3):
                if point[a] < lo[a] - pad or point[a] > hi[a] + pad:
                    outside = True
            if outside:
                continue
            support_id = _closest(point, pivot, order, boxes, stack, bounds, support_id)
        r = rotation[support_id]
        if len(order):
            for a in range(3):
                near[a] = point[a] - pivot[support_id, a]
        inside = True
        for a in range(3):
            if len(order):
                p = near[0] * r[0, a] + near[1] * r[1, a] + near[2] * r[2, a]
                pos = local[support_id, a] + p * 1000
            else:
                pos = point[a]
            value = (pos - origin[a]) / pitch
            if not (0 <= value <= field.shape[a] - 1):
                inside = False
                break
            corner[a] = min(math.floor(value), field.shape[a] - 2)
            uvw[a] = 1.0 - (value - corner[a])
        if not inside:
            continue
        d = 0.0
        for a in range(3):
            grad[a] = 0.0
        for i in range(2):
            u = uvw[0] if i == 0 else 1.0 - uvw[0]
            x = corner[0] + i
            for j in range(2):
                v = uvw[1] if j == 0 else 1.0 - uvw[1]
                y = corner[1] + j
                for k in range(2):
                    w = uvw[2] if k == 0 else 1.0 - uvw[2]
                    z = corner[2] + k
                    d += field[x, y, z] * u * v * w
                    for a in range(3):
                        grad[a] += gradient[x, y, z, a] * u * v * w
        old = dist[row]
        if d >= old and d - old >= join:
            continue
        if d <= band:
            gx, gy, gz = _unit(grad[0], grad[1], grad[2])
            for a in range(3):
                grad[a] = r[a, 0] * gx + r[a, 1] * gy + r[a, 2] * gz
            if len(order):
                grad[0], grad[1], grad[2] = _unit(grad[0], grad[1], grad[2])
        else:
            for a in range(3):
                grad[a] = 0.0
        if abs(old - d) < join:
            ratio = 0.5 + 0.5 * (d - old) / join
            d = d + ratio * (old - d) - join * ratio * (1.0 - ratio)
            for a in range(3):
                grad[a] = ratio * normals[row, a] + (1.0 - ratio) * grad[a]
            grad[0], grad[1], grad[2] = _unit(grad[0], grad[1], grad[2])
        elif d >= old:
            continue
        dist[row] = d
        for a in range(3):
            normals[row, a] = grad[a]


class Field:
    def __init__(self, bone, center, grid, bind, pose):
        self.grid = grid
        if bind is None:
            r = pose[bone, :3, :3]
            self.rotation = np.ascontiguousarray(r[None])
            self.pivot = (r @ center + pose[bone, :3, 3])[None]
            self.local = np.zeros((1, 3))
            self.order = np.empty(0, np.int64)
            self.boxes = np.empty((0, 2, 3))
            half = (np.asarray(grid.distance.shape) - 1) * grid.pitch / 2
            mid = self.pivot[0] + r @ (grid.origin + half) * 0.001
            extent = abs(r) @ half * 0.001
            self.lo, self.hi = mid - extent, mid + extent
        else:
            vertices, joints, weights, self.order = bind
            self.rotation, shift = _pose(vertices, joints, weights, pose)
            # Preserve the reference contraction order at exact contacts.
            self.pivot = np.einsum("nij,nj->ni", self.rotation, vertices) + shift
            self.local = (vertices - center) * 1000
            self.boxes = _boxes(self.pivot, self.order)
            self.lo, self.hi = self.boxes[1]


def distances(world, carriers, clearance, join):
    d = np.full(len(world), np.inf)
    n = np.zeros((len(world), 3))
    for c in carriers:
        g = c.grid
        # Rigid inverse transforms use the same matrix operation as _Field.
        # A reordered dot product can change the sign of a zero-depth panel.
        positions = world if len(c.order) else ((world - c.pivot[0]) @ c.rotation[0]) * 1000
        _accumulate(
            positions,
            c.rotation,
            c.pivot,
            c.local,
            c.order,
            c.boxes,
            c.lo,
            c.hi,
            g.origin,
            g.pitch,
            g.distance,
            g.gradient,
            clearance,
            join,
            d,
            n,
        )
    return d, n
