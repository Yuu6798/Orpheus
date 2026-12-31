"""Small, bone-local spheres for convex tips that vanish in a sampled distance field."""

from dataclasses import dataclass

import numpy as np

from ..preflight_data import number


def parse(items):
    if not isinstance(items, list):
        raise ValueError("tip_spheres must be a list")
    result = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"center_mm", "radius_mm"}:
            raise ValueError("tip_spheres need center_mm and radius_mm")
        center = item["center_mm"]
        if not isinstance(center, list) or len(center) != 3:
            raise ValueError("tip_spheres need three center_mm coordinates")
        xyz = [number(x, "center_mm", -np.finfo(float).max) for x in center]
        radius = number(item["radius_mm"], "radius_mm")
        if radius <= 0:
            raise ValueError("radius_mm must be positive")
        result.append((np.asarray(xyz) * 0.001, radius))
    return result


@dataclass(frozen=True)
class Sphere:
    center: np.ndarray  # metres in the current pose
    radius: float  # millimetres, like the sampled distances
    axis: np.ndarray  # deterministic fallback at the centre


def placed(specs, rest, matrix):
    rotation = matrix[:3, :3]
    for offset, radius in specs:
        center = rotation @ (rest + offset) + matrix[:3, 3]
        length = np.linalg.norm(offset)
        axis = rotation @ (offset / length) if length else rotation[:, 2]
        yield Sphere(center, radius, axis)


def guarded(sample, spheres):
    """Hard union after smoothing the body fields. Do not widen the joint blend."""

    def query(world, fields, clearance, join):
        d, n = sample(world, fields, clearance, join)
        for sphere in spheres:
            delta = world - sphere.center
            length = np.linalg.norm(delta, axis=1)
            depth = 1000 * length - sphere.radius
            hit = (depth < d) & (depth <= clearance + join)
            if hit.any():
                d[hit] = depth[hit]
                n[hit] = sphere.axis
                regular = hit & (length > 1e-14)
                n[regular] = delta[regular] / length[regular, None]
        return d, n

    return query


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def closest(triangles, sphere):
    """Closest point on each triangle, including edges and collapsed triangles."""
    a, b, c = triangles.transpose(1, 0, 2) - sphere.center
    normal = np.cross(b - a, c - a)
    area2 = _dot(normal, normal)
    interior = area2 > 0
    nearest = a.copy()
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        interior &= _dot(np.cross(start, end), normal) >= 0
        length2 = _dot(edge, edge)
        t = np.divide(-_dot(start, edge), length2, out=np.zeros_like(length2), where=length2 > 0)
        point = start + np.clip(t, 0, 1)[:, None] * edge
        take = _dot(point, point) < _dot(nearest, nearest)
        nearest[take] = point[take]
    face = normal[interior]
    nearest[interior] = face * (_dot(face, a[interior]) / area2[interior])[:, None]
    length = np.linalg.norm(nearest, axis=1)
    direction = np.broadcast_to(sphere.axis, nearest.shape).copy()
    # At a coplanar hit choose the face normal pointing away from the bone.
    flat = (length <= 1e-14) & (area2 > 0)
    direction[flat] = normal[flat] / np.sqrt(area2[flat, None])
    direction[flat & ((direction @ sphere.axis) < 0)] *= -1
    regular = length > 1e-14
    direction[regular] = nearest[regular] / length[regular, None]
    return length * 1000 - sphere.radius, direction


def intersections(vertices, faces, spheres, clearance):
    """A small tip can pass between every vertex, centroid and edge midpoint."""
    # Most hair groups remain entirely below a horn. Skip gathering all their faces.
    low, high = vertices.min(0), vertices.max(0)
    nearby = []
    for sphere in spheres:
        pad = (sphere.radius + clearance) * 0.001
        if np.all(low <= sphere.center + pad) and np.all(high >= sphere.center - pad):
            nearby.append((sphere, pad))
    if not nearby:
        return
    tri = vertices[faces]
    lo, hi = tri.min(1), tri.max(1)
    for sphere, pad in nearby:
        near = np.flatnonzero(((lo <= sphere.center + pad) & (hi >= sphere.center - pad)).all(1))
        if len(near):
            d, n = closest(tri[near], sphere)
            hit = d < clearance - 1e-5
            if hit.any():
                yield faces[near[hit]], d[hit], n[hit]


def _translate(vertices, hits, clearance):
    """Translate each face as a unit and average the votes at shared vertices."""
    correction = np.zeros_like(vertices)
    counts = np.zeros(len(vertices), dtype=int)
    for hot, distances, normals in hits:
        shift = normals * ((clearance - distances) * 0.001)[:, None]
        np.add.at(correction, hot, shift[:, None, :])
        np.add.at(counts, hot, 1)
    moved = counts > 0
    vertices[moved] += correction[moved] / counts[moved, None]


def _outward(tri, sphere, distance, normal):
    """Don't separate a pierced face toward the base of the tip.

    Choose the plane normal facing away from the bone. Its signed distance
    can be negative: the sphere centre may already be on the outside of the
    plane. For grazing contacts and collapsed faces keep the closest point.
    """
    back = np.flatnonzero((distance < 0) & ((normal @ sphere.axis) < 0))
    if not len(back):
        return
    a, b, c = tri[back].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    side = np.sign(face @ sphere.axis)
    length = np.linalg.norm(face, axis=1)
    use = (length > 1e-14) & (side != 0)
    n = face[use] * (side[use] / length[use])[:, None]
    normal[back[use]] = n
    distance[back[use]] = _dot(n, a[use] - sphere.center) * 1000 - sphere.radius


def prepare(vertices, hits, spheres, clearance, query):
    """Move only faces touching a tip before the ordinary per-vertex solve.

    Separating the corners first can wrap an oblique triangle around the
    shaft. At each step take the deepest of the exact sphere contacts and
    the carrier distances at the corners, edge midpoints and centroid.
    """
    if not hits:
        return vertices
    hot = np.unique(np.concatenate([f for f, _, _ in hits]), axis=0)
    ids, local = np.unique(hot, return_inverse=True)
    local = local.reshape(-1, 3)
    points = vertices[ids]
    weights = np.vstack((np.eye(3), (1 - np.eye(3)) / 2, np.full(3, 1 / 3)))
    first = np.arange(len(local)) * len(weights)
    for iteration in range(6):
        tri = points[local]
        d, n = query((weights @ tri).reshape(-1, 3))
        nearest = first + d.reshape(-1, len(weights)).argmin(1)
        depth, direction = d[nearest], n[nearest]
        for sphere in spheres:
            distance, normal = closest(tri, sphere)
            if iteration == 0:
                _outward(tri, sphere, distance, normal)
            use = distance < depth
            depth[use], direction[use] = distance[use], normal[use]
        active = depth < clearance - 1e-5
        if not active.any():
            break
        _translate(points, [(local[active], depth[active], direction[active])], clearance)
    result = vertices.copy()
    result[ids] = points
    return result


def clear_panels(vertices, faces, spheres, clearance):
    """Finish with exact sphere tests after the carrier solve."""
    for _ in range(5):
        hits = list(intersections(vertices, faces, spheres, clearance))
        if not hits:
            return 0.0
        _translate(vertices, hits, clearance)
    return max(
        (float(-d.min(initial=0)) for _, d, _ in intersections(vertices, faces, spheres, clearance)), default=0.0
    )
