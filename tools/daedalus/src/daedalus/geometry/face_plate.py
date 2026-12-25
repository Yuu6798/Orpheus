"""Contour-clipped shallow plates, including concave shapes and transparent holes."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import PartMesh, area_vectors, grid


def plate(
    name,
    coords,
    table,
    layer,
    box,
    *,
    lift_px=0.6,
    dome_px=0.4,
    line=0.0,
    resolution=40,
    mirror_x=False,
    uv_layout="shape",
):
    """Triangulate the subpixel zero set on a resampled lattice. Positive forward is toward the viewer.

    resolution counts the cells along the longer side. Where they cut a stroke it doubles, up to the layer's own pixels.
    """
    x0, r0, x1, r1 = box
    if not (x1 > x0 and r1 > r0 and 4 <= resolution <= 256):
        raise ValueError("invalid plate box or resolution")
    if uv_layout not in ("shape", "box"):
        raise ValueError("expected shape or box plate UV layout")
    finest = max(layer.sdf.shape)
    while True:
        part, whole = _plate(
            name, coords, table, layer, box, lift_px, dome_px, line, resolution, mirror_x, uv_layout
        )
        # Smoothing thins a stroke of two pixels to about half, so the finest lattice may hold less
        if whole > (0.4 if resolution == finest else 0.8):
            return part
        if resolution == finest:
            raise ValueError(f"{name}: a stroke is no wider than a pixel, use a larger picture of the layer")
        resolution = min(2 * resolution, finest)


def _whole(uv, faces, layer):
    """How much of a stroke its largest piece still holds, for the worst stroke of the layer.

    Specks under a fiftieth of the largest stroke do not count.
    """
    h, w = layer.sdf.shape
    drawn = layer.sdf < 0
    stroke, count = ndimage.label(drawn, np.ones((3, 3)))
    size = np.bincount(stroke.ravel(), minlength=count + 1)[1:]
    links = coo_matrix((np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())), (len(uv),) * 2)
    pieces, piece = connected_components(links, directed=False)
    a, b, c = (uv * [w, h])[faces].transpose(1, 0, 2)
    (bx, by), (cx, cy) = (b - a).T, (c - a).T
    col, row = np.clip(((a + b + c) / 3).astype(int), 0, [w - 1, h - 1]).T
    near = ndimage.distance_transform_edt(~drawn, return_distances=False, return_indices=True)
    owner = stroke[tuple(near)][row, col] - 1
    pairs, which = np.unique(owner * pieces + piece[faces[:, 0]], return_inverse=True)
    held = np.zeros(count)
    np.maximum.at(held, pairs // pieces, np.bincount(which, abs(bx * cy - by * cx) / 2))
    return (held / size)[size > 0.02 * size.max()].min()


def _plate(name, coords, table, layer, box, lift_px, dome_px, line, resolution, mirror_x, uv_layout):
    x0, r0, x1, r1 = box
    h, w = layer.sdf.shape
    ny, nx = np.maximum(4, np.ceil(resolution * np.array([h, w]) / max(h, w)).astype(int))
    yy, xx = np.meshgrid(np.linspace(-1, h, ny + 2), np.linspace(-1, w, nx + 2), indexing="ij")
    sdf = ndimage.gaussian_filter(np.pad(layer.sdf, 1, constant_values=1), 0.65)
    field = ndimage.map_coordinates(sdf, [yy + 1, xx + 1], order=1).ravel()
    xy = np.stack((xx + 0.5, yy + 0.5), -1).reshape(-1, 2) / [w, h]
    vertices, triangles, distances, cache = [], [], [], {}
    # Two edge crossings at the same grid corner can collapse when exported to
    # float32. Snap to a shared node before triangulation to avoid a crack.
    span = max(abs(x0), abs(x1), abs(coords.floor_row - r0), abs(coords.floor_row - r1))
    cell = min((x1 - x0) / (nx + 1), (r1 - r0) / (ny + 1))
    snap = min(0.05, 4 * np.finfo(np.float32).eps * span / cell)

    def node(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            t = 0 if a == b else field[a] / (field[a] - field[b])
            if a != b and min(t, 1 - t) <= snap:
                corner = a if t < 0.5 else b
                index = node(corner, corner)
                distances[index] = 0.0
                cache[key] = index
                return index
            cache[key] = len(vertices)
            vertices.append(xy[a] + (xy[b] - xy[a]) * t)
            distances.append(-field[a] if a == b else 0.0)
        return cache[key]

    faces = grid(*xx.shape)
    for tri in faces[np.any(field[faces] < 0, axis=1)]:
        poly = []
        for a, b in zip(tri, (tri[1], tri[2], tri[0]), strict=True):
            if field[a] < 0:
                poly.append(node(a, a))
            if (field[a] < 0) != (field[b] < 0):
                poly.append(node(a, b))
        poly = list(dict.fromkeys(poly))
        for k in range(1, len(poly) - 1):
            triangles.append([poly[0], poly[k], poly[k + 1]])
    if not triangles:
        return None, 0.0
    uv = np.array(vertices)
    faces = np.asarray(triangles)
    if mirror_x:
        faces = faces[:, ::-1]
    x = x0 + (1 - uv[:, 0] if mirror_x else uv[:, 0]) * (x1 - x0)
    row = r0 + uv[:, 1] * (r1 - r0)
    distance = np.asarray(distances) / max(max(distances), 1e-12)
    forward = table.surface(x, row) + lift_px + dome_px * distance * (2 - distance)
    points = coords.to_xyz(x, forward, row)
    projected = area_vectors(points.astype(np.float32), faces)[:, 1]
    faces = faces[projected < -1e-15]
    if not len(faces):
        raise ValueError("plate too small for float32 positions")
    used, indices = np.unique(faces, return_inverse=True)
    uv, faces = uv[used], indices.reshape(-1, 3)
    whole = _whole(uv, faces, layer)
    if uv_layout == "shape":
        uv = (uv - uv.min(0)) / np.ptp(uv, axis=0)
    uv[:, 1] = 1 - uv[:, 1]
    return PartMesh(name, points[used], faces, uv.clip(0, 1), line * np.clip(distance[used] * 6, 0, 1)), whole
