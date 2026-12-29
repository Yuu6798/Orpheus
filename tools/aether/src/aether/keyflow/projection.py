"""Perspective motion of a sparse, part-stratified bind-space grid, in camera pixels."""

import numpy as np


def stratified(vertices, part, spacing=0.006):
    """Choose the first vertex of each occupied voxel within each surface."""
    vertices = np.asarray(vertices, np.float64)
    part = np.asarray(part)
    if (
        vertices.ndim != 2
        or not len(vertices)
        or vertices.shape[1] != 3
        or part.shape != (len(vertices),)
        or part.dtype.kind not in "iu"
        or not np.isfinite(vertices).all()
        or np.min(part) < 0
        or not np.isfinite(spacing)
        or spacing <= 0
    ):
        raise ValueError("invalid bind-space grid")
    # An offset shared across all parts fixes the lattice independently of the mesh extent.
    xyz = np.rint((vertices + 2.0) / spacing)
    if not np.isfinite(xyz).all() or np.max(np.abs(xyz)) > 2**51:
        raise ValueError("unrepresentable grid coordinates")
    x, y, z = xyz.T
    order = np.lexsort((z, y, x, part))
    changed = (part[order[1:]] != part[order[:-1]]) | (xyz[order[1:]] != xyz[order[:-1]]).any(axis=1)
    return order[np.r_[True, changed]]


def marker_frame(vertices, joints, weights, levels, matrices, camera, point_indices=None, offsets=None):
    """Map affine skinning, then sparse world offsets, through a pinhole camera."""
    eye, axes, focal, principal = camera
    eye, axes, principal = (np.asarray(v, dtype=float) for v in (eye, axes, principal))
    if (
        eye.shape != (3,)
        or axes.shape != (3, 3)
        or principal.shape != (2,)
        or not np.isfinite(eye).all()
        or not np.isfinite(axes).all()
        or not np.isfinite(principal).all()
        or not np.isfinite(focal)
        or focal <= 0
        or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-5, rtol=0)
    ):
        raise ValueError("expected a pinhole camera with orthonormal axes")
    vertices, joints, weights, matrices = (np.asarray(v) for v in (vertices, joints, weights, matrices))
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or vertices.dtype.kind != "f"
        or matrices.ndim != 3
        or matrices.shape[1:] != (4, 4)
        or matrices.dtype.kind != "f"
        or not np.isfinite(matrices).all()
        or weights.shape != joints.shape
        or joints.ndim != 2
        or not joints.size
        or len(joints) != len(vertices)
        or joints.dtype.kind not in "iu"
        or joints.min() < 0
        or joints.max() >= len(matrices)
        or weights.dtype.kind not in "iu"
        or type(levels) is not int
        or not 0 < levels <= 65535
        or weights.min() < 0
        or weights.max() > levels
        or np.any(weights.sum(1) != levels)
    ):
        raise ValueError("invalid bound markers or matrices")
    if (point_indices is None) != (offsets is None):
        raise ValueError("supply markers and offsets together")
    if point_indices is not None:
        point_indices, offsets = np.asarray(point_indices), np.asarray(offsets)
        if (
            point_indices.ndim != 1
            or point_indices.dtype.kind not in "iu"
            or len(point_indices) != len(np.unique(point_indices))
            or (point_indices.size and (point_indices.min() < 0 or point_indices.max() >= len(vertices)))
            or offsets.shape != (len(point_indices), 3)
            or offsets.dtype.kind != "f"
        ):
            raise ValueError("invalid corrective offsets")
    world = np.zeros_like(vertices, dtype=np.float64)
    x, y, z = vertices.T
    for idx, weight in zip(joints.T, weights.T, strict=True):
        sample = matrices[idx, :3, :4]
        for i in range(3):
            a, b, c, d = sample[:, i].T
            world[:, i] += (weight / float(levels)) * (a * x + b * y + c * z + d)
    if point_indices is not None:
        world[point_indices] += offsets
    # Right, up, backward in world space. Increasing image y points down.
    coords = (world - eye) @ axes.T
    u, v, back = coords.T
    depth = -back
    if not np.isfinite(coords).all() or np.any(depth <= 0):
        raise ValueError("a marker is not in front of the camera")
    track = np.empty((len(vertices), 3), np.float32)
    track[:, 0] = principal[0] + focal * u / depth
    track[:, 1] = principal[1] - focal * v / depth
    track[:, 2] = depth
    if not np.isfinite(track).all():
        raise ValueError("unrepresentable projected track")
    return track
