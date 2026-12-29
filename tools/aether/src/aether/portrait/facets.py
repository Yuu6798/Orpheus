"""Faceted jewellery and silhouette curves on the lower face."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..lighting import unit
from ..raster import Gaussians
from .binding import dot, position, smooth, stack


def jewels(binding, mat, camera):
    """Subdivide the facet groups in material space; light individual faces.
    A view glint is evaluated in the vertex normal field of each facet."""
    ids, f = binding.mesh("stone")
    if not len(f):
        return stack([])
    p, n = position(binding.model, ids, mat)
    q = p[f]
    e1 = q[:, 1] - q[:, 0]
    e2 = q[:, 2] - q[:, 0]
    face = unit(np.cross(e1, e2))
    graph = csr_matrix((np.ones(f.size), (f.ravel(), np.roll(f, 1, axis=1).ravel())), shape=(len(ids), len(ids)))
    count, labels = connected_components(graph, directed=False)
    # Use the actual connected stones. A stone can have any number of facets.
    order = np.argsort(labels, kind="stable")
    clusters = np.split(order, np.cumsum(np.bincount(labels, minlength=count))[:-1])
    mid = np.asarray([p[c].mean(0) for c in clusters])
    group = labels[f[:, 0]]
    outward = unit(q.mean(1) - mid[group])
    face *= np.where(dot(face, outward) > 0.0, 1.0, -1.0)[:, None]
    transpose = np.asarray([[i, j] for i in range(8) for j in range(8 - i)])
    bary = (transpose + 1.0 / 3.0) / 8.0
    b = np.column_stack((1.0 - bary.sum(1), bary))
    center = np.einsum("km,fmj->fkj", b, q).reshape(-1, 3)
    N = unit(np.einsum("km,fmj->fkj", b, n[f]).reshape(-1, 3))
    flat = np.repeat(face, len(b), axis=0)
    N *= np.where(dot(N, flat) > 0, 1.0, -1.0)[:, None]
    view = unit(camera.position - center)
    radial = unit(center - np.repeat(mid[group], len(b), axis=0))
    # A slightly rounded highlight on a genuinely faceted body.
    axis = unit(0.65 * flat + 0.35 * N)
    near = dot(axis, view)
    h = unit(view + unit(np.array([[-0.47, -0.91, 0.84]])))
    shine = unit(0.12 * flat + 0.44 * N + 0.44 * radial)
    glint = np.clip(dot(shine, h), 0.0, 1.0) ** 146
    panel = np.clip(dot(axis, unit(view + np.array([0.87, -0.54, -0.65]))), 0.0, 1.0) ** 7
    dawn = np.clip(dot(axis, unit(view + np.array([-0.95, -0.60, 0.4]))), 0.0, 1.0) ** 4
    deep = smooth((near + 0.12) / 0.62)
    base = np.array([0.224, 0.058, 0.265]) + deep[:, None] * np.array([0.232, 0.050, 0.35])
    lit = base + panel[:, None] * np.array([0.53, 0.27, 0.54]) + dawn[:, None] * np.array([0.33, 0.138, 0.44])
    lit *= 0.86 + 0.14 * flat[:, 2:]
    lit += glint[:, None] * np.array([1.6, 1.45, 1.2])
    # Normalized two-dimensional footprint of the sample grid, with
    # a fillet smaller than the main bake's general-purpose thickness.
    e = np.stack((e1 * 0.096, e2 * 0.096, face * 0.000125), axis=2)
    cov = np.repeat(e @ e.transpose(0, 2, 1), len(b), axis=0)
    cov += np.eye(3)[None] * 0.000080**2
    return Gaussians(center, cov, lit, np.ones(len(center)))


def jawline(binding, mat, cam):
    """Find the contour generator on the curved skin using the signed view-normal field.
    Keep the lower visible face. The 3-D raster decides visibility against hair and ornaments."""
    model = binding.model
    ids, f = binding.mesh("face")
    if not len(f):
        return stack([])
    P, N = position(model, ids, mat)
    U = model["vertices"][ids]
    signed = dot(unit(cam.position - P), N)
    x = signed[f]
    good = (x.min(1) < 0) & (x.max(1) >= 0) & (U[f, 2].mean(1) < binding.anchors.profile_z / 1000)
    f = f[good]
    a, b = f, np.roll(f, 1, axis=1)
    keep = (signed[a] < 0) != (signed[b] < 0)
    a, b = a[keep], b[keep]
    t = (signed[a] / (signed[a] - signed[b]))[:, None]
    curves = ((1 - t) * P[a] + t * P[b]).reshape(-1, 2, 3)
    normal = unit((1 - t) * N[a] + t * N[b]).reshape(-1, 2, 3)
    height = ((1 - t) * U[a] + t * U[b]).reshape(-1, 2, 3)[:, :, 2]
    # Sample the original profile in millimetres. Place a light edge inside the plum line.
    cloud = []
    for cr, n, h in zip(curves, normal, height, strict=True):
        dt = np.linalg.norm(cr[1] - cr[0])
        if dt < 1e-8:
            continue
        samples = int(np.ceil(dt / 0.000135))
        if samples > 8192:
            raise ValueError("expected a head in metres")
        s = (np.arange(samples) + 0.5)[:, None] / samples
        p = cr[0] + (cr[1] - cr[0]) * s
        out = unit(n[0] + (n[1] - n[0]) * s)
        v = unit(cam.position - p)
        fade = smooth((binding.anchors.fade_z / 1000 - (h[0] + (h[1] - h[0]) * s[:, 0])) / 0.029)
        for d, w, c in [(0.00058, 0.00022, [0.285, 0.084, 0.123]), (-0.000130, 0.00030, [1.0, 0.962, 0.951])]:
            pos = p + d * out + 0.008 * v
            cov = np.broadcast_to(np.eye(3) * w**2, (len(p), 3, 3))
            color = np.broadcast_to(c, p.shape)
            cloud.append((pos, cov, color, fade * 0.82))
    return stack(cloud)
