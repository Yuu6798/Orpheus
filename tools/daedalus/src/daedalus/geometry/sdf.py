"""Analytic implicit solids in world metres and a dual-grid Surface Nets extractor."""

import numpy as np

from .mesh import PartMesh


def ellipsoid(center, radii):
    """First-order distance to an ellipsoid. Exact on its zero set and for spheres."""
    radii = np.broadcast_to(np.asarray(radii, float), (3,))
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("invalid radii")

    def field(p):
        q = (np.asarray(p) - center) / radii
        k = np.linalg.norm(q, axis=-1)
        g = np.linalg.norm(q / radii, axis=-1)
        return np.where(g > 0, k * (k - 1) / np.maximum(g, 1e-30), -min(radii))

    return field


def round_cone(a, b, radius_a, radius_b):
    """Minimum distance to the linearly swept ball, with both spherical caps."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = np.linalg.norm(b - a)
    if min(radius_a, radius_b) <= 0:
        raise ValueError("nonpositive cone radius")
    if abs(radius_b - radius_a) >= length:
        return ellipsoid(a if radius_a >= radius_b else b, max(radius_a, radius_b))
    e = (b - a) / length
    slope = (radius_b - radius_a) / length
    factor = slope / np.sqrt(1 - slope * slope)

    def field(p):
        d = np.asarray(p) - a
        s = np.sum(d * e, axis=-1)
        r = np.linalg.norm(d - s[..., None] * e, axis=-1)
        t = np.clip(s + factor * r, 0, length)
        return np.hypot(s - t, r) - (radius_a + slope * t)

    return field


def capsule(a, b, radius):
    return round_cone(a, b, radius, radius)


def smin(a, b, width):
    if width < 0:
        raise ValueError("negative blend width")
    if width == 0:
        return np.minimum(a, b)
    return np.minimum(a, b) - 0.25 * width * np.maximum(1 - abs(a - b) / width, 0) ** 2


def section_field(coords, table):
    def field(p):
        x, f, row = coords.from_xyz(p)
        axial = np.maximum(table.start - row, row - table.end)
        if hasattr(table, "radial"):
            return np.maximum(table.radial(x, f, row), axial) * coords.px_to_m
        half, front, back, cheek, cx = table(row)
        u = (x - cx) / half
        depth = (cheek - back) * 0.5
        middle = (cheek + back) * 0.5
        bulge = (front - cheek) * np.maximum(0, 1 - u * u) ** 9.5
        v = (f - middle) / (depth + np.where(f > middle, bulge, 0))
        radial = (np.hypot(u, v) - 1) * np.minimum(half, depth)
        return np.maximum(radial, axial) * coords.px_to_m

    return field


def surface_nets(part_id, field, bounds, step, *, line=1.0):
    """One vertex per sign-changing cell, one consistently wound quad per crossing edge."""
    lo, hi = np.asarray(bounds, float)
    if not (np.isfinite(bounds).all() and np.all(hi > lo) and np.isfinite(step) and step > 0):
        raise ValueError("invalid field bounds")
    cells = np.ceil((hi - lo) / step)
    if (cells < 2).any() or np.prod(cells + 1) > 8_000_000:
        raise ValueError("SDF grid too small or too large")
    cells = cells.astype(int)
    axes = [np.linspace(a, b, n + 1) for a, b, n in zip(lo, hi, cells, strict=True)]
    delta = (hi - lo) / cells
    values = np.empty(cells + 1)
    for start in range(0, cells[0] + 1, 12):
        xx = axes[0][start : start + 12]
        values[start : start + 12] = field(np.stack(np.meshgrid(xx, *axes[1:], indexing="ij"), -1))
    inside = values < 0
    if not np.isfinite(values).all() or not inside.any():
        raise ValueError("empty or nonfinite solid")
    if any(np.take(values, [0, -1], axis=k).min() <= 0 for k in range(3)):
        raise ValueError("solid clipped by grid, pad bounds")
    quads, samples = [], []
    axes_i = np.eye(3, dtype=int)
    for k in range(3):
        start = np.argwhere(np.diff(inside, axis=k))
        a = values[tuple(start.T)]
        b = values[tuple((start + axes_i[k]).T)]
        q = start.astype(float)
        q[:, k] += a / (a - b)
        u, v = axes_i[(k + 1) % 3], axes_i[(k + 2) % 3]
        faces = start[:, None, :] - np.array([u + v, v, [0, 0, 0], u])
        faces[a >= 0] = faces[a >= 0, ::-1]
        quads.append(np.ravel_multi_index(faces.transpose(2, 0, 1), cells))
        samples.append(q)
    active, inv = np.unique(np.vstack(quads).ravel(), return_inverse=True)
    quads = inv.reshape(-1, 4)
    accum = np.zeros((len(active), 3))
    crossings = np.vstack(samples)
    for corner in quads.T:
        np.add.at(accum, corner, crossings)
    # A tiny cell-centre bias prevents adjacent cells collapsing onto an exact zero corner.
    centers = np.array(np.unravel_index(active, cells)).T + 0.5
    points = (accum + 1e-3 * centers) / (np.bincount(inv)[:, None] + 1e-3)
    v = lo + points * delta
    faces = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    uv = ((v - lo) / (hi - lo))[:, [0, 2]]
    return PartMesh(part_id, v, faces, uv, line, field)


def solid(name, coords, section, primitives, bounds, step_px, line=1.0):
    """Translate a recipe's pixel-space field tree to a callable kept on the mesh."""
    unit = coords.px_to_m
    terms = []
    for item in primitives:
        kind = item["shape"]
        if kind == "section":
            fn = section_field(coords, section(item["table"]))
        elif kind == "ellipsoid":
            fn = ellipsoid(coords.points(item["center"]), np.asarray(item["radii"]) * unit)
        elif kind in ("capsule", "round_cone"):
            radius = item["radius"]
            fn = round_cone(
                coords.points(item["a"]),
                coords.points(item["b"]),
                radius * unit,
                item.get("end_radius", radius) * unit,
            )
        else:
            raise ValueError(f"unknown solid {kind}")
        terms.append((fn, item.get("blend", 0) * unit))
    if not terms:
        raise ValueError("empty SDF recipe")

    def field(p):
        value = terms[0][0](p)
        for fn, width in terms[1:]:
            value = smin(value, fn(p), width)
        return value

    box = coords.points(bounds)
    return surface_nets(name, field, [box.min(0), box.max(0)], step_px * unit, line=line)
