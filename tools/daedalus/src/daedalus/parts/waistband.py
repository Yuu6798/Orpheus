"""A wrapped superelliptic band with an inward lining and two optional edge trims."""

import numpy as np

from ..geometry.loft import surface
from ..look.outline import rim_tube


def waistband(
    name,
    coords,
    table,
    *,
    material,
    thickness_px,
    power=2,
    axis_px=0,
    trim_px=0,
    trim_material=None,
    rows=19,
    sides=80,
    uv_layout="split",
):
    if power < 1 or thickness_px <= 0 or trim_px < 0 or rows < 2 or sides < 4:
        raise ValueError("invalid waistband section or sampling")
    t = np.linspace(table.start, table.end, rows)[:, None]
    a = np.linspace(-np.pi, np.pi, sides + 1)
    half, front, back, _, x = table(t)
    if np.any(front <= axis_px) or np.any(back >= axis_px):
        raise ValueError("waistband axis must stay between front and back")
    f, u = np.cos(a), np.sin(a)
    depth = np.where(f >= 0, front - axis_px, axis_px - back)
    radius = (np.abs(u / half) ** power + np.abs(f / depth) ** power) ** (-1.0 / power)
    rings = coords.to_xyz(x + u * radius, axis_px + f * radius, t)
    band = surface(name, rings, thickness=coords.px_to_m * thickness_px, uv_layout=uv_layout)
    band.material = material
    parts = [band]
    if trim_px:
        for end, i in (("upper", 0), ("lower", -1)):
            parts.append(
                rim_tube(name + "." + end, rings[i, :-1], coords.px_to_m * trim_px, trim_material or material)
            )
    return parts
