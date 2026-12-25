"""Rectangular sampled surfaces with inward offsets. Seams smooth only around U."""

import numpy as np

from .mesh import PartMesh, grid, normals


def surface(
    part_id, points, *, wrap=True, thickness=0, caps=False, line=1.0, uv_layout="split", apex=None, flip=False
):
    """points[row, column, xyz] includes a duplicate last column for a closed ring.

    The front surface never moves. End walls use distinct vertices to preserve hard normals.
    """
    p = np.array(points, float, copy=True)
    h, w, _ = p.shape
    if uv_layout not in ("split", "shared"):
        raise ValueError("uv_layout must be split or shared")
    if h < 2 or w < (4 if wrap else 2) or thickness < 0 or (caps and (not wrap or thickness)):
        raise ValueError("invalid grid, thickness or cap policy")
    if wrap:
        if not np.allclose(p[:, 0], p[:, -1], atol=1e-12, rtol=0):
            raise ValueError("closed ring needs repeating end column")
        p[:, -1] = p[:, 0]
    n = h * w
    ids = np.arange(n).reshape(h, w)
    seam = ids.copy()
    if wrap:
        seam[:, -1] = ids[:, 0]
    v = p.reshape(-1, 3)
    f = grid(h, w)
    uv = np.stack(np.meshgrid(np.linspace(0, 1, w), np.linspace(1, 0, h)), -1).reshape(-1, 2)
    width = np.broadcast_to(line, (h, w)).ravel()
    if apex is not None:
        if not wrap or caps:
            raise ValueError("a single smooth apex requires a closed ring without flat caps")
        v = np.vstack((v, apex))
        fan = np.column_stack((ids[0, :-1], ids[0, 1:], np.full(w - 1, n)))
        f = np.vstack((f, fan))
        width = np.r_[width, 0.0]
        seam = np.r_[seam.ravel(), n]
        uv = np.vstack((uv * [1, (h - 1) / h], [0.5, 1]))
        n += 1
    if flip:
        f = f[:, ::-1]
    if not (thickness or caps):
        return PartMesh(part_id, v, f, uv, width, seam=seam.ravel())

    vertices, faces, tex, lines, seams = [v], [f], [uv], [width], [seam.ravel()]
    count = n
    if thickness:
        inner = v - thickness * normals(v, f, seam.ravel())
        vertices.append(inner)
        faces.append(f[:, ::-1] + n)
        # Reserve disjoint atlas intervals for the underside and end walls.
        if uv_layout == "split":
            tex[0] = uv * [0.72, 1]
            tex.append(uv * [0.12, 1] + [0.74, 0])
        else:
            tex.append(uv)
        lines.append(np.zeros(n))
        seams.append(seam.ravel() + n)
        count += n
        rims = [ids[-1, ::-1]] if apex is not None else [ids[0], ids[-1, ::-1]]
        if not wrap:
            rims.extend((ids[::-1, 0], ids[:, -1]))
        for k, ring in enumerate(rims):
            size = len(ring)
            vertices.append(np.vstack((v[ring], inner[ring])))
            wall_faces = grid(2, size)
            faces.append((wall_faces if flip else wall_faces[:, ::-1]) + count)
            x = np.linspace(0.88 + k * 0.03, 0.90 + k * 0.03, 2)
            if uv_layout == "split":
                tex.append(np.column_stack((np.repeat(x, size), np.tile(np.linspace(1, 0, size), 2))))
            else:
                tex.append(np.tile(uv[ring], (2, 1)))
            lines.append(np.concatenate((width[ring], np.zeros(size))))
            wall = np.arange(count, count + 2 * size).reshape(2, size)
            if wrap:
                wall[:, -1] = wall[:, 0]
            seams.append(wall.ravel())
            count += 2 * size
    else:
        for ring in (ids[0], ids[-1, ::-1]):
            c = v[ring[:-1]].mean(0)
            vertices.append(np.vstack((v[ring[:-1]], c)))
            j = np.arange(w - 1)
            cap = np.column_stack((j, (j + 1) % (w - 1), np.full(w - 1, w - 1)))
            faces.append(count + (cap[:, ::-1] if flip else cap))
            tex.append(np.vstack((uv[ring[:-1]], [0.5, uv[ring[0], 1]])))
            lines.append(np.r_[width[ring[:-1]], 0.0])
            seams.append(count + np.arange(w))
            count += w
    return PartMesh(
        part_id,
        np.vstack(vertices),
        np.vstack(faces),
        np.vstack(tex),
        np.concatenate(lines),
        seam=np.concatenate(seams),
    )


def _clustered_rows(start, end, rows, focus_rows):
    lo, hi, share = (float(v) for v in focus_rows)
    if not (start <= lo < hi <= end) or not 0 < share < 1 or rows < 6:
        raise ValueError("focus_rows requires [lo, hi, share] within [start, end] and 0 < share < 1")
    n_focus = max(3, min(rows - 2, int(round(rows * share))))
    rest = rows - n_focus
    above = lo - start
    below = end - hi
    span = above + below
    if span <= 0:
        return np.linspace(start, end, rows)
    n_above = int(round(rest * above / span)) if above > 0 else 0
    if above > 0:
        n_above = max(1, min(rest - (1 if below > 0 else 0), n_above))
    n_below = rest - n_above
    parts = []
    if n_above:
        parts.append(np.linspace(start, lo, n_above + 1)[:-1])
    parts.append(np.linspace(lo, hi, n_focus))
    if n_below:
        parts.append(np.linspace(hi, end, n_below + 1)[1:])
    return np.concatenate(parts)


def _clustered_angles(sides, focus_front_deg):
    half_deg, share = (float(v) for v in focus_front_deg)
    if not 5 <= half_deg < 180 or not 0 < share < 1 or sides < 8:
        raise ValueError("focus_front_deg requires [half_deg in [5,180), share in (0,1)]")
    n_front = max(4, min(sides - 4, int(round(sides * share))))
    if n_front % 2:
        n_front += 1 if n_front + 1 <= sides - 2 else -1
    n_back_left = max(2, (sides - n_front) // 2)
    n_back_right = sides - n_front - n_back_left
    left = np.linspace(-np.pi, -np.deg2rad(half_deg), n_back_left, endpoint=False)
    front = np.linspace(-np.deg2rad(half_deg), np.deg2rad(half_deg), n_front, endpoint=False)
    right = np.linspace(np.deg2rad(half_deg), np.pi, n_back_right + 1)
    return np.concatenate((left, front, right))


def ring(table, row, angle):
    """Places across and forward around one section, angle 0 in front."""
    if hasattr(table, "ring"):
        return table.ring(row, angle)
    half, front, back, cheek, cx = table(row)
    c = np.cos(angle)
    depth = (cheek + back + (cheek - back) * c) / 2 + (front - cheek) * np.maximum(0, c) ** 20
    return cx + half * np.sin(angle), depth


def loft(
    part_id,
    coords,
    table,
    *,
    rows=24,
    sides=32,
    thickness_px=0,
    caps=None,
    line=1.0,
    uv_layout="split",
    cosine_rows=False,
    focus_rows=None,
    focus_front_deg=None,
):
    if focus_rows is not None and cosine_rows:
        raise ValueError("use either focus_rows or cosine_rows, not both")
    if focus_rows is not None:
        row = _clustered_rows(table.start, table.end, rows, focus_rows)[:, None]
    elif cosine_rows:
        t = np.linspace(0, np.pi, rows)[:, None]
        row = table.start + (table.end - table.start) * (0.5 - 0.5 * np.cos(t))
    else:
        row = np.linspace(table.start, table.end, rows)[:, None]
    a = (
        np.linspace(-np.pi, np.pi, sides + 1)
        if focus_front_deg is None
        else _clustered_angles(sides, focus_front_deg)
    )
    x, depth = ring(table, row, a)
    points = coords.to_xyz(x, depth, row)
    part = surface(
        part_id,
        points,
        thickness=thickness_px * coords.px_to_m,
        caps=not thickness_px if caps is None else caps,
        line=line,
        uv_layout=uv_layout,
    )
    if hasattr(table, "radial") and not thickness_px and caps is not False:
        from .sdf import section_field

        part.sdf_ref = section_field(coords, table)
    return part
