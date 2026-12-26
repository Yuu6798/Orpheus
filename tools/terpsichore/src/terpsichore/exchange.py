"""BVH for Blender and frame-indexed tables. Root translation is absolute in centimetres."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import Motion

# Export to the conventional Y-up frame, facing +Z in the bind pose.
C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def cm(p):
    return p @ C.T * 100


def euler_track(rotations):
    """Choose the closest of the two equivalent intrinsic ZXY branches."""
    angles = Rotation.from_matrix(rotations).as_euler("ZXY")
    period = 2 * np.pi
    alt = angles * np.array([1.0, -1.0, 1.0]) + np.pi
    for i in range(1, len(angles)):
        prev = angles[i - 1]
        a = angles[i] + np.rint((prev - angles[i]) / period) * period
        b = alt[i] + np.rint((prev - alt[i]) / period) * period
        angles[i] = a if np.sum((a - prev) ** 2) <= np.sum((b - prev) ** 2) else b
    return np.rad2deg(angles)


def write_bvh(m: Motion, path: Path):
    lines = ["HIERARCHY"]
    columns = [cm(m.points[:, 0])]

    def offset(v):
        return " ".join("%.8f" % x for x in v)

    def branch(i, level):
        indent = "  " * level
        p = m.parent[i]
        delta = np.zeros(3) if p < 0 else cm(m.rest[i] - m.rest[p])
        channels = "6 Xposition Yposition Zposition " if p < 0 else "3 "
        lines.extend(
            indent + s
            for s in [
                ("ROOT " if p < 0 else "JOINT ") + m.names[i],
                "{",
                "  OFFSET " + offset(delta),
                "  CHANNELS " + channels + "Zrotation Xrotation Yrotation",
            ]
        )
        world = m.rotations[:, i]
        local = world if p < 0 else m.rotations[:, p].swapaxes(-2, -1) @ world
        columns.append(euler_track(C @ local @ C.T))
        children = np.flatnonzero(m.parent == i)
        for child in children:
            branch(child, level + 1)
        if not len(children):
            lines.extend(indent + s for s in ["  End Site", "  {", "    OFFSET " + offset(cm(m.tips[i])), "  }"])
        lines.append(indent + "}")

    branch(0, 0)
    lines.extend(["MOTION", f"Frames: {m.count}", f"Frame Time: {m.dt:.14f}"])
    with path.open("w", encoding="ascii", newline="\n") as out:
        out.write("\n".join(lines) + "\n")
        np.savetxt(out, np.column_stack(columns), fmt="%.8f")
    return verify_bvh(m, path)


def _step_bvh_row(fields, stack, parent, offsets, tips):
    head = fields[0]
    if head in ("ROOT", "JOINT"):
        key = fields[1]
        parent[key] = stack[-1] if stack else None
        stack.append(key)
        return
    if head == "End":
        stack.append(None)
        return
    if head == "}":
        stack.pop()
        return
    if head == "OFFSET":
        vector = np.array(fields[1:], float)
        target = tips if stack[-1] is None else offsets
        target[stack[-2] if stack[-1] is None else stack[-1]] = vector
        return
    if head == "CHANNELS":
        expected = ["Zrotation", "Xrotation", "Yrotation"]
        if len(stack) == 1:
            expected = ["Xposition", "Yposition", "Zposition", *expected]
        if fields[1:] != [str(len(expected)), *expected]:
            raise ValueError("BVH channel order changed")


def _parse_bvh_hierarchy(rows):
    stack, parent, offsets, tips = [], {}, {}, {}
    for row in rows:
        _step_bvh_row(row.split(), stack, parent, offsets, tips)
    return stack, parent, offsets, tips


def _zxy_rotation(angles_deg, count):
    z, x, y = np.deg2rad(angles_deg).T
    cz, cx, cy = np.cos(z), np.cos(x), np.cos(y)
    sz, sx, sy = np.sin(z), np.sin(x), np.sin(y)
    return np.stack(
        [
            cz * cy - sz * sx * sy,
            -sz * cx,
            cz * sy + sz * sx * cy,
            sz * cy + cz * sx * sy,
            cz * cx,
            sz * sy - cz * sx * cy,
            -cx * sy,
            sx,
            cx * cy,
        ],
        -1,
    ).reshape(count, 3, 3)


def verify_bvh(m: Motion, path: Path):
    """Read back the written bytes with an independent ZXY matrix calculation."""
    lines = path.read_text("ascii").splitlines()
    split = lines.index("MOTION")
    if int(lines[split + 1].split()[-1]) != m.count or abs(float(lines[split + 2].split()[-1]) - m.dt) > 1e-12:
        raise ValueError("BVH frame clock changed")
    stack, parent, offsets, tips = _parse_bvh_hierarchy(lines[1:split])
    matrix = np.loadtxt(lines[split + 3 :])
    if (
        stack
        or set(parent) != set(m.names)
        or matrix.shape != (m.count, 3 + 3 * len(m.names))
        or not np.isfinite(matrix).all()
        or set(tips) != set(parent) - set(parent.values())
    ):
        raise ValueError("incomplete BVH")
    points, world, errors, basis = {}, {}, [], []
    for i, (name, ancestor) in enumerate(parent.items()):
        k = m.index[name]
        if ancestor != (m.names[m.parent[k]] if m.parent[k] >= 0 else None):
            raise ValueError("BVH parents changed")
        local = _zxy_rotation(matrix[:, 3 + i * 3 : 6 + i * 3], m.count)
        if ancestor is None:
            points[name] = matrix[:, :3] + offsets[name]
            world[name] = local
        else:
            points[name] = points[ancestor] + world[ancestor] @ offsets[name]
            world[name] = world[ancestor] @ local
        basis.append(np.max(np.abs(C.T @ world[name] @ C - m.rotations[:, k])))
        errors.append(np.linalg.norm(points[name] - cm(m.points[:, k]), axis=1))
        if name in tips:
            actual = points[name] + world[name] @ tips[name]
            ideal = cm(m.points[:, k] + m.rotations[:, k] @ m.tips[k])
            errors.append(np.linalg.norm(actual - ideal, axis=1))
    worst = float(np.max(errors) * 10)
    if not np.isfinite(worst) or worst > 0.02 or np.max(basis) > 1e-5:
        raise ValueError(f"BVH round trip error {worst:.6g} mm")
    return {"max_joint_or_end_site_mm": worst, "max_basis_error": float(max(basis))}


def write_joints(m: Motion, path: Path):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["frame", "time_s", "R_foot_anchor_id", "L_foot_anchor_id"]
            + [f"{name}_{axis}_m" for name in m.names for axis in "xyz"]
        )
        for i, row in enumerate(m.points):
            writer.writerow(
                [
                    i + 1,
                    "%.9f" % (m.fps.denominator * i / m.fps.numerator),
                    *m.support[i],
                    *("%.7f" % v for v in row.ravel()),
                ]
            )
