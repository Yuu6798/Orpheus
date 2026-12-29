"""Pressure at material points inside long triangles. World-space, no screen inputs.

The contact renderer and the independent distance audit both consume the same
per-vertex field. The solver uses a hashed, projected triangle table and Jacobi
pressure accumulation. It does not use the verifier's distance hierarchy.
"""

import math

import numpy as np


def arm_sides(model, rig):
    """Classify inner/outer faces and arm support without name conventions."""
    names = model["part_names"]
    faces = model["part"][model["faces"][:, 0]]
    source, target = rig.pairs["sleeve_arm"]
    sf = faces[np.isin(names, source)[faces]]
    tf = faces[np.isin(names, target)[faces]]
    weight = {}
    lining = []
    for side, sign in zip(rig.sides, (1, -1), strict=True):
        weight.update({side.coat: sign, side.lining: sign, side.arm: sign})
        lining.append(side.lining)
    values = np.array([weight.get(name, 0) for name in names], np.int8)
    orientation = np.where(np.isin(names, lining), 1.0, -1.0)
    return values[sf], orientation[sf], values[tf]


def press(ops, obj, x, tri, tables, links, limits, topology, arm=None, max_steps=14, edge=0.0047):
    empty = np.empty(0, np.int8)
    normal = np.empty((0, 3), float)
    side = field = empty
    if arm is not None:
        side, ori, field = arm
        ab = obj[tri[:, 1]] - obj[tri[:, 0]]
        ac = obj[tri[:, 2]] - obj[tri[:, 0]]
        normal = np.cross(ab, ac)
        normal *= (ori / np.maximum(1.0e-15, np.linalg.norm(normal, axis=1)))[:, None]
    best_score = math.inf
    best = x.copy()
    initial = x.copy()
    trace = []
    active = np.zeros(len(x), np.bool_)
    for k in range(max_steps + 1):
        if k:
            active = np.any(x != initial, axis=1)
        data = np.zeros((len(x), 4))
        forces = []
        for it, t in enumerate(tables):
            d, count, n, energy, face = ops.inspect_faces(
                x,
                tri,
                active,
                t,
                k == 0,
                edge,
                0.00055 if k < 3 else 0.00032,
                data,
                side,
                field if it == 0 else empty,
                normal,
            )
            forces.append((d * 1000, count, n, energy * 1.0e6, face))
        depth = max(a[0] for a in forces)
        score = depth**2 + 0.018 * sum(a[3] for a in forces)
        if k:
            delta = x - initial
            score += (0.009 if arm is not None else 0.002) * 1.0e6 * np.einsum("ij,ij->i", delta, delta).max()
        trace.append(forces)
        if score < best_score:
            best_score = score
            best = x.copy()
        if depth <= 0.42 or k == max_steps:
            break
        ops.correction(x, data, topology, 1.04 if k < 4 else 0.8, 0.78)
        ops.constrain(links, limits, x, 4, 0.0017 if k < 5 else 0.0024)
    return best, trace
