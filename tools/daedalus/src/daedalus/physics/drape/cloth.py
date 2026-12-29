"""World-space cloth correctives on the real wide sleeve and its lining.

The seam is skinned directly to the upper arm and has no Sway DOF. The last
contact solve may therefore move material points independently of the rig.
Solve against torso and BOTH arms simultaneously in posed space. Stitches,
edges and neighbouring material points share impulses. No frame labels, images,
camera or screen landmarks enter the solve. The same offsets drive splat centres,
surface differentials, numerical projection and the audit mesh.
"""

import numpy as np
from scipy.sparse import csr_matrix

from .pressure import arm_sides, press
from .skin_contact import submesh
from .weave import neighbours, structure


def elastic(rest, faces):
    # Smooth vector increments in bind space. Neighbour links also stitch
    # together duplicated UV seams and the matching inner and outer layers.
    i, j = neighbours(rest, 0.0135).T
    a, b = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    x = np.r_[i, j, a, b]
    y = np.r_[j, i, b, a]
    dist = np.linalg.norm(rest[x] - rest[y], axis=1)
    wt = np.exp(-0.5 * (dist / 0.0078) ** 2)
    v = csr_matrix((wt, (x, y)), shape=(len(rest), len(rest)))
    v.setdiag(1.0)
    return v.multiply(1.0 / np.asarray(v.sum(axis=1))).tocsr()


def contacts(ops, g, parts, M, s, patches, iterations, geometry):
    obj = ops.lbs(g, M)
    offsets = np.zeros_like(obj)

    links = geometry
    limits = ops.tension(links, obj, g[0])
    tables = [
        ops.hash_triangles(ops.lbs(b, M), b[3], scale) for b, scale in zip(parts, (260.0, 240.0), strict=True)
    ]
    risk = 1e12
    trace = []
    for k in range(iterations + 1):
        x = obj + offsets
        if k > 0:
            ops.constrain(
                links,
                limits,
                x,
                4,
                0.0004 if k < 11 else (0.0012 if k < 20 else 0.0023),
            )
            offsets = x - obj
        data = np.zeros((len(x), 4))
        maximum = area = 0.0
        group = []
        active = s
        if k:
            move = np.einsum("ij,ij->i", offsets, offsets) > 1.0e-20
            active = ops.moving(move, g[3])
        for table in tables:
            ids, values = ops.witnesses(x, g[3], active, table)
            depths = values[:, 6] * 1.0e3
            peak = depths.max(initial=0.0)
            maximum = max(peak, maximum)
            area += (depths**2).sum()
            group.append((round(peak, 3), len(ids)))
            if len(ids):
                ops.add_forces(g[3], ids, values, data, 0.0008 if k < 8 else 0.0004, k)
        trace.append(group)
        score = maximum * maximum + 0.012 * area
        if score < risk:
            risk = score
            best = offsets.copy()
        if k == iterations or maximum < 0.3:
            break

        # Jacobi relaxation on a membrane under contact pressure, followed by
        # local inequalities. Early passes move the panel, late ones remove
        # only the remaining contact points.
        raw = data[:, :3] / np.maximum(1e-12, data[:, 3:])
        sm = data
        for _ in range(4 if k < 5 else 2):
            sm = ops.diffuse(patches, sm)
        shift = sm[:, :3] / (sm[:, 3:] + (0.00065 if k < 7 else 0.002))
        w = 0.24 if k < 4 else (0.55 if k < 10 else 0.94)
        blend = shift * (1.0 - w) + raw * w
        offsets += blend * (1.0 if k < 19 else 0.62)
        if k < 10:
            for _ in range(2 if k < 5 else 1):
                offsets = offsets + (0.80 if k < 5 else 0.38) * (ops.diffuse(patches, offsets) - offsets)
    return best, trace, obj, limits, tables


def solve(model, poses, rig, ops, steps=29):
    pairs = rig.pairs
    a = pairs["sleeve_arm"][0]
    g = submesh(model, a)
    ids = np.flatnonzero(np.isin(model["part_names"], a)[model["part"]])
    parts = [submesh(model, pairs[n][1]) for n in ("sleeve_arm", "hair_trunk")]
    s = np.arange(len(g[0]) + len(g[3]), dtype=np.int32)
    matrix = elastic(g[0], g[3])
    patches = (matrix.indptr, matrix.indices, matrix.data)

    geometry = structure(g)
    arm = arm_sides(model, rig)
    hair = submesh(model, [rig.outer])
    hair_ids = np.flatnonzero((model["part_names"] == rig.outer)[model["part"]])
    hair_links = structure(hair)
    hair_mat = elastic(hair[0], hair[3])
    hair_top = (hair_mat.indptr, hair_mat.indices, hair_mat.data)
    hair_sequence = []
    offsets = []
    rows = []

    for M in poses:
        d, trace, raw, limit, tables = contacts(ops, g, parts, M, s, patches, steps, geometry)
        initial = raw + d
        post, corrected = press(ops, raw, initial.copy(), g[3], tables, geometry, limit, patches, arm)
        d = post - raw
        h = ops.lbs(hair, M)
        hpost, htrace = press(
            ops,
            h,
            h.copy(),
            hair[3],
            tables[1:],
            hair_links,
            ops.tension(hair_links, h, hair[0]),
            hair_top,
            max_steps=10,
        )
        hdelta = hpost - h
        hair_sequence.append(hdelta)
        del tables
        q = np.linalg.norm(d, axis=1) * 1000
        rows.append(
            dict(
                stages=trace,
                moved_gt1mm=int((q > 1.0).sum()),
                max_mm=q.max(),
                sleeve_pressure=corrected,
                outer_hair_pressure=htrace,
                outer_hair_max_mm=np.linalg.norm(hdelta, axis=1).max() * 1000,
                extra_sleeve_max_mm=np.linalg.norm(post - initial, axis=1).max() * 1000,
            )
        )
        offsets.append(d)
    changed = np.logical_or.reduce([np.any(d != 0.0, axis=1) for d in hair_sequence])
    field = np.concatenate([np.array(offsets), np.array([d[changed] for d in hair_sequence])], axis=1)
    indices = np.concatenate([ids, hair_ids[changed]])
    return (
        indices,
        field,
        dict(
            probes=len(s),
            vertices=len(ids),
            field_size=len(indices),
            outer_hair_vertices=len(hair_ids),
            outer_hair_active=int(changed.sum()),
            rows=rows,
            pressure_columns=[
                "plane_mm",
                "contacts",
                "examined",
                "squared_mm_sum",
                "peak_triangle_local",
            ],
            pressure_policy=dict(
                edge_mm=4.7,
                arm_steps=14,
                hair_steps=10,
                initial_clearance_mm=0.55,
                stop_mm=0.42,
            ),
        ),
    )
