"""Weights have a single normalisation rule on both sides of the GPU boundary."""

from collections import defaultdict

import numpy as np

LEVELS = 4095


def normalized(weights):
    w = np.array(weights, float, copy=True)
    if w.ndim != 2 or not np.isfinite(w).all() or (w < 0).any() or (w.sum(axis=1) <= 0).any():
        raise ValueError("weights must be finite, nonnegative and nonempty")
    return w / w.sum(1, keepdims=True)


def top_four(weights):
    """Subtract the fifth share. At an exact five-way maximum the limit is undefined; prefer stable order."""
    w = normalized(weights)
    order = np.argsort(-w, axis=1, kind="stable")[:, :5]
    top = order[:, :4]
    raw = np.take_along_axis(w, top, axis=1)
    if w.shape[1] > 4:
        reduced = np.maximum(0, raw - np.take_along_axis(w, order[:, 4:5], axis=1))
        raw = np.where(reduced.sum(1, keepdims=True) > 0, reduced, raw)
    padding = ((0, 0), (0, 4 - top.shape[1]))
    return np.pad(top, padding).astype(np.uint16), np.pad(normalized(raw), padding)


def quantize(weights):
    """Four unsigned twelve-bit values stored in uint16 lanes, always summing to 4095."""
    scaled = normalized(weights) * LEVELS
    base = np.floor(scaled).astype(np.int64)
    rank = np.argsort(np.argsort(base - scaled, axis=1, kind="stable"), axis=1)
    extra = LEVELS - base.sum(axis=1, keepdims=True)
    return (base + (rank < extra)).astype(np.uint16)


def blend(vertices, joints, shares, transforms):
    """Apply a per-bone [3,4] or [4,4] affine map to vertices, one pose at a time."""
    p = np.column_stack((vertices, np.ones(len(vertices))))
    return np.einsum("nk,nkij,nj->ni", shares, transforms[joints, :3], p)


def catmull_clark(count, faces):
    """Return the very same sparse stencil for positions, UVs and dense weights, plus output quads.

    Use the original (unsplit) control cage for smooth edges. Boundaries follow the cubic crease rule.
    """
    from scipy import sparse

    face_list = [list(map(int, f)) for f in faces]
    edges = defaultdict(list)
    adjacent = [[] for _ in range(count)]
    neighbors = [set() for _ in range(count)]
    for fi, face in enumerate(face_list):
        if len(set(face)) != len(face) or len(face) < 3 or min(face) < 0 or max(face) >= count:
            raise ValueError("invalid control face")
        for a, b in zip(face, face[1:] + face[:1], strict=True):
            edges[tuple(sorted((a, b)))].append(fi)
            adjacent[a].append(fi)
            neighbors[a].add(b)
            neighbors[b].add(a)
    if any(len(f) > 2 for f in edges.values()):
        raise ValueError("non-manifold edge")
    edge_ids = {edge: count + i for i, edge in enumerate(sorted(edges))}
    base = count + len(edges)
    matrix = sparse.lil_matrix((base + len(face_list), count), dtype=float)
    for fi, face in enumerate(face_list):
        matrix[base + fi, face] = 1 / len(face)

    def add_face(row, fi, share):
        face = face_list[fi]
        for v in face:
            matrix[row, v] += share / len(face)

    border = defaultdict(list)
    for (a, b), eid in edge_ids.items():
        incident = edges[a, b]
        if len(incident) == 1:
            matrix[eid, [a, b]] = 0.5
            border[a].append(b)
            border[b].append(a)
        else:
            matrix[eid, [a, b]] = 0.25
            for fi in incident:
                add_face(eid, fi, 0.25)
    for i, faces_at in enumerate(adjacent):
        n = len(faces_at)
        if i in border:
            if len(border[i]) != 2:
                raise ValueError("ambiguous boundary")
            matrix[i, i] = 0.75
            matrix[i, border[i]] = 0.125
        elif n and len(neighbors[i]) == n:
            # (F + 2R + (n-3)P)/n, with F and R the averages of face points and edge midpoints.
            matrix[i, i] = (n - 2) / n
            for other in sorted(neighbors[i]):
                matrix[i, other] += 1 / (n * n)
            for fi in faces_at:
                add_face(i, fi, 1 / (n * n))
        else:
            raise ValueError("isolated or non-manifold vertex")
    quads = []
    for fi, face in enumerate(face_list):
        for k, v in enumerate(face):
            a, b = face[k - 1], face[(k + 1) % len(face)]
            quads.append([v, edge_ids[tuple(sorted((v, b)))], base + fi, edge_ids[tuple(sorted((a, v)))]])
    return matrix.tocsr(), np.asarray(quads, int)
