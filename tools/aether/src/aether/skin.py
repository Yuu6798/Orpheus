"""Interpolate sparse bone fields in world space, including changes of one-ring support."""

import numpy as np
from scipy import sparse

LEVELS = 4095
MOVES = ("move_names", "move_index", "move_vertex", "move_offset")


def array(data, key, shape, *, integer=False):
    a = data[key]
    if a.shape != shape or a.dtype.kind not in ("iu" if integer else "iuf") or not np.isfinite(a).all():
        raise ValueError(f"invalid {key}, expected shape {shape}")
    return a.astype(np.int64 if integer else np.float64, copy=False)


def names(data, key):
    a = data[key]
    if a.ndim != 1 or a.dtype.kind != "U" or len(set(a.tolist())) != len(a) or "" in a:
        raise ValueError(f"invalid {key}")
    return a


def validate_moves(data, count):
    if not any(key in data for key in MOVES):
        return
    moves = names(data, "move_names")
    index = array(data, "move_index", (len(moves) + 1,), integer=True)
    rows = array(data, "move_vertex", (len(data["move_vertex"]),), integer=True)
    array(data, "move_offset", (len(rows), 3))
    if index[0] or index[-1] != len(rows) or np.any(np.diff(index) < 0) or np.any((rows < 0) | (rows >= count)):
        raise ValueError("invalid sparse move bounds")
    for start, stop in zip(index[:-1], index[1:], strict=True):
        if np.any(np.diff(rows[start:stop]) <= 0):
            raise ValueError("move vertices must be strictly increasing")


def validate_skin(data, count, *, source=False):
    lanes = 4 if source else data["joints"].shape[1]
    if not 1 <= lanes <= 12:
        raise ValueError("expected at most three sets of four influences")
    shape = (count, lanes)
    joints = array(data, "joints", shape, integer=True)
    weights = array(data, "weights", shape, integer=True)
    if (joints < 0).any() or (joints > 65535).any():
        raise ValueError("invalid joints")
    if "weight_levels" in data and data["weight_levels"].item() != LEVELS:
        raise ValueError("invalid weight_levels")
    if (weights < 0).any() or (weights > LEVELS).any() or (weights.sum(axis=1) != LEVELS).any():
        raise ValueError("integer bone weights must sum to 4095")
    array(data, "aU", shape)
    array(data, "aV", shape)
    extra = array(data, "gradient_extra", (len(data["gradient_extra"]), 3))
    if ((extra[:, 0] < 0) | (extra[:, 0] > 65535) | (extra[:, 0] % 1 != 0)).any():
        raise ValueError("invalid gradient joint")
    offsets, sizes = array(data, "gradient_range", (count, 2), integer=True).T
    if (
        (sizes < 0).any()
        or sizes.sum() != len(extra)
        or np.any((sizes > 0) & (offsets != np.cumsum(sizes) - sizes))
    ):
        raise ValueError("invalid gradient_range")
    for key in ("tangent", "normals"):
        vectors = array(data, key, (count, 3))
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError(f"expected unit {key}")
    if np.any(np.abs((data["tangent"] * data["normals"]).sum(axis=1)) > 1e-5):
        raise ValueError("non-orthogonal rest tangent")
    validate_moves(data, count)


def _quantize(weights):
    """Largest remainders, ties awarded by increasing joint index."""
    scaled = weights * (LEVELS / weights.sum(axis=1, keepdims=True))
    base = np.floor(scaled).astype(np.int64)
    order = np.argsort(base - scaled, axis=1, kind="stable")
    ranks = np.argsort(order, axis=1, kind="stable")
    return (base + (ranks < LEVELS - base.sum(axis=1, keepdims=True))).astype(np.uint16)


def _pack(weights, slopes):
    weights.eliminate_zeros()
    weights.sort_indices()
    counts = np.diff(weights.indptr)
    n = len(counts)
    shape = (n, max(4, int(counts.max())))
    rows = np.repeat(np.arange(n), counts)
    columns = weights.indices
    slots = np.arange(len(rows)) - weights.indptr[rows]
    joints = np.zeros(shape, np.uint16)
    joints[rows, slots] = columns
    shares = np.zeros(shape)
    shares[rows, slots] = weights.data
    local, remaining = [], []
    for slope in slopes:
        v = np.asarray(slope[rows, columns]).ravel()
        packed = np.zeros(shape)
        packed[rows, slots] = v
        local.append(packed)
        remaining.append(slope - sparse.csr_matrix((v, (rows, columns)), shape=weights.shape))
    # Keep derivative-only joints separately. They change tangents even at zero rest weight.
    u, v = remaining
    row, joint = (abs(u) + abs(v)).nonzero()
    extra = np.empty((len(row), 3))
    if len(row):
        extra[:, 0] = joint
        extra[:, 1] = np.asarray(u[row, joint]).ravel()
        extra[:, 2] = np.asarray(v[row, joint]).ravel()
    counts = np.bincount(row, minlength=n)
    return dict(
        joints=joints,
        weights=_quantize(shares),
        weight_levels=np.uint16(LEVELS),
        aU=local[0],
        aV=local[1],
        gradient_range=np.column_stack((np.cumsum(counts) - counts, counts)).astype(np.int32),
        gradient_extra=extra,
    )


def interpolate_skin(mesh, samples, tangent, normal):
    """Convert vertex slopes to 3D before interpolating, then project onto the new tangent frame."""
    v = len(mesh["vertices"])
    joints, extra = mesh["joints"], mesh["gradient_extra"]
    width = int(max(joints.max(), extra[:, 0].max(initial=0))) + 1
    primary = np.repeat(np.arange(v), 4), joints.ravel()
    weights = samples @ sparse.csr_matrix((mesh["weights"].ravel().astype(float), primary), shape=(v, width))
    owner = np.repeat(np.arange(v), mesh["gradient_range"][:, 1].astype(int))
    rows = np.concatenate((primary[0], owner))
    columns = np.concatenate((primary[1], extra[:, 0].astype(int)))
    u, w = mesh["tangent"], np.cross(mesh["normals"], mesh["tangent"])
    a = np.concatenate((mesh["aU"].ravel(), extra[:, 1]))
    b = np.concatenate((mesh["aV"].ravel(), extra[:, 2]))
    axes = (tangent, np.cross(normal, tangent))
    slopes = [sparse.csr_matrix(weights.shape) for _ in axes]
    for dim in range(3):
        gradient = u[rows, dim] * a + w[rows, dim] * b
        values = samples @ sparse.csr_matrix((gradient, (rows, columns)), shape=(v, width))
        for i, axis in enumerate(axes):
            slopes[i] += values.multiply(axis[:, dim, None])
    return _pack(weights, slopes)


def interpolate_moves(mesh, samples):
    """One sparse table per move, now indexed by splat, including feather copies."""
    moves = mesh.get("move_names", np.empty(0, dtype="U1"))
    index, rows, offsets = [0], [np.empty(0, np.int32)], [np.empty((0, 3))]
    for i in range(len(moves)):
        first, last = mesh["move_index"][i : i + 2]
        delta = np.zeros_like(mesh["vertices"], dtype=float)
        delta[mesh["move_vertex"][first:last]] = mesh["move_offset"][first:last]
        offset = samples @ delta
        row = np.flatnonzero(np.any(offset != 0, axis=1))
        rows.append(row.astype(np.int32))
        offsets.append(offset[row])
        index.append(index[-1] + len(row))
    return dict(
        move_names=moves,
        move_index=np.array(index, np.int32),
        move_vertex=np.concatenate(rows),
        move_offset=np.concatenate(offsets),
    )
