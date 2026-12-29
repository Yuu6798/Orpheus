"""Per-chain contact constraints in metres, for the opt-in partitioned Sway solver.

Direction variables have fixed lengths. A contact on a deep link has a lever arm
on every earlier link. Use its tangent-space Jacobian, without displacing any
root or modifying the animated body. The original solver bars and body relief
are retained verbatim in the narrow phase.
"""

from __future__ import annotations

import numpy as np


def _relief(shape, envelope):
    if not hasattr(shape, "depth") or min(shape.depth.shape) < 2 or shape.cell <= 0:
        raise ValueError("expected sampled relief maps at least two cells wide and high")
    widths = []
    for i in range(len(shape.depth)):
        z = shape.top - i * shape.cell
        strip = envelope[np.abs(envelope[:, 2] - z) < 0.78 * shape.cell]
        widths.append((np.max(abs(strip[:, 0])) if len(strip) else -shape.left) + shape.cell)
    width = np.broadcast_to(np.asarray(widths)[:, None], shape.depth.shape)
    return np.stack((shape.depth, *shape.slope, width), axis=2)


def field_table(engine, body, envelope):
    """Precompute world primitives only once. Reference rows are link-local."""
    bars = engine.bars
    faces = engine.faces
    b = np.zeros((len(body), len(bars), 9))
    field = np.zeros((len(body), len(faces), 3, 4))
    atlas = {}
    meta = np.zeros((len(faces), 5))
    rows = [[] for _ in engine.long]
    for k, c in enumerate(bars):
        m = body[:, c["bone"]]
        b[:, k, :3] = m[:, :3, :3] @ c["a"] + m[:, :3, 3]
        b[:, k, 3:6] = m[:, :3, :3] @ c["d"]
        b[:, k, 6] = 1 / np.maximum(1e-12, (b[:, k, 3:6] ** 2).sum(1))
        b[:, k, 7] = c["ra"]
        b[:, k, 8] = c["rb"] - c["ra"]
        for i, t in zip(c["bones"], c["off"], strict=True):
            rows[i].append((k, c["at"], t))
    for k, c in enumerate(faces):
        shape = c["shape"]
        m = body[:, c["bone"]]
        field[:, k, :, :3] = m[:, :3, :3].transpose(0, 2, 1)
        field[:, k, :, 3] = -np.einsum("tij,tj->ti", field[:, k, :, :3], m[:, :3, 3])
        if id(shape) not in atlas:
            atlas[id(shape)] = _relief(shape, envelope)
        meta[k] = list(atlas).index(id(shape)), shape.left, shape.top, 1 / shape.cell, 1 if shape.back else -1
        for i, t in zip(c["bones"], c["off"], strict=True):
            rows[i].append((-k - 1, c["at"], t))
    if len({x.shape for x in atlas.values()}) > 1:
        raise ValueError("expected relief maps on equal sized grids")
    atlas = np.stack(list(atlas.values())) if faces else np.zeros((0, 2, 2, 4))
    w = walls(engine, body)
    return (
        np.ascontiguousarray(b),
        np.ascontiguousarray(field),
        meta,
        atlas,
        np.asarray([p for r in rows for p in r], dtype=float).reshape(-1, 3),
        offsets_of(rows),
        w,
    )


def offsets_of(rows):
    return np.r_[0, np.cumsum([len(x) for x in rows])]


def walls(engine, body):
    w = np.zeros((len(body), len(engine.long), 4))
    if len(engine.walled):
        ix = engine.walled
        w[:, ix, :3] = np.einsum("tnij,nj->tni", body[:, engine.follow[ix], :3, :3], engine.wall)
        w[:, ix, 3] = (engine.d0[ix] * engine.wall).sum(1) * engine.long[ix]
    return w
