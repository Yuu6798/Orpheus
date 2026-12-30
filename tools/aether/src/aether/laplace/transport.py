"""Displacement interpolation on explicitly ordered rows of the same material.

The renderer already has illumination separate from its texture. Move only the
selected shadow or rear-light signal, before shading, and leave ambient alone.
"""

import numpy as np

from ..contract import keys, number
from .light import DARK, FADE, REAR


def transport(a, b, t):
    """Move a nonnegative layer between equal-width bins, integrating at bin edges."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not 0 <= t <= 1:
        raise ValueError("expected equal nonempty rows and 0 <= t <= 1")
    if any(not np.isfinite(x).all() or x.min() < 0 for x in (a, b)):
        raise ValueError("expected nonnegative finite light")
    if t == 0 or np.array_equal(a, b):
        return a.copy()
    if t == 1:
        return b.copy()
    if not a.any() or not b.any():
        return a + t * (b - a)
    # A small uniform density keeps quantiles defined across empty runs.
    floor = 1e-4
    edges = np.arange(len(a) + 1, dtype=float)
    left, right = (np.r_[0.0, np.cumsum(x + floor)] for x in (a, b))
    mass = (1 - t) * left[-1] + t * right[-1]
    left /= left[-1]
    right /= right[-1]
    q = np.union1d(left, right)
    moved = (1 - t) * np.interp(q, left, edges) + t * np.interp(q, right, edges)
    layer = np.maximum(0.0, np.diff(np.interp(edges, moved, q)) * mass - floor)
    total = layer.sum()
    if not total:
        return a + t * (b - a)
    return layer * (((1 - t) * a.sum() + t * b.sum()) / total)


def separated(a, b, t, base):
    """A moving highlight and a moving deficit have separate, positive masses."""
    bright = transport(np.maximum(0, a - base), np.maximum(0, b - base), t)
    dark = transport(np.maximum(0, base - a), np.maximum(0, base - b), t)
    return base + bright - dark


def strips(f, rows):
    """A row follows mesh edges, never vertex storage order, a seam or a different part."""
    if not rows:
        return []
    size = len(f.rest)
    used, result, required = set(), [], []
    for row in rows:
        keys(row, ("layer", "vertices", "base"), "predict.transport")
        layer, ids = row.get("layer"), row.get("vertices")
        if layer not in ("shadow", "rim"):
            raise ValueError("transport layer must be shadow or rim")
        if not isinstance(ids, list) or len(ids) < 2 or any(type(v) is not int or not 0 <= v < size for v in ids):
            raise ValueError("expected at least two transport vertices of this mesh")
        if len(set(ids)) != len(ids) or any((layer, v) in used for v in ids):
            raise ValueError("a transport vertex can occur only once per layer")
        used.update((layer, v) for v in ids)
        v = np.array(ids)
        a, b = v[:-1], v[1:]
        if np.any(f.part[v] != f.part[v[0]]):
            raise ValueError("transport vertices must follow connected edges of one part")
        required.append(np.minimum(a, b) * size + np.maximum(a, b))
        if layer == "shadow" and ("base" in row or f.group[v[0]] < 0):
            raise ValueError("shadow transport needs a lit part and has a fixed zero base")
        base = number(row.get("base", 0.0), "rim base", lower=0.0, upper=1.0)
        result.append((layer, v, base))
    # Check all rows in one pass over the mesh, even for many short strips.
    edges = np.asarray(f.faces, np.int64)
    other = np.roll(edges, 1, axis=1)
    links = np.minimum(edges, other) * size + np.maximum(edges, other)
    if not np.isin(np.concatenate(required), links).all():
        raise ValueError("transport vertices must follow connected edges of one part")
    return result


def apply(rows, where, known, j, out):
    """Keep every measured point. A broken row or mixed time brackets stay linear."""
    count = 0
    for layer, ids, base in rows:
        measured = where[:, ids] >= 0
        if measured[j].any():
            continue
        left = j - np.argmax(measured[j::-1], axis=0)
        right = j + np.argmax(measured[j:], axis=0)
        if np.ptp(left) or np.ptp(right):
            continue
        a, b = int(left[0]), int(right[0])
        t = (j - a) / (b - a)
        x, y = known[where[a, ids]].astype(float), known[where[b, ids]].astype(float)
        if layer == "rim":
            out[ids, REAR] = np.clip(separated(x[:, REAR], y[:, REAR], t, base), 0, 1)
        else:
            dark = np.clip(transport(x[:, DARK], y[:, DARK], t), 0, 1)
            out[ids, DARK] = dark
            out[ids, FADE] = np.minimum(transport(x[:, FADE], y[:, FADE], t), dark)
        count += 1
    return count
