"""Local contact impulses for a length-constrained 3-D Sway chain.

A bar can hit the middle of a link. The contact then moves with every
ancestor as well as a fraction of that link. These derivatives live in the
two-dimensional tangent plane of each link, with the root held fixed.
"""

import numpy as np

from .avoidance import minimum_action
from .layer_guard import LayerViolation

# Fixed-size active sets bound the dense dual solve. Every sample, including
# constraints outside this set, is rechecked on the actual nonlinear pose.
MAX_ROWS = 64
MAX_TURN = 0.35  # tangent of the largest turn per nonlinear iteration


def _directions(s, root):
    head = np.where((s.above < 0)[:, None], root, s.x[s.above])
    return (s.x - head) / s.long[:, None]


def predictors(s, contacts):
    """The time-domain predictor only needs the deepest sample per endpoint."""
    directions = _directions(s, s.root)
    samples = {}
    for bone, fraction, depth, normal in contacts:
        axis = directions[bone]
        projected = fraction * (normal - axis * (normal @ axis))
        if bone not in samples or depth > samples[bone][0]:
            samples[bone] = depth, projected
    return samples


def _gradient(s, directions, bone, fraction, normal, row):
    while bone >= 0:
        axis = directions[bone]
        delta = fraction * (normal - axis * (normal @ axis))
        row[bone] = row.get(bone, 0) + delta
        bone = s.above[bone]
        fraction = 1.0


def _constraints(s, directions, contacts, limit, apart):
    rows = []
    for bone, fraction, depth, normal in sorted(contacts, key=lambda c: -c[2])[:MAX_ROWS]:
        if depth <= limit * 0.4:
            break
        row = {}
        _gradient(s, directions, bone, fraction, normal, row)
        rows.append((row, depth - 0.2 * limit))
    # Prevent the impulse from opening a seam between two neighbouring
    # chains. Consider near-active edges as well as already stretched ones.
    edges = []
    for a, b, far in s.links:
        vector = s.x[a] - s.x[b]
        distance = np.linalg.norm(vector, axis=1)
        gap = distance - far - apart
        for j in np.flatnonzero((gap > -0.003) & (distance > 1e-12)):
            edges.append((gap[j], a[j], b[j], vector[j] / distance[j]))
    for gap, one, two, normal in sorted(edges, key=lambda e: -e[0])[:MAX_ROWS]:
        row = {}
        _gradient(s, directions, one, 1.0, -normal, row)
        _gradient(s, directions, two, 1.0, normal, row)
        rows.append((row, gap + 0.001))
    return rows


def _rotate(s, root, directions, constraints):
    indices = sorted({bone for row, _ in constraints for bone in row})
    if not indices:
        return False
    index = {bone: j for j, bone in enumerate(indices)}
    matrix = np.zeros((len(constraints), len(indices), 3))
    target = np.empty(len(constraints))
    for i, (row, gap) in enumerate(constraints):
        target[i] = 1000 * gap
        for bone, delta in row.items():
            matrix[i, index[bone]] = delta
    # Incompatible normals are possible next to an immovable shoulder.
    # This squared slack penalty permits a finite trial even in that case.
    step = minimum_action(matrix.reshape(len(target), -1), target, regularizer=0.004)
    delta = step.reshape(-1, 3) / (1000 * s.long[indices, None])
    directions[indices] += delta / np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True) / MAX_TURN)
    directions[indices] /= np.linalg.norm(directions[indices], axis=1, keepdims=True)
    # Rebuild descendants from the fixed roots, preserving every rest length.
    moved = np.isin(s.first, s.first[indices])
    proposed = s._lay(np.empty_like(s.x), root, directions)
    s.x[moved] = proposed[moved]
    return True


def resolve(s, now, note, contacts, limit_mm, separation_mm):
    """Resolve residual pressure inside the simulation, before the next tick."""
    limit = limit_mm / 1000
    apart = max(0, min(note["apart_mm"], separation_mm)) / 1000
    original = s.x.copy()
    best = original
    depth = note["inside_mm"]
    _, root = s.aims(*now)
    for _ in range(10):
        directions = _directions(s, root)
        constraints = _constraints(s, directions, contacts, limit, apart)
        if not _rotate(s, root, directions, constraints):
            break
        # A large rotation can open a previously slack edge. Bring the
        # neighbouring chains together, then recheck *all* the body samples.
        for repair in range(5):
            contacts = []
            trial = s.measure(*now, contacts)
            if trial["apart_mm"] <= 1000 * apart + 1e-6 or repair == 4:
                break
            directions = _directions(s, root)
            edges = _constraints(s, directions, [], limit, apart)
            if not _rotate(s, root, directions, edges):
                break
        if (
            (trial["inside_mm"] < depth or trial["inside_mm"] <= limit_mm)
            and trial["apart_mm"] <= 1000 * apart + 1e-6
            and np.all(s.x[:, 2] >= np.minimum(original[:, 2], s.lim.floor) - 1e-12)
        ):
            if s.guard:
                try:
                    s.guard.check(s.x, s.guard.normals(now[0]), "contact impulse")
                except LayerViolation:
                    continue
            best = s.x.copy()
            depth = trial["inside_mm"]
            if depth <= limit_mm:
                break
    s.x = best
    # Match the Verlet solver's contact friction. Carry both position
    # and previous position forward; never splice corrected output matrices.
    s.old += s.grip * (best - original)
    return float(1000 * np.linalg.norm(best - original, axis=1).max())
