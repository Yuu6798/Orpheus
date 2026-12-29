"""Keep selected columns of a baked sheet near their sewn neighbours."""

import numpy as np

from ..rig import quaternion as q


def _point(m, v):
    return np.einsum("...ij,...j->...i", m[..., :3, :3], v) + m[..., :3, 3]


def _edges(sway, active):
    # A neighbour outside the moving region is still an anchor.
    edges = [e for e in sway.links if active[e[0]] or active[e[1]]]
    left, right, maximum = np.array(edges, float).reshape(-1, 3).T
    return left.astype(int), right.astype(int), maximum


class LinkSpacing:
    """Observe excess distance at sewn edges, including the boundary of the selection.

    Pass Check(probe.limits, probe) to fit. With individual=True, one
    existing stretched seam cannot mask damage to a different edge.
    """

    def __init__(self, sway, chains, *, prefix="links", tolerance_mm=0.5, individual=False, floor=None):
        if (
            isinstance(chains, str)
            or not chains
            or len(set(chains)) != len(chains)
            or not set(chains) <= sway.chains.keys()
        ):
            raise ValueError("expected distinct sway chains")
        if not isinstance(prefix, str) or not prefix or type(individual) is not bool:
            raise ValueError("invalid link labels")
        if type(tolerance_mm) not in (int, float) or not np.isfinite(tolerance_mm) or tolerance_mm < 0:
            raise ValueError("expected nonnegative tolerance in millimetres")
        if floor is not None and (type(floor) not in (int, float) or not np.isfinite(floor)):
            raise ValueError("expected floor height in metres")
        self.active = np.array([b["chain"] in chains for b in sway.bones])
        self.left, self.right, self.maximum = _edges(sway, self.active)
        if not len(self.left):
            raise ValueError("no sewn neighbours in selection")
        self.tail = np.stack([b["tail"] for b in sway.bones])
        self.floor = floor
        self.prefix = prefix
        self.tolerance = tolerance_mm
        self.limits = {prefix + "_apart": tolerance_mm, prefix + "_count": 0}
        if floor is not None:
            self.limits[prefix + "_below"] = 0
        self.columns = tuple(f"{prefix}_edge_{i}" for i in range(len(self.left))) if individual else ()
        self.limits.update(dict.fromkeys(self.columns, tolerance_mm))

    def __call__(self, poses):
        n = len(self.tail)
        if poses.ndim != 4 or poses.shape[1] < n or poses.shape[2:] != (4, 4):
            raise ValueError("expected a batch of pose matrices")
        tips = _point(poses[:, -n:], self.tail)
        gaps = np.linalg.norm(tips[:, self.left] - tips[:, self.right], axis=-1) - self.maximum
        mm = np.maximum(0, 1000 * gaps)
        result = {self.prefix + "_apart": mm.max(axis=1), self.prefix + "_count": (mm > self.tolerance).sum(axis=1)}
        if self.floor is not None:
            low = tips[:, self.active, 2].min(axis=1)
            result[self.prefix + "_below"] = 1000 * np.maximum(0, self.floor - low)
        if self.columns:
            result.update(zip(self.columns, mm.T, strict=True))
        return result


def _within_bend(axis, segment, length, limit):
    """Keep the nearest direction inside the cone about an already fixed parent."""
    unit = segment / length[None, :, None]
    cosine = np.clip((axis * unit).sum(axis=2), -1.0, 1.0)
    frame, link = np.where(cosine < np.cos(limit))
    if not len(frame):
        return segment
    a = axis[frame, link]
    angle = limit[frame, link]
    tangent = unit[frame, link] - a * cosine[frame, link, None]
    size = np.linalg.norm(tangent, axis=1)
    opposite = size < 1e-12
    if opposite.any():
        # For opposite directions there is no preferred meridian. Pick
        # the least aligned coordinate, breaking ties in coordinate order.
        v = a[opposite]
        tangent[opposite] = np.cross(v, np.eye(3)[np.argmin(abs(v), axis=1)])
        size[opposite] = np.linalg.norm(tangent[opposite], axis=1)
    segment[frame, link] = length[link, None] * (
        a * np.cos(angle)[:, None] + tangent * (np.sin(angle) / size)[:, None]
    )
    return segment


def _bend_caps(response, old, head, length, parent, bend):
    n = len(head)
    unit = (old - _point(response.source[:, -n:], head)) / length[None, :, None]
    previous = np.arccos(np.clip((unit * unit[:, parent]).sum(axis=2), -1.0, 1.0))
    # Never open a joint beyond its old violation. Stay a nanoradian
    # inside the cone to allow for conversion back to rotation matrices.
    limit = np.maximum(bend[None, :], previous)
    return np.where(limit < np.pi, np.maximum(0, limit - 1e-9), np.pi)


def rejoin(sway, response, trial, weight, passes, bend):
    """Project horizontal separations, then rebuild fixed-length chains root first.

    Only the active endpoints move. The weight controls how much of the
    original overextension to pull back on each frame. This is a candidate,
    not a promise of convergence: check distances again on the final pose.
    """
    n = len(sway.bones)
    ids = response.ids - trial.shape[1] + n
    active = np.zeros(n, bool)
    active[ids] = True
    a, b, maximum = _edges(sway, active)
    if not len(a):
        return trial
    movable_a, movable_b = active[a], active[b]
    split = movable_a.astype(int) + movable_b
    degree = np.bincount(np.r_[a, b], minlength=n)
    gain = np.minimum(1, 2 / np.maximum(degree[a], degree[b]))

    tail = np.stack([bone["tail"] for bone in sway.bones])
    head = np.stack([bone["head"] for bone in sway.bones])
    parent = np.array([bone["above"] for bone in sway.bones])
    old = _point(response.source[:, -n:], tail)
    pos = _point(trial[:, -n:], tail)
    initial = _point(trial[:, -n:], head)
    direction = pos - initial
    length = np.linalg.norm(tail - head, axis=1)
    if np.any(length[ids] <= 1e-12):
        raise ValueError("zero-length link")
    gap = np.maximum(np.linalg.norm(old[:, a] - old[:, b], axis=-1) - maximum, 0)
    wanted = maximum + (1 - weight[:, None]) * gap
    start = initial.copy()
    limit = _bend_caps(response, old, head, length, parent, bend)
    frames = np.arange(len(pos))[:, None]
    for _ in range(passes):
        delta = pos[:, b] - pos[:, a]
        distance = np.linalg.norm(delta, axis=-1)
        step = np.maximum(0, 1 - wanted / np.maximum(distance, 1e-15)) * (gain / split)
        offsets = step[..., None] * delta
        # Synchronous updates. A tip may have several neighbours.
        np.add.at(pos, (frames, a[movable_a][None]), offsets[:, movable_a])
        np.add.at(pos, (frames, b[movable_b][None]), -offsets[:, movable_b])
        for level in response.levels:
            j = ids[level]
            p = parent[j]
            start[:, j] = np.where((p >= 0)[None, :, None], pos[:, p], initial[:, j])
            v = pos[:, j] - start[:, j]
            norm = np.linalg.norm(v, axis=-1)
            segment = np.where(
                (norm > 1e-12)[..., None], v * (length[j] / np.maximum(norm, 1e-12))[..., None], direction[:, j]
            )
            if p[0] >= 0 and np.any(limit[:, j] < np.pi):
                axis = (pos[:, p] - start[:, p]) / length[p][None, :, None]
                segment = _within_bend(axis, segment, length[j], limit[:, j])
            pos[:, j] = start[:, j] + segment
    turns = q.matrix(q.arc(direction[:, ids], pos[:, ids] - start[:, ids]))
    return response.rebuild(turns @ trial[:, response.ids, :3, :3], np.arange(len(trial)))
