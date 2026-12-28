"""Retest the sway solver's sampled clearance on a corrected chain.

Rendering uses skinning matrices. A probe on a rigid chain link moves with
that matrix, including when the clip has left the simulation or was retimed.
The sheet's physical triangles and the solver's working margin are distinct.
"""

import numpy as np

from ..craft.sway import Solver


def probes(solver, bone, bar, start):
    """Match both ends: a body bone may carry several collision bars."""
    samples = []
    for row in solver.bars:
        if (
            row["bone"] == bone
            and np.array_equal(row["a"], bar["a"])
            and np.array_equal(row["d"], bar["b"] - bar["a"])
            and (row["ra"], row["rb"]) == (bar["ra"], bar["rb"])
        ):
            ids = row["bones"]
            head = solver.head0[ids]
            points = head + row["at"] * (solver.tail0[ids] - head)
            samples.append((start + ids, points, row["off"]))
    if samples:
        return tuple(np.concatenate(column) for column in zip(*samples, strict=True))
    return None


def intrusion_mm(pose, bone, bar, samples):
    if samples is None:
        return 0.0
    ids, rest, offsets = samples
    transforms = pose[ids]
    points = np.einsum("nij,nj->ni", transforms[:, :3, :3], rest) + transforms[:, :3, 3]
    turn, translation = pose[bone, :3, :3], pose[bone, :3, 3]
    q = points - (turn @ bar["a"] + translation)
    d = turn @ (bar["b"] - bar["a"])
    # Use the axial projection and the per-probe offset of Solver.look.
    t = np.clip((q @ d) / max(d @ d, 1e-12), 0, 1)
    radius = bar["ra"] + (bar["rb"] - bar["ra"]) * t + offsets
    return 1000 * float((radius - np.linalg.norm(q - t[:, None] * d, axis=1)).max(initial=0))


class Guard:
    """The response search has to clear both constraints on each registered bar."""

    def __init__(self, surface, sk, sway, fps):
        self.surface = surface
        self.groups = surface.groups
        self.rows = surface.rows
        self.links = surface.links
        self.samples = [None] * len(self.rows)
        self.limit_mm = 0.0
        if sway.lookahead:
            self.limit_mm = sway.lookahead.limit_mm
            solver = Solver(sway, sk, fps)
            start = len(sk.names) - len(sway.bones)
            self.samples = [probes(solver, bone, bar, start) for _, bone, bar, _ in self.rows]

    def margins(self, pose, group=None):
        indices = range(len(self.rows)) if group is None else group
        return np.array([intrusion_mm(pose, self.rows[i][1], self.rows[i][2], self.samples[i]) for i in indices])

    def depths(self, pose, group=None):
        mesh = self.surface.depths(pose, group)
        return np.maximum(mesh, self.margins(pose, group) - self.limit_mm)
