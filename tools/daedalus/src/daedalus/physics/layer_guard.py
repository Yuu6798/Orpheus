"""Directional clearance between corresponding nodes of two Sway sheets.

The drawing supplies the outside of each panel. Never infer it from a pose
that may already be inverted. All distances used by the solver are metres.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..rig import quaternion as Q

EPS = 1e-10  # metres, for rigid transforms at a plane boundary
SEAM_ROUNDS = 32  # cap for a taut seam between two moving sheets
REPAIR = 6  # first few joint rounds and final body-only rounds
PRESSURE = 0.0001  # 0.1 mm, below the usual 0.5 mm lookahead threshold


class LayerViolation(ValueError):
    """A pose cannot keep the declared layer clearance."""


@dataclass(frozen=True)
class Pair:
    inner: str
    outer: str
    outward: tuple
    gap_mm: float


def parse(rows):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("sway_layers must be a list")
    pairs = {}
    directions = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) - {"inner", "outer", "outward", "gap_mm"}:
            raise ValueError("invalid sway_layers entry")
        a, b, axis = row.get("inner"), row.get("outer"), row.get("outward")
        gap = row.get("gap_mm", 1.5)
        if not all(isinstance(s, str) and s for s in (a, b)) or (a, b) in pairs:
            raise ValueError("expected distinct named sway layer pairs")
        if type(gap) not in (int, float) or not math.isfinite(gap) or gap <= 0:
            raise ValueError("expected positive finite layer gap_mm")
        if (
            not isinstance(axis, (tuple, list))
            or len(axis) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in axis)
            or not 0 < math.hypot(*axis) < math.inf
        ):
            raise ValueError("expected a finite nonzero outward vector")
        normal = tuple(v / math.hypot(*axis) for v in axis)
        if directions.setdefault(b, normal) != normal:
            raise ValueError("each outer chain needs a single outward direction")
        pairs[a, b] = Pair(a, b, normal, float(gap))
    if any(a in directions for a, _ in pairs):
        raise ValueError("a chain cannot be both inner and outer")
    return tuple(pairs[key] for key in sorted(pairs))


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _check(slack, gap, stage):
    # Roundoff at a boundary must never allow an actual inversion or contact.
    if not np.isfinite(slack).all() or np.any(slack < -EPS) or np.any(slack <= -gap):
        raise LayerViolation(f"insufficient layer clearance at {stage}")


class LayerGuard:
    """Keep body corrections on the inner sheet. Only the outer sheet yields."""

    def __init__(self, sway, solver):
        rows = []
        for pair in sway.layers:
            if pair.inner not in sway.chains or pair.outer not in sway.chains:
                raise ValueError("unknown sway layer chain")
            inner, outer = sway.chains[pair.inner], sway.chains[pair.outer]
            if len(inner) != len(outer):
                raise ValueError("paired layers need the same number of links")
            for a, b in zip(inner, outer, strict=True):
                rows.append((sway._at[a], sway._at[b], pair.outward, pair.gap_mm / 1000))
        a, b, axis, gap = map(np.asarray, zip(*rows, strict=True))
        if np.any(solver.at[a] != solver.at[b]):
            raise ValueError("paired layers must have the same root driver")
        for x in (solver.head0, solver.tail0):
            _check(_dot(x[b] - x[a], axis) - gap, gap, "rest")
        self.inner, self.gap = a, gap
        self.outer, first, self.slot = np.unique(b, return_index=True, return_inverse=True)
        self.axis = axis[first]
        self.driver = solver.at[self.outer]
        levels = solver.level[self.outer]
        self.groups = [np.flatnonzero(levels == i) for i in range(levels.max() + 1)]
        self.member = np.zeros(len(sway.bones), bool)
        self.member[a] = self.member[b] = True
        self.links = []
        for left, right, far in solver.links:
            both = self.member[left] & self.member[right]
            if both.any():
                self.links.append((left[both], right[both], far[both]))
        self.bars = [i for i, bar in enumerate(solver.bars) if self.member[bar["bones"]].any()]
        self.enclosed = any("out" in solver.bars[i] for i in self.bars)

    def normals(self, turn):
        return Q.rotate(turn[self.driver], self.axis)

    def _slack(self, x, normal):
        return _dot(x[self.outer[self.slot]] - x[self.inner], normal[self.slot]) - self.gap

    def check(self, x, normal, stage):
        _check(self._slack(x, normal), self.gap, stage)

    def _required(self, x, normal):
        # Several inner chains can press on one outer link. A maximum, not
        # a sum of impulses, enforces all their parallel separating planes.
        required = np.full(len(self.outer), -np.inf)
        np.maximum.at(required, self.slot, -self._slack(x, normal))
        return required

    def push(self, x, normal, touched):
        need = self._required(x, normal)
        active = need > EPS
        ids = self.outer[active]
        x[ids] += need[active, None] * normal[active]
        touched[ids] = True

    def finish(self, solver, x, root, normal, touched, bars):
        """Restoring lengths can put a point back inside a moving thigh.

        Reapply only geometric constraints, never the spring, wind or time
        step. Do not spend the last body correction on closing a seam.
        """
        self.truncate(solver, x, root, normal, touched)
        if not self.links and not self.bars:
            return
        for step in range(SEAM_ROUNDS + REPAIR):
            trial = x.copy()
            if step < SEAM_ROUNDS:
                solver._close_links(trial, self.links)
                # Mild over-relaxation helps a long row of linked points
                # converge before length and contact projection undo the move.
                trial += 0.5 * (trial - x)
            free = solver._free(x, root, bars)
            pressure = any(free[i] < -PRESSURE for i in self.bars)
            # Only continue beyond the first rounds for substantial corrections.
            tolerance = PRESSURE / 2 if step < REPAIR else 0.0005
            quiet = not pressure and np.max(abs(trial - x)) < tolerance
            if quiet and not self.enclosed:
                break
            # _free returns zero for a bar surrounded by a ring of cloth.
            # Measure its actual correction before deciding to stop.
            before_bars = trial.copy() if quiet else None
            hit = np.zeros(len(x), bool)
            for i in self.bars:
                c, a, d, o = bars[i]
                solver._off_bar(c, trial, root, a, d, o, hit)
            trial[~self.member] = x[~self.member]
            if before_bars is not None and np.max(np.linalg.norm(trial - before_bars, axis=1)) < PRESSURE:
                break
            if np.max(abs(trial - x)) < EPS:
                break
            self.push(trial, normal, hit)
            solver._lengths(trial, root)
            self.truncate(solver, trial, root, normal, hit)
            x[self.member] = trial[self.member]
            touched |= hit & self.member

    def truncate(self, solver, x, root, normal, touched):
        """After length restoration, clip only a residual inward move.

        Intersect the separating plane with the sphere about the current
        parent. Keep the tangential heading and carry any changed parent
        displacement to its children. Never pull an inner link into a bar.
        """
        need = self._required(x, normal)
        if not np.any(need > EPS):
            self.check(x, normal, "tick")
            return
        original = x.copy()
        for level, group in enumerate(self.groups):
            ids = self.outer[group]
            n = normal[group]
            if level:
                parent = solver.above[ids]
                shift = x[parent] - original[parent]
                x[ids] += shift
                need[group] -= _dot(shift, n)
                head = x[parent]
            else:
                head = root[ids]
            active = need[group] > EPS
            if not active.any():
                continue
            b, h, direction = ids[active], head[active], n[active]
            v = x[b] - h
            along = _dot(v, direction)
            bound = along + need[group][active]
            radius = solver.long[b]
            if np.any(bound > radius + EPS):
                raise LayerViolation("layer clearance exceeds the reach of the outer link")
            tangent = v - along[:, None] * direction
            length = np.linalg.norm(tangent, axis=1)
            if np.any(length < EPS):
                raise LayerViolation("ambiguous tangent at the layer boundary")
            scale = np.sqrt(np.maximum(0, radius**2 - bound**2)) / length
            x[b] = h + np.minimum(bound, radius)[:, None] * direction + scale[:, None] * tangent
        outer = self.outer
        if np.any(x[outer, 2] < solver.lim.floor - EPS):
            raise LayerViolation("layer clearance conflicts with the floor")
        touched[outer] |= np.any(x[outer] != original[outer], axis=1)
        self.check(x, normal, "tick")


def tips(sway):
    """The skeleton records joint heads. Save just the missing terminal points."""
    names = {name for p in sway.layers for name in (p.inner, p.outer)}
    return {name: sway.bones[sway._at[sway.chains[name][-1]]]["tail"].tolist() for name in sorted(names)}


def audit(pairs, rig, poses, ends):
    """Remeasure the actual output, including changes made after Sway ran.

    Verification uses the sealed numerical rig and poses, never the recipe.
    """
    names = {name for p in pairs for name in (p.inner, p.outer)}
    if not isinstance(ends, dict) or set(ends) != names:
        raise ValueError("missing or unexpected sway layer tips")
    index = {name: i for i, name in enumerate(rig["names"])}
    rest = np.asarray(rig["rest"], float)

    def chain(name):
        bones = rig.get("sway", {}).get(name)
        tip = np.asarray(ends[name], float)
        if not bones or tip.shape != (3,) or not np.isfinite(tip).all():
            raise ValueError("invalid sway layer chain or tip")
        ids = [index[b] for b in bones]
        driver = rig["parent"][ids[0]]
        if driver < 0 or [rig["parent"][i] for i in ids[1:]] != ids[:-1]:
            raise ValueError("invalid sway layer parent")
        points = np.vstack([rest[ids], tip])
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if (lengths < 1e-6).any():
            raise ValueError("degenerate sway layer link")
        # Apply the driver to the root, then each link to its own tip.
        m = poses[:, [driver, *ids], :3]
        moved = np.einsum("fnij,nj->fni", m[..., :3], points) + m[..., 3]
        heads = np.einsum("fnij,nj->fni", m[:, 1:, :, :3], points[:-1]) + m[:, 1:, :, 3]
        if not np.allclose(moved[:, :-1], heads, atol=1e-8, rtol=0):
            raise LayerViolation("detached sway layer link")
        if not np.allclose(np.linalg.norm(np.diff(moved, axis=1), axis=2), lengths, atol=1e-8, rtol=0):
            raise LayerViolation("stretched sway layer link")
        return driver, points, moved

    measurements = []
    for pair in pairs:
        driver, a, inner = chain(pair.inner)
        other, b, outer = chain(pair.outer)
        if driver != other or a.shape != b.shape:
            raise ValueError("incompatible sway layer chains")
        normal = poses[:, driver, :3, :3] @ pair.outward
        if not np.allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-7, rtol=0):
            raise LayerViolation("invalid sway layer driver rotation")
        initial = (b - a) @ pair.outward
        gaps = _dot(outer - inner, normal[:, None])
        gap = pair.gap_mm / 1000
        _check(initial - gap, gap, "rest")
        _check(gaps - gap, gap, "output")
        measurements.append(
            dict(
                inner=pair.inner,
                outer=pair.outer,
                nodes=len(a),
                gap_mm=pair.gap_mm,
                rest_min_mm=float(initial.min() * 1000),
                min_mm=float(gaps.min() * 1000),
            )
        )
    return dict(accepted=False, tips=ends, pairs=measurements)
