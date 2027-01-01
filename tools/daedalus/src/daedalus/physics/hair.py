"""Phase lag on long locks, and a deterministic projected footprint for marked turns."""

import math
from dataclasses import dataclass

import numpy as np

from .layer_guard import LayerViolation

GOLDEN_ANGLE = 2.399963


@dataclass(frozen=True)
class HairWave:
    chains: tuple
    spin_ranges: tuple
    view_yaw_deg: tuple
    travel_rad: float
    w_spread: float

    @classmethod
    def parse(cls, row):
        if not isinstance(row, dict) or set(row) - {
            "chains",
            "spin_ranges",
            "view_yaw_deg",
            "travel_rad",
            "w_spread",
        }:
            raise ValueError("invalid lookahead hair_wave options")
        names = row.get("chains")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(n, str) and n for n in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("hair_wave.chains must name each lock exactly once")
        spans = row.get("spin_ranges", [])
        if not isinstance(spans, list):
            raise ValueError("expected a list of spin_ranges")
        last = -1
        for pair in spans:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(type(v) is int for v in pair)
                or not last < pair[0] <= pair[1]
            ):
                raise ValueError("spin_ranges must be sorted disjoint inclusive pairs")
            last = pair[1]
        yaw = row.get("view_yaw_deg", 0)
        yaw = yaw if isinstance(yaw, list) else [yaw]
        travel, weight = row.get("travel_rad", math.tau), row.get("w_spread", 1.0)
        if (
            not yaw
            or not all(type(x) in (int, float) and math.isfinite(x) for x in [*yaw, travel, weight])
            or weight < 0
            or abs(travel) > 8 * math.pi
        ):
            raise ValueError("invalid hair_wave projection or response")
        return cls(tuple(names), tuple((a, b + 1) for a, b in spans), tuple(yaw), travel, weight)

    def bind(self, sway, count):
        if not sway.wind_field or not sway.wind_field.waves:
            raise ValueError("hair_wave requires waves in a shared wind field")
        if set(self.chains) - set(sway.chains):
            raise ValueError("unknown hair_wave chain")
        if len(self.view_yaw_deg) not in (1, count) or any(b > count for _, b in self.spin_ranges):
            raise ValueError("hair_wave view or spin outside the take")
        phase = np.zeros(len(sway.bones))
        mask = np.zeros(len(sway.bones), bool)
        for i, bone in enumerate(sway.bones):
            name = bone["chain"]
            if name in self.chains:
                mask[i] = True
                rank = self.chains.index(name)
                phase[i] = rank * GOLDEN_ANGLE + self.travel_rad * bone["level"] / max(
                    1, len(sway.chains[name].bones) - 1
                )
        return phase, mask

    def area(self, matrices, tails, frame):
        yaw = math.radians(self.view_yaw_deg[0 if len(self.view_yaw_deg) == 1 else frame])
        world = np.einsum("bij,bj->bi", matrices[:, :3, :3], tails) + matrices[:, :3, 3]
        u = math.cos(yaw) * world[:, 0] + math.sin(yaw) * world[:, 1]
        return hull_area(zip(u.tolist(), world[:, 2].tolist(), strict=True))


def hull_area(points):
    """Convex envelope of the projected tips in m², without random perturbation of collinear data."""

    def half(rows):
        h = []
        for p in rows:
            while len(h) > 1:
                a, b = h[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                h.pop()
            h.append(p)
        return h[:-1]

    ordered = sorted(set(points))
    if len(ordered) < 3:
        return 0.0
    hull = half(ordered) + half(reversed(ordered))
    return 0.5 * abs(sum(a * d - b * c for (a, b), (c, d) in zip(hull, hull[1:] + hull[:1], strict=True)))


def spread(wave, rollout, spans, plan, matrices, notes, candidates, correction, shared):
    """Search the actual resets. A larger silhouette cannot buy a deeper collision at any frame."""
    if not wave.w_spread or not wave.spin_ranges:
        return []
    solver = rollout.solver
    mask = rollout.lock_mask
    tails = solver.tail0[mask]
    checks = []

    def metric(track, first, stop):
        return sum(wave.area(track[i][mask], tails, i) for i in range(first, stop)) / (stop - first)

    for first, stop in wave.spin_ranges:
        touched = list(shared(s for s in spans if s[0] < stop and s[2] > first))
        baseline = metric(matrices, first, stop)
        best_score = -wave.w_spread * baseline
        best = None
        rejected = 0
        for target in candidates:
            trial = correction(first, stop, target, hair_only=True)
            changes, reports = {}, {}
            try:
                for span in touched:
                    rollout.chunk(span, [*plan, trial], changes, reports)
            except LayerViolation:
                rejected += 1
                continue
            if any(row["inside_mm"] > notes[i]["inside_mm"] for i, row in reports.items()):
                rejected += 1
                continue
            area = metric(changes, first, stop)
            score = (
                1e-4 * sum((v - d) ** 2 for v, d in zip(target, (0.0, 1.0, 1.0), strict=True))
                - wave.w_spread * area
            )
            if score < best_score:
                best_score = score
                best = trial, changes, reports
        if best is not None:
            pulse, changes, reports = best
            plan.append(pulse)
            for i, row in reports.items():
                matrices[i], notes[i] = changes[i], row
        checks.append(
            dict(
                first=first + 1,
                last=stop,
                area_before_m2=baseline,
                area_after_m2=metric(matrices, first, stop),
                candidates=1 + len(candidates),
                rejected=rejected,
                correction=list(best[0].target) if best else None,
            )
        )
    return checks
