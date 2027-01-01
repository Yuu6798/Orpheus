"""Independent one-second Sway chunks and local, deterministic parameter trials.

Indexes are zero-based and intervals half-open internally. Only the audit uses
one-based frame numbers. No candidate touches the animated body or its keys.
"""

import math
from bisect import insort
from copy import copy
from dataclasses import dataclass
from itertools import groupby, product

import numpy as np

from ..craft.sway import WORST, Solver, worst
from .hair import HairWave, spread
from .layer_guard import LayerViolation

FADE_S = 0.2
GRID = tuple(product((0.0, -0.2, 0.25), (1.0, 0.85, 1.2), (1.0, 0.8, 1.2)))
FIRST = tuple(p for p in GRID if p[2] == 1.0)
REST = FIRST[0]


@dataclass(frozen=True)
class Options:
    limit_mm: float = 0.5
    lead_s: float = 1.0
    warmup_s: float = 3.0
    hair_wave: HairWave | None = None
    shooting: bool = False
    jobs: int = 1

    @classmethod
    def parse(cls, values, laps):
        if type(laps) is not int or laps < 1:
            raise ValueError("lookahead requires positive laps")
        if isinstance(values, dict) and values.get("solver") == "shooting":
            if set(values) - {"solver", "jobs", "limit_mm", "hair_wave"}:
                raise ValueError("shooting lookahead expects only jobs, limit_mm and hair_wave")
            jobs = values.get("jobs", 1)
            if type(jobs) is not int or not 1 <= jobs <= 8:
                raise ValueError("shooting lookahead jobs must be between 1 and 8")
            limit = values.get("limit_mm", 0.5)
            if type(limit) not in (float, int) or not math.isfinite(limit) or limit < 0:
                raise ValueError("invalid lookahead limit_mm")
            wave = HairWave.parse(values["hair_wave"]) if "hair_wave" in values else None
            return cls(limit_mm=limit, warmup_s=0, shooting=True, jobs=jobs, hair_wave=wave)
        if laps != 1:
            raise ValueError("lookahead requires a non-looping clip (laps=1) or solver=shooting")
        if not isinstance(values, dict) or set(values) - {"lead_s", "warmup_s", "limit_mm", "hair_wave"}:
            raise ValueError("lookahead expects limit_mm, lead_s, warmup_s or hair_wave")
        values = dict(values)
        wave = HairWave.parse(values.pop("hair_wave")) if "hair_wave" in values else None
        for name, value in values.items():
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value < 0
                or (name == "lead_s" and not value)
            ):
                raise ValueError(f"invalid lookahead {name}")
        return cls(**values, hair_wave=wave)


def chunks(n, fps, warmup_s):
    """Calculate each boundary from absolute time, avoiding drift at e.g. 30000/1001."""
    num, den = fps
    first = 0
    while first < n:
        second = first * den // num
        stop = min(n, ((second + 1) * num + den - 1) // den)
        warm = max(0, math.ceil((second - warmup_s) * num / den))
        yield warm, first, stop
        first = stop


def shared_starts(spans):
    """Adjacent chunks starting from the very same reset can share their prefix."""
    for warm, group in groupby(spans, key=lambda span: span[0]):
        block = list(group)
        yield warm, block[0][1], block[-1][2]


def peaks(depths, limit):
    """One marker per contiguous excursion, earliest maximum at ties."""
    above = np.asarray(depths) > limit
    edges = np.flatnonzero(np.diff(above, prepend=False, append=False))
    for first, stop in edges.reshape(-1, 2):
        yield int(first + np.argmax(depths[first:stop]))


@dataclass(frozen=True)
class SwayState:
    x: np.ndarray
    old: np.ndarray
    root: np.ndarray

    @classmethod
    def capture(cls, solver):
        return cls(solver.x.copy(), solver.old.copy(), solver.root.copy())

    def restore(self, solver):
        solver.x, solver.old, solver.root = self.x.copy(), self.old.copy(), self.root.copy()


@dataclass(frozen=True)
class Correction:
    start: int
    stop: int
    target: tuple
    hair_only: bool = False

    def weight(self, time, fps):
        # The ramp runs on physics ticks. Even overlapping corrections join smoothly.
        def ramp(distance):
            a = min(1.0, max(0.0, distance * fps[1] / fps[0] / FADE_S))
            return 0.5 - 0.5 * math.cos(math.pi * a)

        # A short or truncated pulse can have overlapping ramps. Their product has
        # a continuous first derivative even where they cross.
        return ramp(time - self.start) * ramp(self.stop - time)


class Rollout:
    def __init__(self, sway, skeleton, fps, turn, place, air, hz, *, way=None):
        config = copy(sway)
        config.rate = hz
        self.solver = solver = Solver(config, skeleton, fps)
        if sway.lookahead and sway.lookahead.hair_wave is not None:
            solver.wind_phase, self.lock_mask = sway.lookahead.hair_wave.bind(sway, len(turn))
        self.fps, self.turn, self.place, self.air = fps, turn, place, air
        self.way = way
        self.settle = round(sway.settle * fps[0] / fps[1])
        self.default = solver.stiff, solver.pull, solver.damp
        self.omega = 2 * math.pi * np.array([b["hz"] for b in sway.bones]) * solver.dt
        self.damping = np.array([b["damping"] for b in sway.bones])

    def drive(self, index, plan):
        s = self.solver
        active = [c for c in plan if c.start <= index < c.stop]
        s.stiff, s.pull, s.damp = self.default
        if not active:
            return None

        def set_tick(tick):
            stiff, damp, hz = REST
            for c in active:
                w = c.weight(index + tick / s.ticks, self.fps)
                if c.hair_only:
                    w = w * self.lock_mask
                stiff += w * (c.target[0] - stiff)
                damp += w * (c.target[1] - damp)
                hz += w * (c.target[2] - hz)
            omega = self.omega * hz
            s.stiff = np.clip(self.default[0] + stiff, 0, 1)
            s.pull = np.minimum(omega * omega, 1.0)
            s.damp = np.exp(-2 * self.damping * damp * omega)

        return set_tick

    def step(self, index, warm, plan):
        before = max(warm, index - 1)
        now = self.turn[index], self.place[index]
        self.solver.frame(
            (self.turn[before], self.place[before]),
            now,
            self.air[index],
            drive=self.drive(index, plan),
            index=index,
            travel=None if self.way is None else (self.way[before], self.way[index]),
        )
        return now

    def prepare(self, warm, first, plan):
        """Warm once, stopping immediately *before* first. Never read warm-1."""
        s = self.solver
        s.stiff, s.pull, s.damp = self.default
        initial = self.turn[warm], self.place[warm]
        s.reset(*initial)
        if warm == 0:
            for i in range(-self.settle, 0):
                s.frame(
                    initial,
                    initial,
                    (0.0, 0.0),
                    index=i,
                    travel=None if self.way is None else (self.way[0], self.way[0]),
                )
        for i in range(warm, first):
            self.step(i, warm, plan)
        return SwayState.capture(s)

    def chunk(self, span, plan, matrices, notes):
        warm, first, stop = span
        self.prepare(warm, first, plan)
        for i in range(first, stop):
            now = self.step(i, warm, plan)
            matrices[i] = self.solver.matrices(*now)
            notes[i] = self.solver.look(*now)

    def trials(self, window, plan, keep=None):
        """Score in candidate order. With a rank limit, return infinity for proven losers.

        A prefix maximum can only increase. Once it ties the last retained score,
        the older candidate wins the tie. Callers needing every exact score leave
        the limit unset. No partial simulation is used for playback.
        """
        if keep is not None and (type(keep) is not int or keep < 1):
            raise ValueError("keep must be a positive integer")
        warm, first, stop = window
        fork = self.prepare(warm, first, plan)
        best = []

        def score(target):
            fork.restore(self.solver)
            path = plan if target == REST else [*plan, Correction(first, stop, target)]
            maximum = 0.0
            for i in range(first, stop):
                try:
                    now = self.step(i, warm, path)
                except LayerViolation:
                    return math.inf
                maximum = max(maximum, self.solver.look(*now)["inside_mm"])
                if len(best) == keep and maximum >= best[-1]:
                    return math.inf
            if keep is not None:
                insort(best, maximum)
                del best[keep:]
            return maximum

        return score


def choose(fine, coarse, window, plan, limit):
    try:
        measure = fine.trials(window, plan, 1)
    except LayerViolation:
        # Independent warm-ups can differ from the already feasible clip.
        return REST, 0, []
    scores = {p: measure(p) for p in FIRST}
    shortlist = []
    if min(scores.values()) > limit:
        try:
            cheap = coarse().trials(window, plan, 3)
        except LayerViolation:
            # A 120 Hz warm-up need not be feasible at the same start pose.
            pass
        else:
            shortlist = sorted(GRID, key=cheap)[:3]
        for p in shortlist:
            if p not in scores:
                scores[p] = measure(p)
    # Dict insertion order and stable sorting keep the original on an exact tie.
    return min(scores, key=scores.__getitem__), len(scores), shortlist


def depths(notes):
    return [row["inside_mm"] for row in notes]


def solve(sway, skeleton, fps, turn, place, air, options, *, way=None):
    """Evaluate one clip. Recompute only chunks whose output or lead-in intersects a chosen pulse."""
    if options.shooting:
        from .anticipation import solve_clip

        return solve_clip(sway, skeleton, fps, turn, place, air, options, way)
    n = len(turn)
    fine = Rollout(sway, skeleton, fps, turn, place, air, max(240, sway.rate), way=way)
    spans = list(chunks(n, fps, options.warmup_s))
    matrices = np.empty((n, len(sway.bones), 4, 4))
    notes = [{} for _ in range(n)]
    for span in shared_starts(spans):
        fine.chunk(span, [], matrices, notes)

    before = depths(notes)
    limit = options.limit_mm
    lead = max(1, round(options.lead_s * fps[0] / fps[1]))
    plan, events = [], []

    def coarse():
        return Rollout(sway, skeleton, fps, turn, place, air, 120, way=way)

    for peak in peaks(before, limit):
        if notes[peak]["inside_mm"] <= limit:
            continue
        first, stop = max(0, peak - lead), min(n, peak + lead)
        warm = next(w for w, a, b in spans if a <= peak < b)
        window = min(first, warm), first, stop
        best, exact, shortlist = choose(fine, coarse, window, plan, limit)
        changed = []
        if best != REST:
            trial = [*plan, Correction(first, stop, best)]
            touched = [span for span in spans if span[0] < stop and span[2] > first]
            # Final check uses the actual independent resets, including the trailing warm-ups.
            candidate, reports = {}, {}
            try:
                for span in shared_starts(touched):
                    fine.chunk(span, trial, candidate, reports)
            except LayerViolation:
                # Do not install a partial replay or replace a feasible baseline.
                best = REST
            if best != REST and _improves(notes, reports, first, stop, limit):
                plan = trial
                for i, row in reports.items():
                    matrices[i], notes[i] = candidate[i], row
                changed = [a + 1 for _, a, _ in touched]
            else:
                best = REST
        events.append(
            dict(
                frame=peak + 1,
                first=first + 1,
                last=stop,
                before_mm=before[peak],
                stiff_delta=best[0],
                damping_scale=best[1],
                hz_scale=best[2],
                fine_candidates=exact,
                coarse_candidates=len(GRID) if shortlist else 0,
                shortlist=shortlist,
                recomputed_from_frames=changed,
            )
        )
    wave = options.hair_wave
    turns = spread(wave, fine, spans, plan, matrices, notes, FIRST[1:], Correction, shared_starts) if wave else []
    after = depths(notes)
    for event in events:
        event["after_mm"] = after[event["frame"] - 1]
    audit = dict(
        schema_version="lookahead-audit/0.1",
        accepted=False,
        fps=fps,
        limit_mm=limit,
        lead_s=options.lead_s,
        warmup_s=options.warmup_s,
        transition_s=FADE_S,
        chunk_start_frames=[a + 1 for _, a, _ in spans],
        ticks_per_frame=fine.solver.ticks,
        before_mm=max(before),
        after_mm=max(after),
        events=events,
        remaining=[dict(frame=i + 1, inside_mm=after[i]) for i in peaks(after, limit)],
    )
    if wave:
        audit["hair_wave"] = dict(
            chains=list(wave.chains), travel_rad=wave.travel_rad, w_spread=wave.w_spread, turns=turns
        )
    return matrices, dict(
        bones=len(sway.bones), ticks=fine.solver.ticks, lookahead=audit, **{k: worst(k, notes) for k in WORST}
    )


def _improves(current, trial, first, stop, limit):
    old = max(n["inside_mm"] for n in current[first:stop])
    new = max(trial[i]["inside_mm"] for i in range(first, stop))
    return new < old and all(
        row["inside_mm"] <= max(limit, current[i]["inside_mm"])
        for i, row in trial.items()
        if i < first or i >= stop
    )
