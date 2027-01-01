"""Continuous 3-D Sway with a reduced, per-link contact response.

Only the tangent predictor separates the links. The authoritative pass is the
coupled Verlet solver, including length, cloth and body constraints at each tick.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..craft.sway import WORST, worst
from ..workers import pool, worker_count
from .avoidance import minimum_action
from .coupled import predictors, resolve
from .layer_guard import LayerViolation
from .lookahead import FIRST, REST, Correction, Rollout, SwayState, peaks


@lru_cache(maxsize=64)
def _response(length, dt, pull, damp):
    """Free endpoint and impulse response of a damped Verlet link.

    Express the previous position as x - dt*v. The state then has two
    rows (position, velocity), each with three world coordinates.
    """
    keep = 1 - pull
    step = np.array([[keep, dt * damp * keep], [-pull / dt, damp * keep]])
    powers = np.empty((length + 1, 2, 2))
    powers[0] = np.eye(2)
    for k in range(length):
        powers[k + 1] = step @ powers[k]
    impulse = powers[:-1] @ (keep * np.array([dt**2, dt]))
    return powers, impulse


def _segment(task):
    length, dt, params, contacts, start = task
    forces = {}
    end = np.empty_like(start)
    tangent = np.empty((len(start), 2, 2))
    for i, (bone, pull, damp) in enumerate(params):
        powers, response = _response(length, dt, pull, damp)
        tangent[i] = powers[-1]
        end[i] = powers[-1] @ start[i]
        if bone not in contacts:
            continue
        # Constrain the largest observed deficits first, in a bounded
        # scratch matrix. Every original constraint is measured on replay.
        rows = sorted(contacts[bone], key=lambda r: -r[1])[:32]
        g = np.zeros((len(rows), length, 3))
        target = np.empty(len(rows))
        for j, (tick, depth, normal) in enumerate(rows):
            target[j] = 1000 * (depth - normal @ (powers[tick, 0] @ start[i]))
            g[j, :tick] = 1000 * response[:tick, 0][::-1, None] * normal
        if target.max() <= 0:
            continue
        force = minimum_action(g.reshape(len(rows), -1), target).reshape(length, 3)
        end[i] += response[::-1].T @ force
        forces[bone] = force
    return end, tangent, forces


def _actions(solver, spans, samples, options):
    """Three updates of action and seams, with a free terminal boundary."""
    problems = []
    affected = set()
    for first, stop in spans:
        block = {}
        for k in range(first, stop):
            for bone, (depth, normal) in samples[k].items():
                if depth * 1000 > options.limit_mm and np.linalg.norm(normal) > 1e-9:
                    tick = (k - first + 1) * solver.ticks
                    block.setdefault(bone, []).append((tick, depth, normal))
                    affected.add(bone)
        problems.append(((stop - first) * solver.ticks, block))
    if not affected:
        return {}, 0
    params = [(i, float(solver.pull[i]), float(solver.damp[i])) for i in sorted(affected)]
    starts = np.zeros((len(spans), len(params), 2, 3))
    count = worker_count(options.jobs, len(spans), 192 << 20)
    with pool(count, None) if count > 1 else nullcontext() as executor:
        dispatch = executor.map if executor else map
        for _ in range(min(4, len(spans))):
            tasks = (
                (length, solver.dt, params, rows, start)
                for (length, rows), start in zip(problems, starts, strict=True)
            )
            results = list(dispatch(_segment, tasks))
            # For fixed actions the response is affine. Forward block
            # substitution therefore closes the seams in one update.
            correction = np.zeros_like(starts[0])
            for i, (end, tangent, _) in enumerate(results[:-1]):
                correction = (end - starts[i + 1]) + tangent @ correction
                starts[i + 1] += correction
            if len(spans) == 1 or all(not p[1] for p in problems[1:]):
                break
    actions = {}
    for (first, _stop), (_, _, forces) in zip(spans, results, strict=True):
        if not forces:
            continue
        indices = np.array(list(forces))
        block = np.stack(list(forces.values()), axis=1)
        if not np.isfinite(block).all():
            raise ValueError("non-finite lookahead action")
        for i, first_tick in enumerate(range(0, len(block), solver.ticks)):
            actions[first + i] = (indices, block[first_tick : first_tick + solver.ticks])
    return actions, len(affected)


@dataclass
class _Clip:
    poses: np.ndarray
    notes: list
    depths: np.ndarray
    impulse_mm: np.ndarray
    lap_position_mm: float
    lap_velocity_mm_s: float


def _play(roll, initial, laps, actions, scale, samples=None, *, constraints=None, pulses=()):
    """Settle once before calling this function. Never reset at a cut in the solver grid."""
    s = roll.solver
    initial.restore(s)
    s.stiff, s.pull, s.damp = roll.default
    n = len(roll.turn)
    poses = np.empty((n, len(s.x), 4, 4))
    notes = []
    depths = np.empty(n * laps)
    impulse = np.zeros(n * laps)
    lap_start = initial
    for step in range(n * laps):
        if step == (laps - 1) * n:
            lap_start = SwayState.capture(s)
        i = step % n
        prev = (step - 1) % n if step else 0
        now = roll.turn[i], roll.place[i]
        travel = None if roll.way is None else (roll.way[prev], roll.way[i])
        action = actions.get(step)
        wind = roll.drive(i, pulses) if pulses else None

        def drive(tick, selected=action, hair=wind):
            if hair:
                hair(tick)
            if selected:
                indices, values = selected
                s.action = (indices, scale * values[tick - 1])

        s.action = None
        s.frame(
            (roll.turn[prev], roll.place[prev]),
            now,
            roll.air[i],
            index=i,
            travel=travel,
            drive=drive if action or wind else None,
        )
        contacts = []
        row = s.measure(*now, contacts)
        if samples is not None:
            samples.append(predictors(s, contacts) if contacts else {})
        if constraints:
            limit, separation = constraints
            if row["inside_mm"] > limit or row["apart_mm"] > separation:
                impulse[step] = resolve(s, now, row, contacts, limit, separation)
                row = s.look(*now)
        depths[step] = row["inside_mm"]
        if step >= (laps - 1) * n:
            poses[i] = s.matrices(*now)
            notes.append(row)
    s.action = None
    if not np.isfinite(poses).all() or not np.isfinite(depths).all():
        raise ValueError("non-finite Sway trajectory")
    return _Clip(
        poses,
        notes,
        depths,
        impulse,
        float(np.linalg.norm(s.x - lap_start.x, axis=1).max() * 1000),
        float(np.linalg.norm((s.x - s.old) - (lap_start.x - lap_start.old), axis=1).max() * 1000 / s.dt),
    )


def _apart(clip):
    return max(0.0, max(row["apart_mm"] for row in clip.notes))


def _improves(base, trial, best, n, limit):
    """Never open a new breach, even in a lap preceding the delivered one."""
    before, after = base.depths, trial.depths
    return (
        after[-n:].max() < best.depths[-n:].max()
        and np.all(after <= np.maximum(before, limit))
        and _apart(trial) <= _apart(base) + 1e-6
    )


def _spread(wave, roll, clip, replay):
    """A wind change persists beyond a marked turn. Recheck the entire trajectory."""
    turns, plan = [], []
    mask = roll.lock_mask
    tails = roll.solver.tail0[mask]

    def area(result, first, stop):
        return sum(wave.area(result.poses[i, mask], tails, i) for i in range(first, stop)) / (stop - first)

    for first, stop in wave.spin_ranges if wave.w_spread else ():
        baseline = area(clip, first, stop)
        best_score = -wave.w_spread * baseline
        best, choice, rejected = clip, None, 0
        for target in FIRST[1:]:
            pulse = Correction(first, stop, target, hair_only=True)
            try:
                trial = replay([*plan, pulse])
            except LayerViolation:
                rejected += 1
                continue
            if np.any(trial.depths > clip.depths) or _apart(trial) > _apart(clip) + 1e-6:
                rejected += 1
                continue
            change = sum((v - d) ** 2 for v, d in zip(target, REST, strict=True))
            score = 1e-4 * change - wave.w_spread * area(trial, first, stop)
            if score < best_score:
                best_score, best, choice = score, trial, pulse
        clip = best
        if choice:
            plan.append(choice)
        turns.append(
            dict(
                first=first + 1,
                last=stop,
                area_before_m2=baseline,
                area_after_m2=area(clip, first, stop),
                candidates=len(FIRST),
                rejected=rejected,
                correction=list(choice.target) if choice else None,
            )
        )
    return clip, turns


def solve_clip(sway, skeleton, fps, turn, place, air, options, way):
    roll = Rollout(sway, skeleton, fps, turn, place, air, max(240, sway.rate), way=way)
    n = len(turn)
    laps = sway.laps
    initial = roll.prepare(0, 0, [])
    samples = []
    base = _play(roll, initial, laps, {}, 0.0, samples)
    firsts = sorted(
        {(k * 2 * fps[0] + fps[1] - 1) // fps[1] for k in range((n * laps - 1) * fps[1] // (2 * fps[0]) + 1)}
    )
    spans = list(zip(firsts, firsts[1:] + [n * laps], strict=True))
    actions, active = _actions(roll.solver, spans, samples, options)
    result, gain = base, 0.0
    limit = options.limit_mm
    if base.depths[-n:].max() > limit:
        for strength in (1.0, 0.5) if actions else (0.0,):
            try:
                trial = _play(roll, initial, laps, actions, strength, constraints=(limit, _apart(base)))
            except LayerViolation:
                continue
            if _improves(base, trial, result, n, limit):
                result, gain = trial, strength
                if result.depths[-n:].max() <= limit:
                    break
    wave = options.hair_wave
    if wave:
        constraints = None if result is base else (limit, _apart(base))

        def replay(pulses):
            return _play(roll, initial, laps, actions, gain, constraints=constraints, pulses=pulses)

        result, turns = _spread(wave, roll, result, replay)
    before, after = base.depths[-n:], result.depths[-n:]
    audit = dict(
        schema_version="lookahead-audit/1.0",
        solver="shooting",
        accepted=False,
        fps=fps,
        limit_mm=limit,
        warmup_s=0.0,
        settle_frames=roll.settle,
        laps=laps,
        chunk_start_frames=[k + 1 for k in firsts],
        ticks_per_frame=roll.solver.ticks,
        before_mm=float(before.max()),
        after_mm=float(after.max()),
        action_scale=gain,
        controlled_links=active if gain else 0,
        proposed_links=active,
        residual_frames=int(np.count_nonzero(result.impulse_mm[-n:])),
        max_residual_step_mm=float(result.impulse_mm[-n:].max()),
        before_apart_mm=_apart(base),
        after_apart_mm=_apart(result),
        above_limit_before=int(np.count_nonzero(before > limit)),
        above_limit_after=int(np.count_nonzero(after > limit)),
        worsened_frames=(np.flatnonzero(after > np.maximum(limit, before)) + 1).tolist(),
        technical_pass=bool(after.max() <= limit),
        contacts_tested=False,
        events=[
            dict(frame=i + 1, before_mm=float(before[i]), after_mm=float(after[i])) for i in peaks(before, limit)
        ],
        remaining=[dict(frame=i + 1, inside_mm=float(after[i])) for i in peaks(after, limit)],
    )
    if laps > 1:
        audit.update(lap_position_mm=result.lap_position_mm, lap_velocity_mm_s=result.lap_velocity_mm_s)
    if wave:
        audit["hair_wave"] = dict(
            chains=list(wave.chains), travel_rad=wave.travel_rad, w_spread=wave.w_spread, turns=turns
        )
    return result.poses, dict(
        bones=len(sway.bones),
        ticks=roll.solver.ticks,
        lookahead=audit,
        **{k: worst(k, result.notes) for k in WORST},
    )
