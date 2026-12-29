"""Local corrections to one baked sway shot, before projection or blur.

A measurement has its own units, frames and limit. There is no exchange
rate between a millimetre of cloth intrusion and a covered iris sample.
All public frame numbers and reported candidate numbers are one-based.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Callable

import numpy as np

from ..craft.sway import Solver, body_of
from ..rig import quaternion as q
from .links import rejoin
from .response import Response, fades, quat


@dataclass(frozen=True)
class Check:
    """Measure an ordered batch of poses, independently per frame.

    Return one real, finite, nonnegative vector per named limit. Pass
    frames for a sparse observation, e.g. only beats where both eyes face
    the camera. Missing measurements never count as clear.
    """

    limits: dict[str, float]
    measure: Callable[[np.ndarray], dict[str, np.ndarray]]
    frames: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Tilt:
    """Rotate named chains in the carrier frame, starting at a zero-based link."""

    weights: dict[str, float]
    axis: tuple[float, float, float]
    degrees: float
    link_passes: int = 0
    link_recovery: float = 1.0
    from_level: int = 0


@dataclass(frozen=True)
class Relax:
    """Project contacts on the baked pose and blend back just these chains."""

    chains: tuple[str, ...]
    rounds: int
    strength: float = 1.0
    link_passes: int = 0
    link_recovery: float = 1.0
    from_level: int = 0


@dataclass(frozen=True)
class MotionBudget:
    """Caps on the correction to each link tip, relative to the original shot."""

    offset_mm: float
    speed_m_s: float
    accel_m_s2: float


@dataclass(frozen=True)
class Window:
    """Full effect from first through last, cosine ramps outside the plateau."""

    target: str
    first: int
    last: int
    span: int
    moves: tuple[Tilt | Relax, ...]


@dataclass(frozen=True)
class Excursions:
    """Find consecutive above-threshold observations on the original tape.

    A higher trigger restricts the search. It never relaxes the check itself.
    """

    target: str
    span: int
    moves: tuple[Tilt | Relax, ...]
    above: float | None = None
    peak_only: bool = False


def _number(x):
    return type(x) in (float, int) and isfinite(x)


class _Motion:
    def __init__(self, budget, sway, fps, source):
        if not isinstance(budget, MotionBudget) or any(not _number(v) or v < 0 for v in asdict(budget).values()):
            raise ValueError("expected finite nonnegative motion budgets")
        self.limits = asdict(budget)
        self.tail = np.stack([b["tail"] for b in sway.bones])
        self.rate = fps[0] / fps[1]
        self.original = self.positions(source)

    def positions(self, tape):
        links = tape[:, -len(self.tail) :]
        return np.einsum("...ij,...j->...i", links[..., :3, :3], self.tail) + links[..., :3, 3]

    def measure(self, delta):
        def peak(order):
            a = np.diff(delta, n=order, axis=0)
            return float(np.linalg.norm(a, axis=-1).max(initial=0))

        return dict(offset_mm=1000 * peak(0), speed_m_s=self.rate * peak(1), accel_m_s2=self.rate**2 * peak(2))

    def permits(self, tape, first, trial):
        # The second difference reaches two samples beyond the modified window.
        lo = max(0, first - 2)
        hi = min(first + len(trial) + 2, len(tape))
        positions = self.positions(tape[lo:hi])
        positions[first - lo : first - lo + len(trial)] = self.positions(trial)
        values = self.measure(positions - self.original[lo:hi])
        return all(values[k] <= limit for k, limit in self.limits.items())

    def audit(self, tape):
        values = self.measure(self.positions(tape) - self.original)
        if any(values[k] > v for k, v in self.limits.items()):
            raise ValueError("motion budget exceeded on replay")
        return dict(budget=self.limits, measured=values)


def _prepare(checks, n):
    limits, batches, frames = {}, [], {}
    for check in checks:
        if not check.limits or not callable(check.measure):
            raise ValueError("each check needs named limits and a measurement")
        selected = check.frames
        if selected is None:
            rows = np.arange(n)
        else:
            if not selected or any(type(i) is not int or not 1 <= i <= n for i in selected):
                raise ValueError("frames must be one-based and within the cut")
            rows = np.array(selected) - 1
            if np.any(np.diff(rows) <= 0):
                raise ValueError("frames must increase strictly")
        for name, limit in check.limits.items():
            if not isinstance(name, str) or not name or name in limits or not _number(limit) or limit < 0:
                raise ValueError("unique names and finite nonnegative limits required")
            limits[name], frames[name] = limit, rows
        batches.append((check, rows))
    if not limits:
        raise ValueError("no checks supplied")
    return limits, batches, frames


def _observe(check, poses):
    poses.flags.writeable = False
    result = check.measure(poses)
    if not isinstance(result, dict) or result.keys() != check.limits.keys():
        raise ValueError("missing or unexpected measurement")
    readings = {}
    for name, values in result.items():
        a = np.asarray(values)
        if a.shape != (len(poses),) or a.dtype.kind not in "uif":
            raise ValueError(f"{name}: expected one real number per frame")
        a = a.astype(float)
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f"{name}: invalid reading")
        readings[name] = a
    return readings


def _measure(batches, poses):
    result = {}
    for check, rows in batches:
        result.update(_observe(check, poses[rows]))
    return result


def _project(solver, poses, rounds):
    # Private scratch solver. Do not step time, change the live SwayState, or
    # use the projected positions as a starting point for another candidate.
    turns, places = body_of(solver.skeleton, poses)
    n = len(solver.tail0)
    out = []
    for pose, turn, place in zip(poses, turns, places, strict=True):
        _, root = solver.aims(turn, place)
        links = pose[-n:]
        x = np.einsum("nij,nj->ni", links[:, :3, :3], solver.tail0) + links[:, :3, 3]
        solver.x = x
        touched = np.zeros(n, bool)
        bars = solver._world_bars(turn, place)
        for _ in range(rounds):
            for c, a, d, normal in bars:
                solver._off_bar(c, x, root, a, d, normal, touched)
            for c in solver.faces:
                solver._off_face(c, x, root, turn, place, touched)
            x[:, 2] = np.maximum(x[:, 2], solver.lim.floor)
            if len(solver.walled):
                solver._off_wall(x, root, turn)
            solver._lengths(x, root)
        out.append(solver.matrices(turn, place)[:, :3, :3])
    return np.stack(out)


def _validate(sway, move):
    if isinstance(move, Tilt):
        chains = move.weights
        if not _number(move.degrees) or abs(move.degrees) > 180:
            raise ValueError("tilt must be within half a turn")
        if any(not _number(v) or not 0 < v <= 1 for v in move.weights.values()):
            raise ValueError("chain weights must be in (0, 1]")
        if len(move.axis) != 3 or not all(_number(x) for x in move.axis):
            raise ValueError("tilt requires a finite local axis")
        norm = np.linalg.norm(move.axis)
        if not 0 < norm < np.inf:
            raise ValueError("tilt requires a nonzero local axis")
    elif isinstance(move, Relax):
        chains = move.chains
        if type(move.rounds) is not int or move.rounds < 1:
            raise ValueError("contact rounds must be a positive integer")
        if not _number(move.strength) or not 0 < move.strength <= 1:
            raise ValueError("contact strength must be in (0, 1]")
    else:
        raise ValueError("unknown adjustment")
    if type(move.link_passes) is not int or move.link_passes < 0:
        raise ValueError("link passes must be a nonnegative integer")
    if not _number(move.link_recovery) or not 0 <= move.link_recovery <= 1:
        raise ValueError("link recovery must be in [0, 1]")
    if move.link_recovery != 1 and not move.link_passes:
        raise ValueError("link recovery requires link passes")
    if not chains or len(set(chains)) != len(chains) or not set(chains) <= sway.chains.keys():
        raise ValueError("expected distinct sway chains")
    if type(move.from_level) is not int or any(
        not 0 <= move.from_level < len(sway.chains[name].bones) for name in chains
    ):
        raise ValueError("starting link must exist in every selected chain")


def _regions(sway, windows, limits, frames, before):
    for spec in windows:
        if not isinstance(spec, (Window, Excursions)) or spec.target not in frames:
            raise ValueError("unknown correction target")
        if type(spec.span) is not int or spec.span < 1 or not spec.moves:
            raise ValueError("invalid correction window")
        for move in spec.moves:
            _validate(sway, move)
        if isinstance(spec, Window):
            yield spec
            continue
        key = spec.target
        threshold = limits[key] if spec.above is None else spec.above
        if not _number(threshold) or threshold < limits[key] or type(spec.peak_only) is not bool:
            raise ValueError("invalid excursion trigger")
        hits = np.flatnonzero(before[key] > threshold)
        if not len(hits):
            continue
        gaps = np.flatnonzero(np.diff(frames[key][hits]) > 1) + 1
        for block in np.split(hits, gaps):
            if spec.peak_only:
                block = [block[np.argmax(before[key][block])]]
            start, stop = (int(frames[key][i]) + 1 for i in (block[0], block[-1]))
            yield Window(key, start, stop, spec.span, spec.moves)


def _propose(sk, sway, fps, tape, weights, move):
    chains = move.weights if isinstance(move, Tilt) else move.chains
    start = len(sk.names) - len(sway.bones)
    ids = np.array(
        [start + i for i, b in enumerate(sway.bones) if b["chain"] in chains and b["level"] >= move.from_level]
    )
    fit = Response(sk, sway, tape, ids)
    base = tape[:, ids, :3, :3]
    solver = Solver(sway, sk, fps) if move.link_passes else None
    if isinstance(move, Tilt):
        factors = np.array([move.weights[sway.bones[i - start]["chain"]] for i in ids])
        axis = fit.base @ (np.asarray(move.axis, float) / np.linalg.norm(move.axis))
        angle = move.degrees * weights[:, None] * factors
        orientation = q.matrix(q.about(axis, angle)) @ base
    else:
        projected = _project(solver or Solver(sway, sk, fps), tape, move.rounds)
        target = projected[:, ids - start]
        orientation = q.matrix(q.slerp(quat(base), quat(target), move.strength * weights[:, None]))
    trial = fit.rebuild(orientation, np.arange(len(tape)))
    if solver is not None:
        trial = rejoin(sway, fit, trial, weights * move.link_recovery, move.link_passes, solver.bend)
    if not np.isfinite(trial).all():
        raise ValueError("non-finite proposal")
    return trial


def _score(values, limit):
    excess = np.maximum(0, values - limit)
    return (float(excess.max()), int(np.count_nonzero(excess)), float(excess.sum()))


def _summary(data, limit):
    return dict(peak=float(data.max()), over=int((data > limit).sum()), values=data.tolist())


def _compare(batches, first, poses, current):
    # Window boundaries need not coincide with a sparse check's first or last observation.
    updated = current.copy()
    for check, rows in batches:
        loc = np.flatnonzero((first <= rows) & (rows < first + len(poses)))
        if not len(loc):
            continue
        readings = _observe(check, poses[rows[loc] - first])
        for name, limit in check.limits.items():
            values = current[name].copy()
            if np.any(readings[name] > np.maximum(limit, values[loc])):
                return None, name
            values[loc] = readings[name]
            updated[name] = values
    return updated, None


def _select(sk, sway, fps, tape, spec, limits, batches, frames, current, motion):
    start, stop, span = spec.first, spec.last, spec.span
    key = spec.target
    if any(type(i) is not int for i in (start, stop)) or not 1 <= start <= stop <= len(tape):
        raise ValueError("invalid correction window")
    if not np.any((frames[key] >= start - 1) & (frames[key] < stop)):
        raise ValueError("no observation of target on the plateau")
    mask = np.zeros(len(tape), bool)
    mask[start - 1 : stop] = True
    weight = fades(mask, span)
    rows = np.flatnonzero(weight > 0)
    first = int(rows[0])
    high = int(rows[-1]) + 1
    limit = limits[key]
    score = _score(current[key], limit)
    best, best_data, chosen = None, current, None
    blocked = []
    for number, move in enumerate(spec.moves, 1):
        trial = _propose(sk, sway, fps, tape[rows], weight[rows], move)
        if motion is not None and not motion.permits(tape, first, trial):
            blocked.append("motion_budget")
            continue
        readings, reason = _compare(batches, first, trial, current)
        blocked.append(reason)
        if readings is not None:
            rank = _score(readings[key], limit)
            if rank < score:
                score, best, best_data, chosen = rank, trial, readings, number
    if best is not None:
        tape[rows] = best
    selected = spec.moves[chosen - 1] if chosen else None
    event = dict(
        target=key,
        first=start,
        last=stop,
        span=span,
        affected=[first + 1, high],
        chosen=chosen,
        blocked_by=blocked,
        selected=dict(kind=type(selected).__name__, **asdict(selected)) if selected else None,
    )
    return best_data, event


def fit(sk, sway, fps, matrices, checks, windows, *, budget=None):
    """Return a new pose tape and an audit. No change to authored animation or live solver.

    The target's peak excess, count and total excess rank safe alternatives
    lexicographically. Every observation, including other channels on the two
    ramps, must stay within its limit or improve on its previous violation.
    """
    if len(fps) != 2 or any(type(k) is not int or k <= 0 for k in fps):
        raise ValueError("fps requires a positive integer ratio")
    source = np.asarray(matrices)
    if (
        source.ndim != 4
        or source.shape[1:] != (len(sk.names), 4, 4)
        or not len(source)
        or source.dtype.kind != "f"
        or not np.isfinite(source).all()
    ):
        raise ValueError("expected a nonempty finite pose tape")
    r = source[..., :3, :3]
    if (
        not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=1e-6, rtol=0)
        or (np.linalg.det(r) <= 0).any()
        or not np.all(source[..., 3, :] == [0, 0, 0, 1])
    ):
        raise ValueError("expected proper rigid transforms before camera exaggeration")
    if not sway.bones or sk.names[-len(sway.bones) :] != [b["name"] for b in sway.bones]:
        raise ValueError("skeleton and sway bones disagree")
    limits, batches, frames = _prepare(checks, len(source))
    motion = _Motion(budget, sway, fps, source) if budget is not None else None
    tape = source.copy()
    before = current = _measure(batches, tape)
    events = []
    for spec in _regions(sway, windows, limits, frames, before):
        current, event = _select(sk, sway, fps, tape, spec, limits, batches, frames, current, motion)
        events.append(event)
    final = _measure(batches, tape)
    report = {}
    for key, limit in limits.items():
        if not np.array_equal(current[key], final[key]):
            raise ValueError(f"{key}: measurement changed on full replay")
        report[key] = dict(
            limit=limit,
            frames=(frames[key] + 1).tolist(),
            unobserved=len(tape) - len(frames[key]),
            before=_summary(before[key], limit),
            after=_summary(final[key], limit),
        )
    observed_clear = all(np.all(final[key] <= limit) for key, limit in limits.items())
    return tape, dict(
        schema_version="sway-clearance/0.1",
        accepted=False,
        motion=motion.audit(tape) if motion is not None else None,
        observed_clear=observed_clear,
        all_clear=observed_clear and all(not row["unobserved"] for row in report.values()),
        checks=report,
        windows=events,
    )
