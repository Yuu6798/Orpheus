"""Versioned, local-only score fitting, replay and prescribed-drive experiments."""

from functools import partial

import numpy as np

from ..contract import destination, digest, hashes, write
from ..physics.avoidance import WALL_LIMIT_MM
from ..physics.controlled import controlled, forward_controlled, windows
from ..physics.shooting import LINKS, RATE, WINDOW, sample
from .branches import (
    DEFAULT_LOOKAHEAD_S,
    DEFAULT_OOD_THRESHOLD_MM,
    settled_until_tick,
    solve_branch_fallback,
)
from .inference import infer
from .primitives import DELTA, dictionary, drive_from
from .score import MAX_TICKS, _baselines, _columns, _number, _rows, _settings, _stats

VERSION = "daedalus-sway-score/1.0"
COMMON = {
    "schema_version",
    "rate",
    "units",
    "frames",
    "limit_m",
    "frequencies_hz",
    "pins",
    "wall",
    "profile",
    "boundary",
    "laps",
    "pin_tolerance_mm",
    "ood_threshold_mm",
    "lookahead_s",
    "branch_fallback",
    "settled_until_s",
    "settled_until_tick",
}


def _wall(spec, frames):
    if spec is None:
        return (), np.zeros(frames + 1), 0.0
    if not isinstance(spec, dict) or set(spec) - {"links", "lower_m", "margin_mm"}:
        raise ValueError("expected a lower wall with links, lower_m and optional margin_mm")
    links = spec.get("links")
    if (
        not isinstance(links, list)
        or not links
        or any(type(i) is not int or not 0 <= i < LINKS for i in links)
        or len(links) != len(set(links))
    ):
        raise ValueError("wall links must be distinct integers from 0 to 7")
    margin = spec.get("margin_mm", 2.0)
    if not _number(margin) or margin <= 0:
        raise ValueError("wall margin_mm must be positive")
    lower = spec.get("lower_m")
    if _number(lower):
        track = np.full(frames + 1, float(lower))
    else:
        if not isinstance(lower, list) or not 2 <= len(lower) <= frames + 1:
            raise ValueError("lower_m must be a number or [tick, metres] knots")
        previous = -1
        for row in lower:
            if (
                not isinstance(row, list)
                or len(row) != 2
                or type(row[0]) is not int
                or not previous < row[0] <= frames
                or not _number(row[1])
            ):
                raise ValueError("invalid or unordered wall knot")
            previous = row[0]
        if lower[0][0] != 0 or lower[-1][0] != frames:
            raise ValueError("wall knots must cover tick 0 through the terminal tick")
        track = np.interp(np.arange(frames + 1), *np.asarray(lower).T)
    return tuple(sorted(links)), track, margin * 0.001


def _validate(data):
    modes = {"observations", "coefficients", "drive_m"}.intersection(data)
    if len(modes) != 1:
        raise ValueError("provide exactly one of observations, coefficients or drive_m")
    mode = modes.pop()
    fitting = mode == "observations"
    if data.keys() - COMMON - {mode} - ({"observed_frames", "check"} if fitting else set()):
        raise ValueError("unknown or mixed score options")
    frames, laps = data.get("frames"), data.get("laps", 1)
    if type(frames) is not int or not 2 <= frames <= MAX_TICKS:
        raise ValueError("frames must be a tick count between 2 and 14400")
    if type(laps) is not int or laps < 1 or frames * laps > 10 * MAX_TICKS:
        raise ValueError("laps must be positive, at most 10 minutes total")
    profile, boundary = data.get("profile", "whip"), data.get("boundary", "rest")
    if profile not in ("whip", "sway") or boundary not in ("rest", "periodic"):
        raise ValueError("unknown chain profile or boundary")
    if fitting and (profile != "whip" or boundary != "rest" or laps != 1):
        raise ValueError("fit one whip drive from rest, then replay for loops or a different profile")
    tol = data.get("pin_tolerance_mm", 1000 * DELTA)
    if not _number(tol) or tol < 0:
        raise ValueError("invalid pin_tolerance_mm")
    ood_tol = data.get("ood_threshold_mm", DEFAULT_OOD_THRESHOLD_MM)
    if not _number(ood_tol) or ood_tol < 0:
        raise ValueError("invalid ood_threshold_mm")
    lookahead_s = data.get("lookahead_s", DEFAULT_LOOKAHEAD_S)
    if not _number(lookahead_s) or lookahead_s < 0:
        raise ValueError("invalid lookahead_s")
    branch_fallback = data.get("branch_fallback", False)
    if type(branch_fallback) is not bool:
        raise ValueError("branch_fallback must be boolean")
    settled_s = data.get("settled_until_s")
    if settled_s is not None and (not _number(settled_s) or settled_s < 0):
        raise ValueError("invalid settled_until_s")
    settled_tick = data.get("settled_until_tick")
    if settled_tick is not None and (type(settled_tick) is not int or not 0 <= settled_tick <= frames):
        raise ValueError("invalid settled_until_tick")
    return mode, frames, laps, profile, boundary, tol, float(ood_tol), float(lookahead_s), branch_fallback


def _points(data, frames):
    observed = data.get("observed_frames", frames)
    if type(observed) is not int or not 1 <= observed <= frames:
        raise ValueError("invalid observed_frames")
    observations = _rows(data, "observations")
    pins = _rows(data, "pins")
    check = _rows(data, "check")
    train = sorted(observations + pins)
    if any(k >= observed for k, _, _ in observations):
        raise ValueError("future observations must be declared as pins or held out")
    if any(k >= frames for k, _, _ in train + check):
        raise ValueError("point outside score")
    if len({(k, i) for k, i, _ in train + check}) != len(train) + len(check):
        raise ValueError("duplicate tick and link")
    times = {k for k, _, _ in train}
    if "observations" in data and (len(times) < 2 or len(train) > MAX_TICKS):
        raise ValueError("need at least two sampling times and at most 14400 training points")
    if times.intersection(k for k, _, _ in check):
        raise ValueError("check ticks must be held out from all links")
    return observed, train, pins, check


def _settled_horizon(mode, data, observed, pins, lookahead_s):
    if mode != "observations":
        return data.get("settled_until_tick"), data.get("settled_until_s")
    max_obs_boundary = (observed // WINDOW) * WINDOW
    future_pins = [r for r in pins if r[0] >= observed]
    if future_pins:
        first_future = int(min(r[0] for r in future_pins))
        tick, _ = settled_until_tick(first_future, lookahead_s=lookahead_s)
        tick = min(tick, max_obs_boundary)
    else:
        tick = max_obs_boundary
    return tick, round(tick / RATE, 6)


def _compose(data, frames, freqs, limit, train, pins, observed, contact_links, simulate):
    if "drive_m" in data:
        raw = data["drive_m"]
        if not isinstance(raw, list) or len(raw) != frames or any(not _number(x) or abs(x) > limit for x in raw):
            raise ValueError("drive_m requires one bounded displacement per tick")
        return np.asarray(raw, dtype=float), {"drive_m": raw}, {}
    fitting = "observations" in data
    # Leave room on the right for the observable part of an accent.
    # Expand the search into the future only for explicit anchors.
    end = frames if any(k >= observed for k, _, _ in pins) else observed
    names, basis = dictionary(frames, freqs, accent_stop=end - 2 * RATE // 5 + 1 if fitting else None)
    info: dict = dict(dictionary=len(names))
    if fitting:
        ticks, links, values = _columns(train)
        protected = {(k, link) for k, link, _ in pins}
        pinned = np.array([(k, link) in protected for k, link, _ in train])
        result = infer(basis, ticks, links, values, pinned, limit, contact_links, simulate)
        weights = result.weights
        rejected = {(train[i][0], train[i][1]) for i in np.flatnonzero(result.outliers)}
        info.update(
            seed_points=result.seed_points,
            terms_per_step=result.terms_per_step,
            constrained_steps=result.constrained_steps,
            model_penalty_bits=result.model_bits,
            outlier_rows=[i for i, (k, link, _) in enumerate(data["observations"]) if (k, link) in rejected],
            raw_huber_would_discard_pins=result.raw_huber_would_discard_pins,
        )
    else:
        coeff = data["coefficients"]
        if not isinstance(coeff, dict) or set(coeff) - set(names):
            raise ValueError("unknown score atom")
        if any(not _number(x) or abs(x) > limit for x in coeff.values()):
            raise ValueError("invalid amplitude or coefficient exceeds limit_m")
        weights = np.array([coeff.get(name, 0.0) for name in names], dtype=float)
    active = np.flatnonzero(weights)
    terms = {names[i]: float(weights[i]) for i in active}
    # Replay may have a larger search dictionary. Sum the same active
    # columns in exactly the same order independent of the unused columns.
    drive = drive_from(basis[:, active], weights[active], limit)
    return drive, {"coefficients": terms}, info


def _fit_past_law(frames, freqs, limit, train, observed, contact_links, simulate):
    past_rows = [r for r in train if r[0] < observed]
    if len({r[0] for r in past_rows}) < 2:
        return np.zeros(frames, dtype=float)
    _, basis = dictionary(frames, freqs, accent_stop=observed - 2 * RATE // 5 + 1)
    ticks, links, values = _columns(past_rows)
    pinned = np.zeros(len(past_rows), dtype=bool)
    result = infer(basis, ticks, links, values, pinned, limit, contact_links, simulate)
    active = np.flatnonzero(result.weights)
    return drive_from(basis[:, active], result.weights[active], limit)


def run(path, data, checksum, target, jobs):
    freqs, limit = _settings(data)
    mode, frames, laps, profile, boundary, pin_tol, ood_tol, lookahead_s, branch_fallback = _validate(data)
    observed, train, pins, check = _points(data, frames)
    links, wall, margin = _wall(data.get("wall"), frames)
    periodic = boundary == "periodic"
    if (periodic or laps > 1) and wall[0] != wall[-1]:
        raise ValueError("repeated or periodic wall must close")
    if laps > 1 and not periodic:
        wall = np.r_[np.tile(wall[:-1], laps), wall[-1]]
    samples = frames if periodic else frames * laps
    interpolation = [r for r in check if r[0] < observed]
    future = [r for r in check if r[0] >= observed]
    linear, pchip = _baselines(train, interpolation)
    settled_tick, settled_s = _settled_horizon(mode, data, observed, pins, lookahead_s)

    def _errors(drive_arr, mot, rows):
        k, indices, v = _columns(rows)
        return sample(drive_arr, mot, k, indices) - v

    solver_mode = {"observations": "mdl_dictionary", "coefficients": "replay", "drive_m": "drive"}[mode]
    fallback_report = None
    out_of_dictionary = False

    with windows(jobs, samples) as (mapper, workers):
        if periodic:
            simulate = partial(
                controlled, links=links, lower=wall, margin=margin, profile=profile, periodic=True, mapper=mapper
            )
        else:
            simulate = partial(forward_controlled, links=links, lower=wall, margin=margin, profile=profile)

        drive, atoms, info = _compose(data, frames, freqs, limit, train, pins, observed, links, simulate)
        if laps > 1 and not periodic:
            drive = np.tile(drive, laps)
        motion = simulate(drive)

        if mode == "observations" and pins:
            dict_pin_stats = _stats(_errors(drive, motion, pins))
            dict_pin_max = dict_pin_stats["max_mm"]
            out_of_dictionary = bool(dict_pin_max is not None and dict_pin_max > ood_tol)
            future_pins = [r for r in pins if r[0] >= observed]
            if (
                branch_fallback
                and out_of_dictionary
                and future_pins
                and settled_tick is not None
                and settled_tick < frames
            ):
                u_law = _fit_past_law(frames, freqs, limit, train, observed, links, simulate)
                past_motion, z_states = forward_controlled(
                    u_law, links=links, lower=wall, margin=margin, profile=profile, return_states=True
                )
                start_seg = settled_tick // WINDOW
                prefix = (past_motion.state[:settled_tick], past_motion.acceleration[:settled_tick])
                simulate_tail = partial(
                    forward_controlled,
                    links=links,
                    lower=wall,
                    margin=margin,
                    profile=profile,
                    start_seg=start_seg,
                    z_start=z_states[start_seg],
                    prefix=prefix,
                )
                fb = solve_branch_fallback(simulate_tail, u_law, settled_tick, future_pins, limit_m=limit)
                motion_full = simulate(fb["drive"])
                past_identical = bool(
                    np.array_equal(motion_full.state[:settled_tick], past_motion.state[:settled_tick])
                    and np.array_equal(
                        motion_full.acceleration[:settled_tick], past_motion.acceleration[:settled_tick]
                    )
                )
                drive = fb["drive"]
                motion = motion_full
                atoms = {"drive_m": drive.tolist()}
                solver_mode = f"branch_fallback:{fb['picked_branch']}"
                fallback_report = dict(
                    picked_branch=fb["picked_branch"],
                    branch_scores_mm=fb["branch_scores_mm"],
                    query_tick=fb["query_tick"],
                    query_s=fb["query_s"],
                    max_branch_spread_mm=fb["max_branch_spread_mm"],
                    dictionary_pin_max_mm=dict_pin_max,
                    past_below_settled_byte_identical=past_identical,
                    seed_pin_times=fb["seed_pin_times"],
                    extra_pin_times=fb["extra_pin_times"],
                    accepted=False,
                )

    def errors(rows):
        return _errors(drive, motion, rows)

    if pins and laps > 1:
        k, indices, v = _columns(pins)
        pin_errors = (
            np.tile(errors(pins), laps)
            if periodic
            else np.concatenate([sample(drive, motion, k + lap * frames, indices) - v for lap in range(laps)])
        )
    else:
        pin_errors = errors(pins)
    pin_stats = _stats(pin_errors)
    validation = _stats(errors(interpolation))
    held = _columns(interpolation)[2]
    validation["linear_rmse_mm"] = _stats(linear - held)["rmse_mm"]
    validation["pchip_rmse_mm"] = _stats(pchip - held)["rmse_mm"]
    validation["beats_both"] = bool(interpolation) and validation["rmse_mm"] < min(
        validation["linear_rmse_mm"], validation["pchip_rmse_mm"]
    )
    failures = []
    if pins and pin_stats["max_mm"] > pin_tol:
        failures.append("pin_residual")
    if motion.penetration_mm > WALL_LIMIT_MM:
        failures.append("wall_penetration")
    summary = dict(
        mode={"observations": "fit", "coefficients": "replay", "drive_m": "drive"}[mode],
        solver_mode=solver_mode,
        frames=frames,
        laps=laps,
        terms=len(atoms.get("coefficients", {})),
        pins=pin_stats,
        check=validation,
        future_check=_stats(errors(future)),
        max_penetration_mm=motion.penetration_mm if links else None,
        settled_until_s=settled_s,
        settled_until_tick=settled_tick,
        out_of_dictionary=out_of_dictionary,
        failures=failures,
        technical_pass=not failures,
        accepted=False,
    )
    result = dict(
        schema_version=VERSION,
        rate=RATE,
        units="m",
        frames=frames,
        laps=laps,
        profile=profile,
        boundary=boundary,
        limit_m=limit,
        frequencies_hz=freqs,
        wall=data.get("wall"),
        pins=pins,
        pin_tolerance_mm=pin_tol,
        **({"settled_until_s": settled_s, "settled_until_tick": settled_tick} if settled_tick is not None else {}),
        **atoms,
    )
    if digest(path) != checksum:
        raise ValueError("input changed during solve")
    repeated = laps if periodic else 1
    with destination(target) as work:
        write(work / "score.json", result)
        np.savez(
            work / "preview.npz",
            drive_m=np.tile(drive, repeated),
            position_m=np.tile(motion.state[:, :LINKS], (repeated, 1)),
            velocity_m_s=np.tile(motion.state[:, LINKS:], (repeated, 1)),
            control_m_s2=np.tile(motion.acceleration, (repeated, 1)),
            terminal=motion.terminal,
        )
        report = dict(
            summary,
            **info,
            schema_version="daedalus-sway-score-report/1.0",
            input_sha256=checksum,
            files=hashes(work),
            profile=profile,
            boundary=boundary,
            observations=_stats(errors(_rows(data, "observations"))),
            observed_frames=observed if mode == "observations" else None,
            huber_delta_mm=1000 * DELTA,
            ood_threshold_mm=ood_tol,
            lookahead_s=lookahead_s,
            peak_drive_mm=float(1000 * np.max(abs(drive))),
            position_jump_mm=motion.position_jump_mm,
            velocity_jump_mm_s=motion.velocity_jump_mm_s,
            passes=motion.passes,
            segments=(samples + WINDOW - 1) // WINDOW,
            control_rms_m_s2=float(np.sqrt(np.mean(motion.acceleration**2))),
            control_peak_m_s2=float(np.max(abs(motion.acceleration))),
            wall_tested=bool(links),
            contacts_tested=False,
        )
        if fallback_report is not None:
            report["branch_fallback"] = fallback_report
        write(work / "report.json", report)
    return dict(summary, workers=workers)
