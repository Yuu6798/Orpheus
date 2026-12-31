"""Fit or replay a motion sketch. Never publish a replacement pose track."""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..contract import destination, digest, hashes, read, write
from ..physics.shooting import LINKS, RATE, sample, shoot
from .primitives import DELTA, FREQUENCIES, dictionary, discover, drive_from

VERSION = "daedalus-sway-score/0.1"
MAX_TICKS = 60 * RATE


def _number(x):
    return type(x) in (int, float) and abs(x) <= sys.float_info.max


def _rows(data, name):
    rows = data.get(name, [])
    if not isinstance(rows, list) or len(rows) > MAX_TICKS:
        raise ValueError(f"{name} must be a list of up to {MAX_TICKS} points")
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"{name} expects [tick, link, metres]")
        tick, link, value = row
        if type(tick) is not int or not 0 <= tick < MAX_TICKS:
            raise ValueError(f"invalid tick in {name}")
        if type(link) is not int or not -1 <= link < LINKS or not _number(value):
            raise ValueError(f"invalid link or displacement in {name}")
    return sorted(rows)


def _settings(data):
    if data.get("units") != "m" or type(data.get("rate")) is not int or data["rate"] != RATE:
        raise ValueError("score requires metres and 240 Hz")
    limit = data.get("limit_m")
    if not _number(limit) or limit <= 0:
        raise ValueError("limit_m must be positive")
    freqs = data.get("frequencies_hz", FREQUENCIES)
    if (
        not isinstance(freqs, list)
        or not 1 <= len(freqs) <= 40
        or any(not _number(f) or not 0 < f < RATE / 2 or round(f, 2) != f for f in freqs)
        or len(set(freqs)) != len(freqs)
    ):
        raise ValueError("expected distinct positive frequencies below 120 Hz to 0.01 Hz")
    return sorted(freqs), limit


def _parse(data):
    if not isinstance(data, dict) or data.get("schema_version") != VERSION:
        raise ValueError(f"expected {VERSION}")
    freqs, limit = _settings(data)
    fields = {"schema_version", "rate", "units", "limit_m", "frequencies_hz", "pins"}
    fitting = "observations" in data
    fields.update(("observations", "check") if fitting else ("frames", "coefficients"))
    if set(data) - fields:
        raise ValueError("unknown or mixed score options")
    observations = _rows(data, "observations")
    pins = _rows(data, "pins")
    check = _rows(data, "check")
    train = observations + pins if fitting else []
    rows = observations + pins + check
    if len({(tick, link) for tick, link, _ in rows}) != len(rows):
        raise ValueError("duplicate tick and link")
    if fitting:
        ticks = {r[0] for r in train}
        if len(ticks) < 2 or len(train) > MAX_TICKS:
            raise ValueError("need at least two sampling times and at most 14400 training points")
        if ticks.intersection(r[0] for r in check):
            raise ValueError("check ticks must be held out from all links")
        frames = max(ticks) + 1
    else:
        frames = data.get("frames")
        if type(frames) is not int or not 2 <= frames <= MAX_TICKS or any(k >= frames for k, _, _ in pins):
            raise ValueError("invalid score length or pin outside score")
    return frames, freqs, limit, sorted(train), pins, check


def _columns(rows):
    ticks, links, values = np.asarray(rows, dtype=float).reshape(-1, 3).T
    return ticks.astype(int), links.astype(int), values


def _stats(delta):
    return dict(
        count=len(delta),
        rmse_mm=float(np.sqrt(np.mean(delta**2)) * 1000) if len(delta) else None,
        max_mm=float(np.max(abs(delta)) * 1000) if len(delta) else None,
    )


def _baselines(train, check):
    """Match each check to two training observations of the same link."""
    ticks, links, values = _columns(train)
    k, indices, _ = _columns(check)
    linear = np.empty(len(check))
    pchip = np.empty(len(check))
    for link in np.unique(indices):
        known = links == link
        t = ticks[known]
        wanted = k[indices == link]
        if len(t) < 2 or wanted.min() <= t[0] or wanted.max() >= t[-1]:
            raise ValueError("each check must be bracketed by samples of the same link")
        linear[indices == link] = np.interp(wanted, t, values[known])
        pchip[indices == link] = PchipInterpolator(t, values[known], extrapolate=False)(wanted)
    return linear, pchip


def score(plan, target, *, jobs=1):
    path = Path(plan)
    checksum = digest(path)
    data = read(path)
    if isinstance(data, dict) and data.get("schema_version") == "daedalus-sway-score/1.0":
        from .score_v1 import run

        return run(path, data, checksum, target, jobs)
    if type(jobs) is not int or jobs != 1:
        raise ValueError("parallel score requires daedalus-sway-score/1.0")
    frames, freqs, limit, train, pins, check = _parse(data)
    linear, pchip = _baselines(train, check)
    names, basis = dictionary(frames, freqs)
    fitting = "observations" in data
    if fitting:
        ticks, links, values = _columns(train)
        protected = {(k, link) for k, link, _ in pins}
        pinned = np.array([(k, link) in protected for k, link, _ in train])
        weights = discover(basis, ticks, links, values, pinned, limit)
    else:
        coeff = data.get("coefficients")
        if not isinstance(coeff, dict) or set(coeff) - set(names):
            raise ValueError("unknown score atom")
        if any(not _number(x) or abs(x) > limit for x in coeff.values()):
            raise ValueError("invalid amplitude or coefficient exceeds limit_m")
        weights = np.array([coeff.get(name, 0.0) for name in names], dtype=float)
    drive = drive_from(basis, weights, limit)
    motion = shoot(drive)

    def errors(rows):
        k, indices, v = _columns(rows)
        return sample(drive, motion, k, indices) - v

    validation = _stats(errors(check))
    held = _columns(check)[2]
    validation["linear_rmse_mm"] = _stats(linear - held)["rmse_mm"]
    validation["pchip_rmse_mm"] = _stats(pchip - held)["rmse_mm"]
    terms = {names[i]: float(weights[i]) for i in np.flatnonzero(weights)}
    summary = dict(
        mode="fit" if fitting else "replay",
        frames=frames,
        terms=len(terms),
        pins=_stats(errors(pins)),
        check=validation,
        accepted=False,
    )
    result = dict(
        schema_version=VERSION,
        rate=RATE,
        units="m",
        frames=frames,
        limit_m=limit,
        frequencies_hz=freqs,
        coefficients=terms,
        pins=pins,
    )
    if digest(path) != checksum:
        raise ValueError("input changed during solve")
    with destination(target) as work:
        write(work / "score.json", result)
        np.savez(
            work / "preview.npz",
            drive_m=drive,
            position_m=motion.state[:, :LINKS],
            velocity_m_s=motion.state[:, LINKS:],
            terminal=motion.terminal,
        )
        report = dict(
            summary,
            schema_version="daedalus-sway-score-report/0.1",
            input_sha256=checksum,
            files=hashes(work),
            dictionary=len(names),
            observations=_stats(errors(_rows(data, "observations"))),
            huber_delta_mm=1000 * DELTA,
            peak_drive_mm=float(1000 * np.max(abs(drive))),
            position_jump_mm=motion.position_jump_mm,
            velocity_jump_mm_s=motion.velocity_jump_mm_s,
            passes=motion.passes,
            contacts_tested=False,
        )
        write(work / "report.json", report)
    return summary
