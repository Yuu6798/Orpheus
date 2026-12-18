"""Candidate pulse clocks from an isolated PCM signal. No editorial positions."""

import math

import numpy as np

from .metre import Metre

HZ = 50


def _norm(x, p=0.98):
    return np.minimum(1, x / max(1e-7, np.quantile(x, p)))


def _window(x, half):
    c = np.cumsum(np.r_[0.0, np.pad(x, half, mode="edge")])
    return (c[2 * half + 1 :] - c[: -2 * half - 1]) / (2 * half + 1)


def _bands(audio, sr):
    """Log spectral flux on bass, middle and high frequency bands at 20 ms steps."""
    width = 2 * round(sr * 0.024)
    limit = min(11000, (sr - 1) / 2)
    f = np.fft.rfftfreq(width, 1 / sr)
    ends = np.searchsorted(f, [30, 175, 1400, limit])
    times = np.arange(math.ceil(len(audio) * HZ / sr))
    start = np.rint(times * sr / HZ).astype(int)
    x = np.pad(audio, width // 2 + 1)
    hann = np.hanning(width)
    frames = np.lib.stride_tricks.sliding_window_view(x, width)
    # Fixed-size blocks independent of recording length.
    result = []
    scale = max(float(np.max(np.abs(audio))), 1e-5)
    for pos in range(0, len(times), 256):
        spec = np.abs(np.fft.rfft(frames[start[max(0, pos - 1) : pos + 256]] * hann))[:, : ends[-1]]
        onset = np.diff(np.log1p(spec * (120 / (width * scale))), axis=0)
        means = [onset[:, a:b].clip(min=0).mean(axis=1) for a, b in zip(ends, ends[1:])]
        result.append(np.column_stack(means))
    values = np.concatenate(result)
    values = np.vstack((np.zeros(3), values))
    return np.array([_norm(col) for col in values.T])


def _envelope(bands):
    raw = 0.34 * bands[0] + 0.39 * bands[1] + 0.27 * bands[2]
    base = _window(raw, 10)
    pulse = _norm((raw - base * 0.74).clip(min=0), 0.97)
    return _norm(np.convolve(pulse, [0.16, 0.68, 0.16], "same"))


def _path(pulse, prior, wide=False):
    """Dynamic programming over time and the previous inter-beat interval."""
    if wide:
        periods = np.arange(14, 56)
        miss, pace, flex = 0.40, 0.34, 24
    else:
        periods = np.arange(max(14, int(prior * 0.78)), min(56, int(prior * 1.24 + 1)))
        miss, pace, flex = 0.46, 0.75, 32
    n, m = len(pulse), len(periods)
    # Local accelerations up to four samples, subject to a relative penalty.
    step = np.arange(-4, 5)
    ids = np.arange(m)[:, None] + step
    prev = ids.clip(0, m - 1)
    cost = flex * (np.log(periods[prev] / periods[:, None])) ** 2
    cost[ids != prev] = np.inf
    bias = pace * np.square(np.log2(periods / prior))
    if wide:
        bias = np.minimum(bias, pace * (np.square(np.log2(2 * periods / prior)) + 0.16))
    # Negative indices in the first block reach the zero-valued suffix.
    # Compute one block at a time so each predecessor is already final.
    score = np.zeros((n + periods[-1], m))
    back = np.empty((n, m), np.int8)
    for pos in range(0, n, periods[0]):
        at = np.arange(pos, min(pos + periods[0], n))
        times = at[:, None, None] - periods[None, :, None]
        candidates = score[times, prev[None, :, :]] - cost
        arg = candidates.argmax(axis=2)
        hist = np.take_along_axis(candidates, arg[:, :, None], axis=2)[:, :, 0]
        score[at] = hist + pulse[at, None] - miss - bias
        back[at] = arg
    tail = np.arange(n - periods[-1], n)
    end_score = score[tail].copy()
    end_score[n - tail[:, None] > periods[None, :]] = -np.inf
    best, i = np.unravel_index(end_score.argmax(), end_score.shape)
    t = tail[best]
    out = []
    while t >= 0:
        out.append(t)
        t, i = t - periods[i], prev[i, back[t, i]]
    return np.array(out[::-1], dtype=int)


def _events(raw, pts):
    lead = np.mean(raw[pts])
    mid = np.mean(raw[np.rint((pts[1:] + pts[:-1]) * 0.5).astype(int)])
    weak = min(np.mean(raw[pts[::2]]), np.mean(raw[pts[1::2]]))
    return float(lead), float(mid), float(weak)


def _energy(pts, d, metre, bands, pulse):
    frames = np.minimum(len(metre.beat) - 1, np.rint(pts * d["fps"] / HZ).astype(int))
    return np.stack(
        [
            metre.harmony[frames],
            metre.tone[frames],
            metre.phrase[frames],
            metre.pulse[frames],
            pulse[pts],
            bands[0, pts],
            np.asarray(d["rms"])[frames],
        ]
    )


def _regular(pulse, raw, ratio):
    """Use the stable global lattice across rests, if onsets support it."""
    period = raw["period_s"] * HZ
    n = len(pulse)
    anchor = raw["phase_s"] * HZ
    pts = np.arange(anchor % period, n, period)
    index = np.arange(n)

    def peaks(t):
        return np.maximum.reduce([np.interp(t + j, index, pulse) for j in (-1.0, 0, 1.0)]).mean()

    base = peaks(pts)
    half = peaks(pts + period * 0.5)
    quarters = (peaks(pts + period * 0.25) + peaks(pts + period * 0.75)) * 0.5
    single = 0.95 < ratio < 1.05 and base > 0.54 and base - max(half, quarters) > 0.22
    double = 1.90 < ratio < 2.10 and min(half, base) > 0.47 and min(half, base) - quarters > 0.22
    if not (single or double):
        return None
    step = period / round(ratio)
    clock = np.arange(anchor % step, n, step)
    centre = np.rint(clock).astype(int)
    near = np.clip(centre[:, None] + np.arange(-2, 3), 0, n - 1)
    marks = near[np.arange(len(clock)), np.argmax(pulse[near], axis=1)]
    return np.where(pulse[marks] > 0.42, marks, centre).clip(0, n - 1)


def _select(analysis, metre, bands, pulse, selector):
    raw = analysis["grid"]
    base = raw["period_s"] * HZ
    choices = []
    # A separate search per octave avoids switching octave during a quiet bar.
    for name, div in (("initial", 1.0), ("double", 2.0), ("half", 0.5), ("wide", 1.0)):
        wide = name == "wide"
        if not wide and not 15 <= base / div <= 51:
            continue
        pts = _path(pulse, base / div, wide)
        if len(pts) < 4:
            continue
        lead, mid, weak = _events(pulse, pts)
        if wide and not (lead > 0.70 and weak > 0.60 and lead - mid > 0.24):
            continue
        periods = np.diff(pts)
        jitter = periods.std() / periods.mean()
        if lead < 0.49 or lead - mid < 0.05 or weak < 0.35 or jitter > 0.13:
            continue
        bpm = 60 * HZ / periods.mean()
        energy = _energy(pts, analysis, metre, bands, pulse)
        score = (
            0.43 * lead
            + 0.27 * weak
            + 0.13 * energy[5].mean()
            + 0.17 * energy[3].mean()
            - 0.14 * mid
            - 0.64 * jitter
            - 0.11 * abs(np.log2(bpm / 115))
        )
        choices.append((float(score), name, pts, float(bpm)))
    if not choices:
        return None
    possible = choices if selector is None else selector(choices)
    if not possible:
        return None
    _, name, pts, bpm = max(possible, key=lambda row: row[0])
    stable = _regular(pulse, raw, bpm / raw["bpm"])
    if stable is not None:
        pts = stable
    if pulse[pts[0]] < 0.16:
        pts = pts[1:]
    if len(pts) and pulse[pts[-1]] < 0.16:
        pts = pts[:-1]
    evidence = {
        "path": name,
        "stable": stable is not None,
        "candidates": [
            {"path": label, "score": round(score, 6), "bpm": round(rate, 6)} for score, label, _, rate in choices
        ],
    }
    return pts, evidence


def track(audio, analysis, size, *, selector=None):
    """Return a proposed grid, or None if rhythmic support is too weak."""
    if analysis["samples"] < analysis["rate"] * 8 or np.max(np.abs(audio)) < 1e-6:
        return None
    bands = _bands(audio, analysis["rate"])
    if bands.mean() > 0.45:
        return None
    pulse = _envelope(bands)
    metre = Metre(analysis)
    selected = _select(analysis, metre, bands, pulse, selector)
    if selected is None:
        return None
    pts, evidence = selected
    if len(pts) < max(8, 3 * size):
        return None
    energy = _energy(pts, analysis, metre, bands, pulse)
    accent = np.array([1, 0.85, 0.6, 0.7, 0.35, 0.6, 0.75]) @ energy
    phases = [float(accent[j::size].mean()) for j in range(size)]
    evidence["accents"] = [round(v, 6) for v in phases]
    return (pts / HZ).tolist(), int(np.argmax(phases)), evidence
