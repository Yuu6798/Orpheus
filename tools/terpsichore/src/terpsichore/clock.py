"""Musical beat at every frame: constant or changing tempo, measured beat times and a silent lead-in."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.interpolate import PchipInterpolator

from .motion import MAX_FRAMES, number

BPM = (40, 220)
MAX_LEAD = 60.0
# The dancer waits half a beat before the first downbeat and reaches full speed exactly on it.
REST = 0.5


@dataclass
class Clock:
    beat: np.ndarray  # frame -> beat, may be negative during the lead-in
    bpm: object  # the constant tempo, or one local value per frame
    times: list  # seconds of beat 0 .. beats


def tempo_times(tempo, beats, lead):
    """Cumulative time of each beat for [[first beat, bpm], ...]. A change applies from its beat onwards."""
    if not isinstance(tempo, list) or not tempo:
        raise ValueError("tempo is a list of [beat, bpm]")
    for row in tempo:
        if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int:
            raise ValueError("tempo is a list of [beat, bpm]")
        number(row[1], "bpm", *BPM)
    starts = [row[0] for row in tempo]
    if starts[0] != 0 or any(a >= b for a, b in zip(starts[:-1], starts[1:], strict=True)) or starts[-1] >= beats:
        raise ValueError("tempo changes start at beat 0, increase and stay inside the score")
    total = Fraction(str(lead))
    times = [total]
    for i in range(beats):
        bpm = next(row[1] for row in reversed(tempo) if row[0] <= i)
        total += 60 / Fraction(str(bpm))
        times.append(total)
    return times


def measured_times(values, beats):
    if not isinstance(values, list) or len(values) != beats + 1:
        raise ValueError("beat_times needs the time of every beat and the end of the last beat (beats + 1 values)")
    for v in values:
        number(v, "beat time", 0, 36_000)
    if values[0] > MAX_LEAD:
        raise ValueError(f"the first beat must start within {MAX_LEAD:g} s")
    gaps = np.diff(values)
    if gaps.min() < 60 / BPM[1] - 1e-9 or gaps.max() > 60 / BPM[0] + 1e-9:
        raise ValueError(f"beat_times must stay between {BPM[0]} and {BPM[1]} BPM")
    return [Fraction(str(v)) for v in values]


def beat_times(beats, *, bpm=None, tempo=None, times=None, lead_s=None):
    """Exact beat times, or None when the plain constant clock of the older jobs applies."""
    if type(beats) is not int or beats < 1:
        raise ValueError("beats must be a positive integer")
    if sum(v is not None for v in (bpm, tempo, times)) > 1:
        raise ValueError("use only one of bpm, tempo and beat_times")
    if times is not None:
        if lead_s is not None:
            raise ValueError("beat_times already contains the lead-in")
        return measured_times(times, beats)
    if tempo is None and lead_s is None:
        return None
    lead = number(0 if lead_s is None else lead_s, "lead_s", 0, MAX_LEAD)
    return tempo_times([[0, 120 if bpm is None else bpm]] if tempo is None else tempo, beats, lead)


def variable(times, beats, fps):
    count = round(times[-1] * fps)
    if not 3 <= count <= MAX_FRAMES:
        raise ValueError("score frame count outside supported range")
    seconds = np.arange(count) * fps.denominator / fps.numerator
    knots = np.array([float(t) for t in times])
    if beats == 1:
        beat = (seconds - knots[0]) / (knots[1] - knots[0])
        speed = np.full(count, 1 / (knots[1] - knots[0]))
    else:
        # Monotone and exact on every beat. The speed stays continuous across a tempo change.
        curve = PchipInterpolator(knots, np.arange(beats + 1))
        beat, speed = curve(seconds), curve(seconds, 1)
    before = seconds < knots[0]
    if before.any():
        first = float(speed[~before][0])
        # Constant acceleration from rest covers half a beat in one beat at the opening tempo.
        ramp = np.clip(1 + (seconds[before] - knots[0]) * first, 0, 1)
        beat[before] = REST * (ramp**2 - 1)
        speed[before] = first * ramp
    return Clock(beat, 60 * speed, [float(t) for t in times])


def constant(bpm, beats, fps):
    """The clock of every earlier job. Kept as is, because recorded states depend on its rounding."""
    number(bpm, "bpm", *BPM)
    if type(beats) is not int or beats < 1:
        raise ValueError("beats must be a positive integer")
    count = round(Fraction(60 * beats) * fps / Fraction(str(bpm)))
    if not 3 <= count <= MAX_FRAMES:
        raise ValueError("score frame count outside supported range")
    period = Fraction(60) / Fraction(str(bpm))
    beat = np.arange(count) * fps.denominator / fps.numerator * bpm / 60
    return Clock(beat, bpm, [float(i * period) for i in range(beats + 1)])
