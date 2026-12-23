"""Beat-level accents and a two-part call and response for the rehearsal dancer."""

import wave
from fractions import Fraction

import numpy as np
from scipy.interpolate import PchipInterpolator

from .motion import number

# Shoulder-relative waypoints in arm lengths, positive x towards the outside.
# A repeated waypoint rests the hand while the other side takes the lead.
LOW = (0.32, -0.24, -0.81)
FOLD = (-0.17, -0.51, -0.27)
OPEN = (0.96, -0.22, 0.10)
HIGH = (0.58, -0.24, 0.76)
CUT = (-0.45, -0.60, 0.18)
GUARD = (0.14, -0.45, 0.27)
OUT = (0.74, -0.39, -0.39)
WAYPOINTS = {"LOW": LOW, "FOLD": FOLD, "OPEN": OPEN, "HIGH": HIGH, "CUT": CUT, "GUARD": GUARD, "OUT": OUT}
RIGHT = (LOW, OPEN, HIGH, CUT, FOLD, FOLD, FOLD, OUT, LOW, GUARD, CUT, CUT, LOW, OUT, OPEN, HIGH)
LEFT = (FOLD, FOLD, FOLD, LOW, LOW, OPEN, HIGH, GUARD, CUT, CUT, LOW, OPEN, HIGH, GUARD, FOLD, FOLD)


def arm_path(beat, sign, keys=None):
    if keys is None:
        keys = RIGHT if sign < 0 else LEFT
    # Pad across both joins so the tangent at phase zero matches that at the end of the cycle.
    curve = PchipInterpolator(np.arange(-1, len(keys) + 2), (keys[-1], *keys, *keys[:2]))
    return curve(beat % len(keys))


def accent_curve(beat, beats, accents):
    if accents is None:
        return np.zeros_like(beat)
    if not isinstance(accents, list) or len(accents) != beats:
        raise ValueError("accents needs one number per beat")
    values = np.array([number(x, "accent", 0, 1) for x in accents])
    # Smooth attack and release centred on the beat. No jump at a loop seam.
    nearest = np.rint(beat).astype(int)
    return values[nearest % beats] * np.cos(np.pi * (beat - nearest)) ** 4


def pcm_samples(raw, width):
    if width == 3:
        # Sign-extend packed little-endian 24-bit integers.
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        return ((packed ^ 0x800000) - 0x800000).astype(float)
    return np.frombuffer(raw, dtype=f"<i{width}").astype(float)


def leading_silence(path, threshold_db=-40):
    """Seconds before the first 5 ms window above a level relative to the loudest one.

    This finds where the sound starts. Whether that is the first downbeat is for the listener to decide.
    """
    number(threshold_db, "threshold_db", -90, -6)
    try:
        with wave.open(str(path), "rb") as stream:
            size, channels, rate = stream.getsampwidth(), stream.getnchannels(), stream.getframerate()
            if size not in (2, 3, 4) or channels not in (1, 2) or not 8000 <= rate <= 192000:
                raise ValueError("expected mono or stereo 16/24/32-bit integer PCM WAV at 8–192 kHz")
            width = round(0.005 * rate)
            levels = []
            while raw := stream.readframes(width * 4096):
                samples = pcm_samples(raw, size)
                samples = samples[: len(samples) // (width * channels) * width * channels]
                levels.append(np.sqrt(np.mean(samples.reshape(-1, width * channels) ** 2, axis=1)))
    except (wave.Error, EOFError) as error:
        raise ValueError("expected integer PCM WAV") from error
    level = np.concatenate(levels) if levels else np.zeros(0)
    if not len(level) or level.max() <= 0:
        raise ValueError("the WAV is silent")
    return float(np.argmax(level >= level.max() * 10 ** (threshold_db / 20)) * width / rate)


def wav_accents(path, bpm, beats, times=None):
    """Estimate relative attack levels on a supplied grid, starting on the first downbeat.

    ``times`` (beats + 1 seconds from the start of the file) replaces the constant tempo.
    """
    number(bpm, "bpm", 40, 220)
    if beats < 1:
        raise ValueError("beats must be positive")
    try:
        with wave.open(str(path), "rb") as stream:
            rate = stream.getframerate()
            channels = stream.getnchannels()
            size = stream.getsampwidth()
            if size not in (2, 3, 4) or channels not in (1, 2) or not 8000 <= rate <= 192000:
                raise ValueError("expected mono or stereo 16/24/32-bit integer PCM WAV at 8–192 kHz")
            period = Fraction(rate * 60) / Fraction(str(bpm))
            # A sample-accurate trim may floor the fractional final sample.
            starts = [i * period for i in range(beats + 1)]
            if times is not None:
                starts = [Fraction(str(t)) * rate for t in times]
            required = int(starts[-1])
            if stream.getnframes() < required:
                raise ValueError("WAV is shorter than the requested beats")
            stream.setpos(required - 1)
            if len(stream.readframes(1)) != size * channels:
                raise ValueError("truncated WAV")
            strength = []
            width = round(0.02 * rate)
            for i in range(beats):
                # Compare the loudest 20 ms window of the attack with the preceding 40 ms.
                start = round(starts[i])
                # Without 40 ms in front of the first beat there is nothing to compare it with.
                before = start >= 2 * width
                stream.setpos(start - 2 * width if before else start)
                count = (7 if before else 5) * width
                raw = stream.readframes(count)
                if len(raw) != count * channels * size:
                    raise ValueError("truncated WAV")
                energy = np.sqrt(np.mean(pcm_samples(raw, size).reshape(-1, width * channels) ** 2, axis=1))
                baseline = energy[:2].mean() if before else 0.0
                strength.append(max(0.0, energy[-5:].max() - baseline))
    except (wave.Error, EOFError) as error:
        raise ValueError("expected integer PCM WAV") from error
    return (np.array(strength) / max(1.0, max(strength))).round(6).tolist()
