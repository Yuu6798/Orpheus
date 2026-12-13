"""Procedural six-note vocal synthesizer for the timing fixture."""

import math
import wave

import numpy as np


def synthesize(rows, path):
    sr = 48000
    rng = np.random.default_rng(11)
    length = round(sr * 2.5)
    voice = np.zeros(length)
    music = np.zeros(length)

    def note(m):
        return 440 * 2 ** ((m - 69) / 12)

    def ramp(x, attack=0.015):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip(x / attack, 0, 1))

    def off(t, b, r=0.04):
        return ramp(b - t, r)

    def lp(x, w):
        return np.convolve(x, np.ones(w) / w, mode="same")

    def pluck(start, pitch, duration, level, color=1):
        i = int(start * sr)
        j = min(i + round(sr * duration), length)
        t = np.arange(j - i) / sr
        phi = 2 * np.pi * t * note(pitch)
        value = (
            np.sin(phi) + 0.36 * np.sin(2 * phi + np.sin(phi) * 0.2) + 0.16 * np.sin(4.003 * phi) * np.exp(-9 * t)
        )
        music[i:j] += value * ramp(t, 0.004) * np.exp(-4 * t * color) * off(t, t[-1]) * level

    # Original short arpeggio and a six-note vowel phrase.
    for t, m in [
        (0, 50),
        (0.125, 57),
        (0.25, 62),
        (0.5, 66),
        (0.75, 69),
        (0.875, 73),
        (1, 74),
        (1.25, 45),
        (1.375, 57),
        (1.50, 61),
        (1.625, 64),
        (1.75, 69),
        (1.875, 76),
        (2, 73),
        (2.125, 76),
        (2.25, 81),
    ]:
        pluck(t, m, 0.85, 0.075 if m > 60 else 0.135, 0.78)
    for t, m in [(0, 38), (0.5, 45), (1, 47), (1.25, 33), (1.75, 45)]:
        pluck(t, m, 0.8, 0.155, 0.56)
    for onset in [0, 0.50, 1.25, 1.75]:
        i = round(onset * sr)
        t = np.arange(int(0.17 * sr)) / sr
        music[i : i + len(t)] += (
            0.15
            * np.sin(2 * np.pi * (53 * t + 2 * (1 - np.exp(-39 * t))))
            * np.exp(-17 * t)
            * ramp(t, 0.006)
            * off(t, t[-1])
        )
    for onset in [0.125, 0.375, 0.625, 0.875, 1.125, 1.375, 1.625, 1.875, 2.125]:
        i = round(onset * sr)
        t = np.arange(int(0.1 * sr)) / sr
        h = rng.normal(size=len(t))
        music[i : i + len(t)] += 0.018 * (h - lp(h, 11)) * np.exp(-36 * t) * ramp(t, 0.001)
    vowels = {
        "i": [(303, 108, 1), (2210, 167, 0.7), (2890, 290, 0.43)],
        "a": [(784, 130, 1), (1250, 160, 0.78), (2460, 209, 0.37)],
        "e": [(554, 115, 1), (1933, 164, 0.78), (2620, 283, 0.39)],
        "o": [(482, 140, 0.95), (917, 127, 0.73), (2500, 211, 0.22)],
    }
    notes = [n for line in rows for n in line["mora"]]
    fprev = note(61)
    for m, (syllable, start, end) in zip([64, 66, 69, 64, 66, 69], notes, strict=True):
        i = round(start * sr)
        b = round(end * sr)
        t = np.arange(b - i) / sr
        pitch = note(m)
        f = pitch + (fprev - pitch) * np.exp(-t * 65)
        f = f * (1 + 0.008 * np.sin(33 * t) * ramp(t, 0.2) - 0.018 * np.maximum(0, 1 - (end - start - t) / 0.065))
        ph = np.cumsum(f) * (2 * np.pi / sr)
        z = np.zeros_like(t)
        for h in range(1, 22):
            zz = (
                0.22 / h
                + sum(
                    amp * math.exp(-0.5 * ((pitch * h - f0) / width) ** 2)
                    for f0, width, amp in vowels[syllable[-1]]
                )
                * 0.82
            )
            z += zz / np.sqrt(h) * np.sin(h * ph + 0.055 * h**1.6)
        z = z / np.max(np.abs(z))
        attack = {"hi": 0.026, "so": 0.038, "ke": 0.024, "ra": 0.011}.get(syllable, 0.002)
        env = ramp(t - attack, 0.021) * off(t, end - start, 0.036) * (0.9 + 0.1 * np.cos(8 * t))
        h = rng.normal(size=len(t))
        noise = lp(h, 5) - lp(h, 23)
        if syllable in ("so", "hi", "ke"):
            env_n = ramp(t, 0.005) * off(t, attack + 0.038, 0.046)
            voice[i:b] += (
                (noise if syllable != "so" else h - lp(h, 9)) * env_n * (0.059 if syllable == "so" else 0.086)
            )
        if syllable == "ra":
            voice[i:b] += 0.1 * np.sin(ph) * np.exp(-100 * t)
        voice[i:b] += z * env * 0.5
        fprev = pitch
    main = voice + music
    out = np.stack([main] * 2, axis=-1)
    for sec, gain, ch in [
        (0.075, 0.065, 0),
        (0.112, 0.08, 1),
        (0.171, 0.041, 0),
        (0.218, 0.034, 1),
        (0.269, 0.024, 0),
        (0.3, 0.012, 1),
    ]:
        a = round(sec * sr)
        out[a:, ch] += main[:-a] * gain
    out *= off(np.arange(len(out)) / sr, 2.5, 0.116)[:, None]
    pcm = (out * (27600 / np.max(np.abs(out)))).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setparams((2, 2, sr, length, "NONE", "not compressed"))
        w.writeframes(pcm.tobytes())
