"""A self-contained, instrumental 12-second demo. Nothing is downloaded."""

import math
import wave

import numpy as np
from PIL import Image, ImageDraw

from ..io import atomic_json


def _score(path):
    """Electric keys, a bass pulse and a stereo bell answer on a known 120 BPM grid."""
    rate = 48000
    seconds = 12
    track = np.zeros((seconds * rate, 2))

    def note(start, pitch, length, strength, pan, decay):
        start = round(start * rate)
        part = track[start:start + round(length * rate)]
        t = np.arange(len(part)) / rate
        phase = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t
        tone = np.sin(phase + .34 * np.sin(2 * phase) * np.exp(-9 * t))
        tone += .33 * np.sin(phase * 2.003) + .14 * np.sin(phase * 3.005)
        tone *= np.minimum(1, t * 80) * np.minimum(1, (len(t) / rate - t) * 14)
        tone *= strength * np.exp(-decay * t)
        part += tone[:, None] * np.array([1 - pan, 1 + pan])

    chords = [(38, 57, 60, 64, 65), (34, 53, 57, 60, 62), (41, 57, 60, 64, 67),
              (36, 55, 59, 62, 64), (34, 53, 57, 60, 65), (38, 57, 60, 64, 69)]
    melody = (76, 81, 79, 77, 74, 72, 69, 72, 76, 79, 81, 84,
              83, 79, 76, 74, 77, 76, 72, 69, 74, 81, 76, 74)
    for i, chord in enumerate(chords):
        for j, pitch in enumerate(chord[1:]):
            note(2 * i + j * .025, pitch, 2.8, .08, (j - 1.5) / 5, 1.2)
        for j in range(4):
            t = 2 * i + j / 2
            note(t, chord[0], .65, .25 if j % 2 == 0 else .14, 0, 5)
            note(t, melody[4 * i + j], 1.35, .117, -.12, 3.3)
            note(t + .375, melody[4 * i + j], 1, .037, .55, 4.2)
    track[-rate:] *= np.linspace(1, 0, rate)[:, None]
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, rate, 0, "NONE", ""))
        wav.writeframes((track * (25000 / np.max(np.abs(track)))).astype("<i2").tobytes())


def _landscape(index, portrait):
    """Layered paper hills, a sun disk and its broken reflection on the sea."""
    w, h = (900, 1600) if portrait else (1600, 900)
    horizon = int(h * .56)
    rng = np.random.default_rng(415 + index)
    sky, glow, sun, far, middle, near, sea = [
        ("#0c1939", "#9d7891", "#ffe6b7", "#605776", "#313b60", "#101d3b", "#2b4264"),
        ("#413265", "#ff9275", "#fff0af", "#b0556c", "#623c63", "#261f44", "#773e5c"),
        ("#0f5979", "#ffc897", "#fff4ce", "#7d8393", "#315471", "#112c4d", "#31617e"),
    ][index]
    image = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, horizon, w, h), fill=sea)
    for y in range(horizon):
        p = (y / horizon) ** 1.25
        color = tuple(round(int(sky[i:i+2], 16) * (1 - p) + int(glow[i:i+2], 16) * p) for i in (1, 3, 5))
        draw.line((0, y, w, y), fill=color)
    cx = round(w * (.32, .67, .5)[index])
    cy = round(h * (.26, .39, .32)[index])
    radius = round(min(w, h) * (.077, .146, .19)[index])
    if index < 2:
        for _ in range(115):
            x, y = rng.integers(0, [w, round(horizon * .6)]).tolist()
            draw.ellipse((x-1, y-1, x+1, y+1), fill=sun)
    draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), fill=sun)
    draw.line((0, horizon, w, horizon), fill=glow, width=4)
    for _ in range(240):
        y = int(rng.integers(horizon, h))
        x = round(cx + rng.normal(0, (.08 + .25 * (y - horizon) / h) * min(w, h)))
        extent = int(rng.integers(2, max(4, int(w * .065))))
        draw.line((x, y, x + extent, y), fill=sun if y < h * .61 else glow, width=2)
    for layer, color in enumerate((far, middle, near)):
        base = horizon + round(h * (.012, .061, .14)[layer])
        for side in (0, 1):
            reach = (cx if not side else w - cx) * (1.05 - .19 * layer)
            ridge = []
            for i in range(51):
                p = i / 50
                x = p * reach
                rolling = .21 + .046 * math.sin(8 * p + side + index) + .04 * math.cos(16 * p + layer)
                y = base - (1 - p) * h * (rolling + rng.normal(0, .009))
                ridge.append((round(w - x if side else x), round(y)))
            draw.polygon(ridge + [(ridge[-1][0], base), (ridge[0][0], base)], fill=color)
    for i in range(5):
        x, y = int(w * (.73 - .054 * i)), int(h * (.18 + .024 * math.sin(i * 1.4)))
        span = 17 - i
        draw.line((x-span, y-5, x-4, y-3, x, y, x+6, y-5, x+span, y-8), fill=near, width=3)
    return image


def fixtures(root, size):
    source = root / "demo"
    source.mkdir()
    audio, lyrics = source / "song.wav", source / "lines.json"
    _score(audio)
    images, rows = [], []
    for i, text in enumerate(("Under a paper moon", "The tide remembers", "We wake in gold")):
        path = source / f"sea-{i+1}.png"
        _landscape(i, size[1] > size[0]).save(path)
        images.append(path)
        rows.append({"text": text, "start": 4 * i + .5, "end": 4 * i + 3.65})
    atomic_json(lyrics, rows)
    return audio, lyrics, images
