"""Prepare a local timing editor. The media stays beside the page and is never embedded."""

import math
import wave
from pathlib import Path

import numpy as np

from .. import page
from ..io import read_json


def _levels(wav, bars=156):
    # Always the pipeline's own 48 kHz, PCM16 stereo clip.
    with wave.open(str(wav), "rb") as track:
        n = math.ceil(track.getnframes() / bars)
        levels = []
        for _ in range(bars):
            chunk = np.frombuffer(track.readframes(n), dtype="<i2")
            levels.append(float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) if chunk.size else 0)
    scale = max(1, max(levels))
    return [max(1, round(22 * x / scale)) for x in levels]


def _peaks(wav, most=60000):
    """拡大表示の波形。1 秒 100 点まで、長い曲は全体で most 点まで。"""
    with wave.open(str(wav), "rb") as track:
        rate, count = track.getframerate(), track.getnframes()
        stride = max(math.ceil(rate / 100), math.ceil(count / most))
        peaks = []
        while len(chunk := np.frombuffer(track.readframes(stride * 512), dtype="<i2")):
            loud = np.abs(chunk.astype(np.int32))
            peaks.extend(np.maximum.reduceat(loud, np.arange(0, len(loud), stride * track.getnchannels())).tolist())
    scale = max(1, max(peaks, default=1))
    return {"interval": stride / rate, "peaks": [round(100 * x / scale) for x in peaks]}


def write(root, result):
    states = {"unreviewed": "試写版", "user_confirmed": "確認後の動画", "synthetic_fixture": "合成デモ"}
    timings = read_json(root / "timings.json")
    clip = root / "lyrics/work/audio/clip.wav"
    data = {**timings, "fps": result["fps"], "duration": result["timing"]["audio_seconds"],
            "state": states[result["review"]], "video": Path(result["video"]).name,
            "wave": _levels(clip), "peaks": _peaks(clip), "input": page.fingerprint([timings, result["fps"]])}
    out = root / "review.html"
    with out.open("x", encoding="utf-8", newline="\n") as file:
        file.write(page.build("song_review", data))
    return str(out)
