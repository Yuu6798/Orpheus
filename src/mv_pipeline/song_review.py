"""Prepare a local timing editor. The media stays beside the page and is never embedded."""

import json
import math
import wave
from pathlib import Path

import numpy as np

from .io import read_json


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


def write(root, result):
    here = Path(__file__).parent
    template = (here / "song_review.html").read_text(encoding="utf-8")
    script = (here / "song_review.mjs").read_text(encoding="utf-8")
    states = {"unreviewed": "試写版", "user_confirmed": "確認後の動画", "synthetic_fixture": "合成デモ"}
    data = {**read_json(root / "timings.json"), "fps": result["fps"], "duration": result["timing"]["audio_seconds"],
            "state": states[result["review"]], "video": Path(result["video"]).name,
            "wave": _levels(root / "lyrics/work/audio/clip.wav")}
    # User text goes exclusively into JSON, never into executable code or HTML.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = template.replace("/* ORPHEUS_SCRIPT */", script).replace("__ORPHEUS_DATA__", payload)
    out = root / "review.html"
    with out.open("x", encoding="utf-8", newline="\n") as file:
        file.write(page)
    return str(out)
