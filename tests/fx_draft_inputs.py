"""`mv fx draft` のテストが使う小さな素材（合成の画像 2 枚・音・歌詞 1 行）。"""
import wave

import numpy as np
import pytest
from PIL import Image, ImageFont

from mv_pipeline.io import atomic_json


def write_audio(path, rate=48_000, channels=2):
    samples = (np.sin(np.arange(rate * 2) * (2 * np.pi * 308 / rate)) * 4_000).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(np.repeat(samples, channels).tobytes())


@pytest.fixture
def draft_inputs(tmp_path):
    material = tmp_path / "material"
    images = material / "images"
    images.mkdir(parents=True)
    for name, color in (("red", (145, 25, 25)), ("blue", (25, 25, 145))):
        Image.new("RGB", (150, 100), color).save(images / f"{name}.png")
    cuts = {"size": [144, 96], "fps": 10, "frames": 20,
            "cuts": [{"id": "first", "image": "images/red.png", "start_s": 0, "move": "hold", "in": "cut"},
                     {"id": "second", "image": "images/blue.png", "start_s": 1, "move": "hold", "in": "xfade",
                      "in_dur_s": 0.2}]}
    lyrics = {"lines": [{"id": "line", "text": "Draft", "start_s": 0.15, "end_s": 1.4, "section": "chorus"}]}
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", lyrics)
    write_audio(material / "audio.wav")
    font = material / "caption.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    out = tmp_path / "out"
    return material, out, font
