"""Synthetic frame codes, a timed audio burst and a stub detector. No downloaded models."""

import csv
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

from terpsichore import video
from terpsichore.camera import Camera
from terpsichore.comparison import MATCH, match_job, verify_match
from terpsichore.generation import generate
from terpsichore.jobs import read, write
from terpsichore.match_points import HEADER
from terpsichore.skeleton import Body

FFMPEG = Path(imageio_ffmpeg.get_ffmpeg_exe())


def ffmpeg(*args, data=None):
    return subprocess.run(
        [str(FFMPEG), "-v", "error", *args], input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def clip(path, fps, count, *, sound=False):
    audio = []
    if sound:
        with wave.open(str(path.with_suffix(".wav")), "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", ""))
            y = np.zeros(48000)
            y[14000:15200] = np.sin(2 * np.pi * np.arange(1200) / 60)
            wav.writeframes((y * 28000).astype("<i2").tobytes())
        audio = ["-i", str(path.with_suffix(".wav")), "-c:a", "aac"]
    # Encode six binary stripes per frame so compression and colour range rounding
    # cannot be mistaken for a one-frame shift.
    bits = (np.arange(count)[:, None, None] >> (np.arange(90) // 15)) & 1
    frames = np.broadcast_to((32 + 192 * bits).astype("uint8"), (count, 160, 90))
    ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        "90x160",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        *audio,
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "1",
        str(path),
        data=frames.tobytes(),
    )


def test_movie_codes_and_independent_model_clock(tmp_path):
    clip(tmp_path / "left.mp4", 24, 19, sound=True)
    clip(tmp_path / "right.mp4", 48, 33)
    for k, frames in [("a", range(4, 16)), ("b", range(3, 27, 2))]:
        with (tmp_path / f"{k}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            for f in frames:
                for label, x, y in (("eye", 45, 18), ("ankle.L", 60, 120), ("ankle.R", 30, 120)):
                    writer.writerow([f, label, "visible", x, y, ""])
    spec = {
        "schema_version": MATCH,
        "inputs": {"reference": "a.csv", "model": "b.csv", "video": "left.mp4", "render": "right.mp4"},
        "source": {"fps": [24, 1], "pixels": [90, 160], "window": [4, 16]},
        "model": {"fps": [48, 1], "first_frame": 3},
        "calibration": [4, 7],
    }
    job, out = tmp_path / "job.json", tmp_path / "pair"
    write(job, spec)
    match_job(job, out, movie=True)
    assert verify_match(out)["movie"]
    media = read(out / "match.json")["media"]
    w, h = media["size"]
    path = str(out / "comparison.mp4")
    samples = ffmpeg(
        "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"
    )
    frames = np.frombuffer(samples, np.uint8).reshape(12, h, w)
    for side, expected in enumerate([np.arange(4, 16), np.arange(3, 27, 2)]):
        x = side * w // 2 + w // 24 + np.arange(6) * (w // 12)
        code = (frames[:, h // 2, x] > 128) @ (1 << np.arange(6))
        np.testing.assert_array_equal(code, expected)
    signal = ffmpeg("-i", path, "-map", "0:a:0", "-ar", "48000", "-ac", "1", "-f", "s16le", "-")
    samples = np.frombuffer(signal, "<i2").astype(float)
    onset = np.flatnonzero(abs(samples) > 7000)[0]
    assert abs(onset - (14000 - 4 * 2000)) < 96
    with pytest.raises(ValueError, match="clock"):
        video.checked_decoder(FFMPEG, tmp_path / "left.mp4", 6, [90, 160], Fraction(30), first=4)
    with pytest.raises(ValueError, match="timestamps"):
        video.checked_decoder(FFMPEG, tmp_path / "right.mp4", 8, [90, 160], Fraction(48), first=26)
    with pytest.raises(ValueError, match="aspect ratio"):
        video.checked_decoder(FFMPEG, tmp_path / "right.mp4", 3, [80, 160], Fraction(48), first=3)
    (out / "comparison.mp4").write_bytes(b"drift")
    with pytest.raises(ValueError, match="modified comparison"):
        verify_match(out)


def test_windowed_capture_solve_refit_no_audio(tmp_path, monkeypatch):
    dancer = generate(Body(), Fraction(30), beats=2)
    clip(tmp_path / "input.mp4", 30, 20)
    camera = Camera(390, 0.85, 319, 179.5, 2, (360, 640))
    xy = camera.landmarks(dancer)[2]
    calls = []

    def fake_model(count):
        def infer(image, boxes):
            pose = np.zeros((1, count, 4))
            pose[0, :17, :2] = xy
            pose[0, :17, 3] = 1
            if len(calls) % 4 >= 2:
                pose[0] = video.unmirror(pose[0], 360)
            pixels = image[0, 30 + np.arange(6) * 60, 0] > 128
            if len(calls) % 4 >= 2:
                pixels = pixels[::-1]
            calls.append(int(pixels @ (1 << np.arange(6))))
            if count == 17:
                return pose[:, :, :2], pose[:, :, 3]
            return pose[:, :, :3], pose[:, :, 3], None, pose[:, :, :2]

        return infer

    monkeypatch.setattr(video, "models", lambda *args: (fake_model(17), fake_model(133)))
    for name in ("body", "whole"):
        (tmp_path / f"{name}.onnx").touch()
    job, out = tmp_path / "shot.json", tmp_path / "shot"
    write(
        job,
        {
            "schema_version": MATCH,
            "inputs": {"video": "input.mp4", "body_model": "body.onnx", "whole_model": "whole.onnx"},
            "source": {"fps": [30, 1], "pixels": [360, 640], "window": [3, 17]},
            "camera": camera.parameters.tolist(),
            "calibration": [3, 6],
        },
    )
    match_job(job, out, movie=True)
    np.testing.assert_array_equal(calls, np.repeat(np.arange(3, 17), 4))
    assert verify_match(out)["frames"] == 14
    assert read(out / "match.json")["media"]["right"] == "projection"
    edits = tmp_path / "hand.csv"
    edits.write_text(",".join(HEADER) + "\n5,wrist.L,occluded,,,overlap\n")
    new = tmp_path / "refitted"
    match_job(out / "refit.json", new, edits=edits)
    assert len(calls) == 4 * 14
    assert read(new / "metrics.json")["positions_pct"]["wrist.L"]["n"] == 13
    assert verify_match(new)["frames"] == 14
    (tmp_path / "input.mp4").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="inputs changed"):
        match_job(out / "refit.json", tmp_path / "wrong", edits=edits)
