"""Exercise real decoding, optical flow and cache replay without any model or production media."""

import subprocess

import imageio_ffmpeg
import numpy as np
import pytest

from terpsichore import video
from terpsichore.jobs import write
from terpsichore.observe import OBSERVE, observe, verify_observations


def fake_model(size):
    def run(frame, boxes):
        assert frame.shape == (96, 160, 3)
        assert boxes == [[0, 0, 160, 96]]
        pose = np.zeros((1, size, 3))
        pose[..., 0] = 79.5
        pose[..., 1] = np.linspace(10, 85, size)
        scores = np.ones((1, size))
        if size == 17:
            return pose[:, :, :2], scores
        return pose, scores, None, pose[:, :, :2]

    return run


def test_video_measurement_cache_and_presentation_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "models", lambda *args: (fake_model(17), fake_model(133)))
    clip = tmp_path / "test.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x96:rate=60000/1001",
            "-frames:v",
            "6",
            "-c:v",
            "libx264",
            str(clip),
        ],
        check=True,
    )
    (tmp_path / "body.onnx").touch()
    (tmp_path / "whole.onnx").touch()
    spec = {
        "schema_version": OBSERVE,
        "fps": [60000, 1001],
        "frames": 6,
        "pixels": [160, 96],
        "inputs": {"video": clip.name, "body_model": "body.onnx", "whole_model": "whole.onnx"},
    }
    job = tmp_path / "video.json"
    write(job, spec)
    tracks = tmp_path / "tracks"
    observe(job, tracks, keep_cache=True)
    record = verify_observations(tracks)
    assert record["measurement"]["timestamps"]["last_pts"] == 5 * 1001
    assert record["cache_saved"]
    assert np.any(np.load(tracks / "fields.npy", allow_pickle=False))
    restored = {
        **spec,
        "inputs": {"detections": "tracks/detections.npz", "flow": "tracks/fields.npy"},
        "expected_marks": record["state_sha256"],
    }
    write(tmp_path / "cached.json", restored)
    result = observe(tmp_path / "cached.json", tmp_path / "recovered")
    assert result["state_sha256"] == record["state_sha256"]
    repeat = tmp_path / "direct"
    assert observe(job, repeat)["state_sha256"] == record["state_sha256"]
    assert not (repeat / "fields.npy").exists()
    assert not verify_observations(repeat)["cache_saved"]
    write(tmp_path / "bad.json", {**spec, "fps": [30, 1]})
    with pytest.raises(ValueError, match="clock"):
        observe(tmp_path / "bad.json", tmp_path / "bad")
    with (tracks / "fields.npy").open("ab") as f:
        f.write(b"unexpected")
    with pytest.raises(ValueError, match="cache changed"):
        verify_observations(tracks)
