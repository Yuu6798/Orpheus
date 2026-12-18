"""Check real presentation stamps. No model or production media is required."""

import subprocess

import imageio_ffmpeg
import pytest

from terpsichore.garment import _clock


def test_verify_complete_handoff_video(tmp_path):
    video = tmp_path / "clip.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x48:r=60000/1001",
            "-frames:v",
            "17",
            "-c:v",
            "mpeg4",
            str(video),
        ],
        check=True,
    )
    assert _clock(video, 17, [60000, 1001])["first_pts"] == 0
    for count in (16, 18):
        with pytest.raises(ValueError, match="decoded timestamps"):
            _clock(video, count, [60000, 1001])
    with pytest.raises(ValueError, match="clock"):
        _clock(video, 17, [30, 1])
    video.write_bytes(video.read_bytes()[:16])
    with pytest.raises(ValueError):
        _clock(video, 17, [60000, 1001])
