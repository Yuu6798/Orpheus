"""Production pipe lifecycle with local stand-ins and no external encoders."""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mv_pipeline import encode, process
from mv_pipeline.io import PipelineError, RecoveryError

_HELPER = """
import pathlib, sys, time
partial = pathlib.Path(sys.argv[1])
partial.write_bytes(b"incomplete")
mode = sys.argv[2]
print("started", file=sys.stderr, flush=True)
if mode == 'write':
    time.sleep(6)
data = sys.stdin.buffer.read()
if mode == 'exit':
    time.sleep(6)
partial.write_bytes(data)
"""


def _command(monkeypatch, mode, seconds="1.5"):
    monkeypatch.setenv(process.TIMEOUT_ENV, seconds)
    monkeypatch.setattr(
        encode,
        "ffmpeg_command",
        lambda partial, *args: [
            sys.executable,
            "-I",
            "-c",
            _HELPER,
            str(partial),
            mode,
        ],
    )


@pytest.mark.parametrize("mode", ["write", "exit"])
def test_stalled_write_or_exit_keeps_prior_movie_and_log(tmp_path, monkeypatch, mode):
    _command(monkeypatch, mode)
    target = tmp_path / "movie.mp4"
    log = tmp_path / "記録" / "video.log"
    target.write_bytes(b"previous")
    frame = np.zeros((1024, 1024, 3), dtype=np.uint8)
    with pytest.raises(RecoveryError) as caught:
        encode.write_video(target, [frame], (1024, 1024), 24, 18, 1, log_path=log)
    error = caught.value
    assert error.recovery_code == "PROCESS_TIMEOUT"
    assert error.recovery_details["timeout_s"] == 1.5
    assert error.recovery_details["process_ended"] is True
    assert Path(error.recovery_details["log"]).samefile(log)
    assert "started" in log.read_text(encoding="utf-8")
    assert target.read_bytes() == b"previous"
    assert not encode.partial_path(target).exists()
    assert not any(t.name == "orpheus-pipe" for t in threading.enumerate())


def test_drawing_time_is_excluded_and_reusing_a_buffer_is_safe(tmp_path, monkeypatch):
    _command(monkeypatch, "copy", "1")
    target = tmp_path / "movie.mp4"
    frame = np.zeros((12, 18, 3), dtype=np.uint8)

    def frames():
        yield frame
        time.sleep(1.1)
        frame.fill(255)
        yield frame

    result = encode.write_video(target, frames(), (18, 12), 24, 18, 2)
    assert result["frames"] == 2
    assert target.read_bytes() == b"\x00" * frame.size + b"\xff" * frame.size


def test_failed_final_flush_does_not_publish_a_partial_movie(tmp_path, monkeypatch):
    class Pipe:
        def write(self, buf):
            pass

        def close(self):
            raise BrokenPipeError("late failure")

    class Child:
        stdin = Pipe()

        def wait(self):
            return 0

    _command(monkeypatch, "copy")
    monkeypatch.setattr(process, "_launch", lambda *a, **kw: (Child(), None))
    monkeypatch.setattr(process, "_stop", lambda *a: None)
    target = tmp_path / "movie.mp4"
    target.write_bytes(b"previous")
    encode.partial_path(target).write_bytes(b"incomplete")
    with pytest.raises(PipelineError, match="late failure"):
        encode.write_video(target, [np.zeros((2, 2, 3), dtype=np.uint8)], (2, 2), 24, 18, 1)
    assert target.read_bytes() == b"previous"
    assert not encode.partial_path(target).exists()
