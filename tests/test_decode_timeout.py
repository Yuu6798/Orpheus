"""One blocked frame must not hold an entire render or inspection."""

import gc
import subprocess
import sys
import threading
from contextlib import closing

import pytest

from mv_pipeline import media, process
from mv_pipeline.fx import probe
from mv_pipeline.inspection import video
from mv_pipeline.io import PipelineError, RecoveryError

_INFO = {"width": 2, "height": 2, "matrix": "bt709"}


def _decoder(monkeypatch, script):
    popen = subprocess.Popen

    def substitute(argv, *args, **kwargs):
        if argv[0] == "local-decoder":
            argv = [sys.executable, "-I", "-c", script]
        return popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", substitute)
    monkeypatch.setattr(media, "ffmpeg", lambda: "local-decoder")
    monkeypatch.setenv(process.TIMEOUT_ENV, "0.8")


@pytest.mark.parametrize("route", ["compare", "dance", "frames", "grab", "selected"])
def test_stalled_rawvideo_is_bounded_on_each_reader(route, monkeypatch):
    _decoder(monkeypatch, "import sys,time;sys.stdout.buffer.write(b'x');sys.stdout.flush();time.sleep(5)")
    with pytest.raises(RecoveryError) as caught:
        if route == "compare":
            with closing(probe.RawFrames("in.mp4", (2, 2, 3), (), "null", "rgb24")) as reader:
                reader.read()
        elif route == "dance":
            pytest.importorskip("cv2")
            from mv_pipeline.dance.clips import _Bt709Capture

            capture = _Bt709Capture("in.mp4", 2, 2)
            try:
                capture.read()
            finally:
                capture.release()
        elif route == "frames":
            list(video.frames("in.mp4", None, _INFO))
        elif route == "grab":
            video.grab("in.mp4", [0], _INFO)
        else:
            list(video.selected_frames("in.mp4", [0], _INFO))
    assert caught.value.recovery_code == "PROCESS_TIMEOUT"
    assert caught.value.recovery_details["process_ended"]
    assert not any(t.name == "orpheus-pipe" for t in threading.enumerate())


def test_early_close_does_not_keep_a_decoder(monkeypatch):
    _decoder(monkeypatch, "import sys,time;sys.stdout.buffer.write(bytes(12));sys.stdout.flush();time.sleep(5)")
    monkeypatch.setenv(process.TIMEOUT_ENV, "5")
    with closing(video.frames("in.mp4", None, _INFO)) as frames:
        assert next(frames)[1].shape == (2, 2, 3)
    assert not any(t.name == "orpheus-pipe" for t in threading.enumerate())


def test_wait_releases_the_reader_without_signalling_a_reaped_child(monkeypatch):
    monkeypatch.setattr(process, "_stop", lambda *args: pytest.fail("already waited"))
    with process.Stream([sys.executable, "-I", "-c", "pass"], stderr=subprocess.DEVNULL) as reader:
        assert reader.read(1) == b""
        assert reader.wait() == 0
        assert not reader._worker.is_alive()
    assert reader.poll() == 0


def test_abandoned_reader_stops_a_worker_and_child(monkeypatch):
    _decoder(monkeypatch, "import sys,time;sys.stdout.buffer.write(bytes(12));sys.stdout.flush();time.sleep(10)")
    monkeypatch.setenv(process.TIMEOUT_ENV, "5")
    reader = process.Stream(["local-decoder"], stderr=subprocess.DEVNULL)
    assert reader.read(12) == bytes(12)
    worker, child = reader._worker, reader._child
    del reader
    gc.collect()
    assert not worker.is_alive() and child.poll() is not None


def test_short_and_surplus_data_do_not_make_a_successful_inspection(monkeypatch):
    with monkeypatch.context() as patch:
        _decoder(patch, "import sys;sys.stdout.buffer.write(bytes(11))")
        with pytest.raises(PipelineError, match="途切れ"):
            list(video.frames("in.mp4", None, _INFO))
    _decoder(monkeypatch, "import sys;sys.stdout.buffer.write(bytes(4_000_000))")
    with pytest.raises(PipelineError, match="指定より多く"):
        list(video.selected_frames("in.mp4", [0], _INFO))
    fallback = {0: object()}
    monkeypatch.setattr(video, "_sequential", lambda *a: fallback)
    assert video.grab("in.mp4", [0], _INFO) is fallback
