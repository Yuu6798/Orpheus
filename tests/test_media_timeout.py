"""Bound media probes and layer rendering, including probes that return nonzero."""

import subprocess
import sys
from pathlib import Path

import pytest

from mv_pipeline import deliver, io, layer, media, process
from mv_pipeline.audio import end
from mv_pipeline.fx import probe
from mv_pipeline.gate import checks, flashes, tail


def test_capturing_a_probe_keeps_both_streams_and_exit_status():
    argv = [sys.executable, "-I", "-c", (
        "import sys;sys.stdout.buffer.write(bytes([13,10,0,255]));"
        "sys.stderr.buffer.write(bytes([255,13,10]));sys.exit(1)"
    )]
    raw = io.run_captured(argv, binary=True)
    assert (raw.returncode, raw.stdout, raw.stderr) == (1, b"\r\n\0\xff", b"\xff\r\n")
    text = io.run_captured(argv)
    assert (text.returncode, text.stdout, text.stderr) == (1, "\n\0\ufffd", "\ufffd\n")


@pytest.mark.parametrize("call", [
    checks._info, flashes.base_rate, lambda path: tail.first_time(path, "v"),
    end.decode, probe.check_video, lambda path: deliver._run(["-i", str(path)], []),
])
def test_ffmpeg_stall_is_a_timeout_even_in_quality_checks(call, tmp_path, monkeypatch):
    popen = subprocess.Popen

    def substitute(argv, *args, **kwargs):
        if argv[0] == "stalling-ffmpeg":
            argv = [sys.executable, "-I", "-c", "import time;time.sleep(10)"]
        return popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", substitute)
    for module in (media, flashes, checks):
        monkeypatch.setattr(module, "ffmpeg", lambda: "stalling-ffmpeg")
    monkeypatch.setenv(process.TIMEOUT_ENV, ".8")
    path = tmp_path / "sample.mp4"
    path.touch()
    with pytest.raises(io.RecoveryError) as caught:
        call(path)
    assert caught.value.recovery_code == "PROCESS_TIMEOUT"
    assert caught.value.recovery_details["process_ended"] is True


@pytest.mark.parametrize("kind", ["flash", "tail"])
def test_gate_does_not_classify_expired_measurement_as_content_failure(monkeypatch, kind):
    def timeout(*args):
        raise io.process_timeout(["ffmpeg"], 1, -1)

    monkeypatch.setattr(flashes if kind == "flash" else tail, "measure", timeout)
    call = checks.check_flashes if kind == "flash" else checks.check_tail
    with pytest.raises(io.RecoveryError) as caught:
        call({}, Path("clip.mp4"), None, {"delta": 0.1, "max_per_s": 2})
    assert caught.value.recovery_code == "PROCESS_TIMEOUT"


@pytest.mark.parametrize("kind", ["flash", "tail"])
def test_invalid_timeout_does_not_become_a_content_failure(monkeypatch, kind):
    monkeypatch.setenv(process.TIMEOUT_ENV, "invalid")
    monkeypatch.setattr(flashes if kind == "flash" else tail, "measure", lambda *args: process.seconds())
    call = checks.check_flashes if kind == "flash" else checks.check_tail
    with pytest.raises(io.RecoveryError, match=process.TIMEOUT_ENV):
        call({}, Path("clip.mp4"), None, {"delta": 0.1, "max_per_s": 2})


def test_timed_out_renderer_leaves_its_partial_log(tmp_path, monkeypatch):
    monkeypatch.setenv(process.TIMEOUT_ENV, "2.5")
    script = tmp_path / "renderer.py"
    script.write_text(
        'import sys,time\nprint("start-render",flush=True)\n'
        'print("diagnostic",file=sys.stderr,flush=True)\ntime.sleep(15)\n',
        encoding="utf-8",
    )
    log = tmp_path / "renderer.log"
    with pytest.raises(io.RecoveryError) as caught:
        layer._run_renderer(script, "entry", "clip", "props", tmp_path, None, 1, log)
    assert caught.value.recovery_code == "PROCESS_TIMEOUT"
    assert Path(caught.value.recovery_details["log"]) == log.resolve()
    contents = log.read_text(encoding="utf-8")
    assert "start-render" in contents and "diagnostic" in contents
