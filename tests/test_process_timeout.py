"""Timeout handling from the local process wrapper through the adapter CLI."""

import json
import sys
import time
from pathlib import Path

import pytest

from mv_pipeline import cli, demo, process
from mv_pipeline.io import RecoveryError, atomic_json, read_json, run
from orpheus_catalog.schemas import validation_errors


def test_bad_limits_fail_before_launch(tmp_path, monkeypatch):
    target = tmp_path / "should not exist"
    argv = [sys.executable, "-c", "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()", target]
    for value in (True, 0, -1, float("inf"), float("nan"), 10**400, "unknown"):
        with pytest.raises(RecoveryError, match="timeout_s"):
            run(argv, timeout=value)
    monkeypatch.setenv(process.TIMEOUT_ENV, "nan")
    with pytest.raises(RecoveryError, match=process.TIMEOUT_ENV):
        run(argv)
    assert not target.exists()


def test_specific_limit_precedes_environment_and_command_default(monkeypatch):
    monkeypatch.delenv(process.TIMEOUT_ENV, raising=False)
    assert process.seconds() == 7200
    assert process.seconds(default=30) == 30
    monkeypatch.setenv(process.TIMEOUT_ENV, "0.125")
    assert process.seconds(default=30) == 0.125
    assert process.seconds(60) == 60
    assert run([sys.executable, "-c", "print('ok')"], timeout=60) == "ok\n"


def test_wait_for_output_inherited_by_worker(tmp_path, monkeypatch):
    worker = """
import pathlib, sys, time
time.sleep(0.35)
pathlib.Path("ready").touch()
print("worker done")
print("diagnostic", file=sys.stderr)
"""
    parent = """
import subprocess, sys
print("parent", flush=True)
subprocess.Popen([sys.executable, "-c", sys.argv[1]])
"""
    if sys.platform == "win32":
        from mv_pipeline.windows_job import Job

        start = Job.start

        def delayed_start(self, child):
            # Force the race with a fast launcher. Its worker must not have run yet.
            time.sleep(0.6)
            assert child.poll() is None and not (tmp_path / "ready").exists()
            start(self, child)

        monkeypatch.setattr(Job, "start", delayed_start)
    log = tmp_path / "worker.log"
    output = run([sys.executable, "-c", parent, worker], cwd=tmp_path, log=log, timeout=15)
    assert (tmp_path / "ready").exists()
    assert output == "parent\nworker done\n"
    assert log.read_text(encoding="utf-8") == "parent\nworker done\ndiagnostic\n"


@pytest.mark.parametrize("hold_parent", [True, False])
def test_timeout_stops_descendant_and_keeps_log(tmp_path, hold_parent):
    # The nested helper writes a file only if it survives until we release it.
    child = """
import pathlib,time
print('子を開始', flush=True)
for _ in range(300):
    if pathlib.Path('release').exists():
        pathlib.Path('survived').touch()
        break
    time.sleep(0.05)
"""
    parent = """
import subprocess,sys
print('途中の記録', file=sys.stderr, flush=True)
child = subprocess.Popen([sys.executable, '-u', '-c', sys.argv[1]])
if sys.argv[2] == "wait":
    child.wait()
"""
    log = tmp_path / "出力" / "log.txt"
    with pytest.raises(RecoveryError) as caught:
        argv = [sys.executable, "-c", parent, child, "wait" if hold_parent else "exit"]
        run(argv, cwd=tmp_path, log=log, timeout=2.0)
    (tmp_path / "release").touch()
    error = caught.value
    assert error.recovery_code == "PROCESS_TIMEOUT"
    assert error.recovery_details["process_ended"] is True and error.recovery_details["timeout_s"] == 2
    assert Path(error.recovery_details["log"]).samefile(log)
    assert "argv" not in error.recovery_details and child not in str(error)
    assert log.read_text(encoding="utf-8") == "子を開始\n途中の記録\n"
    time.sleep(0.4)
    assert not (tmp_path / "survived").exists()


def test_job_termination_waits_for_file_release_without_killing_twice(monkeypatch):
    from types import SimpleNamespace

    events = []
    child = SimpleNamespace(
        poll=lambda: None,
        kill=lambda: pytest.fail("duplicate termination"),
        wait=lambda timeout: events.append(("wait", timeout)),
    )
    job = SimpleNamespace(terminate=lambda: events.append("terminate") or True)
    monkeypatch.setattr(process, "os", SimpleNamespace(name="nt"))
    process._stop(child, job)
    assert events == ["terminate", ("wait", 10)]


def test_a_failed_signal_does_not_skip_waiting_for_cleanup(monkeypatch):
    from types import SimpleNamespace

    def denied(*args):
        raise PermissionError("already exiting")

    waits = []
    child = SimpleNamespace(pid=18, poll=lambda: None, kill=denied, wait=lambda timeout: waits.append(timeout))
    monkeypatch.setattr(process, "os", SimpleNamespace(name="posix", killpg=denied))
    monkeypatch.setattr(process, "signal", SimpleNamespace(SIGKILL=9))
    process._stop(child, None)
    assert waits == [10]


def test_unconfirmed_exit_keeps_partial_output_without_a_success_code(monkeypatch):
    import io
    import subprocess

    class StillOpen:
        stdout = io.BytesIO()
        stderr = io.BytesIO()

        def communicate(self, timeout):
            raise subprocess.TimeoutExpired("encoder", timeout, output=b"partial", stderr=b"waiting")

    monkeypatch.setattr(process, "_launch", lambda *a, **kw: (StillOpen(), None))
    monkeypatch.setattr(process, "_stop", lambda *a: None)
    result, expired = process.capture(["encoder"], None, None, 0.001)
    assert expired and result.returncode is None
    assert result.stdout == "partial" and result.stderr == "waiting"


def test_output_can_exceed_pipe_capacity_and_contain_invalid_utf8(tmp_path):
    script = r"""
import sys
sys.stderr.buffer.write(b'x' * 160000 + b'\r\n')
sys.stdout.buffer.write(b'\xff\r\nok\r')
"""
    log = tmp_path / "large.log"
    assert run([sys.executable, "-c", script], log=log, timeout=15) == "\ufffd\nok\n"
    assert log.read_text(encoding="utf-8") == "\ufffd\nok\n" + "x" * 160000 + "\n"


def test_only_remotion_ffprobe_gets_its_own_macos_libraries(tmp_path, monkeypatch):
    from mv_pipeline import media
    from orpheus_catalog import runtime

    probe = tmp_path / "bundled" / "ffprobe"
    probe.parent.mkdir()
    probe.touch(mode=0o755)
    probe.chmod(0o755)
    calls = []
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("DYLD_LIBRARY_PATH", "parent")
    monkeypatch.delenv("ORPHEUS_FFPROBE", raising=False)
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(media.shutil, "which", lambda name: None)

    def invoke(argv, **kwargs):
        calls.append((argv[0], kwargs.get("extra_env")))
        return str(probe) if argv[-1] == "ffprobe" else "{}"

    monkeypatch.setattr(media, "run", invoke)
    assert media.ffprobe() == str(probe)
    assert media.probe("demo.wav") == {}
    assert calls == [(media.node(), None), (str(probe), {"DYLD_LIBRARY_PATH": str(probe.parent)})]
    doctor = runtime.RuntimeProbe(active=True)
    monkeypatch.setattr(doctor, "tool", lambda req: {"status": "pass", "path": "node"})

    def launch(argv, **kwargs):
        if argv[0] == "node":
            assert kwargs.get("env") is None
            text = str(probe)
        else:
            assert kwargs["env"]["DYLD_LIBRARY_PATH"] == str(probe.parent)
            text = "ffprobe version fixture"
        return runtime.subprocess.CompletedProcess(argv, 0, text, "")

    monkeypatch.setattr(runtime.subprocess, "run", launch)
    assert doctor._ffprobe()["status"] == "pass"
    monkeypatch.setenv("ORPHEUS_FFPROBE", str(probe))
    media.probe("demo.wav")
    assert not calls[-1][1]
    assert runtime.os.environ["DYLD_LIBRARY_PATH"] == "parent"
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    assert runtime.remotion_probe_env(probe) == {}


def test_log_failure_does_not_hide_timeout(tmp_path):
    log = tmp_path / "a-directory"
    log.mkdir()
    with pytest.raises(RecoveryError) as caught:
        run([sys.executable, "-c", "import time;time.sleep(5)"], timeout=0.15, log=log)
    assert caught.value.recovery_code == "PROCESS_TIMEOUT"
    assert "log" not in caught.value.recovery_details
    assert "Could not write log" in str(caught.value)


def test_adapter_timeout_keeps_previous_output_and_allows_manual_retry(tmp_path, capsys):
    root = demo.create(tmp_path / "demo", 320, 180)
    capsys.readouterr()
    previous = root / "work/vocals.wav"
    original = (root / "work/audio/clip.wav").read_bytes()
    previous.write_bytes(original)
    script = """
import pathlib,sys,time
pathlib.Path(sys.argv[1]).write_bytes(b'partial')
print('started',flush=True)
time.sleep(10)
"""
    config = tmp_path / "config.json"
    options = {
        "tool": "fixture",
        "version": "1",
        "timeout_s": 1,
        "offset_s": 0,
        "argv": [sys.executable, "-c", script, "{output}"],
    }
    atomic_json(config, options)
    args = ["--response-json", "run-adapter", str(root), str(config), "--kind", "separation"]
    assert cli.main(args) == 1
    reply = json.loads(capsys.readouterr().out)
    assert validation_errors("mv-response", reply) == []
    assert reply["error"]["code"] == "PROCESS_TIMEOUT"
    assert not reply["error"]["recovery"]["automatic_retry"]
    assert not reply["error"]["recovery"]["resume"]["ready"]
    assert previous.read_bytes() == original
    assert read_json(root / "job.json")["stages"]["separation"]["status"] == "failed"
    assert "started" in (root / "work/adapter.log").read_text(encoding="utf-8")
    assert not (root / "work/separation.provenance.json").exists()
    options.update(
        timeout_s=30,
        argv=[sys.executable, "-c", "import shutil,sys;shutil.copyfile(*sys.argv[1:])", "{audio}", "{output}"],
    )
    atomic_json(config, options)
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert read_json(root / "job.json")["stages"]["separation"]["status"] == "succeeded"
    assert previous.read_bytes() == original and not (root / "work/pending-vocals.wav").exists()
