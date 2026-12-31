"""Exercise real, inherited workers through the same launch paths as the tools."""
import ctypes
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orpheus_catalog import _process_tree, agent_mode
from orpheus_catalog.runtime import RuntimeProbe

_PARENT = """
import os, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
(root / "parent").write_text(str(os.getpid()))
print("parent started", flush=True)
worker = subprocess.Popen([sys.executable, "-c", sys.argv[2], sys.argv[1]])
worker.wait()
"""
_WORKER = """
import os, pathlib, sys, time
root = pathlib.Path(sys.argv[1])
print("worker started", file=sys.stderr, flush=True)
(root / "worker.tmp").write_text(str(os.getpid()))
(root / "worker.tmp").rename(root / "worker")
time.sleep(60)
"""


def _argv(root):
    return [sys.executable, "-c", _PARENT, str(root), _WORKER]


def _alive(pid):
    if sys.platform == "win32":
        # Wait on a handle. os.kill(pid, 0) is destructive on Windows.
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.restype = wintypes.HANDLE
        proc = api.OpenProcess(0x00100000, False, pid)
        if not proc:
            assert ctypes.get_last_error() == 87
            return False
        try:
            return api.WaitForSingleObject(wintypes.HANDLE(proc), 0) != 0
        finally:
            api.CloseHandle(wintypes.HANDLE(proc))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _pids(root):
    pids = [int((root / name).read_text()) for name in ("parent", "worker")]
    assert len(set(pids)) == 2
    return pids


def _assert_gone(root):
    pids = _pids(root)
    until = time.monotonic() + 5
    while any(map(_alive, pids)) and time.monotonic() < until:
        time.sleep(0.025)
    assert not [pid for pid in pids if _alive(pid)]


def test_windows_job_can_be_imported_without_a_windows_loader(monkeypatch):
    module = Path(_process_tree.__file__).with_name("_windows_job.py")
    monkeypatch.delattr(ctypes, "WinDLL", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    job = runpy.run_path(str(module))["Job"]
    with pytest.raises(OSError, match="Windows"):
        job()


def test_timeout_terminates_both_generations_and_keeps_partial_output(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        _process_tree.run(_argv(tmp_path), timeout=3)
    error = caught.value
    assert error.timeout == 3
    assert b"parent started" in (error.stdout or b"")
    assert b"worker started" in (error.stderr or b"")
    _assert_gone(tmp_path)


def test_runtime_probe_keeps_timeout_hint_and_does_not_leak_workers(tmp_path):
    ok, message = RuntimeProbe(root=tmp_path, timeout=2)._run(_argv(tmp_path))
    assert not ok and "timeout (2 秒)" in message and "doctor --timeout 30" in message
    _assert_gone(tmp_path)


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_exec_without_deadline_stops_workers_before_propagating(tmp_path, monkeypatch, failure):
    def interrupt(child, timeout):
        assert timeout is None
        deadline = time.monotonic() + 8
        while not (tmp_path / "worker").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (tmp_path / "worker").is_file()
        assert child.poll() is None
        raise failure("cancelled")

    monkeypatch.setattr(_process_tree, "communicate", interrupt)
    item = {"id": "test.cancel", "kind": "command", "entrypoint": {"argv": ["python", *_argv(tmp_path)[1:]]}}
    with pytest.raises(failure, match="cancelled"):
        agent_mode.exec_capability({"capabilities": [item]}, "test.cancel", timeout=None)
    _assert_gone(tmp_path)


def test_output_from_slow_child_has_no_implicit_deadline():
    proc = _process_tree.run([sys.executable, "-c", "import time; time.sleep(0.65); print('ok')"])
    assert proc.stdout == "ok\n" and not proc.stderr and proc.returncode == 0


def test_blender_timeout_logs_both_partial_streams_and_reaps_workers(tmp_path, monkeypatch):
    from model3d.blender_adapter import launcher
    from model3d.io import ToolError

    monkeypatch.setattr(launcher, "argv_for", lambda *args: _argv(tmp_path))
    log = tmp_path / "logs" / "blender.log"
    with pytest.raises(ToolError, match="Blender が timeout（3 秒）") as error:
        launcher.run_blender(sys.executable, __file__, log=log, timeout=3)
    assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
    assert str(log) in str(error.value)
    text = log.read_text(encoding="utf-8")
    assert "parent started" in text and "worker started" in text
    _assert_gone(tmp_path)


def test_inherited_pipes_outlive_launcher_but_not_its_deadline(tmp_path):
    # The launcher has exited. Only its worker is keeping the pipes open.
    command = _argv(tmp_path)
    command[2] = _PARENT.replace("worker.wait()", "")
    with pytest.raises(subprocess.TimeoutExpired):
        _process_tree.run(command, timeout=3)
    _assert_gone(tmp_path)


if sys.platform == "win32":
    def test_windows_job_close_covers_abrupt_exit_of_the_owner(tmp_path):
        controller = """
import os, pathlib, sys, time
from orpheus_catalog import _process_tree
root = pathlib.Path(sys.argv[1])
child, job = _process_tree.launch([sys.executable, "-c", sys.argv[2], str(root), sys.argv[3]])
try:
    assert job.assigned
    end = time.monotonic() + 8
    while not (root / "worker").exists():
        assert time.monotonic() < end
        time.sleep(0.02)
    os._exit(29)
finally:
    _process_tree.stop(child, job)
    job.close()
"""
        proc = subprocess.run(
            [sys.executable, "-c", controller, str(tmp_path), _PARENT, _WORKER],
            timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert proc.returncode == 29
        _assert_gone(tmp_path)
