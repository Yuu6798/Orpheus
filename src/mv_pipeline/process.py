"""Keep non-interactive subprocesses bounded and preserve partial UTF-8 diagnostics."""

import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

TIMEOUT_ENV = "ORPHEUS_PROCESS_TIMEOUT_S"
DEFAULT_TIMEOUT = 7200


def seconds(timeout=None, default=DEFAULT_TIMEOUT):
    from .io import input_error

    name = "timeout_s"
    if timeout is None:
        name = TIMEOUT_ENV
        timeout = os.environ.get(name, default)
    try:
        value = float(timeout)
    except (TypeError, ValueError, OverflowError):
        value = 0
    if isinstance(timeout, bool) or not math.isfinite(value) or value <= 0:
        raise input_error(f"{name} は 0 より大きい秒数で指定してください。", field=name)
    return value


def _stop(process):
    """Target only the process tree launched for this invocation."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
            subprocess.run(
                [taskkill, "/T", "/F", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (KeyError, OSError, subprocess.SubprocessError):
        pass
    if process.poll() is None:
        try:
            process.kill()
            process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _wait(process, timeout):
    # Bound each Windows wait (DWORD milliseconds) even for very long configured jobs.
    end = time.monotonic() + timeout
    while True:
        try:
            process.wait(timeout=max(0, min(end - time.monotonic(), 3600)))
            return True
        except subprocess.TimeoutExpired:
            if time.monotonic() >= end:
                return False


def capture(argv, cwd, env, timeout):
    # An inherited pipe could otherwise keep communicate() waiting for a grandchild.
    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err,
    ):
        process = subprocess.Popen(
            argv, cwd=cwd, env=env, shell=False, stdout=out, stderr=err, start_new_session=os.name != "nt"
        )
        try:
            finished = _wait(process, timeout)
        finally:
            if process.returncode is None:
                _stop(process)
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(argv, process.returncode, out.read(), err.read()), not finished
