"""Keep non-interactive subprocesses bounded and preserve partial UTF-8 diagnostics."""

import math
import os
import signal
import subprocess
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


def _stop(process, job):
    """Target only the process tree launched for this invocation."""
    try:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        elif not (job and job.terminate()) and process.poll() is None:
            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
            subprocess.run(
                [taskkill, "/T", "/F", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
    except (KeyError, OSError, subprocess.SubprocessError):
        pass
    if process.poll() is None:
        try:
            process.kill()
            process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _communicate(process, timeout):
    # Like subprocess.run(capture_output=True), wait for BOTH inherited output
    # streams as well as the launcher. Bound each Windows wait (DWORD ms).
    end = time.monotonic() + timeout
    while True:
        try:
            return process.communicate(timeout=max(0, min(end - time.monotonic(), 3600)))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= end:
                raise


def _text(data):
    return (data or b"").decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def capture(argv, cwd, env, timeout):
    flags, job = 0, None
    if os.name == "nt":
        from .windows_job import CREATE_SUSPENDED, Job

        flags, job = CREATE_SUSPENDED, Job()
    process = None
    try:
        process = subprocess.Popen(
            argv, cwd=cwd, env=env, shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=os.name != "nt", creationflags=flags,
        )
        if job:
            job.start(process)
        stdout, stderr = _communicate(process, timeout)
        return subprocess.CompletedProcess(argv, process.returncode, _text(stdout), _text(stderr)), False
    except subprocess.TimeoutExpired:
        _stop(process, job)
        try:
            stdout, stderr = process.communicate(timeout=2)
            status = process.returncode
        except subprocess.TimeoutExpired as remaining:
            # A detached worker may still hold a pipe. Never wait indefinitely
            # for it or report that we confirmed completion.
            stdout, stderr = remaining.stdout, remaining.stderr
            status = None
        return subprocess.CompletedProcess(argv, status, _text(stdout), _text(stderr)), True
    except BaseException:
        if process is not None:
            _stop(process, job)
        raise
    finally:
        if job:
            job.close()
        if process is not None and os.name != "nt":
            process.stdout.close()
            process.stderr.close()
