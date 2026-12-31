"""Own an external launcher and its workers, including inherited output pipes.

This standard-library module is also shipped inside each standalone Blender launcher.
"""

import os
import signal
import subprocess
import time
from pathlib import Path


def stop(process, job):
    """Target only the process tree launched for this invocation."""
    signalled = False
    try:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
            signalled = True
        elif job and job.terminate():
            signalled = True
        elif process.poll() is None:
            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
            result = subprocess.run(
                [taskkill, "/T", "/F", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            signalled = result.returncode == 0
    except (KeyError, OSError, subprocess.SubprocessError):
        pass
    if not signalled and process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass
    # On Windows a second kill during job termination can cache an exit code
    # before the process handle signals. Wait for output handles to be released.
    try:
        process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


def launch(argv, **options):
    """On Windows assign the suspended process to its job before it can fork."""
    flags, job = 0, None
    if os.name == "nt":
        from ._windows_job import CREATE_SUSPENDED, Job

        flags, job = CREATE_SUSPENDED, Job()
    child = None
    try:
        child = subprocess.Popen(
            argv, shell=False, start_new_session=os.name != "nt", creationflags=flags, **options
        )
        if job:
            job.start(child)
        return child, job
    except BaseException:
        if child is not None:
            stop(child, job)
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream is not None:
                    stream.close()
        if job:
            job.close()
        raise


def communicate(child, timeout):
    """Wait for both output pipes and the launcher. Let Windows handle Ctrl+C between waits."""
    end = None if timeout is None else time.monotonic() + timeout
    interval = 0.5 if os.name == "nt" else 3600
    while True:
        wait = interval if end is None else max(0, min(end - time.monotonic(), interval))
        try:
            return child.communicate(timeout=wait)
        except subprocess.TimeoutExpired:
            if end is not None and time.monotonic() >= end:
                raise


def text(data):
    return (data or b"").decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


class TreeTimeout(subprocess.TimeoutExpired):
    """Timeout with partial bytes and the result of the bounded shutdown."""

    def __init__(self, child, timeout, stdout, stderr, ended):
        super().__init__(child.args, timeout, output=stdout, stderr=stderr)
        self.process_ended = ended


def run(argv, *, cwd=None, env=None, timeout=None, stdin=None, stdout=subprocess.PIPE, stderr=subprocess.PIPE):
    """Return UTF-8 output or stream it to the caller's log. Keep the original failure on interruption."""
    child, job = launch(argv, cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr)
    try:
        try:
            out, err = communicate(child, timeout)
        except subprocess.TimeoutExpired as exc:
            stop(child, job)
            try:
                out, err = child.communicate(timeout=2)
                ended = child.returncode is not None
            except subprocess.TimeoutExpired as late:
                # Even a detached worker retaining the write end cannot block shutdown.
                out, err, ended = late.stdout, late.stderr, False
            raise TreeTimeout(child, timeout, out or exc.stdout, err or exc.stderr, ended) from exc
        except BaseException:
            stop(child, job)
            raise
        return subprocess.CompletedProcess(argv, child.returncode, text(out), text(err))
    finally:
        if job:
            job.close()
        # On Windows communicate's reader threads own the handles. Closing a
        # buffered reader from this thread could block on a worker's open pipe.
        if os.name != "nt":
            for pipe in (child.stdout, child.stderr):
                if pipe is not None:
                    pipe.close()
