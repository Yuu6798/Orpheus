"""Keep non-interactive subprocesses bounded and preserve partial UTF-8 diagnostics."""

import math
import os
import signal
import subprocess
import time
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from typing import Generic, NamedTuple, TypeVar
from weakref import WeakKeyDictionary, finalize

TIMEOUT_ENV = "ORPHEUS_PROCESS_TIMEOUT_S"
DEFAULT_TIMEOUT = 7200
_running: WeakKeyDictionary = WeakKeyDictionary()   # この処理が起動した外部プログラム → (Windows のジョブ, 起動した時点の中止の印)
_cancel: Event | None = None                        # 作業用のスレッドからの起動にも効くよう、スレッドごとには持たない
_apart: ContextVar[bool] = ContextVar("orpheus-apart", default=False)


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


@contextmanager
def cancellable(event):
    """画面の「中止」用。中では、cancel(event) が実行中の外部プログラムを止め、新しい起動も断る。"""
    global _cancel
    before, _cancel = _cancel, event
    try:
        yield
    finally:
        _cancel = before


@contextmanager
def apart():
    """同じプロセスの中の、別の処理。中で起動したものは、ほかの処理の中止で止まらず、断られもしない。"""
    token = _apart.set(True)
    try:
        yield
    finally:
        _apart.reset(token)


def _mark():
    return None if _apart.get() else _cancel


def cancel(event):
    """event を印にして起動した外部プログラムだけを、子ごと止める。待っている側は失敗として戻り、一時ファイルを片付ける。"""
    event.set()
    for process, (job, mark) in list(_running.items()):
        if mark is event and process.poll() is None:
            _stop(process, job)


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


def _launch(argv, **options):
    mark = _mark()
    if mark is not None and mark.is_set():
        from .io import RecoveryError

        raise RecoveryError("処理を中止しました。", code="INTERRUPTED")
    flags, job = 0, None
    if os.name == "nt":
        from .windows_job import CREATE_SUSPENDED, Job

        flags, job = CREATE_SUSPENDED, Job()
    process = None
    try:
        process = subprocess.Popen(
            argv, shell=False, **options,
            start_new_session=os.name != "nt", creationflags=flags,
        )
        if job:
            job.start(process)
        _running[process] = job, mark
        if mark is not None and mark.is_set():
            _stop(process, job)          # 起動した瞬間に中止された。待つ側が失敗として受け取る
        return process, job
    except BaseException:
        if process is not None:
            _stop(process, job)
            for pipe in (process.stdin, process.stdout, process.stderr):
                if pipe is not None:
                    _close_pipe(pipe)
        if job:
            job.close()
        raise


_Output = TypeVar("_Output", str, bytes)


class Captured(NamedTuple, Generic[_Output]):
    """The return code is unknown when a detached worker retains a pipe."""

    args: list[str]
    returncode: int | None
    stdout: _Output
    stderr: _Output


class _Reader(Thread):
    """1 本のパイプを読み、全文を持ちながら届いた分をその場でログへ渡す。"""

    def __init__(self, name, pipe, log):
        super().__init__(name=f"orpheus-{name}", daemon=True)
        self._source, self._pipe, self._log = name, pipe, log
        self._chunks = []

    def run(self):
        try:
            while data := os.read(self._pipe.fileno(), 65536):
                self._chunks.append(data)
                self._log.feed(self._source, data)
        except (OSError, ValueError):
            pass   # 打ち切りの後に、パイプを先に閉じた
        self._log.feed(self._source, b"", final=True)

    @property
    def data(self):
        return b"".join(self._chunks)


class _LoggedOutput:
    """communicate と同じ形で待ちながら、出力をログへ流す。"""

    def __init__(self, process, log):
        self._process = process
        log.open()
        self._readers = [_Reader("stdout", process.stdout, log), _Reader("stderr", process.stderr, log)]
        for reader in self._readers:
            reader.start()

    def communicate(self, timeout):
        end = time.monotonic() + timeout
        for reader in self._readers:
            reader.join(max(0, end - time.monotonic()))
            if reader.is_alive():
                raise subprocess.TimeoutExpired(self._process.args, timeout, *(r.data for r in self._readers))
        self._process.wait(max(0, end - time.monotonic()))
        return tuple(reader.data for reader in self._readers)


def capture(argv, cwd, env, timeout, *, binary=False, log=None, stdin=None):
    """出力を集めて返す。log（live_log.LiveLog）を渡すと、集めながらファイルへも書く。閉じるのは呼ぶ側。"""
    def captured(status, stdout, stderr):
        if binary:
            return Captured(argv, status, stdout or b"", stderr or b"")
        return Captured(argv, status, _text(stdout), _text(stderr))

    process, job = _launch(argv, cwd=cwd, env=env, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    unread = False
    try:
        output = process if log is None else _LoggedOutput(process, log)
        try:
            stdout, stderr = _communicate(output, timeout)
            return captured(process.returncode, stdout, stderr), False
        except subprocess.TimeoutExpired:
            _stop(process, job)
            try:
                stdout, stderr = output.communicate(timeout=2)
                status = process.returncode
            except subprocess.TimeoutExpired as remaining:
                # A detached worker may still hold a pipe. Never wait indefinitely
                # for it or report that we confirmed completion.
                stdout, stderr = remaining.stdout, remaining.stderr
                status, unread = None, True
            return captured(status, stdout, stderr), True
    except BaseException:
        _stop(process, job)
        if log is not None:
            log.abandon()
        raise
    finally:
        if job:
            job.close()
        # A reader blocked on a detached worker owns its pipe; closing it here could block as well.
        if (os.name != "nt") if log is None else not unread:
            process.stdout.close()
            process.stderr.close()


def _close_pipe(pipe):
    try:
        pipe.close()
    except OSError:
        # The worker may have already closed its end while we were flushing.
        pass


def _pump(requests, pipe):
    """One outstanding operation. The worker also owns the final flush."""
    try:
        while True:
            item = requests.get()
            if item is None:
                return
            method, args, result = item
            try:
                result.set_result(method(*args))
            except BaseException as exc:
                result.set_exception(exc)
            finally:
                # Never retain a frame between requests.
                del item, method, args, result
    finally:
        _close_pipe(pipe)


def _release_stream(child, job, requests, worker):
    """Release a discarded reader without keeping a reference to its owner."""
    try:
        if child is not None:
            _stop(child, job)
    finally:
        requests.put(None)
        worker.join(timeout=2)
        if job:
            job.close()


class Stream:
    """Synchronous one-way frames, with a separate time budget for each blocking call.

    Waiting for Python to draw the next frame is not an encoder timeout. A
    single daemon performs I/O, including the final flush. The caller waits
    for acknowledgement before reusing the buffer. No frame queue builds up.
    """

    def __init__(self, argv, *, stderr, writing=False, log_path=None):
        self._timeout = seconds()
        self._argv = argv
        self._writing = writing
        self._log_path = log_path
        self._closed = False
        self._requests = SimpleQueue()
        self._child, self._job = _launch(
            argv, stdin=subprocess.PIPE if writing else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if writing else subprocess.PIPE, stderr=stderr,
        )
        self._pipe = self._child.stdin if writing else self._child.stdout
        try:
            self._worker = Thread(target=_pump, args=(self._requests, self._pipe), name="orpheus-pipe", daemon=True)
            self._worker.start()
            self._release = finalize(self, _release_stream, self._child, self._job, self._requests, self._worker)
        except BaseException:
            _stop(self._child, self._job)
            self._requests.put(None)
            _close_pipe(self._pipe)
            if self._job:
                self._job.close()
            raise

    def _call(self, method, *args):
        from .io import process_timeout

        if self._closed:
            raise ValueError("Stream is closed")
        result = Future()
        self._requests.put((method, args, result))
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                return result.result(timeout=min(3600, max(0, deadline - time.monotonic())))
            except TimeoutError:
                if result.done():  # the I/O operation itself may have raised TimeoutError
                    return result.result()
                if time.monotonic() >= deadline:
                    self.close()
                    status = None if self._worker.is_alive() else self._child.returncode
                    raise process_timeout(self._argv, self._timeout, status, log=self._log_path) from None

    def poll(self):
        """Return the actual child status, including after a seek or early close."""
        return self._child.poll()

    def read(self, count):
        return self._call(self._pipe.read, count)

    def write(self, data):
        return self._call(self._pipe.write, data)

    def wait(self):
        if self._writing:
            self._call(self._pipe.close)
        code = self._call(self._child.wait)
        # A successful wait has already reaped the child. Release the pipe and
        # job now, and never signal a process group whose ID could be reused.
        self._release.detach()
        self._closed = True
        _release_stream(None, self._job, self._requests, self._worker)
        return code

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
