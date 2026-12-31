"""Atomic publication and persistent-inode locks for standalone packages."""

from __future__ import annotations

import errno
import math
import os
import stat
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

from .waiting import atomic_replace, monotonic, sleep


def write_parts(
    dest: Path, parts: tuple[bytes | memoryview, ...], *, publish: Callable[[Path, Path], object] = atomic_replace
) -> Path:
    """Publish only after the entire payload is durable. The caller owns the parent directory."""
    fd, name = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            for part in parts:
                stream.write(part)
            stream.flush()
            os.fsync(stream.fileno())
        publish(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _check_file(info: os.stat_result, path: Path) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise OSError(f"expected a regular lock file: {path}")


def _acquire(fd: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            # Lock byte zero even for a new, empty file. No write or truncation needed.
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise
    return True


def _release(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def try_lock(path: str | Path) -> Generator[bool, None, None]:
    """Try once, keeping the inode in place for existing waiters and future callers."""
    path = Path(path)
    try:
        _check_file(path.lstat(), path)
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        opened = os.fstat(fd)
        _check_file(opened, path)
        if not os.path.samestat(opened, path.lstat()):
            raise OSError(f"lock file changed: {path}")
        held = _acquire(fd)
        try:
            yield held
        finally:
            if held:
                _release(fd)
    finally:
        os.close(fd)


@contextmanager
def file_lock(path: str | Path, timeout: float = 5.0) -> Generator[None, None, None]:
    """Wait up to timeout seconds for the same exclusive lock, including a nonblocking first try."""
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("lock timeout must be nonnegative and finite")
    deadline = monotonic() + timeout
    while True:
        with try_lock(path) as acquired:
            if acquired:
                yield
                return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out waiting for lock: {path}")
        sleep(min(remaining, 0.05))
