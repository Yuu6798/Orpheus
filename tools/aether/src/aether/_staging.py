"""Reserve output paths and recover only abandoned, locally owned staging directories."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path

from ._file_ops import try_lock, write_parts
from .waiting import time_ns

_OWNER = ".owner.json"
_GRACE_NS = 60 * 10**9


def _plain_dir(info: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(info.st_mode)
        and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _dead(pid: int) -> bool:
    """Only positive evidence of death permits cleanup. os.kill(pid, 0) is destructive on Windows."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER, not access denied
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value != 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError as exc:
        return exc.errno == errno.ESRCH
    return False


def _owner(fields: list[tuple[str, object]]) -> dict[str, object]:
    if len(fields) != 3 or {key for key, _ in fields} != {"pid", "host", "created_ns"}:
        raise ValueError("invalid owner")
    return dict(fields)


def _abandoned(marker: Path, host: str, cutoff: int) -> bool:
    info = marker.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or info.st_nlink != 1
        or info.st_size > 4096
    ):
        return False
    with marker.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            return False
        owner = json.loads(stream.read(4097), object_pairs_hook=_owner)
    if not isinstance(owner, dict) or not host or owner["host"] != host:
        return False
    pid, created = owner["pid"], owner["created_ns"]
    return (
        type(pid) is int and 0 < pid <= 0x7FFFFFFF and type(created) is int and 0 < created <= cutoff and _dead(pid)
    )


def _recover(target: Path, prefix: str, host: str) -> None:
    cutoff = time_ns() - _GRACE_NS
    with suppress(OSError):
        for path in target.parent.iterdir():
            if path == target or not path.name.startswith(prefix):
                continue
            with suppress(OSError, ValueError, RecursionError):
                before = path.lstat()
                if not _plain_dir(before) or not _abandoned(path / _OWNER, host, cutoff):
                    continue
                # Recheck identity after reading the marker. rmtree never traverses symlinks
                # or Windows directory junctions (Python 3.8+).
                after = path.lstat()
                if _plain_dir(after) and os.path.samestat(before, after):
                    shutil.rmtree(path)


@contextmanager
def staging(parent: Path, prefix: str) -> Generator[Path, None, None]:
    """Keep the recovery record outside the tree that gets hashed and renamed."""
    with tempfile.TemporaryDirectory(dir=parent, prefix=prefix) as tmp:
        root = Path(tmp)
        owner = {"pid": os.getpid(), "host": socket.gethostname(), "created_ns": time_ns()}
        write_parts(root / _OWNER, (json.dumps(owner).encode("utf-8"),))
        work = root / "take"
        work.mkdir()
        yield work


def _lock_path(target: Path) -> Path:
    # Never leave coordination files in the take or in a parent which may itself be sealed.
    user = str(os.getuid()) if hasattr(os, "getuid") else "user"
    folder = Path(tempfile.gettempdir()) / f"orpheus-output-locks-{user}"
    folder.mkdir(mode=0o700, exist_ok=True)
    info = folder.lstat()
    if not _plain_dir(info) or (hasattr(os, "getuid") and info.st_uid != os.getuid()):
        raise OSError(f"unsafe output lock directory: {folder}")
    key = os.path.normcase(str(target.resolve()))
    if sys.platform == "darwin":
        key = key.casefold()
    return folder / (hashlib.sha256(os.fsencode(key)).hexdigest() + ".lock")


@contextmanager
def output_folder(
    target: Path,
    prefix: str,
    publish: Callable[[Path, Path], object] | None,
    *,
    invalid: str = "output must be new or empty",
    allow_empty: bool = True,
) -> Generator[Path, None, None]:
    """Hold the same lock through validation, production and publication, including direct log writers."""
    target = target.absolute()
    with try_lock(_lock_path(target)) as acquired:
        if not acquired:
            raise ValueError(f"output already in use: {target}")
        try:
            original = target.lstat()
        except FileNotFoundError:
            original = None
        if original and (not allow_empty or not _plain_dir(original) or any(target.iterdir())):
            raise ValueError(f"{invalid}: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        _recover(target, prefix, socket.gethostname())
        if publish is None:
            yield target
            return
        with staging(target.parent, prefix) as work:
            yield work
            if original and os.path.samestat(original, target.lstat()):
                target.rmdir()  # Never remove a nonempty directory.
            if os.path.lexists(target):
                raise ValueError(f"{invalid}: {target}")
            publish(work, target)
