"""Portable atomic I/O and cache for the catalog and standalone Aether wheel.

Keep src/orpheus_catalog/_storage.py and tools/aether/src/aether/_storage.py in sync.
The distribution boundary is checked by tests/test_foundation.py.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
import time
from pathlib import Path, PureWindowsPath

_WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
        "COM\xb9",
        "COM\xb2",
        "COM\xb3",
        "LPT\xb9",
        "LPT\xb2",
        "LPT\xb3",
    }
)


def _is_windows_reserved(segment: str) -> bool:
    stem = segment.partition(".")[0].partition(":")[0].rstrip(" ").upper()
    return stem in _WINDOWS_RESERVED


def safe_relative_path(name: str) -> Path:
    """OS 非依存で安全なプロジェクト内相対パス（/ 区切り・予約名・親参照なし）を検証して Path を返す。"""
    if (
        not isinstance(name, str)
        or not name
        or any(ord(c) < 32 or c in '<>:"\\|?*' for c in name)
        or PureWindowsPath(name).anchor
        or any(p in ("", ".", "..") or p[-1] in " ." or _is_windows_reserved(p) for p in name.split("/"))
    ):
        raise ValueError(f"unsafe relative path {name!r}")
    return Path(name)


def atomic_replace(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    attempts: int | None = None,
    step_s: float = 0.05,
) -> None:
    """os.replace の Windows ファイルロック（ウイルス検査や状態照会の一瞬の競合）耐性ラッパー。"""
    tries = (40 if os.name == "nt" else 1) if attempts is None else max(1, attempts)
    for attempt in range(tries):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(step_s)


def atomic_write_bytes(path: str | os.PathLike[str], payload: bytes) -> Path:
    """同一ディレクトリの仮ファイルへ fsync してからアトミックに置換する。"""
    return _write_parts(Path(path), (payload,))


def _write_parts(dest: Path, parts: tuple[bytes | memoryview, ...]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            for part in parts:
                stream.write(part)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


_KEY = re.compile(r"[0-9a-f]{64}")
_SUFFIX = re.compile(r"(?:\.[a-zA-Z0-9_-]+)+")
_MAGIC = b"OCS1"
_HEADER_SIZE = len(_MAGIC) + hashlib.sha256().digest_size


def _header(name: str, payload: bytes | memoryview) -> bytes:
    # The key describes the inputs, not the output. Bind the raw bytes to this exact entry too.
    digest = hashlib.sha256(name.encode("ascii") + b"\0")
    digest.update(payload)
    return _MAGIC + digest.digest()


def _directory(path: Path) -> bool:
    """Do not follow a symlink or a Windows junction in a namespace or shard."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(f"expected a cache directory: {path}")
    return True


class ContentAddressedStore:
    """Bounded binary cache with versioned, checked entries addressed by an input SHA-256."""

    def __init__(self, root_dir: str | Path, *, max_entries: int = 512, namespace: str = "v1") -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self._root = Path(root_dir).absolute()
        self.base = self._root / safe_relative_path(namespace)
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0

    def _entry_path(self, key_sha256: str, suffix: str) -> Path:
        key = key_sha256.strip().lower() if isinstance(key_sha256, str) else ""
        if not _KEY.fullmatch(key):
            raise ValueError("expected a SHA-256 key")
        if not isinstance(suffix, str) or not _SUFFIX.fullmatch(suffix) or suffix.lower().endswith(".tmp"):
            raise ValueError("expected a file extension without path components")
        return self.base / key[:2] / f"{key}{suffix}"

    def _ready(self, folder: Path, *, create: bool = False) -> bool:
        path = self._root
        if create:
            path.mkdir(parents=True, exist_ok=True)
        if not _directory(path):
            return False
        for name in folder.relative_to(self._root).parts:
            path /= name
            if create:
                path.mkdir(exist_ok=True)
            if not _directory(path):
                return False
        return True

    def _read(self, path: Path, size: int | None, dest: memoryview | None) -> bytes | memoryview | None:
        if not self._ready(path.parent) or not stat.S_ISREG(path.lstat().st_mode):
            return None
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            length = opened.st_size - _HEADER_SIZE
            if length < 0 or (size is not None and length != size):
                return None
            header = stream.read(_HEADER_SIZE)
            if dest is None:
                payload = stream.read(length)
            else:
                if stream.readinto(dest) != length:
                    return None
                payload = dest
            if len(payload) != length or header != _header(path.name, payload):
                return None
        try:
            # Windows lacks utime(..., follow_symlinks=False). Do not touch a replacement or a link.
            if os.path.samestat(opened, path.lstat()):
                os.utime(path, None)
        except OSError:
            pass
        return payload

    def _get(self, path: Path, size: int | None, dest: memoryview | None = None) -> bytes | memoryview | None:
        try:
            data = self._read(path, size, dest)
        except OSError:
            data = None
        if data is None:
            self.misses += 1
        else:
            self.hits += 1
        return data

    def get_bytes(self, key_sha256: str, *, expected_size: int | None = None, suffix: str = ".bin") -> bytes | None:
        data = self._get(self._entry_path(key_sha256, suffix), expected_size)
        return data if isinstance(data, bytes) else None

    def get_into(self, key_sha256: str, dest: memoryview, *, suffix: str = ".bin") -> bool:
        """Read directly into a contiguous writable buffer. Discard its contents on a miss."""
        view = dest.cast("B")
        return self._get(self._entry_path(key_sha256, suffix), len(view), view) is not None

    def put_bytes(self, key_sha256: str, payload: bytes | memoryview, *, suffix: str = ".bin") -> Path:
        path = self._entry_path(key_sha256, suffix)
        if not self._ready(path.parent, create=True) or path.is_symlink():
            raise OSError(f"invalid cache entry: {path}")
        view = memoryview(payload).cast("B")
        _write_parts(path, (_header(path.name, view), view))
        self.prune_lru()
        return path

    def _entries(self) -> list[tuple[int, Path]]:
        entries = []
        if not self._ready(self.base):
            return entries
        for shard in self.base.iterdir():
            if not re.fullmatch(r"[a-f0-9]{2}", shard.name):
                continue
            try:
                if not _directory(shard):
                    continue
                with os.scandir(shard) as files:
                    for file in files:
                        name = file.name
                        if not (
                            name.startswith(shard.name)
                            and _KEY.fullmatch(name[:64])
                            and _SUFFIX.fullmatch(name[64:])
                            and not name.endswith(".tmp")
                        ):
                            continue
                        try:
                            info = file.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        if stat.S_ISREG(info.st_mode) and info.st_size >= _HEADER_SIZE:
                            entries.append((info.st_mtime_ns, Path(file.path)))
            except OSError:
                continue
        return entries

    def prune_lru(self) -> int:
        try:
            entries = self._entries()
        except OSError:
            return 0
        excess = len(entries) - self.max_entries
        if excess <= 0:
            return 0
        removed = 0
        for touched, path in sorted(entries):
            if removed >= excess:
                break
            try:
                if not self._ready(path.parent):
                    continue
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_mtime_ns != touched:
                    continue
                with path.open("rb") as stream:
                    if stream.read(len(_MAGIC)) != _MAGIC:
                        excess -= 1
                        continue
                if not os.path.samestat(info, path.lstat()):
                    continue
                path.unlink()
                removed += 1
            except OSError:
                continue
        return removed
