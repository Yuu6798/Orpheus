"""エコシステム共通の極小基盤（標準ライブラリのみ）: アトミック I/O・SHA-256 封印・厳格 JSON・空きメモリ安全弁。

外部依存（cv2・numpy・Pillow 等）を一切持たず、orpheus_catalog と mv_pipeline の双方から安全に利用できる。
独立配布されるサブエンジン（aether・daedalus 等）の workers / contract 実装の規範仕様でもある。
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import time
from pathlib import Path, PureWindowsPath
from typing import Any

_WINDOWS_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
    "COM\xb9", "COM\xb2", "COM\xb3", "LPT\xb9", "LPT\xb2", "LPT\xb3",
})
_UNSET = object()


def _is_windows_reserved(segment: str) -> bool:
    stem = segment.partition(".")[0].partition(":")[0].rstrip(" ").upper()
    return stem in _WINDOWS_RESERVED


def sha256_digest(path: str | os.PathLike[str]) -> str:
    """ファイルの SHA-256（小文字 16 進 64 文字）をストリーム計算する。"""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json(data: Any) -> str:
    """キー順固定・NaN/Infinity 拒否の決定論的 JSON 文字列を返す。"""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_strict_json(text: str, *, source_name: str = "<json>") -> Any:
    """重複キーおよび NaN / Infinity を拒否して JSON を読み込む。"""
    def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        duplicates: set[str] = set()
        for key, value in pairs:
            if key in result:
                duplicates.add(key)
            result[key] = value
        if duplicates:
            raise ValueError(f"duplicate JSON key in {source_name}: {', '.join(sorted(duplicates))}")
        return result

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant in {source_name}: {token}")

    parsed = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    canonical_json(parsed)
    return parsed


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


def tree_hashes(folder: str | os.PathLike[str], *, ignore_dirs: frozenset[str] = frozenset()) -> dict[str, str]:
    """フォルダー配下の全ファイルの SHA-256 台帳を返す。シンボリックリンク・ジャンクションは拒否する。"""
    base = Path(folder)

    def _on_error(error: OSError) -> None:
        raise error

    def _reject_link(path: Path) -> None:
        info = path.lstat()
        # Path.is_junction() がない Python 3.11 でも、リンクを辿る前に判別する。
        junction = sys.platform == "win32" and getattr(info, "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT
        if stat.S_ISLNK(info.st_mode) or junction:
            raise ValueError(f"links not allowed in sealed tree: {path.name}")

    _reject_link(base)
    out: dict[str, str] = {}
    for root_str, dirs, files in os.walk(base, onerror=_on_error):
        root = Path(root_str)
        if ignore_dirs:
            dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for entry in (*dirs, *files):
            _reject_link(root / entry)
        for filename in sorted(files):
            target = root / filename
            out[target.relative_to(base).as_posix()] = sha256_digest(target)
    return dict(sorted(out.items()))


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
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


def atomic_write_json(path: str | os.PathLike[str], data: Any, *, indent: int | None = 2, sort_keys: bool = False) -> Path:
    """NaN/Infinity を拒否し、UTF-8・LF 改行で JSON をアトミックに書き出す。"""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            if indent is None:
                stream.write(json.dumps(data, ensure_ascii=False, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False))
            else:
                json.dump(data, stream, ensure_ascii=False, indent=indent, sort_keys=sort_keys, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        atomic_replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


def available_memory_bytes() -> int | None:
    """利用可能な物理メモリ（バイト）を返す。取得不能な環境では None（安全側へ直列化）。"""
    try:
        if sys.platform == "win32":

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    *((k, ctypes.c_uint64) for k in ("total", "free", "pt", "pf", "vt", "vf", "ext")),
                ]

            status = _MemoryStatusEx()
            status.length = ctypes.sizeof(_MemoryStatusEx)
            return int(status.free) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        with open("/proc/meminfo", encoding="ascii") as stream:
            return next(int(line.split()[1]) * 1024 for line in stream if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError, AttributeError):
        return None


def safe_worker_count(jobs: int, tasks: int, worker_bytes: int, *, free_bytes: int | None | object = _UNSET) -> int:
    """空き物理メモリの 60%・タスク数・論理 CPU 上限から安全なワーカー数を決定論的に算出する。"""
    if type(jobs) is not int or jobs < 1:
        raise ValueError("--jobs must be a positive integer")
    if type(worker_bytes) is not int or worker_bytes < 1 or not math.isfinite(worker_bytes):
        raise ValueError("worker_bytes must be a positive integer")
    if jobs == 1 or tasks <= 1:
        return 1
    free = available_memory_bytes() if free_bytes is _UNSET else free_bytes
    fits = 1 if not isinstance(free, int) else free * 3 // (5 * worker_bytes)
    cpu_fn = getattr(os, "process_cpu_count", os.cpu_count)
    cpu_cap = cpu_fn() or 1
    win_cap = 61 if sys.platform == "win32" else jobs
    return max(1, min(jobs, tasks, fits, cpu_cap, win_cap))


_HEX64 = frozenset("0123456789abcdef")


class ContentAddressedStore:
    """入力 SHA-256 指紋をキーとする標準ライブラリのみの透過バイナリ CAS（容量上限つき LRU）。"""

    def __init__(self, root_dir: str | Path, *, max_entries: int = 512, namespace: str = "v1") -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.base = Path(root_dir) / safe_relative_path(namespace)
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0

    def _entry_path(self, key_sha256: str, suffix: str = ".bin") -> Path:
        key = key_sha256.strip().lower()
        if len(key) != 64 or any(c not in _HEX64 for c in key):
            raise ValueError(f"invalid sha256 key: {key_sha256!r}")
        return self.base / key[:2] / f"{key}{suffix}"

    def get_bytes(self, key_sha256: str, *, expected_size: int | None = None, suffix: str = ".bin") -> bytes | None:
        path = self._entry_path(key_sha256, suffix)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            self.misses += 1
            return None
        if expected_size is not None and len(data) != expected_size:
            self.misses += 1
            return None
        try:
            os.utime(path, None)
        except OSError:
            pass
        self.hits += 1
        return data

    def put_bytes(self, key_sha256: str, payload: bytes | memoryview, *, suffix: str = ".bin") -> Path:
        path = self._entry_path(key_sha256, suffix)
        written = atomic_write_bytes(path, bytes(payload))
        self.prune_lru()
        return written

    def prune_lru(self) -> int:
        if not self.base.is_dir():
            return 0
        entries: list[tuple[float, Path]] = []
        for dirpath, _dirs, filenames in os.walk(self.base):
            for fname in filenames:
                if fname.endswith(".tmp"):
                    continue
                fpath = Path(dirpath) / fname
                try:
                    entries.append((fpath.stat().st_mtime, fpath))
                except OSError:
                    continue
        excess = len(entries) - self.max_entries
        if excess <= 0:
            return 0
        entries.sort(key=lambda item: item[0])
        removed = 0
        for _mtime, old_path in entries[:excess]:
            try:
                old_path.unlink()
                removed += 1
            except OSError:
                continue
        return removed
