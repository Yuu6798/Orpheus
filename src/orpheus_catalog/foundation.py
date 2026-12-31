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
from pathlib import Path
from typing import Any

from ._storage import ContentAddressedStore as ContentAddressedStore
from ._storage import atomic_replace as atomic_replace
from ._storage import atomic_write_bytes as atomic_write_bytes
from ._storage import safe_relative_path as safe_relative_path

_UNSET = object()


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
