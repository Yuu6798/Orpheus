"""Strict local JSON, immutable outputs and content identifiers."""

import hashlib
import json
import math
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import sleep

from ..io import PipelineError
from ..validate import require


def map_assets(function, items):
    """Bound independent per-object I/O and return results in ledger order."""
    items = list(items)
    workers = min(len(items), os.cpu_count() or 1, 12)
    if workers < 2 or len(items) < 4:
        return list(map(function, items))
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def seal(payload):
    return {**payload, "digest": digest(payload)}


def write_new(path, obj, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            indent=None if compact else 2,
            separators=(",", ":") if compact else None,
        )
        + "\n"
    )
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(data)
        if compact:
            out.flush()
            os.fsync(out.fileno())


def intact(row):
    return row.get("digest") == digest({k: v for k, v in row.items() if k != "digest"})


def load(path):
    def unique(items):
        result = {}
        for key, value in items:
            require(key not in result, f"{path}: キー重複 {key}")
            result[key] = value
        return result

    def finite(value):
        n = float(value)
        require(math.isfinite(n), f"{path}: 有限の数値を指定してください")
        return n

    try:
        obj = json.loads(
            Path(path).read_text("utf-8-sig"), object_pairs_hook=unique, parse_float=finite, parse_constant=finite
        )
    except (ValueError, RecursionError) as e:
        raise PipelineError(f"{path}: JSON を確認してください ({e})") from e
    require(isinstance(obj, dict), f"{path}: JSONオブジェクトが必要です")
    return obj


def text(v, label):
    require(isinstance(v, str) and v.strip(), f"{label}: 空でない文字列が必要です")
    return v


def ident(v, label="id"):
    require(
        re.fullmatch(r"[\w.-]{1,100}", text(v, label)) and v not in (".", ".."), f"{label}: IDを確認してください"
    )
    return v


def integer(v, label, low=0):
    require(type(v) is int and v >= low, f"{label}: {low} 以上の整数を指定してください")
    return v


def strings(values, label):
    require(isinstance(values, list), f"{label}: 文字列の配列にしてください")
    for item in values:
        text(item, label)
    require(len(values) == len(set(values)), f"{label}: 同じ値が複数あります")
    return values


def fields(row, names, label):
    require(isinstance(row, dict), f"{label}: オブジェクトが必要です")
    extra = set(row) - set(names.split())
    require(not extra, f"{label}: 未知のフィールド {sorted(extra)}")


def indexed(items, name):
    require(isinstance(items, list), f"{name}: 配列が必要です")
    result = {}
    for item in items:
        require(isinstance(item, dict), f"{name}: オブジェクトの配列が必要です")
        key = ident(item.get("id"), name + ".id")
        require(key not in result, f"{name}: ID重複 {key}")
        result[key] = item
    return result


def attributes(values, subjects, label):
    require(isinstance(values, dict), f"{label}: 対象ごとに特徴を指定してください")
    for subject, props in values.items():
        require(subject in subjects and isinstance(props, dict) and props, f"{label}: 対象を確認 {subject}")
        for field, value in props.items():
            ident(field, label)
            require(type(value) in (bool, int, str) and value != "", f"{label}: {field} の値を確認してください")


@contextmanager
def new_directory(destination):
    """Build beside a new destination. Failed runs never leave a usable partial bundle."""
    out = Path(destination).absolute()
    require(not out.exists() and not out.is_symlink(), f"出力先には新しいフォルダーを指定してください: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".story-", dir=out.parent) as tmp:
        yield Path(tmp)
        # Windows can temporarily deny a rename just after files were closed.
        # Retry the final rename only. Never replace a destination that appeared.
        for attempt in range(7):
            require(not out.exists() and not out.is_symlink(), f"出力先が既にあります: {out}")
            try:
                os.rename(tmp, out)
                return
            except OSError as exc:
                if attempt == 6 or getattr(exc, "winerror", None) not in (5, 32, 33):
                    raise
                sleep(0.02 * 2**attempt)
