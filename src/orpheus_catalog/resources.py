"""Paths shared by catalog and commands, independent of the caller's current directory."""
import copy
import json
from collections.abc import Callable
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

_PACKAGE = Path(__file__).resolve().parent
# Only an editable install has the original src layout. Never fall back to a
# caller's working copy or the parent directory of site-packages in a wheel.
SOURCE_TREE = _PACKAGE.parent.name == "src" and (_PACKAGE.parents[1] / "pyproject.toml").is_file()
ROOT = _PACKAGE.parents[1] if SOURCE_TREE else _PACKAGE / "_resources"


def clone_json(value: Any) -> Any:
    """JSON 互換データ（dict/list/基本型）を copy.deepcopy より高速に独立複製する。"""
    t = type(value)
    if t is dict:
        return {k: clone_json(v) for k, v in value.items()}
    if t is list:
        return [clone_json(v) for v in value]
    if t in (str, int, float, bool) or value is None:
        return value
    if t is tuple:
        return tuple(clone_json(v) for v in value)
    return copy.deepcopy(value)


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    repeated: set[str] = set()
    for name, value in pairs:
        if name in result:
            repeated.add(name)
        result[name] = value
    if repeated:
        raise ValueError(f"同じ欄が 2 つあります: {', '.join(sorted(repeated))}")
    return result


def parse_record(text: str) -> Any:
    """人が書く記録を読む。同じ欄が 2 つある JSON（取り込みの食い違いで起きる）は、後の値で黙って上書きせずに断る。"""
    return json.loads(text, object_pairs_hook=_no_duplicates)


def merge_record_shards(package: Traversable, directory: str, field: str, rows: list[Any],
                        extract: Callable[[Any, str], list[Any]]) -> list[Any]:
    """分割前の順を復元する。同日登録の抜粋順も保ち、新規の記録は索引を編集せず末尾に加える。"""
    try:
        entries = sorted(package.joinpath(directory).iterdir(), key=lambda item: item.name)
    except FileNotFoundError:
        if rows:  # 旧形式の配布物は 1 ファイルに全件を持つ。
            return rows
        raise
    merged = list(rows)
    for entry in entries:
        if entry.name.endswith(".json") and entry.is_file():
            record = parse_record(entry.read_text(encoding="utf-8"))
            merged.extend(extract(record, entry.name))
    if not merged:
        raise ValueError(f"{directory}: 記録がありません")

    order = parse_record(package.joinpath("record_order.json").read_text(encoding="utf-8"))
    ids = order.get(field) if isinstance(order, dict) else None
    if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"record_order.json: {field} の順序が不正です")
    positions = {key: index for index, key in enumerate(ids)}

    def position(row: Any) -> int:
        # 形式違反・重複は既存の検査で報告する。ここで記録を捨てない。
        if not isinstance(row, dict):
            return len(positions)
        group = row.get("ids")
        key = group[0] if field == "assessments" and isinstance(group, list) and group else row.get("id")
        return positions.get(key, len(positions)) if isinstance(key, str) else len(positions)

    return sorted(merged, key=position)
