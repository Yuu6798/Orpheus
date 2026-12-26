"""Paths shared by catalog and commands, independent of the caller's current directory."""
import copy
import json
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
