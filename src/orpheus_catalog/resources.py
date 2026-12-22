"""Paths shared by catalog and commands, independent of the caller's current directory."""
import json
from pathlib import Path
from typing import Any

_PACKAGE = Path(__file__).resolve().parent
# Only an editable install has the original src layout. Never fall back to a
# caller's working copy or the parent directory of site-packages in a wheel.
SOURCE_TREE = _PACKAGE.parent.name == "src" and (_PACKAGE.parents[1] / "pyproject.toml").is_file()
ROOT = _PACKAGE.parents[1] if SOURCE_TREE else _PACKAGE / "_resources"


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    names = [name for name, _ in pairs]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"同じ欄が 2 つあります: {', '.join(repeated)}")
    return dict(pairs)


def parse_record(text: str) -> Any:
    """人が書く記録を読む。同じ欄が 2 つある JSON（取り込みの食い違いで起きる）は、後の値で黙って上書きせずに断る。"""
    return json.loads(text, object_pairs_hook=_no_duplicates)
