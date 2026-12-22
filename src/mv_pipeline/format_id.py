"""JSON が自分の形式を名乗る欄の、共通の読み取り口。

新しい形式は `schema_version` に `名前/版` を書く。story の記録は `schema`、履歴と退避は `format` を使ってきたので、
どれも同じ関数で読む。一覧は `orpheus formats`、欄をそろえた写しは `mv formats migrate`。
"""
from __future__ import annotations

import re

from .io import PipelineError

KEYS = ("schema_version", "schema", "format")
PATTERN = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*/\d+(?:\.\d+)?")


def identify(data) -> tuple[str, str] | None:
    """(欄の名前, `名前/版`)。名乗っていなければ None。2 つの欄が違う形式を名乗っていれば止める。"""
    if not isinstance(data, dict):
        return None
    found = [(key, data[key]) for key in KEYS if isinstance(data.get(key), str) and PATTERN.fullmatch(data[key])]
    if len({name for _, name in found}) > 1:
        raise PipelineError("形式の名前が 2 通り書いてあります: " + "、".join(f"{key}={name}" for key, name in found))
    return found[0] if found else None


def format_name(data) -> str | None:
    """`名前/版`。名乗っていなければ None。"""
    found = identify(data)
    return found[1] if found else None


def split(name: str) -> tuple[str, str]:
    """`fx-shot/0.6` → (`fx-shot`, `0.6`)。"""
    family, _, version = name.rpartition("/")
    return family, version
