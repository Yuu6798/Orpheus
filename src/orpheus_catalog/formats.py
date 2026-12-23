"""JSON の形式の登録簿（`formats.json`）。`orpheus formats` が一覧を出し、ソース一式では登録漏れを検査する。

人が書く欄は `role`・`summary`・`note` だけ。`versions`・`key`・`schemas`・`writers`・`readers` はソースから拾って書く
（`ORPHEUS_UPDATE_GOLDEN=1` を付けて tests/test_formats.py を実行する）。
"""
from __future__ import annotations

import importlib
import json
import re
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from . import resources
from ._capability_catalog_impl import CatalogError

SCHEMA = "orpheus-formats/0.1"
ROLES = {
    "input": "人か外部の道具が書いて渡す設定", "data": "道具の間で渡すデータ", "record": "実行や受け渡しの記録・証拠",
    "report": "検査や測定の報告", "response": "命令の返答", "state": "途中経過と控え", "cache": "計算し直せる控え",
}
DERIVED = ("versions", "current", "key", "schemas", "writers", "readers")
_NAME = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")


@lru_cache(maxsize=1)
def _document() -> dict[str, Any]:
    return resources.parse_record(files("orpheus_catalog").joinpath("formats.json").read_text(encoding="utf-8"))


def load() -> dict[str, Any]:
    return json.loads(json.dumps(_document()))


def _number(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def policy(row: dict[str, Any]) -> str:
    """互換の扱い。古い版も読む・その版だけ読む・道具は読まない。"""
    if not row["readers"]:
        return "unread"
    return "reads-older" if len(row["versions"]) > 1 and row.get("reads_older", True) else "exact"


def derive(found: dict[str, dict[str, set[str]]]) -> dict[str, dict[str, Any]]:
    """ソースから拾った形式名を、名前ごとの行にまとめる。"""
    families: dict[str, dict[str, dict[str, set[str]]]] = {}
    for name, seen in found.items():
        family, _, version = name.rpartition("/")
        families.setdefault(family, {})[version] = seen
    result = {}
    for family, versions in sorted(families.items()):
        ordered = sorted(versions, key=_number)
        keys = sorted({key for seen in versions.values() for key in seen["keys"]})
        result[family] = {
            "versions": ordered, "current": ordered[-1], "key": keys[0] if len(keys) == 1 else keys or "schema_version",
            "schemas": {version: sorted(versions[version]["schemas"])[0] for version in ordered if versions[version]["schemas"]},
            "writers": sorted({path for seen in versions.values() for path in seen["writers"]}),
            "readers": sorted({path for seen in versions.values() for path in seen["readers"]}),
        }
    return result


def compare(found: dict[str, dict[str, set[str]]], document: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """登録簿とソースの食い違い。"""
    document = load() if document is None else document
    skipped = {row["name"] for row in document["not_formats"]}
    rows = {row["name"]: row for row in document["formats"]}
    actual = derive({name: seen for name, seen in found.items() if name not in skipped})
    errors: list[dict[str, Any]] = [{"code": "UNREGISTERED_FORMAT", "name": name, "versions": row["versions"],
                                     "writers": row["writers"]} for name, row in actual.items() if name not in rows]
    errors += [{"code": "UNKNOWN_FORMAT", "name": name} for name in rows if name not in actual]
    errors += [{"code": "UNKNOWN_FORMAT", "name": name} for name in sorted(skipped - set(found))]
    for name in sorted(set(rows) & set(actual)):
        errors += [{"code": "STALE_FORMAT", "name": name, "field": field, "registered": rows[name][field], "actual": actual[name][field]}
                   for field in DERIVED if rows[name][field] != actual[name][field]]
    return errors


def shape_errors(document: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """登録簿だけを読んで分かる誤り。JSON Schema と資料の場所は、ソース一式があるときだけ確かめる。"""
    document = load() if document is None else document
    errors: list[dict[str, Any]] = []
    rows = document["formats"]
    names = [row["name"] for row in rows]
    if names != sorted(set(names)):
        errors.append({"code": "UNSORTED_FORMATS"})
    for row in rows:
        if not _NAME.fullmatch(row["name"]) or row.get("role") not in ROLES or not str(row.get("summary", "")).strip():
            errors.append({"code": "BAD_FORMAT", "name": row["name"]})
        if set(row["schemas"]) - set(row["versions"]) or row["current"] not in row["versions"]:
            errors.append({"code": "BAD_FORMAT_VERSION", "name": row["name"]})
    for row in document["unversioned"]:
        if not str(row.get("summary", "")).strip() or not str(row.get("identified_by", "")).strip():
            errors.append({"code": "BAD_FORMAT", "name": row.get("name")})
    if resources.SOURCE_TREE:
        places = [(row["name"], place) for row in rows for place in row["schemas"].values()]
        places += [(row["name"], place) for row in document["unversioned"] for place in (row["schema"], row["docs"]) if place]
        errors += [{"code": "MISSING_FORMAT_FILE", "name": name, "path": place} for name, place in places
                   if not (resources.ROOT / place.split(":")[0]).is_file()]
    return errors


def check() -> list[dict[str, Any]]:
    """登録簿の誤りと、ソースとの食い違い。配布版にはソースが無いので、登録簿だけを見る。"""
    errors = shape_errors()
    if resources.SOURCE_TREE:
        from .format_scan import scan
        errors += compare(scan(resources.ROOT))
    return errors


def listing(*, role: str | None = None, key: str | None = None, without_schema: bool = False) -> dict[str, Any]:
    rows = [{**row, "compatibility": policy(row)} for row in load()["formats"]]
    keys = {name: sum(name == row["key"] or name in row["key"] and isinstance(row["key"], list) for row in rows)
            for name in ("schema_version", "schema", "format")}
    chosen = [row for row in rows if (role is None or row["role"] == role) and (key is None or row["key"] == key)
              and (not without_schema or not row["schemas"])]
    return {"schema_version": SCHEMA, "count": len(chosen), "total": len(rows), "by_key": keys,
            "with_schema": sum(bool(row["schemas"]) for row in rows),
            "formats": [{"name": row["name"], "versions": row["versions"], "key": row["key"], "role": row["role"],
                         "compatibility": row["compatibility"], "schema": bool(row["schemas"]), "summary": row["summary"]} for row in chosen],
            "unversioned": load()["unversioned"] if role is None and key is None and not without_schema else []}


def show(name: str) -> dict[str, Any]:
    """1 つの形式の全部の欄。`fx-shot` でも `fx-shot/0.4` でも引ける。"""
    family, _, version = name.partition("/")
    document = load()
    for row in document["formats"]:
        if row["name"] == family and (not version or version in row["versions"]):
            return {**row, "compatibility": policy(row)}
    for row in document["unversioned"]:
        if row["name"] == name:
            return row
    raise CatalogError("NOT_FOUND", f"知らない形式です: {name}（一覧は orpheus formats）", name=name)


def _read(place: str) -> dict[str, Any]:
    """`src/…/x.schema.json` か `src/…/x.py:変数` を読む。配布版では、入っているパッケージの中を探す。"""
    path, _, variable = place.partition(":")
    parts = Path(path).parts
    if variable:
        return getattr(importlib.import_module(".".join(Path(*parts[parts.index("src") + 1:]).with_suffix("").parts)), variable)
    if resources.SOURCE_TREE or parts[0] != "src":
        return json.loads((resources.ROOT / path).read_text(encoding="utf-8"))
    return json.loads(files(parts[1]).joinpath(*parts[2:]).read_text(encoding="utf-8"))


def schema(name: str) -> dict[str, Any]:
    """形式の JSON Schema。版を省くと今の版。"""
    row = show(name)
    version = name.partition("/")[2] or row.get("current", "")
    place = row["schemas"].get(version) if "schemas" in row else row["schema"]
    if not place:
        raise CatalogError("NO_FORMAT_SCHEMA", f"{name} には JSON Schema がありません", name=name, known=sorted(row.get("schemas", {})))
    try:
        data = _read(place)
    except (ImportError, OSError) as error:
        raise CatalogError("NO_FORMAT_SCHEMA", f"{name} の JSON Schema を読めません（{error}）", name=name) from error
    return {"name": row["name"], "version": version, "place": place, "schema": data}
