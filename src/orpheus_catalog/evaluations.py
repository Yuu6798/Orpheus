"""道具を使うと何が変わったかを測った記録（効果の記録）。実行・送信・成熟度・作品の採否は変えない。"""
from __future__ import annotations

import argparse
import copy
import math
import re
from datetime import date
from functools import lru_cache
from importlib.resources import files
from typing import Any

from .resources import parse_record
from .schemas import load_schema

EVALUATIONS_SCHEMA = "orpheus-evaluations/0.2"
EVALUATIONS_BRIEF_SCHEMA = "orpheus-evaluations-brief/0.1"
EVALUATION_KINDS = ("paired_agent_run", "static_proxy", "records_review")
SUMMARY_FIELDS = ("id", "date", "kind", "headline", "source")
DATE_FIELDS = ("date", "recorded_on")
RATIO_TOLERANCE = 0.01
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


class EvaluationError(ValueError):
    def __init__(self, errors: list[dict[str, Any]]):
        super().__init__("効果の記録が不正です")
        self.errors = errors


def _iter_shard_resources(directory_name: str):
    root = files("orpheus_catalog").joinpath(directory_name)
    try:
        entries = list(root.iterdir())
    except (FileNotFoundError, NotADirectoryError, OSError):
        return []
    return sorted(
        (entry for entry in entries if entry.name.endswith(".json") and entry.is_file()),
        key=lambda item: item.name,
    )


def _extract_shard_evaluations(shard: Any, name: str) -> list[Any]:
    if not isinstance(shard, dict):
        raise ValueError(f"{name}: JSON object が必要です")
    if "evaluations" in shard:
        allowed = {"evaluations", "schema_version"}
        if not set(shard) <= allowed:
            raise ValueError(f"{name}: 未知のトップレベル欄があります: {sorted(set(shard) - allowed)}")
        if "schema_version" in shard and shard["schema_version"] != EVALUATIONS_SCHEMA:
            raise ValueError(f"{name}: schema_version が不正です: {shard['schema_version']}")
        rows = shard["evaluations"]
        if not isinstance(rows, list):
            raise ValueError(f"{name}: evaluations は配列が必要です")
        return rows
    if "id" in shard:
        return [shard]
    raise ValueError(f"{name}: 'evaluations' 配列または単一の評価レコードが必要です")


def load_evaluations() -> dict[str, Any]:
    """配布物に同梱した効果の記録（ルートおよび evaluations_d/*.json シャード）を読む。素材・外部サービスにはアクセスしない。"""
    resource = files("orpheus_catalog").joinpath("evaluations.json")
    try:
        document = parse_record(resource.read_text(encoding="utf-8"))
        if isinstance(document, dict) and isinstance(document.get("evaluations"), list):
            merged = list(document["evaluations"])
            for entry in _iter_shard_resources("evaluations_d"):
                shard = parse_record(entry.read_text(encoding="utf-8"))
                merged.extend(_extract_shard_evaluations(shard, entry.name))
            document["evaluations"] = merged
            if "count" in document:
                document["count"] = len(merged)
        return document
    except (OSError, ValueError) as error:
        raise EvaluationError([{"code": "UNREADABLE_EVALUATIONS", "reason": str(error)}]) from error


def _is_date(value: Any) -> bool:
    if not isinstance(value, str) or not _DATE.fullmatch(value):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ratio_error(identifier: Any, position: int, row: dict[str, Any]) -> dict[str, Any] | None:
    """ratio は with / without を小数 2 桁に丸めた値と 0.01 までの差だけ認める（丸め方の違いを許す幅）。"""
    ratio, with_value, without = row.get("ratio"), row.get("with"), row.get("without")
    if not all(_number(value) for value in (ratio, with_value, without)):
        return None                                  # 型の誤りは schema の検査が出す
    expected = round(with_value / without, 2) if without else None
    if expected is not None and abs(ratio - expected) <= RATIO_TOLERANCE + 1e-9:
        return None
    return {"code": "EVALUATION_RATIO_MISMATCH", "id": identifier, "result": position,
            "metric": row.get("metric"), "ratio": ratio, "expected": expected}


@lru_cache(maxsize=1)
def _evaluations_validator():
    from jsonschema import Draft202012Validator
    return Draft202012Validator(load_schema("evaluations"))


_EVAL_ID = re.compile(r"^eval\.[a-z0-9_.-]+$")
_TARGET_ID = re.compile(r"^(mv|model3d|workflow|orpheus|app|tool|script|terpsichore|aether|daedalus)\.[A-Za-z0-9_.-]+$")
_TOP_KEYS = frozenset({"schema_version", "evaluations", "count"})
_RECORD_KEYS = frozenset({
    "id", "date", "recorded_on", "kind", "question", "targets", "design",
    "results", "headline", "limitations", "not_measured", "source",
})
_RESULT_REQUIRED = frozenset({"metric", "label", "unit", "stat"})
_RESULT_KEYS = _RESULT_REQUIRED | frozenset({"with", "without", "ratio", "pairs", "value", "n", "ci95", "chance"})
_PAIR_KEYS = frozenset({"with", "without"})


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _fast_pairs_ok(pairs: Any) -> bool:
    return (isinstance(pairs, list) and bool(pairs)
            and all(isinstance(p, dict) and set(p) == _PAIR_KEYS and _is_num(p["with"]) and _is_num(p["without"])
                    for p in pairs))


def _fast_result_ok(row: Any) -> bool:
    if not isinstance(row, dict) or not (_RESULT_REQUIRED <= set(row) <= _RESULT_KEYS):
        return False
    if not (("with" in row and "without" in row) or "value" in row):
        return False
    if not all(_is_nonempty_str(row[k]) for k in _RESULT_REQUIRED):
        return False
    if any(k in row and not _is_num(row[k]) for k in ("with", "without", "ratio", "value")):
        return False
    if "n" in row and not _is_nonneg_int(row["n"]):
        return False
    if "chance" in row and (not _is_num(row["chance"]) or not 0 <= row["chance"] <= 1):
        return False
    if "ci95" in row:
        ci = row["ci95"]
        if not isinstance(ci, list) or len(ci) != 2 or not all(_is_num(v) and 0 <= v <= 1 for v in ci):
            return False
    return "pairs" not in row or _fast_pairs_ok(row["pairs"])


def _fast_record_ok(record: Any) -> bool:
    if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
        return False
    if not isinstance(record["id"], str) or not _EVAL_ID.fullmatch(record["id"]):
        return False
    if record["kind"] not in EVALUATION_KINDS:
        return False
    if not all(_is_nonempty_str(record[k]) for k in ("question", "design", "headline", "source")):
        return False
    if not all(isinstance(record[f], str) and bool(_DATE.fullmatch(record[f])) for f in DATE_FIELDS):
        return False
    targets = record["targets"]
    if not isinstance(targets, list) or not targets:
        return False
    if not all(isinstance(t, str) and _TARGET_ID.fullmatch(t) for t in targets):
        return False
    if len(set(targets)) != len(targets):
        return False
    for key in ("limitations", "not_measured"):
        items = record[key]
        if not isinstance(items, list) or not all(_is_nonempty_str(item) for item in items):
            return False
    results = record["results"]
    return isinstance(results, list) and bool(results) and all(_fast_result_ok(row) for row in results)


def _fast_evaluations_ok(document: dict[str, Any]) -> bool:
    """Fast structural mirror of evaluations.schema.json; mismatches fall back to jsonschema."""
    keys = set(document)
    if not ({"schema_version", "evaluations"} <= keys <= _TOP_KEYS):
        return False
    if "count" in document and not _is_nonneg_int(document["count"]):
        return False
    records = document["evaluations"]
    return isinstance(records, list) and all(_fast_record_ok(record) for record in records)


def _schema_errors(document: dict[str, Any], records: list[Any]) -> list[dict[str, Any]]:
    if _fast_evaluations_ok(document):
        return []
    validator = _evaluations_validator()
    failures = sorted(validator.iter_errors(document),
                      key=lambda error: [(0, part, "") if isinstance(part, int) else (1, 0, str(part))
                                         for part in error.absolute_path])
    errors: list[dict[str, Any]] = []
    for failure in failures:
        path = list(failure.absolute_path)
        if len(path) == 3 and path[0] == "evaluations" and path[2] in DATE_FIELDS:
            continue                                 # 日付は下の BAD_EVALUATION_DATE で 1 回だけ出す
        error: dict[str, Any] = {"code": "BAD_EVALUATION", "path": path, "message": failure.message}
        if (len(path) >= 2 and path[0] == "evaluations" and isinstance(path[1], int)
                and path[1] < len(records) and isinstance(records[path[1]], dict)):
            error["id"] = records[path[1]].get("id")
        errors.append(error)
    return errors


def _record_semantic_errors(record: dict[str, Any], seen: set[str], errors: list[dict[str, Any]]) -> None:
    identifier = record.get("id")
    if isinstance(identifier, str):
        if identifier in seen:
            errors.append({"code": "DUPLICATE_EVALUATION_ID", "id": identifier})
        seen.add(identifier)
    for field in DATE_FIELDS:
        if not _is_date(record.get(field)):
            errors.append({"code": "BAD_EVALUATION_DATE", "id": identifier, "field": field,
                           "value": record.get(field)})
    results = record.get("results")
    for row_position, row in enumerate(results if isinstance(results, list) else []):
        if not isinstance(row, dict):
            continue
        if "ratio" in row:
            mismatch = _ratio_error(identifier, row_position, row)
            if mismatch:
                errors.append(mismatch)
        if (_number(row.get("value")) and isinstance(row.get("n"), int)
                and not isinstance(row.get("n"), bool) and row["value"] > row["n"]):
            errors.append({"code": "EVALUATION_VALUE_OVER_N", "id": identifier, "result": row_position,
                           "metric": row.get("metric"), "value": row["value"], "n": row["n"]})


def evaluation_errors(document: Any) -> list[dict[str, Any]]:
    """schema 違反・id の重複・日付の形・ratio の食い違い・n を超える value。カタログとの照合は evaluation_reference_errors。"""
    if not isinstance(document, dict) or document.get("schema_version") != EVALUATIONS_SCHEMA:
        found = document.get("schema_version") if isinstance(document, dict) else None
        return [{"code": "BAD_EVALUATIONS_SCHEMA", "schema_version": found}]
    records = document.get("evaluations")
    records = records if isinstance(records, list) else []
    errors = _schema_errors(document, records)
    seen: set[str] = set()
    for record in records:
        if isinstance(record, dict):
            _record_semantic_errors(record, seen, errors)
    return errors


def evaluation_index(document: Any) -> dict[str, dict[str, Any]]:
    """id の索引（記録の順）。不正な記録を推測で直したり、一部だけ通したりしない。"""
    errors = evaluation_errors(document)
    if errors:
        raise EvaluationError(errors)
    return {record["id"]: record for record in document["evaluations"]}


_DEFAULT_LOAD_EVALUATIONS = load_evaluations


@lru_cache(maxsize=1)
def _default_evaluation_index() -> dict[str, dict[str, Any]]:
    return evaluation_index(_DEFAULT_LOAD_EVALUATIONS())


def _resolved_index(document: Any = None) -> dict[str, dict[str, Any]]:
    if document is None and load_evaluations is _DEFAULT_LOAD_EVALUATIONS:
        return _default_evaluation_index()
    return evaluation_index(load_evaluations() if document is None else document)


def evaluation_records(document: Any = None, *, target: str | None = None) -> list[dict[str, Any]]:
    """記録の全項目（記録の順）。target を渡すと、それを targets に含む記録だけ。"""
    index = _resolved_index(document)
    return [copy.deepcopy(record) for record in index.values() if target is None or target in record["targets"]]


def brief_evaluations(records: list[dict[str, Any]], *, per_kind: int) -> dict[str, Any]:
    """種類ごとに新しい測定を抜粋。検証記録の追加で比較結果を押し出さない。"""
    rows = []
    counts = {}
    for kind in EVALUATION_KINDS:
        group = [record for record in records if record["kind"] == kind]
        counts[kind] = len(group)
        # 同じ測定日なら後に記録したものを優先し、同日登録なら末尾から取る。
        group.sort(key=lambda r: (r["date"], r["recorded_on"]))
        for record in reversed(group[-per_kind:]):
            rows.append({key: record[key] for key in ("id", "date", "kind", "headline")})
    return {"schema_version": EVALUATIONS_BRIEF_SCHEMA, "count": len(rows), "total": len(records),
            "by_kind": counts, "per_kind": per_kind, "evaluations": rows}


def summaries_by_target(document: Any = None) -> dict[str, list[dict[str, Any]]]:
    """カタログの ID ごとの要約（id・date・kind・headline・source）。"""
    out: dict[str, list[dict[str, Any]]] = {}
    for record in _resolved_index(document).values():
        summary = {key: record[key] for key in SUMMARY_FIELDS}
        for target in record["targets"]:
            out.setdefault(target, []).append(dict(summary))
    return out


def apply_evaluations(capabilities: list[dict[str, Any]], workflows: list[dict[str, Any]],
                      document: Any = None) -> None:
    """記録の targets に当たる項目だけに要約を付ける。親・兄弟・workflow へは広げない。"""
    by_target = summaries_by_target(document)
    for item in [*capabilities, *workflows]:
        summaries = by_target.get(item.get("id"))
        if summaries:
            item["evaluations"] = [dict(row) for row in summaries]


def orpheus_commands() -> set[str]:
    """このカタログの CLI（orpheus）のサブコマンド。記録の targets に orpheus.<コマンド> を書ける（例 orpheus.docs）。"""
    from .capabilities_cli import parser  # capabilities_cli がこのモジュールを読むので、使うときに読む
    for action in parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices)
    return set()


def is_orpheus_command(target: str) -> bool:
    component, _, rest = str(target).partition(".")
    return component == "orpheus" and rest in orpheus_commands()


def evaluation_reference_errors(catalog: dict[str, Any], document: Any = None) -> list[dict[str, Any]]:
    """記録そのものの誤りと、カタログに無い targets。optional component の未導入からは不存在と断定しない。"""
    try:
        index = evaluation_index(load_evaluations() if document is None else document)
    except EvaluationError as error:
        return error.errors
    items = {item["id"] for item in [*catalog.get("capabilities", []), *catalog.get("workflows", [])]
             if isinstance(item.get("id"), str)}
    errors = []
    for identifier, record in index.items():
        for target in record["targets"]:
            if target in items:
                continue
            component = target.split(".", 1)[0]
            if component == "orpheus":
                if not is_orpheus_command(target):
                    errors.append({"code": "UNKNOWN_EVALUATION_TARGET", "id": identifier, "target": target})
                continue
            if component == "workflow" or catalog.get("components", {}).get(component, {}).get("state") == "available":
                errors.append({"code": "UNKNOWN_EVALUATION_TARGET", "id": identifier, "target": target})
    return errors
