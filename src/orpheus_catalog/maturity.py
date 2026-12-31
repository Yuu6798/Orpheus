"""記録済みの制作検証に基づく成熟度。実行や作品の採否は変更しない。"""
from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from importlib.resources import files
from typing import Any

from .resources import clone_json, parse_record
from .schemas import load_schema

VALID_MATURITY = {"stable", "verified", "experimental", "external"}
ASSESSMENT_SCHEMA = "orpheus-maturity-assessments/0.1"
_ID = re.compile(r"^(mv|model3d|workflow|orpheus|app|tool|script|terpsichore|daedalus|aether)\.[A-Za-z0-9_.-]+$")
# 確認の根拠（資料かテストの節）が無ければ名乗れない状態
_EVIDENCE_REQUIRED = ("stable", "verified")
_REVIEW_FIELDS = ("reviewed_on", "review_basis", "next_review")


class MaturityAssessmentError(ValueError):
    def __init__(self, errors: list[dict[str, Any]]):
        super().__init__("成熟度の評価記録が不正です")
        self.errors = errors


def _iter_maturity_shards():
    root = files("orpheus_catalog").joinpath("maturity_d")
    try:
        entries = list(root.iterdir())
    except (FileNotFoundError, NotADirectoryError, OSError):
        return []
    return sorted(
        (entry for entry in entries if entry.name.endswith(".json") and entry.is_file()),
        key=lambda item: item.name,
    )


def _extract_shard_assessments(shard: Any, name: str) -> list[Any]:
    if not isinstance(shard, dict):
        raise ValueError(f"{name}: JSON object が必要です")
    if "assessments" in shard:
        allowed = {"assessments", "schema_version"}
        if not set(shard) <= allowed:
            raise ValueError(f"{name}: 未知のトップレベル欄があります: {sorted(set(shard) - allowed)}")
        if "schema_version" in shard and shard["schema_version"] != ASSESSMENT_SCHEMA:
            raise ValueError(f"{name}: schema_version が不正です: {shard['schema_version']}")
        rows = shard["assessments"]
        if not isinstance(rows, list):
            raise ValueError(f"{name}: assessments は配列が必要です")
        return rows
    if "ids" in shard:
        return [shard]
    raise ValueError(f"{name}: 'assessments' 配列または単一の査定レコードが必要です")


def load_assessments() -> dict[str, Any]:
    """配布物に同梱した評価記録（ルートおよび maturity_d/*.json シャード）を読む。素材・外部サービスにはアクセスしない。"""
    resource = files("orpheus_catalog").joinpath("maturity_assessments.json")
    try:
        document = parse_record(resource.read_text(encoding="utf-8"))
        if isinstance(document, dict) and isinstance(document.get("assessments"), list):
            merged = list(document["assessments"])
            for entry in _iter_maturity_shards():
                shard = parse_record(entry.read_text(encoding="utf-8"))
                merged.extend(_extract_shard_assessments(shard, entry.name))
            document["assessments"] = merged
        return document
    except (OSError, ValueError) as error:
        raise MaturityAssessmentError([{"code": "UNREADABLE_MATURITY_ASSESSMENTS",
                                        "reason": str(error)}]) from error


@lru_cache(maxsize=1)
def _assessment_validator():
    from jsonschema import Draft202012Validator
    schema = load_schema("catalog")["$defs"]["maturityAssessment"]
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


_ASSESSMENT_KEYS = frozenset({
    "reviewed_on", "review_basis", "next_review", "reason", "scope",
    "evidence", "limitations", "promotion_criteria",
})
_EVIDENCE_KEYS = frozenset({"path", "section", "summary"})


def _is_iso_date(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 10:
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _fast_assessment_detail_ok(detail: dict[str, Any]) -> bool:
    """Fast structural mirror of catalog.schema.json#$defs/maturityAssessment.

    Any mismatch returns False so Draft202012Validator produces exact schema errors.
    """
    if set(detail) != _ASSESSMENT_KEYS:
        return False
    if not _is_iso_date(detail["reviewed_on"]):
        return False
    if not all(_is_nonempty_str(detail[key]) for key in ("review_basis", "next_review", "reason", "scope")):
        return False
    evidence = detail["evidence"]
    if not isinstance(evidence, list):
        return False
    for row in evidence:
        if not isinstance(row, dict) or set(row) != _EVIDENCE_KEYS:
            return False
        if not all(_is_nonempty_str(row[key]) for key in _EVIDENCE_KEYS):
            return False
    for key in ("limitations", "promotion_criteria"):
        items = detail[key]
        if not isinstance(items, list) or not all(_is_nonempty_str(item) for item in items):
            return False
    return True


def _validate_assessment_header(document: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if not _is_iso_date(document.get("reviewed_on")):
        errors.append({"code": "BAD_MATURITY_REVIEW_DATE"})
    for key in ("review_basis", "next_review"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            errors.append({"code": "BAD_MATURITY_REVIEW", "field": key})
    return errors


def _validate_assessment_record(
    position: int,
    record: Any,
    document: dict[str, Any],
    index: dict[str, dict[str, Any]],
    errors: list[dict[str, Any]],
) -> None:
    if not isinstance(record, dict):
        errors.append({"code": "BAD_MATURITY_ASSESSMENT", "record": position})
        return
    identifiers = record.get("ids")
    if not isinstance(identifiers, list) or not identifiers:
        errors.append({"code": "BAD_MATURITY_IDS", "record": position})
        return
    maturity = record.get("maturity")
    if not isinstance(maturity, str) or maturity not in VALID_MATURITY:
        errors.append({"code": "BAD_MATURITY", "record": position, "maturity": maturity})
    detail = {**{key: document.get(key) for key in _REVIEW_FIELDS},
              **{key: value for key, value in record.items() if key not in {"ids", "maturity"}}}
    if not _fast_assessment_detail_ok(detail):
        for failure in _assessment_validator().iter_errors(detail):
            errors.append({"code": "BAD_MATURITY_ASSESSMENT", "record": position,
                           "path": list(failure.absolute_path), "message": failure.message})
    if maturity in _EVIDENCE_REQUIRED and not detail.get("evidence"):
        errors.append({"code": "MISSING_MATURITY_EVIDENCE", "record": position})
    for identifier in identifiers:
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            errors.append({"code": "BAD_MATURITY_ID", "record": position, "id": identifier})
        elif identifier in index:
            errors.append({"code": "DUPLICATE_MATURITY_ID", "id": identifier})
        else:
            index[identifier] = {"maturity": maturity, "maturity_assessment": detail}


def assessment_index(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """完全一致のID索引。重複・根拠なしの昇格を上書きや推測で通さない。"""
    if not isinstance(document, dict) or document.get("schema_version") != ASSESSMENT_SCHEMA:
        raise MaturityAssessmentError([{"code": "BAD_MATURITY_ASSESSMENT_SCHEMA"}])
    records = document.get("assessments")
    if not isinstance(records, list):
        raise MaturityAssessmentError([{"code": "BAD_MATURITY_ASSESSMENTS"}])
    errors = _validate_assessment_header(document)
    index: dict[str, dict[str, Any]] = {}
    for position, record in enumerate(records):
        _validate_assessment_record(position, record, document, index, errors)
    if errors:
        raise MaturityAssessmentError(errors)
    return index


_DEFAULT_LOAD_ASSESSMENTS = load_assessments


@lru_cache(maxsize=1)
def _default_assessment_index() -> dict[str, dict[str, Any]]:
    return assessment_index(_DEFAULT_LOAD_ASSESSMENTS())


def apply_assessments(capabilities: list[dict[str, Any]], workflows: list[dict[str, Any]],
                      document: dict[str, Any] | None = None) -> None:
    """確認したIDだけを更新する。親・兄弟・workflowへの伝播は行わない。"""
    if document is None and load_assessments is _DEFAULT_LOAD_ASSESSMENTS:
        index = _default_assessment_index()
    else:
        index = assessment_index(load_assessments() if document is None else document)
    unrecorded = [{"code": "UNRECORDED_VERIFIED_CAPABILITY", "id": item["id"]}
                  for item in [*capabilities, *workflows]
                  if item.get("maturity") == "verified" and item["id"] not in index]
    if unrecorded:
        raise MaturityAssessmentError(unrecorded)
    for item in [*capabilities, *workflows]:
        assessment = index.get(item["id"])
        if assessment is not None:
            item.update(clone_json(assessment))


def assessment_reference_errors(catalog: dict[str, Any], document: dict[str, Any] | None = None
                                ) -> list[dict[str, Any]]:
    """存在しない評価先、査定の無い項目、グループ見出しの昇格を検出する。

    成熟度は状態にかかわらず査定が要る。読み込めない部品の項目は、査定漏れと決めない。
    """
    try:
        index = assessment_index(load_assessments() if document is None else document)
    except MaturityAssessmentError as error:
        return error.errors
    errors = []
    items = {item["id"]: item for item in [*catalog.get("capabilities", []),
                                         *catalog.get("workflows", [])] if isinstance(item.get("id"), str)}
    for identifier, assessment in index.items():
        component = identifier.split(".", 1)[0]
        item = items.get(identifier)
        if item is None:
            # optional componentの未導入/破損から、登録済みIDの不存在は判断しない。
            if component == "workflow" or catalog.get("components", {}).get(component, {}).get("state") == "available":
                errors.append({"code": "UNKNOWN_MATURITY_CAPABILITY", "id": identifier})
        elif any(item.get(key) != value for key, value in assessment.items()):
            errors.append({"code": "MATURITY_ASSESSMENT_MISMATCH", "id": identifier})
    for identifier, item in items.items():
        if item.get("maturity") == "verified" and identifier not in index:
            errors.append({"code": "UNRECORDED_VERIFIED_CAPABILITY", "id": identifier})
        elif identifier not in index and _registered(item):
            errors.append({"code": "UNASSESSED_CAPABILITY", "id": identifier, "maturity": item.get("maturity")})
        # 見出しの状態は、中の操作の確認範囲と取り違えられる。確認済みは操作ごとの記録だけで示す
        if item.get("kind") == "command-group" and item.get("maturity") != "experimental":
            errors.append({"code": "GROUP_HEADING_PROMOTED", "id": identifier, "maturity": item.get("maturity")})
    return errors


def _registered(item: dict[str, Any]) -> bool:
    """この環境の登録表から得た項目か（未導入の部品の仮の行ではないか）。"""
    return "component" not in (item.get("availability") or {})
