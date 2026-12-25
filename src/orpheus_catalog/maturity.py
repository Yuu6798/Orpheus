"""記録済みの制作検証に基づく成熟度。実行や作品の採否は変更しない。"""
from __future__ import annotations

import copy
import re
from datetime import date
from functools import lru_cache
from importlib.resources import files
from typing import Any

from .resources import parse_record
from .schemas import load_schema

VALID_MATURITY = {"stable", "verified", "experimental", "external"}
ASSESSMENT_SCHEMA = "orpheus-maturity-assessments/0.1"
_ID = re.compile(r"^(mv|model3d|workflow|orpheus|app|tool|script|terpsichore|daedalus)\.[A-Za-z0-9_.-]+$")
# 確認の根拠（資料かテストの節）が無ければ名乗れない状態
_EVIDENCE_REQUIRED = ("stable", "verified")
_REVIEW_FIELDS = ("reviewed_on", "review_basis", "next_review")


class MaturityAssessmentError(ValueError):
    def __init__(self, errors: list[dict[str, Any]]):
        super().__init__("成熟度の評価記録が不正です")
        self.errors = errors


def load_assessments() -> dict[str, Any]:
    """配布物に同梱した評価記録を読む。素材・外部サービスにはアクセスしない。"""
    resource = files("orpheus_catalog").joinpath("maturity_assessments.json")
    try:
        return parse_record(resource.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise MaturityAssessmentError([{"code": "UNREADABLE_MATURITY_ASSESSMENTS",
                                        "reason": str(error)}]) from error


@lru_cache(maxsize=1)
def _assessment_validator():
    from jsonschema import Draft202012Validator
    schema = load_schema("catalog")["$defs"]["maturityAssessment"]
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def assessment_index(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """完全一致のID索引。重複・根拠なしの昇格を上書きや推測で通さない。"""
    errors: list[dict[str, Any]] = []
    if not isinstance(document, dict) or document.get("schema_version") != ASSESSMENT_SCHEMA:
        raise MaturityAssessmentError([{"code": "BAD_MATURITY_ASSESSMENT_SCHEMA"}])
    records = document.get("assessments")
    if not isinstance(records, list):
        raise MaturityAssessmentError([{"code": "BAD_MATURITY_ASSESSMENTS"}])
    try:
        reviewed_on = document.get("reviewed_on")
        if not isinstance(reviewed_on, str) or date.fromisoformat(reviewed_on).isoformat() != reviewed_on:
            raise ValueError("expected YYYY-MM-DD")
    except ValueError:
        errors.append({"code": "BAD_MATURITY_REVIEW_DATE"})
    for key in ("review_basis", "next_review"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            errors.append({"code": "BAD_MATURITY_REVIEW", "field": key})
    validator = _assessment_validator()
    index: dict[str, dict[str, Any]] = {}
    for position, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append({"code": "BAD_MATURITY_ASSESSMENT", "record": position})
            continue
        identifiers = record.get("ids")
        if not isinstance(identifiers, list) or not identifiers:
            errors.append({"code": "BAD_MATURITY_IDS", "record": position})
            continue
        maturity = record.get("maturity")
        if not isinstance(maturity, str) or maturity not in VALID_MATURITY:
            errors.append({"code": "BAD_MATURITY", "record": position, "maturity": maturity})
        detail = {**{key: document.get(key) for key in _REVIEW_FIELDS},
                  **{key: value for key, value in record.items() if key not in {"ids", "maturity"}}}
        for failure in validator.iter_errors(detail):
            errors.append({"code": "BAD_MATURITY_ASSESSMENT", "record": position,
                           "path": list(failure.absolute_path), "message": failure.message})
        if maturity in _EVIDENCE_REQUIRED and not detail.get("evidence"):
            errors.append({"code": "MISSING_MATURITY_EVIDENCE", "record": position})
        for identifier in identifiers:
            if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
                errors.append({"code": "BAD_MATURITY_ID", "record": position, "id": identifier})
                continue
            if identifier in index:
                errors.append({"code": "DUPLICATE_MATURITY_ID", "id": identifier})
                continue
            index[identifier] = {"maturity": maturity, "maturity_assessment": detail}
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
            item.update(copy.deepcopy(assessment))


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
