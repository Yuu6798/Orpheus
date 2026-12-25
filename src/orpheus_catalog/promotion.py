"""`verified` から `stable` へ上げる準備がどこまでできたかを、記録だけから確かめる（`orpheus readiness`）。

上げる判断はしない。機械で確かめられる条件の過不足を並べ、残りは人が決めることとして出す。昇格には利用者の承認が要り、
承認の無い昇格は `orpheus validate` が落とす。条件の説明は docs/maturity.md。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib.resources import files
from typing import Any

from . import formats, resources

SCHEMA = "orpheus-promotion/0.1"
READINESS = "orpheus-readiness/0.1"
# 条件の名前と、満たすために要ること。並びは表示の順
CHECKS = {
    "state": "実制作で確認済み（verified）であること",
    "evidence": "確認した範囲を示す資料があること",
    "regression_test": "査定がテストの節を指すか、テストがその操作を名指しで動かしていること",
    "parameters": "引数の仕様が機械で読めること",
    "effects": "通信と外部プロセスの宣言があること",
    "interfaces": "受け渡すファイルの形式が promotion.json に書いてあること",
    "format_version": "人が渡す設定か、あとで読み直すファイルに、版の付いた形式名があること",
    "format_schema": "人が渡す設定に JSON Schema があること",
    "format_migration": "版が 2 つ以上ある形式は、古い版を読めるか、移行できること",
    "compatibility": "互換の約束と、変えるときの移行の手順を書いた節があること",
    "criteria": "査定に書いた昇格の条件が、1 つずつ根拠付きで済んでいること",
}
_PATTERN = re.compile(r"([a-z][a-z0-9]*(?:-[a-z0-9]+)*)/\d+(?:\.\d+)*")


@lru_cache(maxsize=1)
def _document() -> dict[str, Any]:
    return resources.parse_record(files("orpheus_catalog").joinpath("promotion.json").read_text(encoding="utf-8"))


def load() -> dict[str, Any]:
    return json.loads(json.dumps(_document()))


def _interfaces(item: dict[str, Any], items: dict[str, Any], document: dict[str, Any], seen: frozenset[str] = frozenset()) -> list[str]:
    """その操作が受け渡す形式。workflow は、必須の工程の操作から集める。"""
    if item["kind"] == "workflow":
        found: list[str] = []
        for step in item["steps"]:
            child = items.get(step["capability"])
            if step["required"] and child is not None and child["id"] not in seen:
                found += _interfaces(child, items, document, seen | {item["id"]})
        return sorted(set(found))
    rows = [row for row in document["interfaces"] if item["id"] == row["prefix"] or item["id"].startswith(row["prefix"] + ".")]
    declared = max(rows, key=lambda row: len(row["prefix"]))["formats"] if rows else []
    written = [match[1] for text in item.get("outputs", []) if (match := _PATTERN.fullmatch(text))]
    return sorted({*declared, *written})


def _place_missing(place: Any) -> bool:
    """資料の節が本当にあるか。配布版には資料が無いので、書いてあることだけを見る。"""
    if not isinstance(place, dict) or not str(place.get("path", "")).strip() or not str(place.get("section", "")).strip():
        return True
    path = resources.ROOT / place["path"]
    return resources.SOURCE_TREE and not (path.is_file() and place["section"] in path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _tests() -> str:
    folders = ("tests", "tools/model3d/tests", "tools/terpsichore/tests", "tools/daedalus/tests")
    return "\n".join(path.read_text(encoding="utf-8") for folder in folders for path in sorted((resources.ROOT / folder).glob("test_*.py")))


def _tested(item: dict[str, Any], evidence: list[dict[str, Any]]) -> list[str]:
    """査定がテストの節を指すか、テストがその命令か操作を名指しで動かしていること。何を確かめているかまでは見ない。"""
    if any("tests/" in row["path"] for row in evidence):
        return []
    if not resources.SOURCE_TREE:
        return ["テストの有無は、ソース一式がある所で確かめる"]
    component, *words = item["id"].split(".")
    called = {"model3d": rf"[\"']{re.escape('.'.join(words))}[\"']",
              "mv": r",\s*".join(rf"[\"']{re.escape(word)}[\"']" for word in words)}.get(component, re.escape(item["id"]))
    return [] if re.search(called, _tests()) else ["名指しで動かすテストが見つからない"]


def _formats(names: list[str], registry: dict[str, Any]) -> dict[str, list[str]]:
    from mv_pipeline.format_migrate import LADDERS
    missing: dict[str, list[str]] = {"format_version": [], "format_schema": [], "format_migration": []}
    for name in names:
        row = registry.get(name)
        if row is None or "versions" not in row:
            missing["format_version"].append(name)
            continue
        if row["role"] == "input" and row["current"] not in row["schemas"]:
            missing["format_schema"].append(name)
        if len(row["versions"]) > 1 and formats.policy(row) != "reads-older" and name not in LADDERS:
            missing["format_migration"].append(name)
    return missing


def assess(item: dict[str, Any], items: dict[str, Any], document: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    """1 つの操作か workflow の準備状況。"""
    record = item.get("maturity_assessment") or {}
    dossier = next((row for row in document["dossiers"] if row["id"] == item["id"]), {})
    evidence = record.get("evidence", [])
    names = _interfaces(item, items, document)
    requires = item.get("requires", {})
    resolved = {row["criterion"] for row in dossier.get("criteria", []) if not _place_missing(row)}
    problems: dict[str, list[str]] = {
        "state": [] if item["maturity"] in ("verified", "stable") else [item["maturity"]],
        "evidence": [] if any(row["path"].startswith("docs/") for row in evidence) else ["資料の節が無い"],
        "regression_test": _tested(item, evidence),
        "parameters": [] if item["kind"] == "workflow" or (item.get("parameters") or {}).get("status") != "undocumented" else ["undocumented"],
        "effects": [name for name in ("network", "external_process") if (requires.get(name) or {}).get("mode") == "unknown"],
        "interfaces": [] if names else ["受け渡す形式が書かれていない"],
        **_formats(names, registry),
        "compatibility": ["互換の約束の節が無い"] if _place_missing(dossier.get("compatibility")) else [],
        "criteria": [text for text in record.get("promotion_criteria", []) if text not in resolved],
    }
    blocked = [{"check": check, "requires": CHECKS[check], "missing": problems[check]} for check in CHECKS if problems[check]]
    approval = dossier.get("approval")
    return {"id": item["id"], "maturity": item["maturity"], "ready": not blocked, "formats": names, "blocked": blocked,
            "passed": [check for check in CHECKS if not problems[check]], "approved": bool(approval),
            "human_decisions": [f"残る限界を受け入れるか: {text}" for text in record.get("limitations", [])]
            + ([] if approval else ["利用者の承認"])}


def _context(catalog: dict[str, Any], document: dict[str, Any] | None):
    document = load() if document is None else document
    items = {item["id"]: item for item in [*catalog["capabilities"], *catalog["workflows"]]}
    entries = formats.load()
    return items, document, {row["name"]: row for row in [*entries["formats"], *entries["unversioned"]]}


def report(catalog: dict[str, Any], *, target: str | None = None, check: str | None = None,
           document: dict[str, Any] | None = None) -> dict[str, Any]:
    """target を省くと、実制作で確認済みの全部。check は、その条件で止まっているものだけに絞る。"""
    items, document, registry = _context(catalog, document)
    if target is not None:
        return {"schema_version": READINESS, **assess(items[target], items, document, registry)}
    rows = [assess(item, items, document, registry) for item in items.values() if item["maturity"] == "verified"]
    counts = {name: sum(any(row["check"] == name for row in result["blocked"]) for result in rows) for name in CHECKS}
    chosen = [row for row in rows if check is None or any(item["check"] == check for item in row["blocked"])]
    return {"schema_version": READINESS, "total": len(rows), "ready": sum(row["ready"] for row in rows), "blocked_by": counts,
            "count": len(chosen), "items": [{"id": row["id"], "ready": row["ready"], "blocked": [item["check"] for item in row["blocked"]]}
                                            for row in sorted(chosen, key=lambda row: (len(row["blocked"]), row["id"]))]}


def errors(catalog: dict[str, Any], document: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """台帳の書き間違いと、準備か承認の無い昇格。"""
    items, document, registry = _context(catalog, document)
    components = catalog.get("components", {})
    known = {str(name).split(".")[0] for name in items}
    found: list[dict[str, Any]] = []

    def installed(identifier: str) -> bool:
        component = identifier.split(".")[0]
        return component in known and components.get(component, {}).get("state", "available") == "available"

    for row in document["interfaces"]:
        found += [{"code": "UNKNOWN_FORMAT", "id": row["prefix"], "name": name} for name in row["formats"] if name not in registry]
        if installed(row["prefix"]) and not any(name == row["prefix"] or name.startswith(row["prefix"] + ".") for name in items):
            found.append({"code": "UNKNOWN_PROMOTION_ID", "id": row["prefix"]})
    for row in document["dossiers"]:
        item = items.get(row.get("id"))
        if item is None:
            if installed(str(row.get("id"))):
                found.append({"code": "UNKNOWN_PROMOTION_ID", "id": row.get("id")})
            continue
        criteria = (item.get("maturity_assessment") or {}).get("promotion_criteria", [])
        found += [{"code": "STALE_PROMOTION_CRITERION", "id": item["id"], "criterion": answer["criterion"]}
                  for answer in row.get("criteria", []) if answer["criterion"] not in criteria]
        found += [{"code": "MISSING_PROMOTION_EVIDENCE", "id": item["id"], "place": place}
                  for place in [row.get("compatibility"), *row.get("criteria", [])] if place is not None and _place_missing(place)]
        approval = row.get("approval")
        if approval is not None and not all(str(approval.get(key, "")).strip() for key in ("on", "by", "scope")):
            found.append({"code": "BAD_PROMOTION_APPROVAL", "id": item["id"]})
    established = set(document["established"])
    for identifier, item in items.items():
        if item["maturity"] != "stable" or identifier in established or "component" in (item.get("availability") or {}):
            continue
        result = assess(item, items, document, registry)
        if not result["ready"] or not result["approved"]:
            found.append({"code": "PROMOTED_WITHOUT_READINESS", "id": identifier, "blocked": [row["check"] for row in result["blocked"]],
                          "approved": result["approved"]})
    return found
