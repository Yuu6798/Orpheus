"""効果の記録が無い操作と、記録の偏りを数える（`orpheus evaluations --coverage`）。良し悪しは決めない。"""
from __future__ import annotations

from collections import Counter
from typing import Any

from .evaluations import EVALUATION_KINDS, evaluation_records

SCHEMA = "orpheus-evaluations-coverage/0.1"
FEW_PAIRS = 3              # docs/evaluations.md の「組は 3 回以上」


def _group(identifier: str) -> str:
    """偏りを見る単位。mv と model3d は 2 つ目の名前まで。"""
    parts = identifier.split(".")
    return ".".join(parts[:2]) if parts[0] in ("mv", "model3d") else parts[0]


def _pairs(record: dict[str, Any]) -> int:
    """記録に残る組の数。組ごとの値が無いものは 0（平均だけの記録）。"""
    return max((len(row.get("pairs", [])) for row in record["results"]), default=0)


def coverage(catalog: dict[str, Any], document: Any = None) -> dict[str, Any]:
    records = evaluation_records(document)
    items = [*catalog["workflows"], *(item for item in catalog["capabilities"] if item["kind"] != "command-group")]
    by_target: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        for target in record["targets"]:
            by_target.setdefault(target, []).append(record)
    rows = {item["id"]: Counter(record["kind"] for record in by_target.get(item["id"], [])) for item in items}
    maturity = {}
    for item in items:
        held = maturity.setdefault(item["maturity"], {"total": 0, "without_records": 0, "without_paired_run": 0})
        held["total"] += 1
        held["without_records"] += not rows[item["id"]]
        held["without_paired_run"] += not rows[item["id"]]["paired_agent_run"]
    groups = Counter(group for record in records for group in {_group(target) for target in record["targets"]})
    paired = [record for record in records if record["kind"] == "paired_agent_run"]
    top = Counter(target for record in records for target in record["targets"]).most_common(10)
    return {
        "schema_version": SCHEMA, "records": len(records),
        "by_kind": {kind: sum(record["kind"] == kind for record in records) for kind in EVALUATION_KINDS},
        "by_maturity": maturity,
        "workflows": [{"id": item["id"], "records": sum(rows[item["id"]].values()), **{kind: rows[item["id"]][kind] for kind in EVALUATION_KINDS}}
                      for item in sorted(catalog["workflows"], key=lambda item: (sum(rows[item["id"]].values()), item["id"]))],
        "without_records": sorted(identifier for identifier, count in rows.items() if not count),
        "groups": [{"group": name, "records": count} for name, count in groups.most_common()],
        "most_measured": [{"id": name, "records": count, "share": round(count / len(records), 2)} for name, count in top] if records else [],
        # 比較した記録のうち、3 組に足りないか、組ごとの値が残っていないもの
        "few_pairs": [{"id": record["id"], "pairs": _pairs(record)} for record in paired if _pairs(record) < FEW_PAIRS],
    }
