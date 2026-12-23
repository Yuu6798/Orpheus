"""昇格の準備状況。足りない条件を見落とさず、承認の無い昇格を通さないこと。"""
import copy
import json

import pytest

from orpheus_catalog import capabilities_cli, promotion
from orpheus_catalog.capability_catalog import build_catalog
from orpheus_catalog.capability_validation import validate_catalog

TARGET = "mv.fx.render"


@pytest.fixture(scope="module")
def catalog():
    return build_catalog(runtime=False)


def complete(catalog):
    """全部の条件を満たした台帳（合成）。"""
    document = promotion.load()
    record = next(item for item in catalog["capabilities"] if item["id"] == TARGET)["maturity_assessment"]
    place = {"path": "docs/formats.md", "section": "## 互換の約束"}
    document["dossiers"] = [{"id": TARGET, "compatibility": place, "approval": None,
                             "criteria": [{"criterion": text, **place} for text in record["promotion_criteria"]]}]
    return document


def blocked(catalog, document=None, target=TARGET):
    return [row["check"] for row in promotion.report(catalog, target=target, document=document)["blocked"]]


def test_nothing_is_promoted_and_the_shipped_record_is_consistent(catalog):
    assert promotion.errors(catalog) == []
    summary = promotion.report(catalog)
    assert summary["total"] == sum(item["maturity"] == "verified" for item in [*catalog["capabilities"], *catalog["workflows"]])
    assert summary["count"] == len(summary["items"]) and set(summary["blocked_by"]) == set(promotion.CHECKS)
    narrowed = promotion.report(catalog, check="interfaces")
    assert narrowed["count"] == summary["blocked_by"]["interfaces"]


def test_a_complete_record_is_ready_but_still_waits_for_the_user(catalog):
    document = complete(catalog)
    result = promotion.report(catalog, target=TARGET, document=document)
    assert result["ready"] and result["blocked"] == [] and not result["approved"] and "利用者の承認" in result["human_decisions"]


@pytest.mark.parametrize("damage, check", [
    (lambda item, row: item.update(maturity="experimental"), "state"),
    (lambda item, row: item["maturity_assessment"].update(evidence=[{"path": "tests/test_fx.py", "section": "", "summary": "x"}]), "evidence"),
    (lambda item, row: item["parameters"].update(status="undocumented"), "parameters"),
    (lambda item, row: item["requires"]["network"].update(mode="unknown"), "effects"),
    (lambda item, row: row["interfaces"].clear(), "interfaces"),
    (lambda item, row: row.update(interfaces=[{"prefix": "mv.fx", "formats": ["gate-config"]}]), "format_version"),
    (lambda item, row: row.update(interfaces=[{"prefix": "mv.fx", "formats": ["fx-quick"]}]), "format_schema"),
    (lambda item, row: row["dossiers"][0].update(compatibility={"path": "docs/formats.md", "section": "## 無い節"}), "compatibility"),
    (lambda item, row: row["dossiers"][0]["criteria"].pop(), "criteria"),
])
def test_each_missing_condition_blocks_by_its_own_name(catalog, damage, check):
    catalog, document = copy.deepcopy(catalog), complete(catalog)
    damage(next(item for item in catalog["capabilities"] if item["id"] == TARGET), document)
    assert blocked(catalog, document) == [check]


def test_an_operation_nobody_tests_by_name_is_blocked(catalog, monkeypatch):
    catalog = copy.deepcopy(catalog)
    item = next(item for item in catalog["capabilities"] if item["id"] == TARGET)
    item["maturity_assessment"]["evidence"] = [{"path": "docs/fx.md", "section": "x", "summary": "x"}]
    assert "regression_test" not in blocked(catalog)
    monkeypatch.setattr(promotion, "_tests", lambda: "")
    assert "regression_test" in blocked(catalog)


def test_a_two_version_format_needs_a_reader_or_a_migration(monkeypatch):
    row = {"name": "sample", "versions": ["0.1", "0.2"], "current": "0.2", "schemas": {"0.2": "x"}, "role": "input",
           "readers": ["x"], "reads_older": False}
    assert promotion._formats(["sample"], {"sample": row})["format_migration"] == ["sample"]
    assert not promotion._formats(["sample"], {"sample": {**row, "reads_older": True}})["format_migration"]


def test_promotion_without_readiness_or_approval_fails_validation(catalog, monkeypatch):
    catalog = copy.deepcopy(catalog)
    next(item for item in catalog["capabilities"] if item["id"] == TARGET)["maturity"] = "stable"
    document = complete(catalog)
    assert [row["code"] for row in promotion.errors(catalog)] == ["PROMOTED_WITHOUT_READINESS"]
    assert promotion.errors(catalog, document)[0] == {"code": "PROMOTED_WITHOUT_READINESS", "id": TARGET, "blocked": [], "approved": False}
    document["dossiers"][0]["approval"] = {"on": "2026-01-01", "by": "利用者", "scope": "試験"}
    assert promotion.errors(catalog, document) == []
    document["dossiers"][0]["approval"] = {"on": "2026-01-01"}
    assert promotion.errors(catalog, document)[0]["code"] == "BAD_PROMOTION_APPROVAL"
    assert "PROMOTED_WITHOUT_READINESS" in {row["code"] for row in validate_catalog(catalog)["errors"]}


def test_stale_records_are_reported(catalog):
    document = complete(catalog)
    document["dossiers"][0]["criteria"][0]["criterion"] = "昔の条件"
    document["dossiers"].append({"id": "mv.gone"})
    document["interfaces"] += [{"prefix": "mv.gone", "formats": ["no-such"]}]
    codes = [row["code"] for row in promotion.errors(catalog, document)]
    assert sorted(codes) == ["STALE_PROMOTION_CRITERION", "UNKNOWN_FORMAT", "UNKNOWN_PROMOTION_ID", "UNKNOWN_PROMOTION_ID"]


def test_command_line(capsys):
    assert capabilities_cli.main(["--compact", "readiness", TARGET]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["id"] == TARGET and result["formats"] == ["fx-run", "fx-shot"]
    assert capabilities_cli.main(["readiness", TARGET, "--check", "state"]) != 0
