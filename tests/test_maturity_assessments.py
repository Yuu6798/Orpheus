"""実績のある操作だけが昇格し、根拠や利用可否を失わないことを確かめる。"""
import copy
import json
import re
from pathlib import Path

import pytest

from orpheus_catalog import capabilities_cli, capability_catalog, maturity
from orpheus_catalog.capability_catalog import build_catalog, get_item, search_catalog
from orpheus_catalog.capability_validation import validate_catalog
from orpheus_catalog.schemas import validation_errors


def _record(*identifiers, status="verified"):
    return {
        "ids": list(identifiers), "maturity": status,
        "reason": "実制作との照合記録を確認した", "scope": "記録にある入力と設定の範囲",
        "evidence": [{"path": "docs/deliver.md", "section": "実制作との比較",
                      "summary": "対象動画で既存出力との一致を確認した"}],
        "limitations": ["全環境を保証しない"], "promotion_criteria": ["互換性の扱いを確定する"],
    }


def _document(*records):
    return {
        "schema_version": maturity.ASSESSMENT_SCHEMA,
        "reviewed_on": "2026-11-20", "review_basis": "既存記録の監査。実素材再実行ではない",
        "next_review": "次の実制作完了時、または対象機能の挙動変更時",
        "assessments": list(records),
    }


def _use_document(monkeypatch, document):
    monkeypatch.setattr(maturity, "load_assessments", lambda: copy.deepcopy(document))


def _other_errors(catalog):
    """数件だけの評価記録で組んだ目録の失敗。残りの項目の査定漏れは別の試験で見る。"""
    return [error for error in validate_catalog(catalog)["errors"] if error["code"] != "UNASSESSED_CAPABILITY"]


def test_assessments_only_change_exact_ids_and_do_not_change_acceptance():
    capabilities = [
        {"id": "mv.deliver", "maturity": "experimental"},
        {"id": "mv.deliver.join", "maturity": "experimental", "accepted": False,
         "availability": {"available": False}, "technical_pass": False},
        {"id": "mv.deliver.new-command", "maturity": "experimental"},
    ]
    workflows = [{"id": "workflow.delivery", "maturity": "experimental"}]
    document = _document(_record("mv.deliver.join"))
    original = copy.deepcopy(capabilities[1])
    maturity.apply_assessments(capabilities, workflows, document)

    assert [item["maturity"] for item in capabilities] == ["experimental", "verified", "experimental"]
    assert workflows[0]["maturity"] == "experimental"
    assert capabilities[1]["maturity_assessment"]["reviewed_on"] == "2026-11-20"
    for key in ("accepted", "availability", "technical_pass"):
        assert capabilities[1][key] == original[key]
    capabilities[1]["maturity_assessment"]["limitations"].append("caller annotation")
    assert document["assessments"][0]["limitations"] == ["全環境を保証しない"]


def test_verified_is_visible_in_show_search_and_filters_with_public_schema(monkeypatch, capsys):
    _use_document(monkeypatch, _document(_record("mv.deliver.join", "workflow.delivery")))
    catalog = build_catalog()
    assert catalog["schema_version"] == "orpheus-capability-catalog/0.7"
    assert validation_errors("catalog", catalog) == []
    search = search_catalog(catalog, "区間を結合", maturity="verified")
    assert search["schema_version"] == "orpheus-capability-search/0.5"
    assert validation_errors("search", search) == []
    assert {row["item"]["id"] for row in search["results"]} == {"mv.deliver.join", "workflow.delivery"}

    assert capabilities_cli.main(["show", "mv.deliver.join"]) == 0
    item = json.loads(capsys.readouterr().out)["result"]
    assert item["maturity"] == "verified"
    assert item["maturity_assessment"]["evidence"][0]["path"] == "docs/deliver.md"
    assert capabilities_cli.main(["capabilities", "--maturity", "verified"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert [item["id"] for item in result["capabilities"]] == ["mv.deliver.join"]
    assert capabilities_cli.main(["workflows", "--maturity", "verified"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert [item["id"] for item in result["workflows"]] == ["workflow.delivery"]


def test_missing_component_keeps_documented_maturity_and_unavailable_state(monkeypatch):
    component = {"available": False, "state": "missing", "reason": "not installed", "operations": 0}
    monkeypatch.setattr(capability_catalog, "_model3d_capabilities", lambda: (component, []))
    _use_document(monkeypatch, _document(_record("model3d.render.eye_sheet")))
    catalog = build_catalog()
    item = get_item(catalog, "model3d.render.eye_sheet")
    assert item["maturity"] == "verified"
    assert item["availability"]["available"] is False
    assert get_item(catalog, "workflow.eye_rebuild")["maturity"] == "experimental"
    assert _other_errors(catalog) == []


def test_search_schema_requires_verified_evidence_and_known_maturity(monkeypatch):
    _use_document(monkeypatch, _document(_record("mv.deliver.join")))
    result = search_catalog(build_catalog(), "区間を結合", maturity="verified")
    assert validation_errors("search", result) == []
    without_assessment = copy.deepcopy(result)
    del without_assessment["results"][0]["item"]["maturity_assessment"]
    assert validation_errors("search", without_assessment)
    without_evidence = copy.deepcopy(result)
    without_evidence["results"][0]["item"]["maturity_assessment"]["evidence"] = []
    assert validation_errors("search", without_evidence)
    unknown_status = copy.deepcopy(result)
    unknown_status["results"][0]["item"]["maturity"] = "self-approved"
    assert validation_errors("search", unknown_status)


def test_search_and_catalog_share_the_same_assessment_contract():
    from orpheus_catalog.schemas import load_schema

    catalog, search = load_schema("catalog"), load_schema("search")
    for name in ("maturityAssessment", "verifiedAssessmentRequirement"):
        assert search["$defs"][name] == catalog["$defs"][name]


@pytest.mark.parametrize("document,code", [
    (_document(_record("mv.deliver.join"), _record("mv.deliver.join")), "DUPLICATE_MATURITY_ID"),
    (_document(_record("mv.deliver.join", "mv.deliver.join")), "DUPLICATE_MATURITY_ID"),
    (_document({**_record("mv.deliver.join"), "evidence": []}), "MISSING_MATURITY_EVIDENCE"),
    (_document({**_record("mv.validate", status="stable"), "evidence": []}), "MISSING_MATURITY_EVIDENCE"),
    (_document({**_record("mv.deliver.join"), "maturity": []}), "BAD_MATURITY"),
    ({**_document(), "reviewed_on": "2026-02-30"}, "BAD_MATURITY_REVIEW_DATE"),
    ({**_document(), "next_review": ""}, "BAD_MATURITY_REVIEW"),
])
def test_invalid_records_fail_instead_of_silently_promoting(document, code):
    with pytest.raises(maturity.MaturityAssessmentError) as caught:
        maturity.assessment_index(document)
    assert code in {error["code"] for error in caught.value.errors}


def test_cli_reports_duplicate_assessments_as_a_structured_error(monkeypatch, capsys):
    _use_document(monkeypatch, _document(_record("mv.deliver.join"), _record("mv.deliver.join")))
    assert capabilities_cli.main(["validate"]) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "INVALID_MATURITY_ASSESSMENTS"
    assert error["retryable"] is False


@pytest.mark.parametrize("arguments", [
    ["show", "model3d.new.unreviewed"],
    ["search", "new"],
    ["capabilities", "--maturity", "verified"],
])
def test_normal_cli_rejects_unrecorded_verified_metadata(monkeypatch, capsys, arguments):
    _use_document(monkeypatch, _document())
    component = {"available": True, "state": "available", "reason": None, "operations": 1}
    operation = {"id": "model3d.new.unreviewed", "kind": "operation", "domain": "model3d",
                 "maturity": "verified", "parameters": {"status": "undocumented", "schema": None}}
    monkeypatch.setattr(capability_catalog, "_model3d_capabilities", lambda: (component, [operation]))
    assert capabilities_cli.main(arguments) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "INVALID_MATURITY_ASSESSMENTS"
    assert any(failure["code"] == "UNRECORDED_VERIFIED_CAPABILITY" for failure in error["details"]["errors"])


def test_validation_rejects_unknown_ids_but_defers_absent_optional_components(monkeypatch):
    _use_document(monkeypatch, _document(_record("mv.deliver.does-not-exist")))
    report = validate_catalog(build_catalog())
    assert report["valid"] is False
    assert {"code": "UNKNOWN_MATURITY_CAPABILITY", "id": "mv.deliver.does-not-exist"} in report["errors"]

    _use_document(monkeypatch, _document(_record("model3d.only-in-optional-registry")))
    component = {"available": False, "state": "missing", "reason": "not installed", "operations": 0}
    monkeypatch.setattr(capability_catalog, "_model3d_capabilities", lambda: (component, []))
    assert _other_errors(build_catalog()) == []


def test_verified_requires_recorded_evidence_and_must_match_the_registry(monkeypatch):
    _use_document(monkeypatch, _document(_record("mv.deliver.join")))
    catalog = build_catalog()
    item = get_item(catalog, "mv.deliver.join")
    item["maturity_assessment"]["evidence"] = []
    assert validation_errors("catalog", catalog)
    report = validate_catalog(catalog)
    assert {"code": "MATURITY_ASSESSMENT_MISMATCH", "id": "mv.deliver.join"} in report["errors"]

    catalog = build_catalog()
    unreviewed = get_item(catalog, "mv.deliver.split")
    unreviewed["maturity"] = "verified"
    assert validation_errors("catalog", catalog)
    report = validate_catalog(catalog)
    assert {"code": "UNRECORDED_VERIFIED_CAPABILITY", "id": "mv.deliver.split"} in report["errors"]


def test_every_registered_item_needs_an_assessment_whatever_its_status(monkeypatch):
    """査定を外すと、stable も experimental も検査で落ちる。未導入の部品の仮の行は数えない。"""
    document = maturity.load_assessments()
    removed = {"mv.archive.release", "mv.validate", "workflow.delivery"}
    for record in document["assessments"]:
        record["ids"] = [identifier for identifier in record["ids"] if identifier not in removed]
    document["assessments"] = [record for record in document["assessments"] if record["ids"]]
    _use_document(monkeypatch, document)
    component = {"available": False, "state": "missing", "reason": "not installed", "operations": 0}
    monkeypatch.setattr(capability_catalog, "_model3d_capabilities", lambda: (component, []))
    catalog = build_catalog(runtime=False)
    errors = maturity.assessment_reference_errors(catalog)
    assert {(error["code"], error["id"]) for error in errors} == {("UNASSESSED_CAPABILITY", id) for id in removed}


def test_group_headings_never_carry_a_verified_or_stable_status(monkeypatch):
    catalog = build_catalog(runtime=False)
    groups = {item["id"]: item["maturity"] for item in catalog["capabilities"] if item["kind"] == "command-group"}
    assert {"mv.story", "mv.workflow", "mv.archive"} <= set(groups) and set(groups.values()) == {"experimental"}

    document = maturity.load_assessments()
    next(row for row in document["assessments"] if row["ids"] == ["mv.story"])["maturity"] = "verified"
    _use_document(monkeypatch, document)
    assert {"code": "GROUP_HEADING_PROMOTED", "id": "mv.story", "maturity": "verified"} in (
        validate_catalog(build_catalog(runtime=False))["errors"])


def test_an_undeclared_effect_fails_validation(monkeypatch):
    monkeypatch.delitem(capability_catalog.MV_RUNTIME, ("audio", "features"))
    monkeypatch.delitem(capability_catalog.MV_RUNTIME, ("status",))
    errors = validate_catalog(build_catalog(runtime=False))["errors"]
    assert {(error["code"], error["id"], error["effect"]) for error in errors} == {
        ("UNDECLARED_EFFECT", id, effect) for id in ("mv.audio.features", "mv.status")
        for effect in ("network", "external_process")}


def test_release_states_what_cannot_be_undone():
    """原本を消す操作は、戻せないこと・途中で止まること・未実施の範囲を必ず読める。"""
    record = get_item(build_catalog(runtime=False), "mv.archive.release")
    assert record["maturity"] == "experimental"
    text = "".join(record["maturity_assessment"]["limitations"])
    for word in ("元に戻せない", "ごみ箱", "消えたまま残る", "記録に無い", "--evidence", "暗号化しない"):
        assert word in text
    assert "一度も試していない" in record["maturity_assessment"]["reason"]


def test_documented_status_matches_each_registered_id_once():
    page = (Path(__file__).resolve().parents[1] / "docs" / "maturity.md").read_text(encoding="utf-8")
    table = page.split("<!-- assessment-table:start -->")[1].split("<!-- assessment-table:end -->")[0]
    labels = {"verified": "実制作検証済み", "experimental": "実験的", "stable": "本体・安定契約", "external": "外部実装"}
    index = maturity.assessment_index(maturity.load_assessments())
    seen = set()
    for line in table.splitlines():
        if line.startswith("| `"):
            ids, status = line.split("|")[1:3]
            for identifier in re.findall(r"`([^`]+)`", ids):
                assert identifier not in seen
                assert status.strip().split("（")[0] == labels[index[identifier]["maturity"]], identifier
                seen.add(identifier)
    assert seen == set(index)


def test_readme_counts_match_the_catalog_with_model3d():
    pytest.importorskip("model3d")
    page = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    catalog = build_catalog(runtime=False)
    labels = {"verified": "実制作検証済み", "experimental": "実験的", "stable": "本体・安定契約", "external": "外部実装"}
    for status, label in labels.items():
        operations = sum(row["maturity"] == status for row in catalog["capabilities"])
        workflows = sum(row["maturity"] == status for row in catalog["workflows"])
        assert f"| {label} | {operations} | {workflows} |" in page.splitlines()
    assert f"{len(catalog['capabilities'])} 操作・{len(catalog['workflows'])} ワークフロー" in page


def test_verified_production_steps_do_not_promote_unmeasured_routes():
    catalog = build_catalog()
    for identifier in (
        "mv.story.plan", "mv.story.check", "mv.story.prepare", "mv.story.compile", "mv.fx.draft",
        "mv.mora-draft", "mv.lipsync", "mv.archive.restore", "workflow.lyric_mv_fx", "workflow.dance_edit",
        "workflow.video_refinish", "workflow.character_3d", "mv.dance.passes", "mv.gate.flashes",
    ):
        item = get_item(catalog, identifier)
        assert item["maturity"] == "verified"
        assessment = item["maturity_assessment"]
        assert assessment["limitations"] and assessment["promotion_criteria"]
        assert any(row["path"] == "docs/production-checks.md" for row in assessment["evidence"])
    for identifier in (
        "mv.cue-editor", "mv.audio.hits", "mv.inspect.cuts", "mv.archive.send", "mv.archive.release",
        "workflow.terpsichore",
    ):
        assert get_item(catalog, identifier)["maturity"] == "experimental"


def test_packaged_assessments_reference_existing_evidence_and_registered_ids():
    document = maturity.load_assessments()
    index = maturity.assessment_index(document)
    assert index, "制作検証の評価記録が空です"
    root = Path(__file__).resolve().parents[1]
    for identifier, record in index.items():
        for evidence in record["maturity_assessment"]["evidence"]:
            source = (root / evidence["path"]).resolve()
            assert source.is_relative_to(root), (identifier, evidence)
            assert source.is_file(), (identifier, evidence)
            assert evidence["section"] in source.read_text(encoding="utf-8"), (identifier, evidence)
    catalog = build_catalog()
    assert maturity.assessment_reference_errors(catalog) == []
    assert validate_catalog(catalog)["valid"] is True


def test_a_record_with_a_repeated_field_is_refused():
    """枝の取り込みで 1 件に 2 つの版が混ざっても、後の値で黙って上書きしない。"""
    from orpheus_catalog.resources import parse_record
    with pytest.raises(ValueError, match="reason"):
        parse_record('{"ids": ["mv.a"], "reason": "1", "scope": "x", "reason": "2"}')
