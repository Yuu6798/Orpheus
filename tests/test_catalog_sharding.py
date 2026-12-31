"""カタログの巨大 JSON（evaluations / maturity_assessments）のドメイン分割および Drop-in 追記の検証。"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from orpheus_catalog import evaluations, maturity
from orpheus_catalog.capability_catalog import build_catalog
from orpheus_catalog.capability_validation import validate_catalog

ROOT = Path(__file__).resolve().parents[1]


def test_sharded_records_load_and_validate_cleanly():
    eval_doc = evaluations.load_evaluations()
    mat_doc = maturity.load_assessments()
    assert len(eval_doc["evaluations"]) >= 100
    assert len(mat_doc["assessments"]) >= 100
    assert evaluations.evaluation_errors(eval_doc) == []
    catalog = build_catalog()
    report = validate_catalog(catalog)
    assert report["valid"] is True and report["errors"] == []

    eval_shards = list((ROOT / "src/orpheus_catalog/evaluations_d").glob("*.json"))
    mat_shards = list((ROOT / "src/orpheus_catalog/maturity_d").glob("*.json"))
    assert len(eval_shards) >= 5
    assert len(mat_shards) >= 5


def test_drop_in_single_record_and_invalid_shard_rejection():
    single_eval = {"id": "eval.sample.2026-12-31", "headline": "ok"}
    assert evaluations._extract_shard_evaluations(single_eval, "dropin.json") == [single_eval]
    with pytest.raises(ValueError, match="schema_version"):
        evaluations._extract_shard_evaluations({"schema_version": "wrong/0.1", "evaluations": []}, "bad.json")
    with pytest.raises(ValueError, match="未知のトップレベル欄"):
        evaluations._extract_shard_evaluations({"evaluations": [], "extra": 1}, "bad2.json")

    single_mat = {"ids": ["mv.demo"], "maturity": "verified"}
    assert maturity._extract_shard_assessments(single_mat, "dropin.json") == [single_mat]
    with pytest.raises(ValueError, match="schema_version"):
        maturity._extract_shard_assessments({"schema_version": "wrong/0.1", "assessments": []}, "bad.json")


def test_ci_scope_treats_drop_in_shards_as_record_files():
    done = subprocess.run(
        [
            sys.executable,
            str(ROOT / ".github/ci-scope.py"),
            "--event",
            "pull_request",
            "--paths",
            "src/orpheus_catalog/evaluations_d/eval.new_feature.json",
            "src/orpheus_catalog/maturity_d/new_feature.json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    flags = json.loads(done.stdout)
    assert all(v is False for v in flags.values())


def test_shards_keep_historical_ties_and_append_new_records_in_filename_order(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluations, "files", lambda _: tmp_path)
    files = tmp_path / "evaluations_d"
    files.mkdir()
    header = {"schema_version": evaluations.EVALUATIONS_SCHEMA, "evaluations": [], "count": 0}
    (tmp_path / "evaluations.json").write_text(json.dumps(header), encoding="utf-8")
    (tmp_path / "record_order.json").write_text('{"evaluations": ["older", "later"]}', encoding="utf-8")
    for name, identifier in (("a", "later"), ("d", "older"), ("c", "new2"), ("b", "new1")):
        (files / f"{name}.json").write_text(json.dumps({"id": identifier}), encoding="utf-8")
    doc = evaluations.load_evaluations()
    assert doc["count"] == 4
    assert [row["id"] for row in doc["evaluations"]] == ["older", "later", "new1", "new2"]


def test_missing_record_directory_does_not_silently_empty_the_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(maturity, "files", lambda _: tmp_path)
    (tmp_path / "maturity_assessments.json").write_text('{"assessments": []}', encoding="utf-8")
    with pytest.raises(maturity.MaturityAssessmentError) as error:
        maturity.load_assessments()
    assert error.value.errors[0]["code"] == "UNREADABLE_MATURITY_ASSESSMENTS"
