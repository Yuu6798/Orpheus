"""File-backed spec errors must identify the editable value and keep inputs intact."""
import json

import pytest

from mv_pipeline import cli
from orpheus_catalog.schemas import validation_errors

SPECS = [
    ("fx render", "fx-shot/0.7"),
    ("fx timeline plan", "fx-timeline/0.2"),
    ("dance plan", "dance-shot/0.3"),
    ("dance passes", "dance-passes/0.1"),
    ("dance finish", "dance-finish/0.1"),
]


@pytest.mark.parametrize(("command", "version"), SPECS)
@pytest.mark.parametrize(("raw", "field", "status"), [
    ([], "", "invalid"),
    ({}, "/schema_version", "missing"),
    ({"schema_version": []}, "/schema_version", "invalid"),
    ({"schema_version": {}}, "/schema_version", "invalid"),
    ({"schema_version": "future"}, "/schema_version", "invalid"),
])
def test_spec_version_problems_are_actionable(tmp_path, capsys, command, version, raw, field, status):
    path = tmp_path / "試写.json"
    original = json.dumps(raw)
    path.write_text(original, encoding="utf-8")
    assert cli.main(["--response-json", *command.split(), str(path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert not validation_errors("mv-response", payload)
    error = payload["error"]
    assert error["code"] == "SCHEMA_ERROR" and "指定してください" in error["message"]
    recovery = error["recovery"]
    assert recovery["automatic_retry"] is False
    item, = recovery["required_inputs"]
    assert item["field"] == field and item["status"] == status and item["path"] == str(path)
    if field:
        assert version in item["evidence"]["choices"] and version in error["message"]
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(("command", "version"), SPECS)
def test_missing_settings_retain_the_file_and_each_field(tmp_path, capsys, command, version):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"schema_version": version}), encoding="utf-8")
    assert cli.main(["--response-json", *command.split(), str(path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert not validation_errors("mv-response", payload)
    error = payload["error"]
    summary, header, details = error["message"].split("\n", 2)
    assert error["code"] == "SCHEMA_ERROR" and "追加してください" in summary
    assert header.endswith(" is invalid:") and "is a required property" in details
    inputs = error["recovery"]["required_inputs"]
    assert inputs and all(item["path"] == str(path) for item in inputs)
    assert inputs[0]["field"].lstrip("/") in error["message"]
    assert not list(tmp_path.rglob("*.mp4"))
