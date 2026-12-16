"""Valid JSON is not necessarily a usable project journal."""

import json

import pytest

from mv_pipeline import cli, demo
from mv_pipeline.io import atomic_json, read_json
from mv_pipeline.runner import Runner
from orpheus_catalog.schemas import validation_errors

_JOB = {"current_run_id": None, "stages": {}}


@pytest.mark.parametrize("entry,field", [
    ([], "全体"),
    ({}, "stages"),
    ({"stages": {}}, "current_run_id"),
    ({**_JOB, "current_run_id": 123}, "current_run_id"),
    ({**_JOB, "current_run_id": "folder/another"}, "current_run_id"),
    ({**_JOB, "last_good_run_id": "."}, "last_good_run_id"),
    ({**_JOB, "stages": []}, "stages"),
    ({**_JOB, "stages": {"render": False}}, "stages の工程"),
    ({**_JOB, "stages": {"render": {"status": []}}}, "stages の status"),
    ({**_JOB, "stages": {"render": {"outputs": []}}}, "stages の outputs"),
    ({**_JOB, "stages": {"render": {"outputs": {"target": {}}}}}, "stages の outputs"),
    ({**_JOB, "input_hashes": "private-value"}, "input_hashes"),
    ({**_JOB, "render_profile": "private-value"}, "render_profile"),
])
@pytest.mark.parametrize("command", ["verify", "resume"])
def test_malformed_project_state_stops_with_a_repair_location(tmp_path, capsys, entry, field, command):
    path = tmp_path / "job.json"
    atomic_json(path, entry)
    original = path.read_bytes()
    assert cli.main(["--response-json", command, str(tmp_path)]) == 1
    out, err = capsys.readouterr()
    assert not err and "private-value" not in out
    report = json.loads(out)
    assert not validation_errors("mv-response", report)
    failure = report["error"]
    assert failure["code"] == "INVALID_INPUT"
    assert "job.json" in failure["message"] and field in failure["message"]
    recovery = failure["recovery"]
    problem, = recovery["required_inputs"]
    assert problem["field"] == field and problem["path"] == str(path.resolve())
    assert not recovery["automatic_retry"] and not recovery["resume"]["ready"]
    assert path.read_bytes() == original and not (tmp_path / "runs").exists()


def test_legacy_state_keeps_unknown_keys_and_status_remains_read_only(tmp_path, capsys):
    path = tmp_path / "job.json"
    data = {**_JOB, "future": ["keep"], "current_run_id": "old-run"}
    atomic_json(path, data)
    runner = Runner(tmp_path)
    assert runner.job["current_run_id"] == "old-run"
    assert "last_good_run_id" not in runner.job and read_json(path) == data
    runner.waiting("analysis", "test")
    assert read_json(path)["future"] == ["keep"]
    atomic_json(path, {"incomplete": True})
    before = path.read_bytes()
    assert cli.main(["--response-json", "status", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == {"incomplete": True}
    assert path.read_bytes() == before


def test_empty_project_explains_first_render_and_missing_input(tmp_path, capsys):
    assert cli.main(["verify", str(tmp_path)]) == 1
    assert "mv render" in capsys.readouterr().err
    assert cli.main(["resume", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "analysis.json" in error and "mv resume" in error


def test_imports_check_job_before_writing_other_files(tmp_path, capsys):
    root = demo.create(tmp_path / "demo", 320, 180)
    capsys.readouterr()
    new_lyrics = tmp_path / "new.txt"
    new_lyrics.write_text("First\nSecond\n", encoding="utf-8")
    raw = read_json(root / "work/analysis.raw.json")
    incoming = tmp_path / "times.json"
    atomic_json(incoming, {
        "audio_sha256": raw["audio"]["sha256"], "offset_s": 0,
        "tool": {"name": "test", "version": "1", "model": None},
        "lyrics": [{"id": raw["lyrics"][0]["id"], "text": raw["lyrics"][0]["text"], "start_s": .3, "end_s": 1.5}],
    })
    storyboard = root / "storyboard.json"
    # A valid file that would change bytes if rewritten by atomic_json.
    storyboard.write_bytes(storyboard.read_bytes() + b" ")
    atomic_json(root / "job.json", {"current_run_id": None, "stages": []})

    def files():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file() and p.name != ".lock"}

    before = files()
    for command, path in [
        ("update-lyrics", new_lyrics), ("apply-edits", root / "edits/timings.json"),
        ("import-alignment", incoming), ("import-assets", root / "assets.json"),
        ("import-storyboard", storyboard),
    ]:
        assert cli.main(["--response-json", command, str(root), str(path)]) == 1
        failure = json.loads(capsys.readouterr().out)["error"]
        assert failure["code"] == "INVALID_INPUT" and "job.json" in failure["message"]
        assert files() == before, command
