"""Recovery is validated through public envelopes and executable resumptions."""
import json
import os
import subprocess
import sys

import jsonschema
import pytest

from mv_pipeline import cli, cli_response, recovery
from mv_pipeline.io import PipelineError, RecoveryError, run
from orpheus_catalog.schemas import load_schema, validation_errors


def invoke(argv, cwd=None, env=None):
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                            encoding="utf-8", timeout=30)
    payload = json.loads(result.stdout)
    assert not validation_errors("mv-response", payload), payload
    return result, payload


def test_journal_number_errors_preserve_the_original_and_accept_finite_values(tmp_path):
    from mv_pipeline.io import JsonReadError
    from mv_pipeline.runner import Runner

    path = tmp_path / "job.json"
    path.write_text('{"stages":{}, "current_run_id":null, "extra":1e999}', encoding="utf-8")
    snapshot = path.read_bytes()
    with pytest.raises(JsonReadError, match="job.json.*有限"):
        Runner(tmp_path)
    assert path.read_bytes() == snapshot
    path.write_text('{"extra":' + "9" * 1200 + '}', encoding="utf-8")
    result, payload = invoke(recovery.cli_argv("status", tmp_path), env={**os.environ, "PYTHONINTMAXSTRDIGITS": "1000"})
    assert result.returncode == 1 and payload["error"]["code"] == "INVALID_JSON"
    assert "桁数" in payload["error"]["message"]
    assert payload["error"]["recovery"]["required_inputs"][0]["path"] == str(path)
    path.write_text('{"stages":{}, "current_run_id":null, "extra":1.7976931348623157e308}', encoding="utf-8")
    assert Runner(tmp_path).job["extra"] == sys.float_info.max
    result, payload = invoke(recovery.cli_argv("status", tmp_path))
    assert result.returncode == 0 and payload["result"] == json.loads(path.read_text(encoding="utf-8"))


def test_journal_depth_counts_containers_independently_of_decoder_limit(tmp_path):
    from mv_pipeline.io import JsonReadError, read_json
    from mv_pipeline.runner import MAX_JOB_DEPTH, Runner

    def journal(depth):
        # Count the outer object and nested arrays, not keys or bracket characters.
        return ('{"stages":{}, "current_run_id":null, "extra":' + "[" * (depth - 1)
                + '"[[{{"' + "]" * (depth - 1) + '}')

    path = tmp_path / "job.json"
    assert MAX_JOB_DEPTH == 256
    path.write_text(journal(MAX_JOB_DEPTH), encoding="utf-8")
    assert Runner(tmp_path).job["stages"] == {}
    result, payload = invoke(recovery.cli_argv("status", tmp_path))
    assert result.returncode == 0 and payload["result"] == read_json(path)
    path.write_text(journal(MAX_JOB_DEPTH + 1), encoding="utf-8")
    assert read_json(path)["stages"] == {}
    snapshot = path.read_bytes()
    with pytest.raises(JsonReadError, match="入れ子.*256"):
        Runner(tmp_path)
    result, payload = invoke(recovery.cli_argv("status", tmp_path))
    assert result.returncode == 1 and payload["error"]["code"] == "INVALID_JSON"
    assert "256" in payload["error"]["message"] and path.read_bytes() == snapshot


def test_missing_json_repair_and_exact_resume_without_venv_path(tmp_path):
    project = tmp_path / "歌詞 project"
    env = {**os.environ, "PATH": os.defpath}
    result, payload = invoke(recovery.cli_argv("status", project), cwd=tmp_path, env=env)
    assert result.returncode == 1
    rec = payload["error"]["recovery"]
    assert rec["required_inputs"][0]["path"] == str(project / "job.json")
    assert rec["required_inputs"][0]["status"] == "missing"
    assert rec["resume"]["argv"][0] == os.path.abspath(sys.executable)
    assert rec["resume"]["cwd"] == str(tmp_path)
    assert not rec["resume"]["ready"] and not rec["automatic_retry"]
    assert rec["resume"]["requires"] == ["input"]
    assert all(not a["requires"] for a in rec["next_actions"])
    assert not project.exists()
    project.mkdir()
    (project / "job.json").write_text('{"status":"restored"}', encoding="utf-8")
    result, payload = invoke(rec["resume"]["argv"], cwd=rec["resume"]["cwd"], env=env)
    assert result.returncode == 0 and payload["result"] == {"status": "restored"}


@pytest.mark.parametrize(("contents", "reason"), [
    (b"{", "1 行 2 列"), (b"\xff", "UTF-8"), (b'{"a":NaN}', "有限"),
    (b'{"a":1e999}', "有限"), (b'{"a":-1.8E308}', "有限"),
    (b"[" * 5000 + b"]" * 5000, "入れ子"),
])
def test_bad_json_reports_file_and_repair_resumes(tmp_path, contents, reason):
    project = tmp_path / "project"
    project.mkdir()
    path = project / "job.json"
    path.write_bytes(contents)
    _, payload = invoke(recovery.cli_argv("status", project))
    assert payload["error"]["code"] == "INVALID_JSON"
    assert reason in payload["error"]["message"] and "job.json" in payload["error"]["message"]
    assert path.read_bytes() == contents
    rec = payload["error"]["recovery"]
    assert "再開" in rec["next_actions"][0]["description"]
    assert rec["required_inputs"][0]["kind"] == "json"
    assert rec["required_inputs"][0]["path"] == str(path)
    path.write_text("{}", encoding="utf-8")
    result, _ = invoke(rec["resume"]["argv"], cwd=rec["resume"]["cwd"])
    assert result.returncode == 0


@pytest.mark.parametrize("args,field,expected", [
    (["inspect", "init", "video.mp4"], "--out", "missing"),
    (["inspect", "init", "video.mp4", "--out"], "--out", "invalid"),
    (["fx", "quick", "image.png", "out", "--fps", "bad"], "--fps", "invalid"),
    (["workflow", "plan", "x", "--purpose", "bad"], "--purpose", "invalid"),
])
def test_parser_uses_action_metadata(args, field, expected, capsys):
    assert cli.main(["--response-json", *args]) == 2
    payload = json.loads(capsys.readouterr().out)
    rec = payload["error"]["recovery"]
    assert not validation_errors("mv-response", payload)
    item = next(item for item in rec["required_inputs"] if item["field"] == field)
    assert item["status"] == expected
    assert item["evidence"]["destination"]
    assert rec["resume"]["argv"] is None
    assert all(action["argv"] is None for action in rec["next_actions"])
    assert all(not action["requires"] for action in rec["next_actions"])


def test_json_pointer_root_empty_key_and_all_required_fields():
    schema = {"type": "object", "required": ["", "a/b", "x~y"]}
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors({}))
    inputs = recovery.schema_requirements(errors)
    assert {item["field"] for item in inputs} == {"/", "/a~1b", "/x~0y"}
    root_errors = list(jsonschema.Draft202012Validator({"type": "object"}).iter_errors([]))
    assert recovery.schema_requirements(root_errors)[0]["field"] == ""
    assert len(inputs) == 3


def test_public_response_embeds_the_same_recovery_schema():
    payload = recovery.build([recovery.requirement("input", "json", "invalid", "fix", evidence={"records": []})])
    assert not validation_errors("mv-recovery", payload)
    assert not validation_errors("mv-response", cli_response.success("mv workflow check", {"recovery": payload}, 1))
    malformed = {**payload, "required_inputs": [{**payload["required_inputs"][0], "evidence": []}]}
    assert validation_errors("mv-recovery", malformed)
    assert validation_errors("mv-response", cli_response.success("mv workflow check", {"recovery": malformed}, 1))
    with pytest.raises(TypeError, match="object"):
        recovery.requirement("input", "json", "invalid", "fix", evidence=[])
    for value in [None, True, [], {"help": "usage"}]:
        assert not validation_errors("mv-response", cli_response.success("mv", value))
    assert load_schema("mv-recovery")["properties"] == load_schema("mv-response")["$defs"]["recovery"]["properties"]


def test_unknown_failure_has_no_retry_or_fabricated_resume():
    value = cli_response.failure("mv check", PipelineError("unexpected words missing file foo"),
                                 argv=recovery.cli_argv("check", "project"))
    rec = value["error"]["recovery"]
    assert rec["status"] == "unknown" and rec["retryable"] is None
    assert rec["resume"]["argv"] is None and rec["required_inputs"] == []


def test_process_failure_has_real_command_cwd_log_and_unknown_cause(tmp_path):
    argv = [sys.executable, "-c", "import sys;print('failure',file=sys.stderr);sys.exit(7)"]
    log = tmp_path / "process.log"
    with pytest.raises(RecoveryError) as caught:
        run(argv, log, cwd=tmp_path)
    payload = cli_response.failure("mv render", caught.value, argv=recovery.cli_argv("render", "project"))
    details = payload["error"]["details"]
    assert details["argv"] == argv and details["cwd"] == str(tmp_path)
    assert details["returncode"] == 7 and details["log"] == str(log)
    assert log.read_text(encoding="utf-8") == "failure\n"
    assert payload["error"]["recovery"]["status"] == "unknown"
    assert payload["error"]["recovery"]["resume"]["argv"] is None
    assert payload["error"]["retryable"] is None


def test_invocation_binds_interpreter_preserves_flags(monkeypatch):
    monkeypatch.setattr(sys, "orig_argv", ["python", "-X", "utf8", "-m", "mv_pipeline.cli", "status", "x"])
    argv = recovery.invocation()
    assert argv == [os.path.abspath(sys.executable), "-X", "utf8", "-m", "mv_pipeline.cli", "status", "x"]
