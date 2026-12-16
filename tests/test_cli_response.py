"""The optional response adapter must not turn a completed check into approval."""
import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mv_pipeline import cli, cli_response
from orpheus_catalog.schemas import validation_errors


def response(capture):
    payload = json.loads(capture.out)
    assert not validation_errors("mv-response", payload)
    return payload


@pytest.mark.parametrize("option, value, label", [
    ("--start", "-1", "開始"), ("--duration", "0", "長さ"),
    ("--width", "63", "偶数"), ("--fps", "0", "fps"),
])
def test_init_names_the_invalid_setting_in_text_and_structured_errors(tmp_path, capsys, option, value, label):
    project = tmp_path / "project"
    args = ["init", str(project), "--audio", "song.wav", "--lyrics", "words.txt", option, value]
    assert cli.main(args) == 1
    output = capsys.readouterr()
    assert not output.out and output.err.startswith("Error: ") and label in output.err
    assert cli.main(["--response-json", *args]) == 1
    payload = response(capsys.readouterr())
    assert payload["error"]["code"] == "PIPELINE_ERROR"
    assert payload["error"]["message"] == output.err.removeprefix("Error: ").strip()
    assert {path.name for path in project.iterdir()} == {".lock"}


@pytest.mark.parametrize(("field", "invalid", "hint"), [
    ("schema_version", "unknown", "計画の版"),
    ("purpose", "unknown", "mv workflow plan --help"),
    ("target", " ", "ファイルかフォルダー"),
    ("lyrics", False, "true に"),
    ("inspection", "always", "required"),
])
def test_bad_plan_identifies_the_field_and_repair(tmp_path, capsys, field, invalid, hint):
    assert cli.main(["workflow", "plan", str(tmp_path / "song"), "--purpose", "lyric-mv"]) == 0
    plan = Path(json.loads(capsys.readouterr().out)["plan"])
    data = json.loads(plan.read_text(encoding="utf-8"))
    data[field] = invalid
    plan.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["--response-json", "workflow", "check", str(plan)]) == 1
    payload = response(capsys.readouterr())
    assert payload["ok"] is False and payload["error"]["code"] == "PIPELINE_ERROR"
    message = payload["error"]["message"]
    assert field in message and hint in message
    assert json.loads(plan.read_text(encoding="utf-8")) == data


def test_incomplete_workflow_keeps_its_result_and_exit_code(tmp_path, capsys):
    plan = tmp_path / "workflow.json"
    assert cli.main(["--response-json", "workflow", "plan", str(tmp_path / "timeline.json"),
                     "--purpose", "fx-timeline", "--lyrics", "--out", str(plan)]) == 0
    assert response(capsys.readouterr())["ok"] is True
    assert cli.main(["--response-json", "workflow", "check", str(plan)]) == 1
    payload = response(capsys.readouterr())
    assert payload["ok"] is True and payload["exit_code"] == 1
    assert payload["command"] == "mv workflow check"
    assert payload["result"]["overall"] == "incomplete"
    assert payload["result"]["requirements_met"] is False
    assert "error" not in payload
    assert cli.main(["--response-json", "workflow", "prepare", "--from-plan", str(plan),
                     "--out", str(tmp_path / "prepare")]) == 1
    prepared = response(capsys.readouterr())
    assert prepared["ok"] is True and prepared["exit_code"] == 1
    assert prepared["result"]["requirements_met"] is False


def test_argument_errors_and_help_are_single_responses(capsys):
    assert cli.main(["--response-json", "inspect", "init", "video.mp4"]) == 2
    payload = response(capsys.readouterr())
    assert payload["command"] == "mv inspect init"
    assert payload["error"]["code"] == "ARGUMENT_ERROR"
    assert payload["error"]["retryable"] is True
    assert "--out" in payload["error"]["message"]
    assert "usage:" in payload["error"]["details"]["usage"]
    assert cli.main(["--response-json", "fx", "timeline", "--help"]) == 0
    payload = response(capsys.readouterr())
    assert payload["command"] == "mv fx timeline"
    assert "render" in payload["result"]["help"]
    assert cli.main(["fx", "timeline", "--response-json"]) == 2
    assert response(capsys.readouterr())["error"]["code"] == "ARGUMENT_ERROR"


def test_legacy_mode_and_filename_after_separator_are_unchanged(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["status", "--", "--response-json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("Error: ")
    with pytest.raises(SystemExit) as raised:
        cli.main(["inspect", "init", "video.mp4"])
    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "usage:" in captured.err


def test_brief_and_command_local_json_keep_structured_data(tmp_path, capsys):
    from PIL import Image

    image = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "navy").save(image)
    assert cli.main(["--response-json", "inspect", "init", str(image), "--out", str(tmp_path / "inspect"), "--brief"]) == 0
    assert isinstance(response(capsys.readouterr())["result"], dict)
    pytest.importorskip("cv2")
    assert cli.main(["--response-json", "fx", "quick", str(image), str(tmp_path / "quick"),
                     "--seconds", "4", "--size", "64x64", "--fps", "1"]) == 0
    assert isinstance(response(capsys.readouterr())["result"], dict)


def test_python_and_inherited_child_stdout_are_diagnostics(monkeypatch, capfd):
    def action(args):
        print("Pythonの進捗")
        # POSIX exercises raw inherited fd 1. On Windows the supported Studio
        # route forwards the redirected stream explicitly (tested below).
        subprocess.run([sys.executable, "-c", "print('child progress')"], check=True,
                       stdout=sys.stdout if os.name == "nt" else None)
        return Path("結果.json")

    monkeypatch.setitem(cli.GROUP_COMMANDS, "audio", action)
    assert cli.main(["--response-json", "audio", "end", "unused.wav"]) == 0
    captured = capfd.readouterr()
    payload = response(captured)
    assert payload["result"] == "結果.json"
    assert "Pythonの進捗" in captured.err and "child progress" in captured.err
    # The descriptor has been restored; subsequent output belongs to stdout.
    print("restored")
    assert capfd.readouterr().out == "restored\n"


@pytest.mark.parametrize("error,code,exit_code", [
    (FileNotFoundError(errno.ENOENT, "missing", "歌詞.json"), "FILE_NOT_FOUND", 1),
    (json.JSONDecodeError("bad JSON", "{", 1), "INVALID_JSON", 1),
    (RuntimeError("unexpected"), "INTERNAL_ERROR", 1),
    (KeyboardInterrupt(), "INTERRUPTED", 130),
])
def test_runtime_errors_preserve_only_known_recovery_details(error, code, exit_code, monkeypatch, capfd):
    def action(args):
        print("before failure")
        raise error

    monkeypatch.setitem(cli.GROUP_COMMANDS, "audio", action)
    assert cli.main(["--response-json", "audio", "end", "unused.wav"]) == exit_code
    captured = capfd.readouterr()
    payload = response(captured)
    assert "before failure" in captured.err
    assert payload["error"]["code"] == code
    assert payload["error"]["retryable"] is (True if code == "FILE_NOT_FOUND" else None)
    assert payload["exit_code"] == exit_code and payload["ok"] is False
    if code == "FILE_NOT_FOUND":
        assert payload["error"]["details"]["path"] == "歌詞.json"
    if code == "INVALID_JSON":
        assert payload["error"]["details"]["line"] == 1
    print("restored")
    assert capfd.readouterr().out == "restored\n"


def test_ascii_stdout_preserves_unicode_and_no_result_is_still_null(tmp_path, monkeypatch, capsys):
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    result = subprocess.run([sys.executable, "-m", "mv_pipeline.cli", "--response-json", "status", str(tmp_path / "歌詞")],
                            capture_output=True, text=True, encoding="ascii", env=env)
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert "歌詞" in payload["error"]["details"]["path"]
    monkeypatch.setitem(cli.GROUP_COMMANDS, "audio", lambda args: None)
    assert cli.main(["--response-json", "audio", "end", "unused.wav"]) == 0
    assert response(capsys.readouterr())["result"] is None


def test_serialization_failure_is_not_a_retry_and_closed_pipe_is_handled(monkeypatch, capsys):
    monkeypatch.setitem(cli.GROUP_COMMANDS, "audio", lambda args: {"value": float("nan")})
    assert cli.main(["--response-json", "audio", "end", "unused.wav"]) == 1
    payload = response(capsys.readouterr())
    assert payload["error"]["code"] == "RESULT_SERIALIZATION_ERROR"
    assert payload["error"]["retryable"] is None

    class ClosedPipe:
        def write(self, text):
            raise BrokenPipeError()

    monkeypatch.setattr(sys, "stdout", ClosedPipe())
    assert cli_response.emit(cli_response.success("mv status", {})) == 1


def test_invalid_argument_on_regular_stdout_is_not_a_closed_pipe(tmp_path, monkeypatch):
    error = OSError(errno.EINVAL, "invalid write")

    class InvalidOutput:
        def write(self, text):
            raise error

        def fileno(self):
            return target.fileno()

    with (tmp_path / "output").open("wb") as target, monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        patch.setattr(sys, "stdout", InvalidOutput())
        with pytest.raises(OSError) as caught:
            cli_response.emit(cli_response.success("mv status", {}))
    assert caught.value is error


def test_closed_real_pipe_does_not_fail_again_at_interpreter_shutdown():
    # Disconnect before launch and drain stderr while the child runs. Waiting
    # before reading can deadlock if a traceback fills the stderr pipe.
    reader, writer = os.pipe()
    os.close(reader)
    try:
        process = subprocess.run([sys.executable, "-m", "mv_pipeline.cli", "--response-json", "audio", "--help"],
                                 stdout=writer, stderr=subprocess.PIPE, timeout=15)
    finally:
        os.close(writer)
    assert process.returncode == 1
    assert process.stderr == b""


def test_catalog_advertises_the_optional_mode_without_changing_default_argv():
    from orpheus_catalog.capability_catalog import build_catalog, get_item

    entry = get_item(build_catalog(runtime=False), "mv.inspect.check")["entrypoint"]
    assert entry["argv"] == ["mv", "inspect", "check"]
    assert entry["response_json"]["argv"] == ["mv", "--response-json", "inspect", "check"]
    assert entry["response_json"]["schema"] == cli_response.SCHEMA


def test_studio_forwards_stderr_explicitly_in_response_mode(tmp_path, monkeypatch, capfd):
    from mv_pipeline import pipeline

    monkeypatch.setattr(pipeline, "prepare_run", lambda *args: ({}, {}, {}, [], [], "key"))
    monkeypatch.setattr(pipeline, "Runner", lambda *args: None)
    monkeypatch.setattr(pipeline, "snapshot", lambda *args: tmp_path / "run")
    monkeypatch.setattr(pipeline.media, "node", lambda: "node")
    forwarded = []

    def studio(argv, **kwargs):
        forwarded.append(kwargs["stdout"])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", studio)
    assert cli.main(["--response-json", "preview", str(tmp_path), "--studio"]) == 0
    assert forwarded.pop() is sys.stderr
    assert "CompletedProcess" in response(capfd.readouterr())["result"]
    assert cli.main(["preview", str(tmp_path), "--studio"]) == 0
    assert forwarded.pop() is None
    assert capfd.readouterr().out.startswith("CompletedProcess(")
