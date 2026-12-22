"""Real runtime blockers retain protected inputs and permit explicit repairs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from mv_pipeline import cli, recovery
from mv_pipeline.demo import create
from mv_pipeline.io import read_json
from mv_pipeline.runner import project_lock
from orpheus_catalog.schemas import validation_errors


def invoke(argv, cwd=None, env=None):
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                            encoding="utf-8", timeout=40)
    payload = json.loads(result.stdout)
    assert not validation_errors("mv-response", payload), payload
    return result, payload


def test_real_project_lock_releases_before_exact_resume(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    with project_lock(project):
        result, payload = invoke(recovery.cli_argv("confirm-assets", project))
    assert result.returncode == 1 and payload["error"]["code"] == "PROJECT_LOCKED"
    assert "使用中" in payload["error"]["message"]
    rec = payload["error"]["recovery"]
    item = rec["required_inputs"][0]
    assert item["kind"] == "lock" and item["path"] == str(project / ".lock")
    assert not any("unlink" in str(action) or "--force" in str(action) for action in rec["next_actions"])
    assert (project / ".lock").exists()
    result, payload = invoke(rec["resume"]["argv"], cwd=rec["resume"]["cwd"])
    assert result.returncode == 0 and payload["result"]["review_required"] == []


@pytest.mark.parametrize("name", ["source_audio", "lyrics"])
def test_original_input_missing_then_restored_can_resume(tmp_path, name):
    project = create(tmp_path / "project", 64, 64)
    config = read_json(project / "project.json")
    path = project / config["source_audio" if name == "source_audio" else "lyrics_path"]
    original = path.read_bytes()
    path.unlink()
    result, payload = invoke(recovery.cli_argv("validate", project))
    assert result.returncode == 1
    rec = payload["error"]["recovery"]
    assert rec["required_inputs"][0]["id"] == name
    assert rec["required_inputs"][0]["status"] == "missing"
    assert rec["required_inputs"][0]["path"] == str(path)
    path.write_bytes(original)
    result, payload = invoke(rec["resume"]["argv"], cwd=rec["resume"]["cwd"], env={**os.environ,"PATH":os.defpath})
    assert result.returncode == 0 and payload["result"]["valid"] is True


def test_original_input_stale_does_not_accept_new_hash(tmp_path):
    project = create(tmp_path / "project", 64, 64)
    config = read_json(project / "project.json")
    path = project / config["source_audio"]
    path.write_bytes(path.read_bytes() + b"changed")
    _, payload = invoke(recovery.cli_argv("validate", project))
    rec = payload["error"]["recovery"]
    assert payload["error"]["code"] == "STALE_INPUT"
    assert "元の音源" in payload["error"]["message"]
    assert rec["required_inputs"][0]["status"] == "stale"
    assert rec["required_inputs"][0]["evidence"]["expected_sha256"] == config["source_sha256"]
    assert read_json(project / "project.json") == config


def test_missing_image_keeps_legacy_message_and_specific_recovery_input(tmp_path):
    project = create(tmp_path / "project", 64, 64)
    asset = read_json(project / "assets.json")["assets"][0]
    path = project / asset["path"]
    path.unlink()
    result, payload = invoke(recovery.cli_argv("validate", project))
    assert result.returncode == 1
    assert payload["error"]["message"] == f"Missing image: {asset['path']}"
    item = payload["error"]["recovery"]["required_inputs"][0]
    assert item["id"] == asset["asset_id"]
    assert item["path"] == str(path) and item["status"] == "missing"


def test_ffmpeg_resolution_records_explicit_configuration(tmp_path, monkeypatch, capsys):
    from mv_pipeline import media
    configured = tmp_path / "missing ffmpeg"
    monkeypatch.setenv("ORPHEUS_FFMPEG", str(configured))
    monkeypatch.setitem(cli.GROUP_COMMANDS, "audio", lambda args: media.ffmpeg())
    assert cli.main(["--response-json", "audio", "end", "unused.wav"]) == 1
    payload = json.loads(capsys.readouterr().out)
    rec = payload["error"]["recovery"]
    assert payload["error"]["code"] == "DEPENDENCY_ERROR"
    assert rec["required_inputs"][0]["evidence"]["fallbacks"][0]["path"] == str(configured)
    assert rec["required_inputs"][0]["id"] == "ffmpeg"
    assert not validation_errors("mv-response", payload)


def test_fx_missing_extra_is_grounded_not_a_generic_error(monkeypatch, capsys):
    import builtins
    original = builtins.__import__
    def without_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ModuleNotFoundError("No module named 'cv2'", name="cv2")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", without_cv2)
    assert cli.main(["--response-json", "fx", "quick", "image.png", "out"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "DEPENDENCY_ERROR"
    rec = payload["error"]["recovery"]
    assert rec["required_inputs"][0]["evidence"]["module"] == "cv2"
    assert rec["next_actions"][0]["automatic"] is False
    assert rec["next_actions"][0]["requires"] == []
    assert not validation_errors("mv-response", payload)


def test_inspection_existing_settings_are_preserved(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "navy").save(image)
    out = tmp_path / "inspect"
    result, _ = invoke(recovery.cli_argv("inspect", "init", image, "--out", out))
    assert result.returncode == 0
    config = out / "inspect.json"
    raw = read_json(config)
    raw["thresholds"] = {"jump_min": 0.09}
    config.write_text(json.dumps(raw), encoding="utf-8")
    original = config.read_bytes()
    _, payload = invoke(recovery.cli_argv("inspect", "init", image, "--out", out))
    rec = payload["error"]["recovery"]
    assert payload["error"]["code"] == "OUTPUT_CONFLICT"
    assert rec["required_inputs"][0]["path"] == str(config)
    assert rec["resume"]["argv"] is None and config.read_bytes() == original
    assert all("--force" not in (action["argv"] or []) for action in rec["next_actions"])


def test_fx_quick_and_timeline_protect_outputs(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "navy").save(image)
    out = tmp_path / "quick"
    args = recovery.cli_argv("fx", "quick", image, out, "--seconds", "4", "--size", "64x64", "--fps", "1")
    result, _ = invoke(args)
    assert result.returncode == 0
    spec = out / "shot.json"
    raw = read_json(spec)
    raw["x_manual"] = "preserve"
    spec.write_text(json.dumps(raw), encoding="utf-8")
    original = spec.read_bytes()
    _, payload = invoke(args + ["--zoom", "1.1"])
    assert payload["error"]["code"] == "OUTPUT_CONFLICT"
    assert payload["error"]["recovery"]["resume"]["argv"] is None
    assert spec.read_bytes() == original
    timeline = out / "new-timeline.json"
    timeline.write_text('{"manual":true}', encoding="utf-8")
    result, payload = invoke(recovery.cli_argv("fx", "timeline", "new", spec,
                          "--starts", "0", "--duration", "4", "--out", timeline))
    assert result.returncode == 1 and payload["error"]["code"] == "OUTPUT_CONFLICT"
    assert read_json(timeline) == {"manual": True}


@pytest.mark.parametrize("environment", ["managed", "external", "environment_override", "project_override"])
def test_fx_install_action_targets_the_running_environment(tmp_path, environment):
    import site
    import venv

    from mv_pipeline.io import REPO
    interpreter = sys.executable
    if environment == "external":
        folder = tmp_path / "external-venv"
        venv.EnvBuilder(with_pip=False).create(folder)
        interpreter = str(folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    # Share the already-installed test dependencies while keeping an actual,
    # distinct sys.prefix. Simulate only the missing optional cv2 dependency.
    code = """import builtins
original = builtins.__import__
def without_cv2(name, *args, **kwargs):
    if name == 'cv2':
        raise ModuleNotFoundError("No module named 'cv2'", name='cv2')
    return original(name, *args, **kwargs)
builtins.__import__ = without_cv2
from mv_pipeline.cli import main
raise SystemExit(main(['--response-json', 'fx', 'quick', 'image.png', 'out']))
"""
    if environment in {"managed", "project_override"}:
        # The tests may run from a shared environment outside this checkout.
        code = f"import sys\nsys.prefix = {str(REPO / '.venv')!r}\n" + code
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), *site.getsitepackages()])}
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("UV_PROJECT", None)
    if environment == "environment_override":
        env["UV_PROJECT_ENVIRONMENT"] = str(tmp_path / "different-environment")
    if environment == "project_override":
        env["UV_PROJECT"] = str(tmp_path / "different-project")
    result, payload = invoke([interpreter, "-c", code], env=env)
    assert result.returncode == 1 and payload["error"]["code"] == "DEPENDENCY_ERROR"
    rec = payload["error"]["recovery"]
    evidence = rec["required_inputs"][0]["evidence"]
    assert evidence["interpreter"] == os.path.abspath(interpreter)
    action = rec["next_actions"][0]
    if environment == "external":
        assert evidence["environment"] == str(folder)
        assert action["argv"] is None
    elif environment == "environment_override":
        assert evidence["uv_project_environment"] == env["UV_PROJECT_ENVIRONMENT"]
        assert action["argv"] is None
    else:
        assert Path(evidence["environment"]).resolve() == (REPO / ".venv").resolve()
        assert action["cwd"] == str(REPO)
        assert action["argv"][1:] == ["sync", "--project", str(REPO), "--locked", "--extra", "fx", "--inexact"]
    assert action["requires"] == [] and action["automatic"] is False
