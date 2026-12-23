"""カタログの starters。書いてある命令をそのまま動かし、書いてある出力が揃うこと。"""
import json
import subprocess
import sys

import pytest

pytest.importorskip("cv2")

from mv_pipeline.io import REPO
from orpheus_catalog.capability_workflows import WORKFLOWS

BY_ID = {item["id"]: item for item in WORKFLOWS}
PROGRAMS = {"python": [], "mv": ["-m", "mv_pipeline.cli"], "model3d": ["-m", "model3d.cli"]}


def run_starter(identifier, project, name=None):
    starter = next(row for row in BY_ID[identifier]["starters"] if name in (None, row["id"]))
    for command in starter["commands"]:
        if command[:2] == ["uv", "sync"]:
            continue
        assert command[:3] == ["uv", "run", "--no-sync"]
        argv = [part.replace("PROJECT_DIR", str(project)) for part in command[3:]]
        done = subprocess.run([sys.executable, *PROGRAMS[argv[0]], *argv[1:]], cwd=REPO, capture_output=True, encoding="utf-8", errors="replace")
        assert done.returncode == 0, (argv, done.stderr[-2000:])
    found = {}
    for pattern in starter["expected_outputs"]:
        matches = list(project.glob(pattern.removeprefix("PROJECT_DIR/").replace("<run_id>", "*")))
        assert matches and matches[0].stat().st_size, pattern
        found[matches[0].name] = matches[0]
    return found


def test_every_workflow_has_an_example_that_exists():
    for item in WORKFLOWS:
        assert item["starters"], item["id"]
        for starter in item["starters"]:
            assert starter["limitations"] and (REPO / starter["docs"]).is_file()
            files = [part for command in starter["commands"] for part in command if part.startswith("examples/")]
            assert all((REPO / part).exists() for part in files), files


@pytest.mark.parametrize("identifier", ["workflow.shorts_from_timeline", "workflow.delivery"])
def test_segment_examples_reach_a_checked_master(identifier, tmp_path):
    found = run_starter(identifier, tmp_path / "example")
    report = json.loads((tmp_path / "example/check/report/workflow_report.json").read_text(encoding="utf-8"))
    assert report["overall"] == "complete" and report["accepted"] is False and report["unperformed"] == "some"
    chain = json.loads((tmp_path / "example/check/workflow-chain.json").read_text(encoding="utf-8"))
    if identifier.endswith("delivery"):                                   # 区間の例は、朗読の例（直した章だけの描き直し）を中で通す
        assert len(chain["kept"]) == 2 and "review.mp4" in found
    else:
        assert chain["interval"] == {"start_s": 3, "duration_s": 2}


def test_narration_uses_the_same_route_as_delivery():
    assert BY_ID["workflow.longform_narration"]["starters"][0]["commands"][1][3:6] == ["python", "examples/segments/run.py", "narration"]


def test_external_renderer_example(tmp_path):
    found = run_starter("workflow.external_renderer", tmp_path / "example")
    assert json.loads(found["manifest.json"].read_text(encoding="utf-8"))["technical_pass"] is True


def test_gpu_job_example_runs_on_this_machine_only(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_JOB_LEDGER", str(tmp_path / "ledger.sqlite3"))
    found = run_starter("workflow.character_3d", tmp_path / "example", "starter.gpu_job_local")
    assert json.loads(found["receipt.json"].read_text(encoding="utf-8"))["schema_version"] == "gpu-job-receipt/0.1"
    assert list((tmp_path / "example/example-out/outputs").rglob("*.png"))


def test_eye_example_needs_no_blender(tmp_path):
    pytest.importorskip("model3d")
    found = run_starter("workflow.eye_rebuild", tmp_path / "example")
    eyes = json.loads(found["eyes.json"].read_text(encoding="utf-8"))["eyes"]
    assert {side: eyes[side]["fan_tris"] for side in ("L", "R")} == {"L": 16, "R": 16}


@pytest.mark.parametrize("identifier", ["workflow.lyric_mv_fx", "workflow.stills_lyric_shorts"])
def test_required_steps_are_what_the_completion_check_needs(identifier):
    """必須の印は、完了確認が見る証拠を作る工程と一致する。見る工程が無いものは任意にする。"""
    steps = {row["capability"]: row["required"] for row in BY_ID[identifier]["steps"]}
    needed = {"mv.workflow.plan", "mv.init", "mv.apply-edits", "mv.gate.lines", "mv.fx.timeline.render", "mv.export.remotion-props",
              "mv.gate.timeline", "mv.overlay", "mv.deliver.join", "mv.gate.check", "mv.workflow.check"}
    assert needed <= {name for name, required in steps.items() if required}
    assert not steps["mv.gate.flashes"] and not steps["mv.sheet"] and not steps["mv.fx.timeline.plan"]
