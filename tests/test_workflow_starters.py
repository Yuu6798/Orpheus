"""カタログの starters。書いてある命令をそのまま動かし、書いてある出力が揃うこと。"""
import json
import shutil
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


def test_sheet_to_model_example_closes_the_gap(tmp_path):
    """読み違えた表から始めても、重ねて測って直すたびに設定画へ近づき、表だけから同じ物を作り直せる。"""
    pytest.importorskip("model3d")
    found = run_starter("workflow.sheet_to_model", tmp_path / "example")
    report = json.loads(found["cycles.json"].read_text(encoding="utf-8"))
    first, last = report["cycles"][0], report["cycles"][-1]
    for view in ("front", "left", "back"):
        assert last[view]["overlap"] > first[view]["overlap"] + 0.03, view
    for view in ("front", "back"):
        assert last[view]["max_percent"] < first[view]["max_percent"] / 2, view
    for mark in ("nose", "chin"):
        assert abs(first["face_forward"][mark]) > 40 and abs(last["face_forward"][mark]) < 15, mark
    assert report["rebuilt_the_same"] is True


def test_sheet_to_model_copy_keeps_the_body_when_the_face_cannot_be_read(tmp_path):
    """レシピのとおり、フォルダーを写して使える。横顔が読めない回でも、全身を測った結果と、読めない理由が残る。"""
    pytest.importorskip("model3d")
    mine = tmp_path / "mychar"
    shutil.copytree(REPO / "examples/sheet_to_model", mine, ignore=shutil.ignore_patterns("__pycache__"))
    with (mine / "sheet.py").open("a", encoding="utf-8") as file:
        file.write('\nIRIS = {"r": [250, 255], "b": [0, 5]}\n')                 # 設定画に無い瞳の色

    def python(*args):
        done = subprocess.run([sys.executable, *args], cwd=mine, capture_output=True, encoding="utf-8", errors="replace")
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout

    (mine / "table.json").write_text(python("-c", "import json, sheet; print(json.dumps(sheet.first_reading()))"), encoding="utf-8")
    python("cycle.py", "table.json", "work/cycle0")
    notes = json.loads((mine / "work/cycle0/notes.json").read_text(encoding="utf-8"))
    assert "瞳の色" in notes["face_not_read"] and set(notes["summary"]) == {"front", "left", "back"}
    assert {row["view"] for row in notes["fix"]} == {"front", "left", "back"}
    assert (mine / "work/cycle0/front_over.png").is_file() and not (mine / "work/cycle0/face_over.png").exists()


@pytest.mark.parametrize("identifier", ["workflow.lyric_mv_fx", "workflow.stills_lyric_shorts"])
def test_required_steps_are_what_the_completion_check_needs(identifier):
    """必須の印は、完了確認が見る証拠を作る工程と一致する。見る工程が無いものは任意にする。"""
    steps = {row["capability"]: row["required"] for row in BY_ID[identifier]["steps"]}
    needed = {"mv.workflow.plan", "mv.init", "mv.apply-edits", "mv.gate.lines", "mv.fx.timeline.render", "mv.export.remotion-props",
              "mv.gate.timeline", "mv.overlay", "mv.deliver.join", "mv.gate.check", "mv.workflow.check"}
    assert needed <= {name for name, required in steps.items() if required}
    assert not steps["mv.gate.flashes"] and not steps["mv.sheet"] and not steps["mv.fx.timeline.plan"]
