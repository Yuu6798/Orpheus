"""記録の並びで確かめる用途（mv workflow）。小さな実描画を並べ、次に 1 か所ずつ壊して止まることを確かめる。"""
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from mv_pipeline import cli, deliver, encode, workflow, workflow_chain
from mv_pipeline.dance import finish_frames
from mv_pipeline.fx import overlay, sequence_render
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256

FPS, SIZE = 10, (64, 48)


def sound(path, seconds=2):
    rate = 48000
    signal = (0.3 * np.sin(np.arange(seconds * rate) / rate * 2764) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(signal.tobytes())
    return path


def caption(folder, count, first=0):
    folder.mkdir()
    for index in range(count):
        rgba = np.zeros((SIZE[1], SIZE[0], 4), dtype=np.uint8)
        rgba[32:38, 8:50] = 255
        Image.fromarray(rgba).save(folder / f"frame_{first + index:04d}.png")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """2 秒の timeline を 3 つに分けて描き、中央に飾りのある字を重ねてつなぐ。"""
    root = tmp_path_factory.mktemp("chain") / "work"
    root.mkdir()
    encode.write_video(root / "source.mp4", (np.full((SIZE[1], SIZE[0], 3), 30 + k, np.uint8) for k in range(20)), SIZE, FPS, 23, 20)
    atomic_json(root / "timeline.json", {
        "schema_version": "fx-timeline/0.2", "output": {"width": SIZE[0], "height": SIZE[1], "fps": FPS}, "duration_s": 2.0,
        "shots": [{"video": {"path": "source.mp4"}, "start": 0}, {"video": {"path": "source.mp4"}, "start": 1}]})
    runs = [sequence_render.render_run(root / "timeline.json", out=root / f"runs{i}", start=start, duration=length, quiet=True)
            for i, (start, length) in enumerate([(0.0, 0.5), (0.5, 0.5), (1.0, 1.0)])]
    caption(root / "words", 5, first=5)
    atomic_json(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1", "layers": [
        {"path": "words", "first_frame": 5, "style": {"glow": {"color": [255, 220, 180], "sigma_px": 6}}}]})
    words = overlay.run_overlay(runs[1]["video"], [], layers_file=root / "layers.json", out=root / "overlays", quiet=True)
    deliver.join([runs[0]["video"], words["output"], runs[2]["video"]], root / "master.mp4", audio=sound(root / "song.wav"))
    return root, {"runs": [Path(run["run_dir"]) for run in runs], "overlay": Path(words["run_dir"]), "join": root / "master.deliver.json"}


def prepare(root, parts, out, records=None, **options):
    records = records if records is not None else [parts["join"], parts["overlay"], *parts["runs"]]
    options.setdefault("lyrics", False)
    return workflow_chain.prepare(root / "timeline.json", "fx-segments", out, records, **options)


def stage(report, name):
    return next(row for row in report["stages"] if row["id"] == name)


def test_segments_overlay_and_join_are_complete_and_say_what_was_not_checked(built, tmp_path, capsys):
    root, parts = built
    result = prepare(root, parts, tmp_path / "plan")
    assert result["requirements_met"] and result["status"] == "prepared", result
    chain = read_json(tmp_path / "plan/workflow-chain.json")
    assert [Path(row["record"]).parent.parent.name for row in chain["steps"]][-1] != "overlays"        # 上流が先、つなぎが最後
    report = workflow.check(tmp_path / "plan/workflow.json")
    assert report["overall"] == "complete" and "20 コマ" in stage(report, "coverage")["summary"]
    assert report["unperformed"] == "some" and [row["key"] for row in report["unperformed_checks"]] == ["audio", "gate"]
    assert "gate_status" not in stage(report, "verification")
    assert cli.main(["workflow", "check", str(tmp_path / "plan/workflow.json"), "--brief"]) == 0
    assert "見ていない検査 2 件" in capsys.readouterr().out
    assert cli.main(["workflow", "check", str(tmp_path / "plan/workflow.json"), "--brief", "--strict"]) == 1
    assert "--strict のため未完了" in capsys.readouterr().out


def test_gate_runs_on_the_joined_master(built, tmp_path):
    root, parts = built
    whole = sequence_render.render_run(root / "timeline.json", out=tmp_path / "whole", quiet=True)
    atomic_json(tmp_path / "gate.json", {"timeline": whole["timeline"], "video": str(root / "master.mp4"), "tail": {}})
    result = prepare(root, parts, tmp_path / "plan", gate_config=tmp_path / "gate.json")
    report = workflow.check(result["plan"], out=tmp_path / "report")
    assert "gate を再実行" in stage(report, "verification")["summary"] and (tmp_path / "report/gate_report").is_dir()
    assert {"beats", "jitter"} <= {row["key"] for row in report["unperformed_checks"]}
    assert stage(report, "verification")["gate_status"] == "pass_with_skips"
    assert "見ていない検査" in (tmp_path / "report/workflow_report.md").read_text(encoding="utf-8")
    atomic_json(tmp_path / "other.json", {"timeline": whole["timeline"], "video": whole["video"], "tail": {}})
    wrong = workflow.check(result["plan"], gate_config=tmp_path / "other.json")
    assert wrong["failed"] == ["verification"] and "最終動画を指定" in stage(wrong, "verification")["summary"]


def test_one_segment_can_be_the_whole_work_only_when_declared(built, tmp_path):
    root, parts = built
    alone = prepare(root, parts, tmp_path / "all", [parts["runs"][0]])
    assert alone["failed"] == ["coverage"]
    part = prepare(root, parts, tmp_path / "part", [parts["runs"][0]], interval=(0, 0.5))
    assert part["requirements_met"], part
    late = prepare(root, parts, tmp_path / "late", [parts["runs"][1]], interval=(0, 0.5))
    assert late["failed"] == ["coverage"]


def test_reused_neighbour_needs_a_reason(built, tmp_path):
    root, parts = built
    records = [parts["join"], parts["overlay"], *parts["runs"][:2]]
    missing = prepare(root, parts, tmp_path / "missing", records)
    assert missing["failed"] == ["coverage"]
    kept = parts["runs"][2] / "timeline.mp4"
    fine = prepare(root, parts, tmp_path / "kept", records, kept=[f"{kept}=前の版と同じ区間"])
    assert fine["requirements_met"], fine
    with pytest.raises(PipelineError, match="使い回す理由"):
        prepare(root, parts, tmp_path / "blank", records, kept=[f"{kept}="])


@pytest.mark.parametrize("damage, failed", [
    ("video", "render"), ("material", "assets"), ("timeline", "assets"), ("order", "coverage"), ("unused", "render"), ("audio", "assets")])
def test_damaged_or_mixed_records_stop(built, tmp_path, damage, failed):
    source, parts = built
    root = tmp_path / "work"
    shutil.copytree(source, root)
    for path in root.rglob("*.json"):
        path.write_text(path.read_text(encoding="utf-8").replace(json.dumps(str(source))[1:-1], json.dumps(str(root))[1:-1]), encoding="utf-8")
    moved = {key: root / value.relative_to(source) for key, value in parts.items() if key != "runs"}
    parts = {**moved, "runs": [root / item.relative_to(source) for item in parts["runs"]]}
    records = [parts["join"], parts["overlay"], *parts["runs"]]
    if damage == "video":
        (parts["runs"][0] / "timeline.mp4").write_bytes(b"changed")
    elif damage == "material":
        with (root / "source.mp4").open("ab") as stream:
            stream.write(b"\0")
    elif damage == "timeline":
        atomic_json(root / "timeline.json", {**read_json(root / "timeline.json"), "duration_s": 1.9})
    elif damage == "order":
        videos = [parts["runs"][2] / "timeline.mp4", moved["overlay"] / "overlay.mp4", parts["runs"][0] / "timeline.mp4"]
        deliver.join(videos, root / "swapped.mp4", audio=root / "song.wav")
        records[0] = root / "swapped.deliver.json"
    elif damage == "unused":
        extra = sequence_render.render_run(root / "timeline.json", out=root / "extra", start=0.0, duration=0.3, quiet=True)
        records.append(Path(extra["run_dir"]))
    elif damage == "audio":
        sound(root / "song.wav", seconds=3)
    result = prepare(root, parts, tmp_path / "plan", records)
    assert failed in result["failed"] and not result["requirements_met"], result


def test_records_of_another_kind_are_refused_with_a_reason(built, tmp_path):
    root, parts = built
    atomic_json(tmp_path / "manifest.json", {"schema_version": "fx-run/0.1", "kind": "legacy"})
    with pytest.raises(PipelineError, match="旧来の経路"):
        prepare(root, parts, tmp_path / "legacy", [tmp_path / "manifest.json"])
    atomic_json(tmp_path / "x.json", {"schema_version": "fx-shot/0.6"})
    with pytest.raises(PipelineError, match="読める記録"):
        prepare(root, parts, tmp_path / "shot", [tmp_path / "x.json"])
    result = workflow_chain.prepare(root / "timeline.json", "dance-frames", tmp_path / "dance", parts["runs"][:1], lyrics=False)
    assert result["failed"] == ["inputs"]
    row = stage(workflow.check(result["plan"]), "inputs")
    assert "dance-frames では timeline の記録を扱いません" in row["summary"]
    with pytest.raises(PipelineError, match="--chain"):
        workflow.check(result["plan"], run_dir=parts["runs"][0])


def test_lyrics_stay_unconfirmed_without_a_gate(built, tmp_path):
    root, parts = built
    result = prepare(root, parts, tmp_path / "plan", lyrics=True)
    assert result["missing"] == ["lyrics"] and not result["failed"]
    workflow.omit(result["plan"], "lyrics", "字は飾りだけ")
    assert workflow.check(result["plan"])["overall"] == "complete_with_omissions"


def test_finished_3d_frames_then_audio(tmp_path):
    from test_dance_finish_frames import _frames, _spec
    _frames(tmp_path, count=30)
    spec = _spec(tmp_path)
    run = finish_frames.render_run(spec, out=tmp_path / "runs", quiet=True)
    video = Path(run["run_dir"]) / "dance.mp4"
    deliver.join([video], tmp_path / "master.mp4", audio=sound(tmp_path / "song.wav"))
    records = [run["run_dir"], tmp_path / "master.deliver.json"]
    result = workflow_chain.prepare(spec, "dance-frames", tmp_path / "plan", records, lyrics=False)
    assert result["requirements_met"], result
    listing = read_json(tmp_path / "frames.json")
    atomic_json(tmp_path / "frames.json", {**listing, "fps": 24})
    report = workflow.check(result["plan"])
    assert report["failed"] == ["assets"] and "素材 frames" in stage(report, "assets")["summary"]


def test_a_waiting_3d_run_is_not_complete(tmp_path):
    atomic_json(tmp_path / "recipe.json", {"name": "x"})
    (tmp_path / "run").mkdir()
    (tmp_path / "run/mesh.json").write_text("{}", encoding="utf-8")
    step = {"id": "check", "operation": "check.mesh", "status": "needs_review", "unresolved": ["向きを見る"], "inputs": {},
            "artifacts": {"mesh": {"path": "mesh.json", "sha256": sha256(tmp_path / "run/mesh.json")}}}
    record = {"schema_version": "model3d-run/0.1", "status": "needs_review", "warnings": [], "inputs": {}, "steps": [step],
              "recipe": {"path": str(tmp_path / "recipe.json"), "sha256": sha256(tmp_path / "recipe.json"), "name": "x"}}
    atomic_json(tmp_path / "run/run_record.json", record)
    result = workflow_chain.prepare(tmp_path / "recipe.json", "model3d", tmp_path / "plan", [tmp_path / "run"], lyrics=False)
    assert result["missing"] == ["render"] and not result["failed"], result
    atomic_json(tmp_path / "run/run_record.json", {**record, "status": "succeeded"})
    assert workflow.check(result["plan"])["requirements_met"]
    atomic_json(tmp_path / "recipe.json", {"name": "y"})
    assert workflow.check(result["plan"])["failed"] == ["assets"]


def test_a_copied_recipe_is_checked_against_its_own_inputs(tmp_path):
    """工程表を別のフォルダーへ写すと、指紋は同じでも、相対パスの入力は別のファイルになる。"""
    fixed = tmp_path / "shared.json"
    fixed.write_text("{}", encoding="utf-8")
    recipe = {"name": "x", "inputs": {"body": {"path": "body.json"}, "shared": {"path": str(fixed)}}}
    for folder, body in (("old", "1"), ("new", "2")):
        atomic_json(tmp_path / folder / "recipe.json", recipe)
        (tmp_path / folder / "body.json").write_text(body, encoding="utf-8")
    run = tmp_path / "old/run"
    run.mkdir()
    (run / "mesh.json").write_text("{}", encoding="utf-8")
    inputs = {"body": {"path": str(tmp_path / "old/body.json"), "sha256": sha256(tmp_path / "old/body.json")},
              "shared": {"path": str(fixed), "sha256": sha256(fixed)}}
    step = {"id": "check", "operation": "check.mesh", "status": "succeeded", "unresolved": [], "inputs": {},
            "artifacts": {"mesh": {"path": "mesh.json", "sha256": sha256(run / "mesh.json")}}}
    record = {"schema_version": "model3d-run/0.1", "status": "succeeded", "warnings": [], "inputs": inputs, "steps": [step],
              "recipe": {"path": str(tmp_path / "old/recipe.json"), "sha256": sha256(tmp_path / "old/recipe.json"), "name": "x"}}
    atomic_json(run / "run_record.json", record)

    def prepare(folder, plan):
        return workflow_chain.prepare(tmp_path / folder / "recipe.json", "model3d", tmp_path / plan, [run], lyrics=False)

    assert prepare("old", "a")["requirements_met"]
    other = prepare("new", "b")
    assert other["failed"] == ["assets"] and "入力 body" in stage(workflow.check(other["plan"]), "assets")["summary"], other
    (tmp_path / "new/body.json").write_text("1", encoding="utf-8")      # 中身が同じなら、場所が違ってもよい
    assert workflow.check(other["plan"])["requirements_met"]


def test_the_preset_and_the_role_map_of_a_3d_run_are_checked(tmp_path):
    """面の選び方や値を決める preset・対応表が、実行の後で変わっていないか。--preset で差し替えた実行は、工程表と結び付かないと伝える。"""
    recipe = {"name": "x", "preset": "preset.json", "semantic_map": "map.json"}
    atomic_json(tmp_path / "recipe.json", recipe)
    for name in ("preset", "map", "other"):
        (tmp_path / f"{name}.json").write_text(f'"{name}"', encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    (run / "mesh.json").write_text("{}", encoding="utf-8")
    step = {"id": "check", "operation": "check.mesh", "status": "succeeded", "unresolved": [], "inputs": {},
            "artifacts": {"mesh": {"path": "mesh.json", "sha256": sha256(run / "mesh.json")}}}
    used = {key: {"path": str(tmp_path / f"{name}.json"), "sha256": sha256(tmp_path / f"{name}.json")}
            for key, name in (("preset", "preset"), ("semantic_map", "map"), ("other", "other"))}
    record = {"schema_version": "model3d-run/0.1", "status": "succeeded", "warnings": [], "inputs": {}, "steps": [step],
              "preset": used["preset"], "semantic_map": used["semantic_map"],
              "recipe": {"path": str(tmp_path / "recipe.json"), "sha256": sha256(tmp_path / "recipe.json"), "name": "x"}}
    atomic_json(run / "run_record.json", record)
    plan = workflow_chain.prepare(tmp_path / "recipe.json", "model3d", tmp_path / "plan", [run], lyrics=False)
    assert plan["requirements_met"], plan
    whole = json.dumps(workflow.check(plan["plan"]), ensure_ascii=False)
    assert "input:preset" not in whole and "input:semantic_map" not in whole
    for name, word in (("preset", "preset"), ("map", "対応表")):
        before = (tmp_path / f"{name}.json").read_bytes()
        (tmp_path / f"{name}.json").write_text("1", encoding="utf-8")
        report = workflow.check(plan["plan"])
        assert report["failed"] == ["assets"] and word in stage(report, "assets")["summary"], report
        (tmp_path / f"{name}.json").write_bytes(before)
    for changed in ({**record, "preset": used["other"]}, {key: value for key, value in record.items() if key != "preset"}):
        atomic_json(run / "run_record.json", changed)
        again = workflow_chain.prepare(tmp_path / "recipe.json", "model3d", tmp_path / f"plan{len(changed)}", [run], lyrics=False)
        assert "input:preset" in json.dumps(workflow.check(again["plan"]), ensure_ascii=False), again


def test_a_choreography_run_is_bound_to_its_job(tmp_path):
    atomic_json(tmp_path / "job.json", {"schema_version": "terpsichore-job/0.3"})
    folder = tmp_path / "take"
    folder.mkdir()
    (folder / "motion.bvh").write_text("HIERARCHY", encoding="utf-8")
    atomic_json(folder / "run.json", {"schema_version": "terpsichore-run/0.1", "inputs": {"job": sha256(tmp_path / "job.json")}, "frames": 30,
                                      "fps": [30, 1], "outputs": {"motion": {"file": "motion.bvh", "sha256": sha256(folder / "motion.bvh")}}})
    result = workflow_chain.prepare(tmp_path / "job.json", "terpsichore", tmp_path / "plan", [folder], lyrics=False)
    assert result["requirements_met"], result
    (folder / "motion.bvh").write_text("changed", encoding="utf-8")
    assert workflow.check(result["plan"])["failed"] == ["render"]


def test_the_chain_file_is_checked_by_its_schema(built, tmp_path):
    root, parts = built
    result = prepare(root, parts, tmp_path / "plan")
    path = Path(result["chain"])
    good = read_json(path)
    for patch in ({"steps": []}, {"steps": [{"run": "x"}]}, {"interval": {"start_s": 0}}, {"kept": [{"path": "a", "reason": " "}]}, {"stpes": 1},
                  {"schema_version": "orpheus-workflow-chain/9"}):
        atomic_json(path, {**good, **patch})
        assert workflow.check(result["plan"])["failed"] == ["inputs"], patch
    with pytest.raises(PipelineError, match="新しい --out"):
        prepare(root, parts, tmp_path / "plan")


def test_command_line_rejects_options_of_the_other_route(tmp_path, capsys):
    (tmp_path / "t.json").write_text("{}", encoding="utf-8")
    base = ["workflow", "prepare", str(tmp_path / "t.json"), "--out", str(tmp_path / "o")]
    assert cli.main([*base, "--record", "x"]) != 0
    assert "--purpose と一緒に" in capsys.readouterr().err
    assert cli.main([*base, "--purpose", "model3d", "--record", "x", "--faces", "f.json"]) != 0
    assert "--faces" in capsys.readouterr().err
