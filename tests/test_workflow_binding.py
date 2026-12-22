"""記録が「対象」に結び付かないとき、mv workflow が完了と言わないこと（docs/workflow.md「何と何を結び付けて確かめるか」）。

それぞれ、結び付けを見る前は complete になっていた組み合わせ。"""
import shutil
from pathlib import Path

import pytest

pytest.importorskip("cv2")

from test_dance_finish_frames import H, W, _frames, _spec, _write  # noqa: E402
from test_fx_shot_07 import cube  # noqa: E402
from test_workflow_chain import built, caption, prepare, sound, stage  # noqa: E402, F401
from test_workflow_fx import build as production  # noqa: E402

from mv_pipeline import cli, deliver, workflow, workflow_chain  # noqa: E402
from mv_pipeline.dance import finish_frames  # noqa: E402
from mv_pipeline.fx import draft, sequence_render  # noqa: E402
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256  # noqa: E402

pytest_plugins = ("test_fx_draft",)
LINE = {"layer": "band", "text": "ことば", "start": 0.5, "end": 1.5, "box": [0.1, 0.7, 0.8, 0.8], "overflow": False, "sung": True, "exclusive": False}


@pytest.fixture
def heard(built, tmp_path):  # noqa: F811
    """音源のある timeline を全尺で描いたもの。"""
    root = tmp_path / "work"
    root.mkdir()
    for name in ("source.mp4", "timeline.json"):
        shutil.copyfile(built[0] / name, root / name)
    sound(root / "song.wav", seconds=3)
    atomic_json(root / "timeline.json", {**read_json(root / "timeline.json"), "audio": {"path": "song.wav", "offset_s": 0.5}})
    run = sequence_render.render_run(root / "timeline.json", out=root / "runs", quiet=True)
    return root, run


def chain(root, out, records, **options):
    options.setdefault("lyrics", False)
    return workflow_chain.prepare(root / "timeline.json", "fx-segments", out, records, **options)


def test_records_of_another_timeline_do_not_finish_this_one(built, tmp_path):  # noqa: F811
    root, parts = built
    raw = read_json(root / "timeline.json")
    atomic_json(root / "never_drawn.json", {**raw, "duration_s": 1.0, "shots": [{**raw["shots"][1], "start": 0}]})
    records = [parts["join"], parts["overlay"], *parts["runs"]]
    for index, given in enumerate((root / "timeline.json", f"{root / 'timeline.json'}=前の版を使う")):
        result = workflow_chain.prepare(root / "never_drawn.json", "fx-segments", tmp_path / str(index), records, sources=[given], lyrics=False)
        report = workflow.check(result["plan"])
        assert "assets" in report["failed"] and not report["requirements_met"], report
        assert ("理由" if index == 0 else "対象に結び付く記録") in stage(report, "assets")["summary"]
        assert "coverage" in report["failed"] and "必要な 10" in stage(report, "coverage")["summary"]      # 長さは対象から


def test_another_timeline_in_the_middle_needs_a_reason_and_is_reported(built, tmp_path):  # noqa: F811
    root, parts = built
    atomic_json(root / "finer.json", {**read_json(root / "timeline.json"), "output": {"width": 64, "height": 48, "fps": 10, "crf": 20}})
    other = sequence_render.render_run(root / "finer.json", out=tmp_path / "other", start=0.5, duration=0.5, quiet=True)
    deliver.join([parts["runs"][0] / "timeline.mp4", other["video"], parts["runs"][2] / "timeline.mp4"], tmp_path / "mixed.mp4")
    records = [parts["runs"][0], parts["runs"][2], other["run_dir"], tmp_path / "mixed.deliver.json"]
    bare = prepare(root, parts, tmp_path / "bare", records, sources=[root / "finer.json"])
    assert bare["failed"] == ["assets"]
    told = prepare(root, parts, tmp_path / "told", records, sources=[f"{root / 'finer.json'}=中央だけ画質を上げた版"])
    report = workflow.check(told["plan"], out=tmp_path / "report")
    assert report["requirements_met"], report
    assert "中央だけ画質を上げた版" in stage(report, "assets")["summary"] and stage(report, "assets")["other_settings"][0]["reason"]
    assert "中央だけ画質を上げた版" in (tmp_path / "report/workflow_report.md").read_text(encoding="utf-8")
    with pytest.raises(PipelineError, match="どの記録の設定とも"):
        prepare(root, parts, tmp_path / "stray", records, sources=[f"{root / 'layers.json'}=x"])


def test_a_silent_master_of_a_timeline_with_sound_is_not_complete(heard, tmp_path):
    root, run = heard
    deliver.join([run["video"]], root / "silent.mp4")
    result = chain(root, tmp_path / "silent", [run["run_dir"], root / "silent.deliver.json"])
    assert result["missing"] == ["audio"] and not result["requirements_met"], result
    assert cli.main(["workflow", "omit", result["plan"], "audio", "--reason", "音は配信側で付ける"]) == 0
    report = workflow.check(result["plan"])
    assert report["overall"] == "complete_with_omissions" and report["omitted"] == ["audio"]


def test_the_sound_of_the_master_is_the_one_of_the_timeline(heard, tmp_path):
    root, run = heard
    deliver.join([run["video"]], root / "good.mp4", audio=root / "song.wav", audio_start=0.5)
    good = chain(root, tmp_path / "good", [run["run_dir"], root / "good.deliver.json"])
    report = workflow.check(good["plan"])
    assert report["requirements_met"] and "0.5 秒" in stage(report, "audio")["summary"], report
    deliver.join([run["video"]], root / "early.mp4", audio=root / "song.wav")
    assert chain(root, tmp_path / "early", [run["run_dir"], root / "early.deliver.json"])["failed"] == ["audio"]
    sound(root / "another.wav", seconds=4)
    deliver.join([run["video"]], root / "wrong.mp4", audio=root / "another.wav", audio_start=0.5)
    wrong = chain(root, tmp_path / "wrong", [run["run_dir"], root / "wrong.deliver.json"])
    assert wrong["failed"] == ["audio"]
    workflow.omit(wrong["plan"], "audio", "違う音のまま")                    # 食い違いは、省略では消えない
    assert workflow.check(wrong["plan"])["failed"] == ["audio"]


def test_a_part_starts_at_its_own_second_of_the_sound(heard, tmp_path):
    root, _ = heard
    part = sequence_render.render_run(root / "timeline.json", out=root / "part", start=1.0, duration=1.0, quiet=True)
    for name, start, failed in (("right", 1.5, []), ("shifted", 0.5, ["audio"])):
        deliver.join([part["video"]], root / f"{name}.mp4", audio=root / "song.wav", audio_start=start)
        result = chain(root, tmp_path / name, [part["run_dir"], root / f"{name}.deliver.json"], interval=(1.0, 1.0))
        assert result["failed"] == failed, result


def test_mixed_sound_and_a_colour_table_are_followed_to_their_files(heard, tmp_path):
    """timeline の JSON も絵も同じまま、混ぜた音の素材か LUT だけが替わる。"""
    root, _ = heard
    sound(root / "voice.wav", seconds=2)
    cube(root / "tone.cube", lambda c: c)
    raw = {key: value for key, value in read_json(root / "timeline.json").items() if key != "audio"}
    atomic_json(root / "timeline.json", {**raw, "schema_version": "fx-timeline/0.3", "look": {"color": [{"op": "lut", "path": "tone.cube"}]},
                                         "mix": {"tracks": [{"id": "voice", "path": "voice.wav"}]}})
    run = sequence_render.render_run(root / "timeline.json", out=root / "mixed", quiet=True)
    deliver.join([run["video"]], root / "mix.mp4", audio=Path(run["run_dir"]) / "mix.wav")
    result = chain(root, tmp_path / "mix", [run["run_dir"], root / "mix.deliver.json"])
    assert result["requirements_met"] and [row["key"] for row in result["unperformed_checks"]] == ["gate"], result
    kept = (root / "voice.wav").read_bytes()
    sound(root / "voice.wav", seconds=1)
    assert workflow.check(result["plan"])["failed"] == ["assets"]
    (root / "voice.wav").write_bytes(kept)
    cube(root / "tone.cube", lambda c: c[::-1])
    report = workflow.check(result["plan"])
    assert report["failed"] == ["assets"] and "LUT" in stage(report, "assets")["summary"], report


def test_audio_features_are_followed_to_their_file(heard, tmp_path):
    """features の指紋は、描いた道具の版が違う記録でも比べる。"""
    root, _ = heard
    cli.main(["audio", "features", str(root / "song.wav"), "--out", str(root / "power.json")])
    raw = read_json(root / "timeline.json")
    atomic_json(root / "timeline.json", {**raw, "features": {"path": "power.json"}})
    run = sequence_render.render_run(root / "timeline.json", out=root / "driven", quiet=True)
    deliver.join([run["video"]], root / "driven.mp4", audio=root / "song.wav", audio_start=0.5)
    manifest = Path(run["run_dir"]) / "manifest.json"
    data = read_json(manifest)
    data["engine"]["fingerprint"] = "0" * 64
    atomic_json(manifest, data)
    result = chain(root, tmp_path / "driven", [run["run_dir"], root / "driven.deliver.json"])
    assert result["requirements_met"] and [row["key"] for row in result["unperformed_checks"]] == ["gate"], result
    power = read_json(root / "power.json")
    power["features"]["bass"] = [0.0] * len(power["features"]["bass"])
    atomic_json(root / "power.json", power)
    report = workflow.check(result["plan"])
    assert report["failed"] == ["assets"] and "features" in stage(report, "assets")["summary"], report


def test_sound_drawn_into_the_run_is_listed_as_not_compared(heard, tmp_path):
    root, run = heard
    result = chain(root, tmp_path / "alone", [run["run_dir"]])
    report = workflow.check(result["plan"])
    assert report["requirements_met"] and "audio" in {row["key"] for row in report["unperformed_checks"]}, report


def test_lyrics_of_an_unrelated_time_table_do_not_pass(heard, tmp_path):
    """字を 1 つも描いていない動画に、手で書いた時刻表を渡す。"""
    root, run = heard
    deliver.join([run["video"]], root / "sung.mp4", audio=root / "song.wav", audio_start=0.5)
    atomic_json(root / "fake_timeline.json", {**read_json(run["timeline"]), "lyrics": [LINE]})
    atomic_json(root / "rows.json", [{"text": "ことば", "start": 0.5, "end": 1.4}])
    atomic_json(root / "gate.json", {"timeline": "fake_timeline.json", "video": "sung.mp4", "measured_lines": "rows.json",
                                     "confirmed": "rows.json", "tail": {}})
    result = chain(root, tmp_path / "plan", [run["run_dir"], root / "sung.deliver.json"], lyrics=True, gate_config=root / "gate.json")
    report = workflow.check(result["plan"])
    assert report["missing"] == ["lyrics"] and not report["requirements_met"], report
    assert "歌詞を重ねた記録" in stage(report, "lyrics")["summary"]


@pytest.fixture(scope="module")
def sung(tmp_path_factory):
    """背景・歌詞の連番・音までを作り、連番から時刻を測った一式。"""
    return production(tmp_path_factory.mktemp("sung") / "work", lyrics=True)


def evidence(root):
    data = read_json(root / "fx-evidence.json")
    return [data["timeline_run"], data["overlay_run"], root / "master.deliver.json"]


def test_lyrics_measured_from_the_overlaid_frames_pass(sung, tmp_path):
    result = chain(sung, tmp_path / "plan", evidence(sung), lyrics=True, gate_config=sung / "gate.json")
    report = workflow.check(result["plan"])
    assert report["requirements_met"] and stage(report, "lyrics")["status"] == "pass" and stage(report, "beats")["status"] == "pass", report
    assert "推定" in stage(report, "lyrics")["summary"]
    assert not workflow.check(result["plan"], strict=True)["requirements_met"]


@pytest.mark.parametrize("change, stage_name", [("no-measure", "lyrics"), ("other-shots", "verification"), ("beats", "verification")])
def test_a_gate_time_table_must_describe_this_video(sung, tmp_path, change, stage_name):
    times = read_json(sung / "gate-timeline.json")
    config = {**read_json(sung / "gate.json"), "video": str(sung / "master.mp4"), "confirmed": str(sung / "confirmed.json"),
              "measured_lines": str(sung / "measured-lines.json")}
    if change == "no-measure":
        times.pop("measured")
    elif change == "other-shots":
        times["clips"] = times["clips"][:1]
    else:
        atomic_json(tmp_path / "beats.json", {"beats": [0.1, 0.9], "downbeats": [0.1]})
        config["beats"] = "beats.json"
    atomic_json(tmp_path / "times.json", times)
    atomic_json(tmp_path / "gate.json", {**config, "timeline": "times.json"})
    report = workflow.check(chain(sung, tmp_path / "plan", evidence(sung), lyrics=True, gate_config=tmp_path / "gate.json")["plan"])
    assert not report["requirements_met"] and stage(report, stage_name)["status"] in ("pending", "fail"), report
    assert stage(report, "lyrics")["status"] != "pass"


def test_lyrics_laid_over_one_part_stay_pending(built, tmp_path):  # noqa: F811
    root, parts = built
    whole = sequence_render.render_run(root / "timeline.json", out=tmp_path / "whole", quiet=True)
    atomic_json(tmp_path / "times.json", {**read_json(whole["timeline"]), "lyrics": [LINE]})
    atomic_json(tmp_path / "rows.json", [{"text": "ことば", "start": 0.5, "end": 1.4}])
    atomic_json(tmp_path / "gate.json", {"timeline": "times.json", "video": str(root / "master.mp4"), "measured_lines": "rows.json",
                                         "confirmed": "rows.json", "tail": {}})
    report = workflow.check(prepare(root, parts, tmp_path / "plan", lyrics=True, gate_config=tmp_path / "gate.json")["plan"])
    assert report["missing"] == ["lyrics"] and "一部の区間" in stage(report, "lyrics")["summary"], report


def choreography(root):
    (root / "take").mkdir()
    (root / "mocap.csv").write_text("a", encoding="utf-8")
    (root / "take/motion.bvh").write_text("x", encoding="utf-8")
    atomic_json(root / "job.json", {"schema_version": "terpsichore-job/0.3", "inputs": {"reference": "mocap.csv"}})
    record = {"schema_version": "terpsichore-run/0.1", "frames": 30, "fps": [30, 1],
              "inputs": {"job": sha256(root / "job.json"), "reference": sha256(root / "mocap.csv")},
              "outputs": {"motion": {"file": "motion.bvh", "sha256": sha256(root / "take/motion.bvh")}}}
    atomic_json(root / "take/run.json", record)
    return record


def test_a_replaced_motion_capture_file_stops_the_choreography(tmp_path):
    record = choreography(tmp_path)
    result = workflow_chain.prepare(tmp_path / "job.json", "terpsichore", tmp_path / "plan", [tmp_path / "take"], lyrics=False)
    assert result["requirements_met"] and not result["unperformed_checks"], result
    (tmp_path / "mocap.csv").write_text("REPLACED", encoding="utf-8")
    report = workflow.check(result["plan"])
    assert report["failed"] == ["assets"] and "reference" in stage(report, "assets")["summary"]
    record["inputs"].pop("reference")                                     # 記録に無い入力は、一致と言わない
    atomic_json(tmp_path / "take/run.json", record)
    report = workflow.check(result["plan"])
    assert "照合していない入力" in stage(report, "assets")["summary"] and "reference" in stage(report, "assets")["summary"]
    assert [row["key"] for row in report["unperformed_checks"]] == ["input:reference"]
    assert not workflow.check(result["plan"], strict=True)["requirements_met"]


def test_replaced_3d_frames_stop_even_if_the_list_is_the_same(tmp_path):
    _frames(tmp_path, count=30)
    run = finish_frames.render_run(_spec(tmp_path), out=tmp_path / "runs", quiet=True)
    result = workflow_chain.prepare(tmp_path / "spec.json", "dance-frames", tmp_path / "plan", [run["run_dir"]], lyrics=False)
    assert result["requirements_met"], result
    import numpy as np
    _write(tmp_path / "frames/f0003.png", np.full((H, W, 3), 9, np.uint8))
    assert workflow.check(result["plan"])["failed"] == ["assets"]


def test_a_dance_with_sound_joined_without_it_is_not_complete(tmp_path):
    _frames(tmp_path, count=30)
    sound(tmp_path / "song.wav", seconds=3)
    run = finish_frames.render_run(_spec(tmp_path, audio={"path": "song.wav", "offset_s": 1.0}), out=tmp_path / "runs", quiet=True)
    for name, options, wanted in (("silent", {}, (["audio"], [])), ("late", {"audio": tmp_path / "song.wav", "audio_start": 2.0}, (["audio"], ["audio"])),
                                  ("right", {"audio": tmp_path / "song.wav", "audio_start": 1.0}, ([], []))):
        deliver.join([Path(run["run_dir"]) / "dance.mp4"], tmp_path / f"{name}.mp4", **options)
        records = [run["run_dir"], tmp_path / f"{name}.deliver.json"]
        result = workflow_chain.prepare(tmp_path / "spec.json", "dance-frames", tmp_path / name, records, lyrics=False)
        assert (result["missing"], result["failed"]) == wanted, result


def test_a_draft_of_another_folder_does_not_finish_this_one(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    draft.render(material, out, font=font)
    shutil.copytree(material, tmp_path / "next")
    cuts = read_json(tmp_path / "next/cuts.json")
    atomic_json(tmp_path / "next/cuts.json", {**cuts, "x_edit": 1})
    result = workflow_chain.prepare(tmp_path / "next", "fx-draft", tmp_path / "plan", [out], lyrics=False)
    assert "assets" in result["failed"] and not result["requirements_met"], result


def test_a_draft_joined_with_an_unknown_video_is_not_complete(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    draft.render(material, out, font=font)
    shutil.copyfile(out / "draft.mp4", tmp_path / "extra.mp4")
    with (tmp_path / "extra.mp4").open("ab") as stream:
        stream.write(b"\0\0\0\x08free")
    deliver.join([out / "draft.mp4", tmp_path / "extra.mp4"], tmp_path / "long.mp4", audio=sound(tmp_path / "long.wav", seconds=30))
    result = workflow_chain.prepare(material, "fx-draft", tmp_path / "plan", [out, tmp_path / "long.deliver.json"], lyrics=False)
    assert "coverage" in result["failed"] and not result["requirements_met"], result


def test_only_chained_purposes_have_a_sound_stage(tmp_path):
    atomic_json(tmp_path / "timeline.json", {})
    plan = workflow.create_plan(tmp_path / "timeline.json", "fx-timeline", lyrics=False)
    with pytest.raises(PipelineError, match="audio"):
        workflow.omit(plan["plan"], "audio", "x")
