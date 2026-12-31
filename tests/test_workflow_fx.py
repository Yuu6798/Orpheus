"""Real tiny renders, then damaged or mismatched evidence. No artwork is accepted."""
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mv_pipeline import deliver, encode, workflow
from mv_pipeline.fx import overlay, sequence_render
from mv_pipeline.fx import timeline as timing
from mv_pipeline.gate import frames_timeline
from mv_pipeline.io import atomic_json, read_json, sha256


def build(root, *, beats=True, lyrics=False, invisible=False, fps=10, title=False, still=False, inspection="optional", split_on_gaps=False):
    pytest.importorskip("cv2")
    root.mkdir()
    audio = root / "song.wav"
    rate = 48000
    t = np.arange(2 * rate) / rate
    signal = (0.3 * np.sin(2 * np.pi * 440 * t) * (t < 1.5) * 32767).astype("<i2")
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(signal.tobytes())
    video = root / "source.mp4"
    count = timing.frame_count(2, fps)
    encode.write_video(video, (np.full((48, 64, 3), 30 + k, dtype=np.uint8) for k in range(count)), (64, 48), fps, 23, count)
    timeline_path = root / "timeline.json"
    spec = {"schema_version": "fx-timeline/0.2", "output": {"width": 64, "height": 48, "fps": fps}, "duration_s": 2.0,
            "shots": [{"video": {"path": "source.mp4"}, "start": 0}, {"video": {"path": "source.mp4"}, "start": 1}]}
    if still:
        Image.new("RGB", (64, 48), (30, 40, 50)).save(root / "source.png")
        atomic_json(root / "shot.json", {"schema_version": "fx-shot/0.1", "output": {"width": 64, "height": 48, "fps": fps},
                                       "duration_s": 2.0, "assets": {"base": "source.png"}})
        spec["shots"] = [{"spec": "shot.json", "start": 0}, {"spec": "shot.json", "start": 1}]
    if beats:
        spec["beats"] = {"bpm": 120, "count": 8}
    atomic_json(timeline_path, spec)
    rendered = sequence_render.render_run(timeline_path, out=root / "runs", quiet=True)
    gate_timeline = read_json(rendered["timeline"])
    evidence = {"schema_version": "orpheus-fx-evidence/0.1", "audio": "song.wav",
                "timeline_run": rendered["run_dir"], "gate_config": "gate.json"}
    config = {"timeline": "gate-timeline.json", "video": "master.mp4", "tail": {}}
    final_video = Path(rendered["video"])
    if lyrics:
        frames = root / "captions"
        frames.mkdir()
        for index in range(count):
            rgba = np.zeros((48, 64, 4), dtype=np.uint8)
            if (2 <= index < 10 or (split_on_gaps and 12 <= index < 18)) and not invisible:
                rgba[32:38, 8:50] = [255, 255, 255, 255]
            Image.fromarray(rgba).save(frames / f"frame_{index:04d}.png")
        atomic_json(root / "props.json", {"schema_version": "remotion-props/0.1", "fps": fps, "width": 64, "height": 48,
                    "duration_frames": count, "lines": [{"id": "line-1", "text": "fixture", "display": "fixture", "sung": True,
                    "start_frame": 2, "end_frame": 10}], "beats": {"frames": [], "downbeat_frames": []}})
        sequence_args = [f"{frames}:line-1"]
        layers = [{"path": "captions", "first_frame": 0}]
        confirmed = [{"text": "fixture", "start": 2 / fps}]
        if title:
            title_frames = root / "title-captions"
            title_frames.mkdir()
            for index in range(count):
                rgba = np.zeros((48, 64, 4), dtype=np.uint8)
                if 12 <= index < 18:
                    rgba[32:38, 8:50] = [255, 255, 255, 255]
                Image.fromarray(rgba).save(title_frames / f"frame_{index:04d}.png")
            props = read_json(root / "props.json")
            props["lines"].append({"id": "title", "text": "TITLE", "display": "TITLE", "sung": False,
                                   "start_frame": 12, "end_frame": 18})
            atomic_json(root / "props.json", props)
            sequence_args.append(f"{title_frames}:title")
            layers.append({"path": "title-captions", "first_frame": 0})
            confirmed.append({"text": "TITLE", "start": 12 / fps})
        if split_on_gaps:
            props = read_json(root / "props.json")
            props["lines"].append({**props["lines"][0], "id": "line-2", "start_frame": 12, "end_frame": 18})
            atomic_json(root / "props.json", props)
            confirmed.append({"text": "fixture", "start": 12 / fps})
            sequence_args = [str(frames)]
        measured, _ = frames_timeline.build(sequence_args, root / "props.json", "band", split_on_gaps=split_on_gaps)
        if invisible:
            measured["measured"]["unseen_lines"] = []  # A forged summary must not override the actual pixels.
        measured.update({key: value for key, value in gate_timeline.items() if key not in {"lyrics", "lyric_fade", "ui_regions"}})
        gate_timeline = measured
        atomic_json(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1", "layers": layers})
        combined = overlay.run_overlay(final_video, [], layers_file=root / "layers.json", out=root / "overlays", quiet=True)
        evidence["overlay_run"] = combined["run_dir"]
        final_video = Path(combined["output"])
        atomic_json(root / "confirmed.json", confirmed)
        sung = confirmed if split_on_gaps else confirmed[:1]
        atomic_json(root / "measured-lines.json", [{**row, "method": "estimate"} for row in sung])
        config.update(confirmed="confirmed.json", measured_lines="measured-lines.json")
    deliver.join([final_video], root / "master.mp4", audio=audio)
    evidence["deliver"] = "master.deliver.json"
    atomic_json(root / "gate-timeline.json", gate_timeline)
    atomic_json(root / "gate.json", config)
    atomic_json(root / "fx-evidence.json", evidence)
    workflow.create_plan(timeline_path, "fx-timeline", lyrics=lyrics, inspection=inspection)
    return root


@pytest.fixture(scope="module")
def productions(tmp_path_factory):
    parent = tmp_path_factory.mktemp("fx-evidence-fixtures")
    return {"plain": build(parent / "plain"), "lyrics": build(parent / "lyrics", lyrics=True),
            "no-beats": build(parent / "no-beats", beats=False)}


@pytest.fixture
def production(tmp_path, productions, request):
    source = productions[getattr(request, "param", "plain")]
    root = tmp_path / "production"
    shutil.copytree(source, root)
    def relocate(value):
        if isinstance(value, str) and value.startswith(str(source)):
            return str(root) + value[len(str(source)):]
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relocate(item) for item in value]
        return value
    for path in root.rglob("*.json"):
        old = read_json(path)
        new = relocate(old)
        if old != new:
            atomic_json(path, new)
    return root


def check(root):
    return workflow.check(root / "workflow.json")


@pytest.mark.parametrize("production", ["plain", "lyrics"], indirect=True)
def test_complete_production_is_never_artwork_acceptance(production):
    report = check(production)
    assert report["overall"] == "complete", report
    assert report["accepted"] is False
    verification = next(row for row in report["stages"] if row["id"] == "verification")
    assert verification["gate_status"] == report["gate"]["overall"] == "pass_with_skips"
    if read_json(production / "workflow.json")["lyrics"]:
        assert next(row for row in report["gate"]["checks"] if row["check"] == "歌詞の時刻")["status"] == "skip"


@pytest.mark.parametrize("key", ["timeline_run", "deliver", "gate_config"])
def test_missing_stage_is_incomplete(production, key):
    path = production / "fx-evidence.json"
    evidence = read_json(path)
    evidence.pop(key)
    atomic_json(path, evidence)
    assert check(production)["overall"] == "incomplete"


@pytest.mark.parametrize("file", ["source.mp4", "song.wav", "master.mp4"])
def test_replaced_media_cannot_complete(production, file):
    with (production / file).open("ab") as stream:
        stream.write(b"changed bytes")
    assert check(production)["overall"] == "failed"


def test_scaled_or_partial_run_is_not_final(production):
    run = Path(read_json(production / "fx-evidence.json")["timeline_run"])
    path = run / "manifest.json"
    manifest = read_json(path)
    manifest["output"]["scale"] = 0.5
    atomic_json(path, manifest)
    assert check(production)["overall"] == "failed"
    manifest["output"]["scale"] = 1.0
    manifest["interval"]["duration"] = 1.0
    atomic_json(path, manifest)
    assert check(production)["overall"] == "failed"


def test_gate_on_another_video_or_without_tail_does_not_complete(production):
    path = production / "gate.json"
    config = read_json(path)
    config["video"] = "source.mp4"
    atomic_json(path, config)
    wrong_video = check(production)
    assert wrong_video["overall"] == "failed"
    assert "納品用の最終動画" in next(row for row in wrong_video["stages"] if row["id"] == "verification")["summary"]
    config["video"] = "master.mp4"
    config.pop("tail")
    atomic_json(path, config)
    no_tail = check(production)
    assert no_tail["overall"] == "failed"
    assert "終端検査 tail" in next(row for row in no_tail["stages"] if row["id"] == "verification")["summary"]


def test_changed_gate_timeline_cannot_be_excused_by_omitting_beats(production):
    path = production / "gate-timeline.json"
    record = read_json(path)
    record["seams"] = []
    atomic_json(path, record)
    workflow.omit(production / "workflow.json", "beats", "free timing")
    assert check(production)["overall"] == "failed"


@pytest.mark.parametrize("production", ["no-beats"], indirect=True)
def test_beats_omission_requires_a_reason_and_remains_visible(production):
    assert check(production)["overall"] == "incomplete"
    workflow.omit(production / "workflow.json", "beats", "This fixture intentionally has no beat grid")
    report = check(production)
    assert report["overall"] == "complete_with_omissions"
    assert report["omitted"] == ["beats"]


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_missing_caption_and_unconfirmed_line_cannot_complete(production):
    path = production / "confirmed.json"
    atomic_json(path, [])
    assert check(production)["overall"] == "failed"
    atomic_json(path, [{"text": "fixture", "start": 0.2}])
    (production / "captions/frame_0005.png").unlink()
    assert check(production)["overall"] == "failed"


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_forged_lyric_timing_is_rebuilt_from_the_actual_frames(production):
    path = production / "gate-timeline.json"
    record = read_json(path)
    record["lyrics"][0]["start"] = 0.3
    atomic_json(path, record)
    atomic_json(production / "confirmed.json", [{"text": "fixture", "start": 0.3}])
    report = check(production)
    assert report["overall"] == "failed"
    assert next(row for row in report["stages"] if row["id"] == "lyrics")["status"] == "fail"


def test_gap_split_single_layer_is_replayed_and_a_one_frame_end_change_blocks_completion(tmp_path):
    from mv_pipeline.workflow.prepare import prepare

    root = build(tmp_path / "single", lyrics=True, split_on_gaps=True)
    prepared = tmp_path / "prepared"
    assert prepare(out=prepared, from_plan=root / "workflow.json")["status"] == "prepared"
    assert check(prepared)["overall"] == "complete"
    path = root / "gate-timeline.json"
    record = read_json(path)
    assert len(record["measured"]["sources"]["frames"]) == 1
    record["measured"]["split_on_gaps"] = "false"
    atomic_json(path, record)
    assert check(root)["overall"] == "failed"
    record["measured"]["split_on_gaps"] = True
    props = read_json(root / "props.json")
    props["lines"][1]["end_frame"] -= 1
    atomic_json(root / "props.json", props)
    record["measured"]["sources"]["props"]["sha256"] = sha256(root / "props.json")
    atomic_json(path, record)
    report = check(root)
    assert report["overall"] == "failed"
    assert "line-2" in next(row for row in report["stages"] if row["id"] == "lyrics")["summary"]


def test_transparent_captions_cannot_be_hidden_by_editing_the_summary(tmp_path):
    root = build(tmp_path / "invisible", lyrics=True, invisible=True)
    report = check(root)
    assert report["overall"] == "failed"
    assert "表示されていない歌詞" in next(row for row in report["stages"] if row["id"] == "lyrics")["summary"]


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_confirmation_uses_the_gate_tolerance_without_losing_one_to_one_coverage(production):
    atomic_json(production / "confirmed.json", [{"text": "fixture", "start": 0.2005}])
    assert check(production)["overall"] == "complete"
    atomic_json(production / "confirmed.json", [{"text": "fixture", "start": 0.205}])
    assert check(production)["overall"] == "failed"


def test_relative_producer_paths_and_explicit_record_origin(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = build(Path("production"), lyrics=True).resolve()
    assert check(root)["overall"] == "complete"
    path = root / "fx-evidence.json"
    evidence = read_json(path)
    evidence["record_base"] = ".."
    atomic_json(path, evidence)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert check(root)["overall"] == "complete"


@pytest.mark.parametrize("lyrics", [False, True])
def test_fractional_fps_uses_probe_precision_without_losing_frames(tmp_path, lyrics):
    root = build(tmp_path / "fractional", lyrics=lyrics, fps=24000 / 1001)
    report = check(root)
    assert report["overall"] == "complete", report
    path = root / "master.deliver.json"
    record = read_json(path)
    record["fps"] = 25
    atomic_json(path, record)
    assert check(root)["overall"] == "failed"


def test_non_sung_title_keeps_visual_checks_without_becoming_a_singing_measurement(tmp_path):
    root = build(tmp_path / "mixed-title", lyrics=True, title=True)
    report = check(root)
    assert report["overall"] == "complete", report
    assert len(read_json(root / "measured-lines.json")) == 1
    assert len(read_json(root / "gate-timeline.json")["lyrics"]) == 2
    # The title remains bound to the authored display and actual PNG evidence.
    (root / "title-captions/frame_0013.png").unlink()
    assert check(root)["overall"] == "failed"


def test_required_inspection_matches_current_fx_shot_source_assets(tmp_path):
    from mv_pipeline.inspection import init_config, run
    root = build(tmp_path / "still-source", still=True, inspection="required")
    assert check(root)["overall"] == "incomplete"
    setup = init_config.create(root / "source.png", root / "inspect")
    run.run(setup["config"], out=root / "inspection-report")
    report = workflow.check(root / "workflow.json", inspect_reports=[root / "inspection-report/inspect_report.json"])
    assert report["overall"] == "complete", report
    row = next(row for row in report["stages"] if row["id"] == "inspection")
    assert row["inspections"][0]["target"] == "assets"
    assert report["accepted"] is False
    Image.new("RGB", (64, 48), (80, 90, 100)).save(root / "other.png")
    setup = init_config.create(root / "other.png", root / "other-inspect")
    run.run(setup["config"], out=root / "other-inspection-report")
    report = workflow.check(root / "workflow.json", inspect_reports=[root / "other-inspection-report/inspect_report.json"])
    assert report["overall"] == "incomplete", report
    assert next(row for row in report["stages"] if row["id"] == "inspection")["inspection_state"] == "stale"


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
@pytest.mark.parametrize("mode,expected", [
    ("under", "complete"), ("after", "failed"), ("disjoint", "complete"),
    ("inactive", "complete"), ("sequence", "failed"),
    ("transparent", "complete"), ("styled", "failed"), ("styled_sequence", "failed"),
    ("invisible_shadow", "complete"), ("invisible_sequence", "complete"),
])
def test_later_layers_cannot_hide_measured_lyrics(production, mode, expected):
    root = production
    rgba = np.zeros((48, 64, 4), dtype=np.uint8)
    if mode == "disjoint":
        rgba[:8, :8] = [30, 40, 50, 255]
    elif mode not in ("transparent", "invisible_shadow", "invisible_sequence"):
        rgba[:] = [30, 40, 50, 255]
    Image.fromarray(rgba).save(root / "title.png")
    title = {"image": "title.png", "start_s": 1.5 if mode == "inactive" else 0, "end_s": 2}
    if mode in ("sequence", "styled_sequence", "invisible_sequence"):
        folder = root / "occluder"
        folder.mkdir()
        for index in range(20):
            Image.fromarray(rgba).save(folder / f"frame_{index:04d}.png")
        title = {"path": "occluder"}
    if mode in ("styled", "styled_sequence", "invisible_shadow", "invisible_sequence"):
        title["style"] = {"shadow": {}}
    captions = {"path": "captions", "first_frame": 0}
    layers = [title, captions] if mode == "under" else [captions, title]
    atomic_json(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1", "layers": layers})
    evidence = read_json(root / "fx-evidence.json")
    manifest = read_json(Path(evidence["timeline_run"]) / "manifest.json")
    background = Path(evidence["timeline_run"]) / manifest["variants"]["timeline"]["path"]
    combined = overlay.run_overlay(background, [], layers_file=root / "layers.json", out=root / "overlays", quiet=True)
    evidence["overlay_run"] = combined["run_dir"]
    deliver.join([Path(combined["output"])], root / "master.mp4", audio=root / "song.wav", force=True)
    atomic_json(root / "fx-evidence.json", evidence)
    report = check(root)
    assert report["overall"] == expected, report
    if expected == "failed":
        assert "測定済みの歌詞に重なって" in next(row for row in report["stages"] if row["id"] == "lyrics")["summary"]


@pytest.mark.parametrize("production", ["lyrics"], indirect=True)
def test_decoration_that_keeps_time_and_place_is_accepted(production):
    root = production
    style = {"tint": [255, 230, 200], "shadow": {}, "glow": {"color": [255, 200, 120], "sigma_px": 3}, "backdrop": {}}
    atomic_json(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1",
                                       "layers": [{"path": "captions", "first_frame": 0, "style": style, "opacity": 0.8}]})
    evidence = read_json(root / "fx-evidence.json")
    background = Path(evidence["timeline_run"]) / "timeline.mp4"
    combined = overlay.run_overlay(background, [], layers_file=root / "layers.json", out=root / "overlays", quiet=True)
    evidence["overlay_run"] = combined["run_dir"]
    deliver.join([Path(combined["output"])], root / "master.mp4", audio=root / "song.wav", force=True)
    atomic_json(root / "fx-evidence.json", evidence)
    report = check(root)
    assert report["overall"] == "complete", report
    assert "飾りを付ける前" in next(row for row in report["stages"] if row["id"] == "lyrics")["summary"]
