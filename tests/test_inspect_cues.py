"""演出との一致は信号単位の報告情報。検出器を変えず、持続する異常をカットだけで隠さない。"""
import json
from pathlib import Path

import pytest

from mv_pipeline.inspection import cues
from mv_pipeline.io import PipelineError


@pytest.mark.parametrize("change, field", [
    ({"fps": -1}, "fps"), ({"fps": True}, "fps"), ({"fps": float("inf")}, "fps"), ({"fps": "NaN"}, "fps"),
    ({"frames": None}, "frames"), ({"frames": [{}]}, "T"), ({"frames": [{"T": None}]}, "T"),
    ({"frames": [{"T": 1, "camera": {"location": [0, 0, 1]}}]}, "target"),
    ({"frames": [{"T": 1, "camera": {"location": [0, 0, 1], "target": [0, 0, float("inf")]}}]}, "target"),
])
def test_track_requires_finite_rate_frame_numbers_and_camera_points(tmp_path, change, field):
    data = {"schema_version": "model3d-stage-track/0.1", "fps": 24, "frames": [{"T": 1}, {"T": 2}], **change}
    (tmp_path / "stage.json").write_text(json.dumps(data).replace("Infinity", "1e999"), encoding="utf-8")
    with pytest.raises(PipelineError, match="stage.json.*" + field):
        cues.load({"track": "stage.json"}, tmp_path)


@pytest.mark.parametrize("grid", [None, {}, {"period": float("inf"), "k0_time": 0},
                                  {"period": True, "k0_time": 0}, {"period": 0.5, "k0_time": "0"}])
def test_light_keys_require_a_valid_grid(tmp_path, grid):
    data = {"schema_version": "model3d-light-keys/0.1", "grid": grid}
    (tmp_path / "keys.json").write_text(json.dumps(data).replace("Infinity", "1e999"), encoding="utf-8")
    with pytest.raises(PipelineError, match="keys.json.*grid"):
        cues.load({"light_keys": "keys.json"}, tmp_path)


@pytest.mark.parametrize("values, field", [
    ({"thresholds": {"freeze_frames": float("inf")}}, "freeze_frames"),
    ({"cues": {"offset_s": float("inf")}}, "offset_s"), ({"cues": {"tolerance_s": float("inf")}}, "tolerance_s"),
    ({"cues": {"cuts": [float("inf")]}}, "cuts"), ({"cues": {"lights": [float("inf")]}}, "lights"),
    ({"cues": {"beats": {"period": float("inf"), "k0_time": 0}}}, "period"),
])
def test_out_of_range_json_number_names_the_setting(tmp_path, values, field):
    from mv_pipeline.inspection import config

    media = tmp_path / "sample.mp4"
    media.touch()
    path = tmp_path / "settings.json"
    data = {"schema_version": config.SCHEMA_VERSION, "clips": [{"path": media.name, "id": "sample"}], **values}
    path.write_text(json.dumps(data).replace("Infinity", "1e999"), encoding="utf-8")
    with pytest.raises(PipelineError, match="settings.json.*" + field):
        config.load(path)


def signal(check, first, last, value=1, threshold=1):
    return {"check": check, "frames": [first, last], "peak": first, "value": value, "threshold": threshold}


@pytest.mark.parametrize("check", ["freeze", "jitter", "costume_drift", "duplicate_cadence", "reference_missing"])
def test_a_cut_never_explains_a_sustained_flaw(check):
    times = cues.load({"cuts": [1.0, 2.0]}, Path("."))
    event = {"signals": [signal(check, 30, 60)]}
    assert cues.match(event, times, 30) == []
    assert cues.context(event, times, 30)["status"] == "unexplained"


def test_a_mixed_event_keeps_each_unexplained_signal_even_with_the_same_check():
    times = cues.load({"cuts": [1.0]}, Path("."))
    event = {"signals": [signal("jump", 30, 31), signal("freeze", 30, 42), signal("jump", 45, 46)]}
    context = cues.context(event, times, 30)
    assert context["status"] == "partly_explained" and context["unexplained_signals"] == [1, 2]
    assert [s["status"] for s in context["signals"]] == ["expected", "unexplained", "unexplained"]


def test_an_instantaneous_cue_does_not_cover_a_long_signal():
    times = cues.load({"cuts": [1], "lights": [1], "beats": [1]}, Path("."))
    assert cues.match({"signals": [signal("flicker", 30, 36)]}, times, 30) == []
    assert cues.match({"signals": [signal("flicker", 30, 31)]}, times, 30)
    assert not cues.match({"signals": [signal("motion_spike", 30, 60)]},
                          cues.load({"moves": [[1, 1.1]]}, Path(".")), 30)


def test_only_an_explicit_still_covering_the_whole_freeze_explains_it():
    event = {"signals": [signal("freeze", 30, 60)]}
    assert cues.context(event, None, 30)["status"] == "unexplained"
    for spec in ({"cuts": [1, 2]}, {"stills": [[1.1, 2]]}, {"stills": [[1, 1.9]]}):
        assert cues.context(event, cues.load(spec, Path(".")), 30)["status"] == "unexplained"
    matched = cues.context(event, cues.load({"stills": [[1, 2]]}, Path(".")), 30)
    assert matched["status"] == "expected" and matched["signals"][0]["cues"][0]["kind"] == "still"


def timeline(path, **extra):
    data = {"schema_version": "dance-timeline/0.1", "fps": 30, "size": [160, 90], "duration_s": 10,
            "interval": {"start": 2, "duration": 4, "frames": 120}, "lyrics": [], "ui_regions": [],
            "clips": [{"path": "still.json", "start": 0, "end": 10, "kind": "fx-shot"}],
            "seam_info": [{"t": t, "from": 0, "to": 1, "kind": kind, "beat_exempt": False}
                          for t, kind in ((1, "cut"), (3, "cut"), (4, "xfade"), (5, "flash"), (9, "cut"))],
            "flash_info": [{"t": 5, "strength": 1, "decay_s": 0.1, "window_s": 0.2,
                            "mode": "lerp_display", "beat_exempt": False}], **extra}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_fx_record_uses_rendered_interval_and_does_not_invent_still_shots(tmp_path):
    path = timeline(tmp_path / "timeline.json")
    derived, source = cues.from_timeline(path)
    assert derived == {"cuts": [1], "lights": [[3, 3.2]], "stills": []}
    assert source["kind"] == "timeline" and len(source["sha256"]) == 64
    loaded = cues.load({"timeline": path.name}, tmp_path)
    assert cues.context({"signals": [signal("freeze", 30, 90)]}, loaded, 30)["status"] == "unexplained"
    timeline(path, x_inspect_stills=[[2.5, 4.5]])
    derived, _ = cues.from_timeline(path)
    assert derived["stills"] == [[0.5, 2.5]]
    moved = cues.load({"timeline": path.name, "offset_s": 0.25}, tmp_path)
    assert moved["stills"] == [[0.25, 2.25]]


@pytest.mark.parametrize("change, message", [({"fps": 24}, "fps"), ({"width": 320}, "大きさ"), ({"seconds": 8}, "尺")])
def test_a_timeline_for_another_video_is_refused(tmp_path, change, message):
    info = {"kind": "video", "width": 160, "height": 90, "fps": 30, "seconds": 4, **change}
    with pytest.raises(PipelineError, match=message):
        cues.from_timeline(timeline(tmp_path / "timeline.json"), info)


def test_check_revalidates_the_recorded_timeline_against_decoded_frame_count(tmp_path):
    timeline(tmp_path / "timeline.json")
    loaded = cues.load({"timeline": "timeline.json"}, tmp_path)
    with pytest.raises(PipelineError, match="コマ数"):
        cues.validate_timeline_sources(loaded, {"width": 160, "height": 90, "fps": 30}, 119)


@pytest.mark.parametrize("frames,status", [([24, 48], "expected"), ([25, 47], "expected"),
                                           ([23, 48], "unexplained"), ([24, 49], "unexplained")])
def test_timeline_stills_use_exact_fractional_frame_boundaries(tmp_path, frames, status):
    fps = 24000 / 1001
    path = timeline(tmp_path / "timeline.json", fps=fps,
                    interval={"start": 0, "duration": 72 / fps, "frames": 72},
                    x_inspect_stills=[[24 / fps + 0.25, 48 / fps + 0.25]])
    loaded = cues.load({"timeline": path.name, "offset_s": 0.25}, tmp_path)
    cues.validate_timeline_sources(loaded, {"width": 160, "height": 90, "fps": 23.98}, 72)
    event = {"signals": [signal("freeze", *frames)]}
    assert cues.context(event, loaded, 23.98)["status"] == status


def test_handwritten_stills_keep_video_seconds_beside_fractional_timeline_cues(tmp_path):
    fps, probe_fps = 24000 / 1001, 23.98
    path = timeline(tmp_path / "timeline.json", fps=fps,
                    interval={"start": 0, "duration": 72 / fps, "frames": 72}, x_inspect_stills=[[0.2, 0.4]])
    loaded = cues.load({"timeline": path.name, "stills": [[24 / probe_fps, 48 / probe_fps]]}, tmp_path)
    event = {"signals": [signal("freeze", 24, 48)]}
    assert cues.context(event, loaded, probe_fps)["status"] == "expected"


def test_the_first_table_keeps_partial_events_and_limits_display_only():
    pytest.importorskip("cv2")
    from mv_pipeline.inspection import report
    events = [{"id": f"e{i:02}", "clip": "clip", "frames": [i, i + 1],
               "signals": [signal("jump", i, i + 1, 100, 1), signal("flicker", i, i + 1, i + 1, 1)],
               "cue_context": {"status": "partly_explained", "unexplained_signals": [1]}} for i in range(40)]
    events.append({**events[0], "id": "expected", "cue_context": {"status": "expected", "unexplained_signals": []}})
    first = report.review_first(events)
    assert len(first) == 30 and [e["id"] for e in first] == [f"e{i:02}" for i in reversed(range(10, 40))]
    assert len(events) == 41 and report.review_priority(first[0]) == 40


def test_long_exact_holds_are_not_demoted_by_their_zero_pixel_difference():
    pytest.importorskip("cv2")
    from mv_pipeline.inspection import report
    events = [{"id": str(held), "clip": "clip", "frames": [0, held + 2],
               "signals": [{**signal("freeze", 0, held + 2, 0, 0.0005), "held_frames": held}],
               "cue_context": {"status": "unexplained", "unexplained_signals": [0]}} for held in (3, 30)]
    events.append({"id": "flicker", "clip": "clip", "frames": [0, 1],
                   "signals": [signal("flicker", 0, 1, 0.2, 0.1)],
                   "cue_context": {"status": "unexplained", "unexplained_signals": [0]}})
    assert [e["id"] for e in report.review_first(events)] == ["30", "flicker", "3"]
    assert report.review_priority(events[1]) == 10
    # Honor the recorded configuration, and do not count the caught-up jump as a hold.
    assert report.review_priority(events[1], {"freeze_frames": 6}) == 5
    assert [e["id"] for e in report.review_first(events, thresholds={"freeze_frames": 30})] == ["flicker", "30", "3"]
