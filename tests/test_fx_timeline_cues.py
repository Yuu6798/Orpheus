"""純正 impact との画素照合、打点が載る最初のコマ、部分描画とシート。"""
import numpy as np
import pytest
from fx_synth import make_project, run_cli

from mv_pipeline import sheet
from mv_pipeline.fx import sequence, sequence_cues
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256


def _raw(cues):
    return {"schema_version": "fx-timeline/0.2", "output": {"width": 320, "height": 180, "fps": 24}, "duration_s": 2,
            "shots": [{"spec": "spec.json", "start": 0}], "beats": {"bpm": 120, "count": 8}, "cues": cues}


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_matches_declared_order_and_pixels_with_final_hook(tmp_path, scale):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import impact
    from mv_pipeline.fx.hooks import Hooks

    make_project(tmp_path, audio=None)
    raw = _raw([{"kind": "ring", "at": {"beat": 1}, "pos": [0.25, .5], "color": [60, 110, 255]},
                {"kind": "burst", "at": {"frame": 12}, "pos": [80, 90], "units": "px", "seed": 7, "n": 70},
                {"kind": "glint", "at": .5, "pos": [.25, .5], "duration_s": .6, "amt": 1.3},
                {"kind": "shake", "at": .5, "amp": .03, "punch": .05, "seed": 9}])
    hook = tmp_path / "finish.py"
    hook.write_text("def final(img,t,ctx):\n    return img * .5\n", encoding="utf-8")
    plain = sequence.Context(sequence.parse_timeline(_raw([]), tmp_path), scale)
    timeline = sequence.parse_timeline(raw, tmp_path)
    ctx = sequence.Context(timeline, scale)
    hooked = sequence.Context(timeline, scale, Hooks(hook))
    try:
        assert np.array_equal(ctx.frame(.49), plain.frame(.49))
        t, k, center = .625, 320 * scale / 1920, (80 * scale, 90 * scale)
        frame = plain.frame(t).astype(np.float32)
        impact.ring(frame, t, .5, center, k=k, color=[60, 110, 255])
        impact.burst(frame, t, .5, center, k=k, seed=7, n=70)
        impact.glint(frame, *center, t, .5, k=k, duration=.6, amt=1.3)
        frame = impact.shake(frame, t, .5, amp=.03, punch=.05, seed=9)
        assert np.array_equal(ctx.frame(t), sequence.finish(frame, None, t))
        assert np.array_equal(hooked.frame(t), sequence.finish(frame * .5, None, t))
        assert not np.array_equal(ctx.frame(t), plain.frame(t))
        assert np.array_equal(ctx.frame(1.99), plain.frame(1.99))
    finally:
        ctx.close()
        plain.close()
        hooked.close()


def test_declared_shakes_move_face_boxes_with_the_pixels(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import impact

    face = [.25, .3, .5, .6]
    make_project(tmp_path, schema_version="fx-shot/0.3", audio=None, camera=None, faces=[{"box": face, "role": "other", "estimated": False}])
    cues = [{"at": .5, "kind": "shake", "amp": .03, "seed": 8},
            {"at": .5, "kind": "shake", "amp": 0, "punch": .25}]
    ctx = sequence.Context(sequence.parse_timeline(_raw(cues), tmp_path), 1)
    try:
        assert ctx.faces_at(.4) == ctx.faces_at(1) == [{"box": face, "role": "other", "estimated": False}]
        # 2 つの揺れを順に掛けた実画素の端と、記録する正規化座標の端を照合する。
        mask = np.zeros((180, 320), np.float32)
        mask[54:108, 80:160] = 1
        mask = impact.shake(mask, .5, .5, amp=.03, seed=8)
        mask = impact.shake(mask, .5, .5, amp=0, punch=.25)
        ys, xs = np.where(mask >= .5)
        edges = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
        moved = ctx.faces_at(.5)[0]
        assert np.array(moved["box"]) * [320, 180, 320, 180] == pytest.approx(edges, abs=1)
        assert moved["role"] == "other" and not moved["estimated"]
    finally:
        ctx.close()


def test_sheet_cues_with_partial_render_and_raw_plan(tmp_path):
    pytest.importorskip("cv2")
    make_project(tmp_path, audio=None)
    raw = _raw([{"at": .17, "kind": "ring", "pos": [.25, .5]},
                {"at": .17, "kind": "burst", "pos": [.25, .5], "seed": 7},
                {"at": .68, "kind": "glint", "pos": [.5, .5]}, {"at": 1.5, "kind": "shake"}])
    path = tmp_path / "input.json"
    atomic_json(path, raw)
    assert "cue ring" in sequence.plan_text(path)
    first = sequence.render_run(path, quiet=True)
    assert first["technical_pass"] and first["hooks"] is None
    assert sequence.render_run(path, quiet=True)["reused"]
    for events in (path, first["timeline"]):
        code, result, err = run_cli("sheet", first["video"], "--events", events, "--out", tmp_path / "sheet.png")
        assert code == 0 and result["cells"] == 3, err
        cells = read_json(result["json"])["cells"]
        assert [c["frame"] for c in cells] == [5, 17, 36]
        assert cells[0]["event"] == "VFX ring+burst"
    part = sequence.render_run(path, start=.5, duration=.5, quiet=True)
    record = read_json(part["timeline"])
    assert record["cues"] == [{"at": .68, "kind": "glint", "frame": 5, "time_s": .5 + 5 / 24}]
    result = sheet.build(part["video"], tmp_path / "part.png", events_path=part["timeline"], kinds=("cues",))
    assert read_json(result["json"])["cells"][0]["frame"] == 5
    raw["cues"][1]["seed"] = 14
    atomic_json(path, raw)
    changed = sequence.render_run(path, quiet=True)
    assert not changed["reused"] and sha256(changed["video"]) != sha256(first["video"])


def test_legacy_dance_cues_are_not_fx_events():
    dance = {"schema_version": "dance-timeline/0.2", "cues": {"drop": [.2]}, "seams": [.1]}
    assert sheet.events_from_timeline(dance) == [(.1, "切れ目", "seam")]


def test_first_frame_of_part_matches_the_full_frame_despite_rounding():
    # 0.7 + 1 / 10 は 8 / 10 より 1 ulp だけ小さい。
    cues = [{"kind": "shake", "at": 8 / 10, "duration_s": .2, "options": {}}]
    assert sequence_cues.events(cues, .7, 3, 10)[0]["frame"] == 1
    assert sequence_cues.active_at(cues, .7 + 1 / 10) == cues
    assert not sequence_cues.active_at(cues, .8 - 1e-10)
    assert not sequence_cues.active_at(cues, 1)
    assert sequence_cues.first_frame(.8 + 1e-10, .7, 10) == 2


def test_schema_and_event_boundaries(tmp_path):
    make_project(tmp_path, audio=None)
    assert sequence.schema("fx-timeline/0.1")["properties"]["cues"] == sequence.schema()["properties"]["cues"]
    ring = {"at": 0, "kind": "ring", "pos": [0, 0]}
    for change in ({"at": 2}, {"at": 1.999}, {"kind": "arbitrary"}, {"pos": [1.01, 0]}, {"units": "px", "pos": [321, 2]},
                   {"kind": "shake"}, {"duration_s": 0}, {"duration_s": .001, "at": .01}, {"amt": False},
                   {"color": [256, 0, 0]}, {"kind": "burst", "n": 1e7}, {"seed": -1}, {"path": "a.py"}):
        with pytest.raises(PipelineError):
            sequence.parse_timeline(_raw([{**ring, **change}]), tmp_path)
    assert sequence_cues.first_frame(5.17, 0, 24) == 125
    assert sequence_cues.first_frame(5.17, 5, 24) == 5
    with pytest.raises(PipelineError):
        sheet.events_from_timeline({"fps": 24, "cues": [{"kind": "ring", "time_s": .2, "frame": 3}]})
