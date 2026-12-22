"""区間の並列と使い回し（fx/segments.py）: 書き出した動画が 1 本で描いたものと同じバイト列で、変えたショットの区間だけを描き直す。"""
import json
import shutil

import fx_synth
import numpy as np
import pytest
from PIL import Image
from test_fx_sequence import TRANSITIONS, timeline_dict, write_shots

from mv_pipeline.audio.features import SCHEMA as FEATURES
from mv_pipeline.fx import codeprint, overlay, runs, segments, sequence
from mv_pipeline.io import PipelineError, sha256


@pytest.fixture
def shots(tmp_path):
    fx_synth.make_scene(tmp_path)
    write_shots(tmp_path)
    grain = {"grain": {"sigma": 2.0}}
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps(timeline_dict(TRANSITIONS, look=grain)), encoding="utf-8")
    return path


def _change(folder, name, **output):
    path = folder / f"{name}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["seed"] = raw["seed"] + 1
    path.write_text(json.dumps(raw), encoding="utf-8")


def _segments(result):
    manifest = json.loads((runs.Path(result["run_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    return manifest["segments"]


def test_split_restarts_at_every_bound():
    assert segments.split(10, [4], 3) == [(0, 3), (3, 4), (4, 7), (7, 10)]
    assert segments.split(5, [0, 5, 9]) == [(0, 5)]


def test_reused_and_parallel_timelines_equal_one_pass(shots, tmp_path):
    whole = sequence.render_run(shots, tmp_path / "whole")
    first = sequence.render_run(shots, tmp_path / "parts", reuse_shots=True, jobs=2)
    assert sha256(first["video"]) == sha256(whole["video"]) and first["warnings"] == whole["warnings"]
    assert _segments(first)["drawn"] == 3 and _segments(first)["jobs"] == 2
    _change(tmp_path, "c")
    again = sequence.render_run(shots, tmp_path / "parts", reuse_shots=True)
    assert _segments(again)["reused"] == 2 and _segments(again)["drawn"] == 1
    assert sha256(again["video"]) == sha256(sequence.render_run(shots, tmp_path / "whole")["video"])
    assert sha256(again["video"]) != sha256(first["video"])
    _change(tmp_path, "a")                                              # 次の xfade で見えるので、2 区間が変わる
    assert _segments(sequence.render_run(shots, tmp_path / "parts", reuse_shots=True))["drawn"] == 2


def test_a_folder_of_material_named_segments_is_left_alone(shots, tmp_path):
    out = tmp_path / "parts"
    (out / "segments").mkdir(parents=True)
    material = [out / "segments" / name for name in ("scene01.mkv", "scene01.json")]
    for path in material:
        path.write_bytes(b"material")
    sequence.render_run(shots, out, reuse_shots=True)
    assert [path.read_bytes() for path in material] == [b"material"] * 2
    index = tmp_path / "other" / "segments" / "index.json"
    index.parent.mkdir(parents=True)
    index.write_text('{"schema_version": "mine/1"}', encoding="utf-8")
    with pytest.raises(PipelineError, match="区間の記録ではありません"):
        sequence.render_run(shots, tmp_path / "other", reuse_shots=True)
    assert index.read_text(encoding="utf-8") == '{"schema_version": "mine/1"}'


def _features(folder, level, seconds=3.0, fps=12):
    """どの値も level の音の特徴（fx-timeline の features）。"""
    count = int(seconds * fps)
    rows = {"fps": fps, "frames": count, "seconds": seconds, **{name: [level] * count for name in ("bass", "mid", "high", "rms", "onset")}}
    (folder / "features.json").write_text(json.dumps({"schema_version": FEATURES, "source": {"sha256": "0" * 64}, "features": rows}), encoding="utf-8")


def test_new_audio_features_redraw_the_shots_that_listen_to_them(shots, tmp_path):
    spec = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    rain = {"id": "r", "type": "emitter", "preset": "rain", "drive": {"audio": "rms", "target": "opacity"}}
    spec = {**spec, "schema_version": "fx-shot/0.7", "layers": {**spec["layers"], "effects": [*spec["layers"].get("effects", []), rain]}}
    (tmp_path / "b.json").write_text(json.dumps(spec), encoding="utf-8")
    shots.write_text(json.dumps(timeline_dict(TRANSITIONS, features={"path": "features.json"})), encoding="utf-8")
    _features(tmp_path, 1.0)
    before = sequence.render_run(shots, tmp_path / "parts", reuse_shots=True)
    _features(tmp_path, 0.0)
    after = sequence.render_run(shots, tmp_path / "parts", reuse_shots=True)
    assert _segments(after) == {**_segments(before), "reused": 2, "drawn": 1, "frames_drawn": 12}       # 音を聞くショット b の区間だけ
    assert sha256(after["video"]) == sha256(sequence.render_run(shots, tmp_path / "whole")["video"]) != sha256(before["video"])


def test_a_fixed_shot_does_not_keep_its_old_warning(shots, tmp_path):
    good = (tmp_path / "a.json").read_text(encoding="utf-8")
    spec = json.loads(good)
    spec["camera"] = {**spec["camera"], "keys": [{"t": 0, "zoom": 1.0, "center": [0.95, 0.5]}]}
    (tmp_path / "a.json").write_text(json.dumps(spec), encoding="utf-8")
    bad = sequence.render_run(shots, tmp_path / "parts", reuse_shots=True)
    assert any("はみ出します" in w for w in bad["warnings"]) and bad["warnings"] == sequence.render_run(shots, tmp_path / "whole")["warnings"]
    (tmp_path / "a.json").write_text(good, encoding="utf-8")
    fixed = sequence.render_run(shots, tmp_path / "parts", reuse_shots=True)
    assert _segments(fixed)["reused"] == 1 and fixed["warnings"] == sequence.render_run(shots, tmp_path / "whole")["warnings"]


def test_every_variant_and_every_timeline_keeps_its_own_segments(shots, tmp_path):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(fx_synth.spec_dict()), encoding="utf-8")
    for _ in range(2):
        rows = _segments(runs.render_run(path, "base,layers,light,both", out=tmp_path / "out", grid=False, reuse_shots=True, force=True))
        sequence.render_run(shots, tmp_path / "out", reuse_shots=True)
    assert len(rows) == 4 and all(row["drawn"] == 0 for row in rows.values())


def test_only_the_last_two_sets_of_segments_stay(shots, tmp_path):
    out = tmp_path / "parts"
    for _ in range(4):
        sequence.render_run(shots, out, reuse_shots=True)
        _change(tmp_path, "c")
    assert len(list((out / "segments").glob("*.mkv"))) == 4               # a・b と、c の新しい 2 つ
    assert not list(out.glob(".segments-*"))


def test_a_damaged_segment_is_drawn_again(shots, tmp_path):
    out = tmp_path / "parts"
    first = sequence.render_run(shots, out, reuse_shots=True)
    victim = sorted((out / "segments").glob("*.mkv"))[0]
    victim.write_bytes(victim.read_bytes()[:-50])
    again = sequence.render_run(shots, out, reuse_shots=True, force=True)
    assert _segments(again)["drawn"] == 1 and sha256(again["video"]) == sha256(first["video"])


def test_music_and_quality_do_not_redraw_but_cues_do(shots, tmp_path):
    out = tmp_path / "parts"
    sequence.render_run(shots, out, reuse_shots=True)
    raw = json.loads(shots.read_text(encoding="utf-8"))
    raw["output"]["crf"] = 30
    shots.write_text(json.dumps(raw), encoding="utf-8")
    assert _segments(sequence.render_run(shots, out, reuse_shots=True))["drawn"] == 0
    raw["cues"] = [{"kind": "glint", "at": 2.5, "pos": [0.5, 0.5], "duration_s": 0.2}]
    shots.write_text(json.dumps(raw), encoding="utf-8")
    assert _segments(sequence.render_run(shots, out, reuse_shots=True))["drawn"] == 1


def test_deep_formats_come_out_the_same_through_segments(shots, tmp_path):
    whole = sequence.render_run(shots, tmp_path / "whole", encoding={"format": "ffv1"})
    parts = sequence.render_run(shots, tmp_path / "parts", encoding={"format": "ffv1"}, reuse_shots=True)
    assert parts["video"].endswith(".mkv") and sha256(whole["video"]) == sha256(parts["video"])


def test_exr_run_is_reused_only_while_every_frame_is_intact(shots, tmp_path):
    first = sequence.render_run(shots, tmp_path / "out", duration=0.5, encoding={"format": "exr"})
    assert first["technical_pass"] and sequence.render_run(shots, tmp_path / "out", duration=0.5, encoding={"format": "exr"})["reused"]
    folder = runs.Path(first["run_dir"]) / "timeline"
    (folder / "000002.exr").write_bytes(b"broken")
    assert not sequence.render_run(shots, tmp_path / "out", duration=0.5, encoding={"format": "exr"})["reused"]


def test_fx_render_in_parallel_equals_one_pass(tmp_path):
    fx_synth.make_scene(tmp_path)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(fx_synth.spec_dict()), encoding="utf-8")
    whole = runs.render_run(path, "both", out=tmp_path / "a", grid=False)["variants"]["both"]["path"]
    parts = runs.render_run(path, "both", out=tmp_path / "b", grid=False, jobs=2, reuse_shots=True)["variants"]["both"]["path"]
    assert sha256(whole) == sha256(parts)
    deep = [runs.render_run(path, "both", out=tmp_path / name, grid=False, reuse_shots=reuse, encoding={"format": "ffv1"})["variants"]["both"]["path"]
            for name, reuse in (("a", False), ("b", True))]
    assert sha256(deep[0]) == sha256(deep[1])
    with pytest.raises(PipelineError, match="grid"):
        runs.render_run(path, "both,base", out=tmp_path / "a", encoding={"format": "hevc"})


def test_overlay_redraws_only_the_segment_of_the_changed_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(segments, "LONGEST", 4)
    monkeypatch.setattr(segments.split, "__defaults__", ((), 4))
    folder = tmp_path / "layer"
    folder.mkdir()
    Image.new("RGB", (64, 48), (30, 60, 90)).save(tmp_path / "base.png")
    for i in range(12):
        Image.new("RGBA", (64, 48), (200, i * 10, 0, 128)).save(folder / f"{i:04d}.png")
    args = (tmp_path / "base.png", [folder], None)
    whole = overlay.run_overlay(*args, tmp_path / "a", 12)
    parts = overlay.run_overlay(*args, tmp_path / "b", 12, reuse_shots=True)
    assert sha256(whole["output"]) == sha256(parts["output"]) and _segments(parts)["drawn"] == 3
    Image.new("RGBA", (64, 48), (0, 0, 200, 128)).save(folder / "0009.png")
    again = overlay.run_overlay(*args, tmp_path / "b", 12, reuse_shots=True)
    assert _segments(again)["drawn"] == 1
    assert sha256(again["output"]) == sha256(overlay.run_overlay(*args, tmp_path / "a", 12)["output"])


def test_dance_redraws_only_where_a_line_is_shown(tmp_path):
    from mv_pipeline.dance import demo
    from mv_pipeline.dance import runs as dance_runs
    demo.create(tmp_path / "d", 160, 288, 4.0, 12, "0.3")
    path = tmp_path / "d" / "spec.json"
    whole = dance_runs.render_run(path, out=tmp_path / "a")
    parts = dance_runs.render_run(path, out=tmp_path / "b", reuse_shots=True, jobs=2)
    video = lambda result: sha256(result["variants"]["dance"]["path"])  # noqa: E731
    assert video(whole) == video(parts)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["lyrics"]["lines"][-1]["style"] = {**raw["lyrics"]["lines"][-1].get("style", {}), "color": [10, 250, 10]}
    path.write_text(json.dumps(raw), encoding="utf-8")
    again = dance_runs.render_run(path, out=tmp_path / "b", reuse_shots=True)
    assert 0 < _segments(again)["drawn"] < _segments(again)["segments"]
    assert video(again) == video(dance_runs.render_run(path, out=tmp_path / "a"))


def test_dance_keys_see_the_face_of_a_font_collection(tmp_path):
    from mv_pipeline.dance import compose, demo
    from mv_pipeline.dance import segments as dance_segments
    from mv_pipeline.dance import spec as dance_spec
    demo.create(tmp_path / "d", 160, 288, 4.0, 12, "0.3")
    ctx = compose.prepare(dance_spec.load_spec(tmp_path / "d" / "spec.json"), 1.0, tmp_path / "out")
    try:
        lyrics, performer = ctx.spec.data["lyrics"], ctx.spec.data["performer"]
        lyrics["fonts"] = {"main": {"path": "a.ttc", "index": 0}}
        assets = {"stage": {"sha256": "s"}, "font:main": {"sha256": "f"}}

        def keys():
            return dance_segments.plan(ctx, assets, 0.0, 24, {})[1]
        seen = [keys()]
        lyrics["fonts"]["main"]["index"] = 1                 # 同じファイル（同じ sha256）の別の書体
        seen.append(keys())
        for part in (ctx.spec.data, lyrics, performer):      # まだ知らない項目は、描き直す側に倒れる
            part["x_new"] = 1
            seen.append(keys())
        assert all(len({row[n] for row in seen}) == len(seen) for n in range(len(seen[0])))
    finally:
        ctx.close()


def test_worker_count_respects_memory_and_input(monkeypatch):
    monkeypatch.setattr(segments, "available_memory", lambda: 2 * 1024 ** 3)
    assert 1 <= segments.worker_count("auto", (1920, 1080), 50) <= 2
    assert segments.worker_count("auto", (1920, 1080), 1) == 1 and segments.worker_count(4, (64, 64), 3) == 3
    with pytest.raises(PipelineError, match="--jobs"):
        segments.worker_count(0, (64, 64), 3)


def test_code_fingerprint_covers_only_what_draws(tmp_path, monkeypatch):
    names = {path.relative_to(codeprint.ROOT).as_posix() for path in codeprint.files(codeprint.KINDS["timeline"])}
    assert {"dance/clips.py", "media.py", "fx/render.py", "fx/fx_timeline.schema.json", "encode.py"} <= names
    assert not {"fx/draft.py", "fx/quick.py", "fx/clipprep.py", "fx/runs.py"} & names
    copy = tmp_path / "mv_pipeline"
    shutil.copytree(codeprint.ROOT, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(codeprint, "ROOT", copy)
    codeprint.drawing.cache_clear()
    before = codeprint.drawing("timeline"), codeprint.drawing("render")
    (copy / "fx" / "draft.py").write_text("changed = 1\n", encoding="utf-8")
    codeprint.drawing.cache_clear()
    assert (codeprint.drawing("timeline"), codeprint.drawing("render")) == before
    (copy / "fx" / "sequence_plan.py").write_text("changed = 1\n", encoding="utf-8")
    codeprint.drawing.cache_clear()
    assert codeprint.drawing("timeline") != before[0] and codeprint.drawing("render") == before[1]
    monkeypatch.undo()
    codeprint.drawing.cache_clear()


def test_segments_reject_a_wrong_shape(tmp_path):
    with pytest.raises(PipelineError, match="形"):
        segments._write(tmp_path / "x.mkv", [np.zeros((4, 4, 3), np.float32)], (4, 4), False)
