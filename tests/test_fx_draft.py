import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

pytest.importorskip("cv2")

from mv_pipeline import media
from mv_pipeline.fx import draft
from mv_pipeline.io import PipelineError, atomic_json, sha256


def _write_audio(path, rate=48_000, channels=2):
    samples = (np.sin(np.arange(rate * 2) * (2 * np.pi * 308 / rate)) * 4_000).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(np.repeat(samples, channels).tobytes())


@pytest.fixture
def draft_inputs(tmp_path):
    material = tmp_path / "material"
    images = material / "images"
    images.mkdir(parents=True)
    for name, color in (("red", (145, 25, 25)), ("blue", (25, 25, 145))):
        Image.new("RGB", (150, 100), color).save(images / f"{name}.png")
    cuts = {"size": [144, 96], "fps": 10, "frames": 20,
            "cuts": [{"id": "first", "image": "images/red.png", "start_s": 0, "move": "hold", "in": "cut"},
                     {"id": "second", "image": "images/blue.png", "start_s": 1, "move": "hold", "in": "xfade",
                      "in_dur_s": 0.2}]}
    lyrics = {"lines": [{"id": "line", "text": "Draft", "start_s": 0.15, "end_s": 1.4, "section": "chorus"}]}
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", lyrics)
    _write_audio(material / "audio.wav")
    font = material / "caption.ttf"
    font.write_bytes(ImageFont.load_default().path.getvalue())
    out = tmp_path / "out"
    return material, out, font


def test_draft_encodes_transitions_painted_captions_and_audio(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    layout = tmp_path / "layout.json"
    atomic_json(layout, {"placements": {"second": "top-right"}})
    result = draft.render(material, out, font=font, layout=layout)
    assert result["technical_pass"] and result["verification"]["decode_ok"] and result["human_review"] == "pending"
    assert result["sheet_sha256"] == sha256(out / draft.SHEET)
    assert set(json.loads((out / draft.REPORT).read_text(encoding="utf-8"))) == {"tools", "skipped", "notes"}
    assert result["frames"] == 20 and result["audio_source_samples"] == 96_000
    assert result["verification"]["audio"]["codec"] == "aac"
    assert result["video_sha256"] == sha256(out / draft.VIDEO)
    assert result["report_sha256"] == sha256(out / draft.REPORT)
    assert json.loads((out / draft.EVIDENCE).read_text(encoding="utf-8")) == result
    line = result["lyrics"][0]
    assert (line["first_frame"], line["last_frame"], line["drawn_frames"]) == (2, 13, 12)
    assert line["ink_height_px"] >= 12
    assert line["cuts"]["first"]["placement"] == "bottom"
    assert line["cuts"]["second"]["placement"] == "top-right"
    assert result["review_points"] == [
        {"kind": "within_line", "frame": 10, "at_s": 1, "blank_frames": 0, "previous_line": "line",
         "line": "line", "from": "bottom", "to": "top-right"}
    ]
    assert set(p.name for p in out.iterdir()) == {*draft.OUTPUTS, ".lock"}

    raw = subprocess.check_output([media.ffmpeg(), "-v", "error", "-i", out / draft.VIDEO, "-an",
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], timeout=45)
    frames = np.frombuffer(raw, np.uint8).reshape((20, 96, 144, 3))
    assert frames[9, 0, 0, 0] > 120 and frames[10, 0, 0, 0] > 120
    assert 55 < frames[11, 0, 0, 0] < 110
    assert frames[12, 0, 0, 2] > 120
    assert np.max(frames[1]) < 200 and np.max(frames[14]) < 200
    for index, cut_id in ((5, "first"), (12, "second")):
        left, top, right, bottom = line["cuts"][cut_id]["ink_box"]
        assert np.max(frames[index, top:bottom, left:right]) > 210


def test_draft_resamples_mono_pcm_and_measures_each_text_row(draft_inputs):
    material, out, font = draft_inputs
    _write_audio(material / "audio.wav", rate=44_100, channels=1)
    atomic_json(material / "lyrics.json", {"lines": [{"id": "two", "text": "Draft\ni",
                                                     "start_s": 0.1, "end_s": 0.6, "section": "chorus"}]})
    result = draft.render(material, out, font=font)
    assert result["audio_source_rate"] == 44_100 and result["audio_source_channels"] == 1
    assert result["verification"]["audio"]["sample_rate"] == 48_000
    assert result["verification"]["audio"]["channels"] == 2
    assert result["lyrics"][0]["ink_height_px"] >= 12


@pytest.mark.parametrize("file, mutate, error", [
    ("cuts.json", lambda data: data["cuts"][0].update(image="../frame.png"), "プロジェクト"),
    ("cuts.json", lambda data: data.update(frames=21), "コマ数"),
    ("cuts.json", lambda data: data.update(duration_s=1.5), "duration_s"),
    ("cuts.json", lambda data: data.update(fps=True), "fps"),
    ("cuts.json", lambda data: data.update(size=[143, 98]), "size"),
    ("cuts.json", lambda data: data["cuts"][0].update(start_s=.01), "0 秒"),
    ("cuts.json", lambda data: data["cuts"][1].update(start_s=.03), "間隔"),
    ("cuts.json", lambda data: data["cuts"][1].update(id="first"), "一意"),
    ("cuts.json", lambda data: data["cuts"][0].update(move="mystery"), "move"),
    ("cuts.json", lambda data: data["cuts"][0].update(avoid=[[0, .8, 1, .1]]), "avoid"),
    ("cuts.json", lambda data: data["cuts"][0].update(placement="no"), "字幕位置"),
    ("cuts.json", lambda data: data["cuts"][0].update(in_dur_s=.5), "in_dur_s"),
    ("lyrics.json", lambda data: data["lines"][0].update(text=" "), "text"),
    ("lyrics.json", lambda data: data["lines"][0].update(end_s=2.1), "音声の範囲"),
    ("lyrics.json", lambda data: data.update(lines=[]), "1 件以上"),
    ("cuts.json", lambda data: data["cuts"][1].update(in_dur_s=1), "カットの長さ"),
    ("lyrics.json", lambda data: data["lines"][0].update(start_s=0.12, end_s=0.13), "表示できるコマ"),
    ("lyrics.json", lambda data: data["lines"].append({"id": "second", "text": "Narrow", "start_s": 1,
                                                       "end_s": 1.5}), "重なって"),
])
def test_draft_rejects_invalid_inputs_before_creating_outputs(draft_inputs, file, mutate, error):
    material, out, font = draft_inputs
    record = material / file
    data = json.loads(record.read_text(encoding="utf-8"))
    mutate(data)
    atomic_json(record, data)
    with pytest.raises(PipelineError, match=error):
        draft.render(material, out, font=font)
    assert not out.exists()


def test_draft_rejects_unknown_layout_cut(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    layout = tmp_path / "layout.json"
    atomic_json(layout, {"placements": {"missing": "bottom-right"}})
    with pytest.raises(PipelineError, match="未知のカット"):
        draft.render(material, out, font=font, layout=layout)


def test_draft_rejects_truncated_audio(draft_inputs):
    material, out, font = draft_inputs
    audio = material / "audio.wav"
    audio.write_bytes(audio.read_bytes()[:-20])
    with pytest.raises(PipelineError, match="途中で切れ"):
        draft.render(material, out, font=font)
    assert not out.exists()


def test_draft_rejects_image_changed_after_fingerprinting(draft_inputs, monkeypatch):
    material, out, font = draft_inputs

    def replace_still(filename, frames, *args):
        Image.new("RGB", (150, 100), "black").save(material / "images/red.png")
        next(frames)

    monkeypatch.setattr(draft.encode, "write_video", replace_still)
    with pytest.raises(PipelineError, match="入力画像が変わ"):
        draft.render(material, out, font=font)
    assert not (out / draft.VIDEO).exists()


def test_draft_verification_failure_preserves_existing_draft(draft_inputs, monkeypatch):
    material, out, font = draft_inputs
    out.mkdir()
    old = {name: name.encode() for name in draft.OUTPUTS}
    for name, value in old.items():
        (out / name).write_bytes(value)

    def fake_encode(filename, frames, *args):
        for _ in frames:
            pass
        Path(filename).write_bytes(b"invalid")
        return {"seconds": 0}

    monkeypatch.setattr(draft.encode, "write_video", fake_encode)
    monkeypatch.setattr(draft, "check_video", lambda *args, **kwargs: {"pass": False, "failures": ["bad video"]})
    with pytest.raises(PipelineError, match="bad video"):
        draft.render(material, out, font=font, force=True)
    assert {name: (out / name).read_bytes() for name in old} == old
    assert set(p.name for p in out.iterdir()) == {*old, ".lock"}


def test_publish_rolls_back_after_partial_replacement(tmp_path, monkeypatch):
    out, staged = tmp_path / "out", tmp_path / "staged"
    for folder in (out, staged):
        folder.mkdir()
    for name in draft.OUTPUTS:
        (out / name).write_bytes(b"previous")
        (staged / name).write_bytes(b"new")
    replace = draft.os.replace

    def locked_report(source, target):
        if source == staged / draft.REPORT:
            raise OSError("report is locked")
        replace(source, target)

    monkeypatch.setattr(draft.os, "replace", locked_report)
    with pytest.raises(OSError, match="locked"):
        draft._publish(staged, out)
    assert all((out / name).read_bytes() == b"previous" for name in draft.OUTPUTS)


def test_sheet_only_uses_same_pixels_without_encoding_or_requiring_ffmpeg(draft_inputs, monkeypatch):
    material, out, font = draft_inputs
    (material / "fonts").mkdir()
    font.rename(material / "fonts" / "type.ttf")
    result = draft.render(material, out)
    assert result["sample_frames"] == [5, 12]
    monkeypatch.setattr(draft.encode, "write_video", lambda *args: pytest.fail("preview encoded a video"))
    monkeypatch.setattr(media, "ffmpeg", lambda: pytest.fail("preview looked up ffmpeg"))
    preview = draft.render(material, out, sheet_only=True)
    assert preview["encoded"] is False and preview["sampled_cuts"] == preview["cuts"] == 2
    assert sha256(out / draft.PREVIEW) == result["sheet_sha256"]
    assert sha256(out / draft.VIDEO) == result["video_sha256"]


def test_avoid_boxes_move_captions_and_forced_conflicts_are_reported(draft_inputs):
    material, out, font = draft_inputs
    data = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    for row in data["cuts"]:
        row["avoid"] = [[0, .5, 1, 1]]
    data["cuts"][1]["placement"] = "bottom"
    atomic_json(material / "cuts.json", data)
    result = draft.render(material, out, font=font)
    entries = result["lyrics"][0]["cuts"]
    assert entries["first"]["placement"] == "top" and not entries["first"]["overlaps_avoid"]
    assert entries["second"]["placement"] == "bottom" and entries["second"]["overlaps_avoid"]
    assert result["repositioned_lines"] == ["line"]
    assert len(result["warnings"]) == 2 and "second" in result["warnings"][0]
    assert "line_placements" in result["warnings"][1]


def test_draft_groups_all_cuts_of_a_line_including_the_current_fade(draft_inputs):
    material, out, font = draft_inputs
    data = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    data["cuts"][1]["avoid"] = [[0, 0.5, 1, 1]]
    atomic_json(material / "cuts.json", data)
    result = draft.render(material, out, font=font)
    assert result["lyric_motion"] == "flow"
    assert result["repositioned_lines"] == [] and not result["warnings"]
    assert [r["placement"] for r in result["lyrics"][0]["cuts"].values()] == ["top", "top"]

    # A caption starting during a dissolve also needs to protect the outgoing subject.
    data["cuts"][0]["avoid"] = data["cuts"][1].pop("avoid")
    atomic_json(material / "cuts.json", data)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "in", "text": "A", "start_s": 1.0, "end_s": 1.2},
        {"id": "after", "text": "B", "start_s": 1.2, "end_s": 2.0}]})
    second = draft.render(material, out, font=font, force=True)
    assert [r["cuts"]["second"]["placement"] for r in second["lyrics"]] == ["top", "bottom"]


def test_draft_line_position_takes_priority_and_warns_on_actual_conflicts(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    data = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    data["cuts"][0]["avoid"] = [[0, 0, 1, 0.5]]
    atomic_json(material / "cuts.json", data)
    layout = tmp_path / "positions.json"
    atomic_json(layout, {"placements": {"first": "bottom"}, "line_placements": {"line": "top-left"}})
    before = sha256(material / "cuts.json")
    result = draft.render(material, out, font=font, layout=layout)
    assert [r["placement"] for r in result["lyrics"][0]["cuts"].values()] == ["top-left", "top-left"]
    assert not result["repositioned_lines"]
    # The first image remains on screen during the second cut's overlap.
    assert len(result["warnings"]) == 2
    assert "first" in result["warnings"][0] and "second" in result["warnings"][1]
    assert sha256(material / "cuts.json") == before


def test_unsampled_line_gets_a_warning_and_actual_switch_times(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "a", "text": "A", "start_s": 0, "end_s": .6},
        {"id": "b", "text": "B", "start_s": .6, "end_s": .7},
        {"id": "c", "text": "C", "start_s": .8, "end_s": 1.6},
        {"id": "d", "text": "D", "start_s": 1.6, "end_s": 2},
    ]})
    layout = tmp_path / "positions.json"
    atomic_json(layout, {"line_placements": {"b": "top", "c": "bottom-right", "d": "bottom-left"},
                         "avoid": {"first": [[0, 0, 1, 0.45]]}})
    preview = draft.render(material, out, font=font, layout=layout, sheet_only=True)
    assert preview["sampled_cuts"] == 2 and preview["checked_lines"] == 4
    assert preview["warning_count"] == 1 and preview["warnings"][0].startswith("b:")
    assert not (out / draft.VIDEO).exists() and not (out / draft.EVIDENCE).exists()
    result = draft.render(material, out, font=font, layout=layout)
    assert 6 not in result["sample_frames"]
    assert result["warnings"] == preview["warnings"]
    assert result["review_points"] == preview["review_points"]
    assert result["review_points"] == [
        {"kind": "between_lines", "frame": 6, "at_s": 0.6, "blank_frames": 0, "previous_line": "a",
         "line": "b", "from": "bottom", "to": "top"},
        {"kind": "between_lines", "frame": 8, "at_s": 0.8, "blank_frames": 1, "previous_line": "b",
         "line": "c", "from": "top", "to": "bottom-right"},
    ]
    assert not result["repositioned_lines"]  # an edge change between phrases isn't movement within a line


def test_extra_avoid_extends_a_frozen_cut_and_covers_the_dissolve(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    cuts = material / "cuts.json"
    data = json.loads(cuts.read_text(encoding="utf-8"))
    original, extra = [0, 0, 1, 0.5], [0, 0.5, 1, 1]
    data["cuts"][0]["avoid"] = [original]
    atomic_json(cuts, data)
    layout = tmp_path / "positions.json"
    atomic_json(layout, {"avoid": {"first": [original, extra]}, "line_placements": {"line": "bottom"}})
    before = (sha256(cuts), sha256(layout))
    plan = draft.prepare(material, font=font, layout=layout)
    assert plan.cuts[0].avoid == (tuple(original), tuple(extra))
    result = draft.render(material, out, font=font, layout=layout, sheet_only=True)
    assert result["warning_count"] == 2
    assert all(cut in warning for cut, warning in zip(("first", "second"), result["warnings"], strict=True))
    assert result["review_point_count"] == 0
    assert before == (sha256(cuts), sha256(layout))


def test_sheet_reports_total_but_limits_examples(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": f"l{i}", "text": "a", "start_s": i / 10, "end_s": (i + 1) / 10} for i in range(20)
    ]})
    layout = tmp_path / "positions.json"
    atomic_json(layout, {"line_placements": {f"l{i}": "top" for i in range(1, 20, 2)},
                         "avoid": {k: [[0, 0, 1, 1]] for k in ("first", "second")}})
    result = draft.render(material, out, font=font, layout=layout, sheet_only=True)
    assert result["checked_lines"] == 20
    assert result["review_point_count"] == 19 and result["warning_count"] == 20
    assert [p["frame"] for p in result["review_points"]] == list(range(1, 7))
    assert len(result["warnings"]) == 6


@pytest.mark.parametrize("settings", [
    {"avoid": {"missing": []}},
    {"avoid": {"first": None}},
    {"avoid": {"second": [[0, 0, 1, 2]]}},
    {"avoid": {"second": [[0, 0, True, 1]]}},
    {"avoid": {"second": [[0.3, 0, 0.3, 0.5]]}},
    {"avoid": []},
    {"line_placements": {"absent": "top"}},
    {"line_placements": {"line": None}},
    {"line_placements": {"line": "above"}},
    {"line_placements": []},
    {"placements": {}, "line_placement": {}},
])
def test_draft_checks_the_entire_layout_before_preview(draft_inputs, tmp_path, settings):
    material, out, font = draft_inputs
    layout = tmp_path / "positions.json"
    atomic_json(layout, settings)
    with pytest.raises(PipelineError):
        draft.render(material, out, font=font, layout=layout, sheet_only=True)
    assert not out.exists()


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_caption_entry_hold_and_exit_preserve_the_entire_drawing(draft_inputs, motion):
    material, _, font = draft_inputs
    plan = draft.prepare(material, font=font, motion=motion)
    line = plan.lines[0]
    glyph = draft.typesetter(plan)(line)
    drawn = {"line": {"cuts": {}, "drawn_frames": 0, "first_frame": None, "last_frame": None}}
    frames = list(draft._frame_stream(plan, draft._Sheet(plan), drawn, False))
    masks = [(frame[:, :, 0] > 190) & (frame[:, :, 1] > 155) & (frame[:, :, 2] > 110) for frame in frames]
    assert not masks[line.start - 1].any() and not masks[line.end].any()
    positions = []
    interior = np.asarray(glyph.image)[:, :, 0] >= 244
    for mask in masks[line.start:line.end]:
        ys, xs = np.nonzero(mask)
        x, y = min(xs) - glyph.ink[0], min(ys) - glyph.ink[1]
        positions.append((x, y))
        assert min(xs) > 0 and max(xs) < plan.size[0] - 1
        assert min(ys) > 0 and max(ys) < plan.size[1] - 1
        assert mask.sum() >= interior.sum()
    if motion == "flow":
        assert positions[0][0] < positions[5][0] < positions[-1][0]
        assert positions[0][1] > positions[5][1] > positions[-1][1]
    else:
        assert positions[0][0] == positions[5][0] == positions[-1][0]
        assert positions[0][1] == positions[-1][1] < positions[5][1]


@pytest.mark.parametrize("placement", ["top-left", "top-right", "bottom-right", "bottom-left"])
def test_extreme_positions_keep_the_margin_through_the_whole_move(draft_inputs, tmp_path, placement):
    from mv_pipeline.fx import draft_captions

    material, _, font = draft_inputs
    layout = tmp_path / "placement.json"
    atomic_json(layout, {"line_placements": {"line": placement}})
    plan = draft.prepare(material, font=font, layout=layout)
    line = plan.lines[0]
    stamp = draft.typesetter(plan)(line)
    record = {"cuts": {}, "drawn_frames": 0, "first_frame": None, "last_frame": None}
    w, h = plan.size
    for index in range(line.start, line.end):
        frame = np.zeros((h, w, 3), np.uint8)
        cut = next(cut for cut in plan.cuts if cut.start <= index < cut.end)
        draft_captions.paint(frame, index, line, cut, stamp, plan, record)
        y, x = np.nonzero(np.any(frame, axis=2))
        assert x.min() >= round(w * .03) and w - 1 - x.max() >= round(w * .03)
        assert y.min() >= round(h * .04) and h - 1 - y.max() >= round(h * .04)


def test_entrance_keeps_the_outline_and_follows_reading_order(draft_inputs):
    from mv_pipeline.fx import draft_captions

    material, _, font = draft_inputs
    plan = draft.prepare(material, font=font)
    line = plan.lines[0]
    stamp = draft.typesetter(plan)(line)
    def intensity(age):
        image, *_ = draft_captions._flow(stamp, line, line.start + age, plan)
        mid = np.array(image)
        assert np.array_equal(mid[:, :, 3], np.asarray(stamp.image)[:, :, 3])
        left, right = np.array_split(mid[:, :, 1], 2, axis=1)
        return int(left.max()) - int(right.max())

    assert intensity(1) > 0 > intensity(3)


def test_reject_output_inside_material_and_preexisting_files(draft_inputs):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="素材フォルダーの外"):
        draft.render(material, material / "images", font=font, force=True)
    assert not (material / "images" / ".lock").exists()
    out.mkdir()
    (out / draft.REPORT).write_bytes(b"existing")
    with pytest.raises(PipelineError, match="force"):
        draft.render(material, out, font=font)
    assert (out / draft.REPORT).read_bytes() == b"existing"


def test_refuse_ambiguous_font_and_unsupported_glyph(draft_inputs):
    material, out, font = draft_inputs
    folder = material / "fonts"
    folder.mkdir()
    for name in ("a.ttf", "b.ttf"):
        (folder / name).write_bytes(font.read_bytes())
    with pytest.raises(PipelineError, match="--font"):
        draft.render(material, out)
    atomic_json(material / "lyrics.json", {"lines": [{"id": "line", "text": "魚", "start_s": 0, "end_s": 1}]})
    with pytest.raises(PipelineError, match="--font"):
        draft.render(material, out, font=font, sheet_only=True)
    assert not (out / draft.PREVIEW).exists()


def test_sheet_only_cli_accepts_project_without_node(draft_inputs, capsys):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    assert main(["fx", "draft", str(material), str(out), "--font", str(font), "--sheet-only"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["encoded"] is False and Path(summary["sheet"]).is_file()
    assert not (out / draft.VIDEO).exists()


def test_transparent_source_has_no_colour_from_hidden_pixels(draft_inputs):
    material, _, font = draft_inputs
    rgba = Image.new("RGBA", (100, 80), (255, 99, 30, 0))
    rgba.putpixel((2, 1), (0, 255, 0, 128))
    rgba.save(material / "images/red.png")
    plan = draft.prepare(material, font=font)
    plate = draft._plate(plan.cuts[0], plan.inputs[plan.cuts[0].image])
    assert tuple(plate[0, 0]) == (0, 0, 0)
    assert tuple(plate[1, 2]) == (0, 128, 0)


def test_fade_does_not_burn_outgoing_caption_into_next_cut(draft_inputs):
    material, _, font = draft_inputs
    atomic_json(material / "lyrics.json", {"lines": [{"id": "last", "text": "End",
                                                     "start_s": 0.2, "end_s": 1}]})
    plan = draft.prepare(material, font=font)
    drawn = {"last": {"first_frame": None, "drawn_frames": 0, "cuts": {}}}
    frames = list(draft._frame_stream(plan, draft._Sheet(plan), drawn, False))
    assert np.max(frames[9]) > 200
    assert all(np.max(frame) == 145 for frame in (frames[0], frames[1], frames[10], frames[12]))
    assert np.max(frames[11]) < 100
    assert np.array_equal(frames[0], frames[10])
    assert drawn["last"]["drawn_frames"] == 8


def test_preview_is_bounded_and_uses_first_and_last_cut(draft_inputs):
    material, out, font = draft_inputs
    cuts = [{"id": str(i), "image": "images/red.png", "start_s": i / 20} for i in range(40)]
    atomic_json(material / "cuts.json", {"size": [144, 96], "fps": 20, "cuts": cuts})
    samples = draft._Sheet(draft.prepare(material, font=font)).samples
    assert len(samples) == 36 and min(samples) == 0 and max(samples) == 39
    result = draft.render(material, out, font=font, sheet_only=True)
    assert result["cuts"] == 40 and result["sampled_cuts"] == 36
    assert set(p.name for p in out.iterdir()) == {draft.PREVIEW, ".lock"}


def test_subframe_boundaries_use_exact_times(draft_inputs):
    material, _, font = draft_inputs
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "a", "text": "One", "start_s": 0.07, "end_s": 0.14},
        {"id": "b", "text": "Two", "start_s": 0.14, "end_s": 0.29},
        {"id": "c", "text": "Three", "start_s": 0.290001, "end_s": 2},
    ]})
    atomic_json(material / "cuts.json", {"size": [144, 96], "fps": 100,
                                         "cuts": [{"id": "cut", "image": "images/red.png", "start_s": 0}]})
    plan = draft.prepare(material, font=font)
    assert [(line.start, line.end) for line in plan.lines] == [(7, 14), (14, 29), (30, 200)]


def test_layout_may_not_replace_itself_even_with_force(draft_inputs):
    material, out, font = draft_inputs
    out.mkdir()
    layout = out / draft.REPORT
    atomic_json(layout, {"placements": {"first": "top"}})
    before = sha256(layout)
    with pytest.raises(PipelineError, match="入力と重なります"):
        draft.render(material, out, font=font, layout=layout, force=True)
    assert sha256(layout) == before


def test_mutated_font_during_preview_keeps_existing_review_sheet(draft_inputs, monkeypatch):
    material, out, font = draft_inputs
    out.mkdir()
    old = out / draft.PREVIEW
    old.write_bytes(b"review")
    frame_stream = draft._frame_stream

    def replace_font(*args):
        yield from frame_stream(*args)
        font.write_bytes(b"changed")

    monkeypatch.setattr(draft, "_frame_stream", replace_font)
    with pytest.raises(PipelineError, match="入力が変わりました"):
        draft.render(material, out, font=font, force=True, sheet_only=True)
    assert old.read_bytes() == b"review"


def test_preview_refuses_to_share_an_output_in_use(draft_inputs):
    material, out, font = draft_inputs
    with draft.project_lock(out), pytest.raises(PipelineError, match="使用中"):
        draft.render(material, out, font=font, sheet_only=True)
    assert not (out / draft.PREVIEW).exists()
