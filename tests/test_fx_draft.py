import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

pytest.importorskip("cv2")

from mv_pipeline import media
from mv_pipeline.fx import draft, draft_files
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


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_explicit_full_frame_hold_keeps_drawn_caption_still(draft_inputs, motion):
    material, _, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text())
    cuts["cuts"][0]["freeze_frame"] = True
    atomic_json(material / "cuts.json", cuts)
    with pytest.raises(PipelineError, match="字幕 line"):
        draft.prepare(material, font=font, motion=motion)
    atomic_json(material / "lyrics.json", {"lines": [{"id": "line", "text": "Draft", "start_s": 0, "end_s": 1}]})
    plan = draft.prepare(material, font=font, motion=motion)
    drawn = {"line": {"cuts": {}, "drawn_frames": 0, "first_frame": None}}
    frames = list(draft._frame_stream(plan, None, drawn, False))
    assert len(frames) == 20 and drawn["line"]["drawn_frames"] == 10
    assert all(np.array_equal(frame, frames[0]) for frame in frames[1:10])
    assert not np.array_equal(frames[0], frames[10])
    cuts["cuts"][0]["move"] = "push_in"
    atomic_json(material / "cuts.json", cuts)
    with pytest.raises(PipelineError, match="freeze_frame"):
        draft.prepare(material, font=font)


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

    def replace_still(filename, frames, *args, **kwargs):
        Image.new("RGB", (150, 100), "black").save(material / "images/red.png")
        next(frames)

    monkeypatch.setattr(draft.encode, "write_video", replace_still)
    with pytest.raises(PipelineError, match="入力画像が変わ"):
        draft.render(material, out, font=font)
    assert not (out / draft.VIDEO).exists()


def test_sequence_checks_keep_input_and_error_order(tmp_path, monkeypatch):
    from mv_pipeline.fx import draft_input

    paths = [tmp_path / f"{i}.png" for i in reversed(range(129))]
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i]))
    expected = {p: sha256(p) for p in paths}
    monkeypatch.setattr(draft_input.os, "cpu_count", lambda: 8)
    assert list(draft_input._fingerprints(paths)) == list(expected.items())
    draft_input.verify_inputs(expected)
    paths[65].write_bytes(b"changed")
    paths[66].unlink()
    with pytest.raises(PipelineError, match=r"描画中に入力が変わりました.*63\.png"):
        draft_input.verify_inputs(expected)
    paths[65].write_bytes(bytes([65]))
    with pytest.raises(PipelineError, match=r"入力ファイルがありません.*62\.png"):
        draft_input.verify_inputs(expected)

    def unexpected_pool(**kwargs):
        pytest.fail("small sets and single-core runs must use the serial path")

    monkeypatch.setattr(draft_input, "ThreadPoolExecutor", unexpected_pool)
    assert list(draft_input._fingerprints(paths[:8])) == list(expected.items())[:8]
    monkeypatch.setattr(draft_input.os, "cpu_count", lambda: 1)
    assert list(draft_input._fingerprints(paths[:64])) == list(expected.items())[:64]


def test_sequence_recheck_prevents_publishing_changed_preview(draft_inputs, monkeypatch):
    material, out, font = draft_inputs
    cuts = []
    for i in range(80):
        image = f"images/{i:02}.png"
        Image.new("RGB", (150, 100), (i, 30, 60)).save(material / image)
        cuts.append({"id": f"C{i}", "image": image, "start_s": i / 40})
    atomic_json(material / "cuts.json", {"size": [144, 96], "fps": 40, "frames": 80, "cuts": cuts})
    original = draft.verify_inputs

    def change_before_recheck(inputs):
        (material / cuts[-1]["image"]).write_bytes(b"changed")
        original(inputs)

    monkeypatch.setattr(draft, "verify_inputs", change_before_recheck)
    out.mkdir()
    previous = out / draft.PREVIEW
    previous.write_bytes(b"keep me")
    with pytest.raises(PipelineError, match=r"描画中に入力が変わりました.*79\.png"):
        draft.render(material, out, font=font, sheet_only=True, force=True)
    assert previous.read_bytes() == b"keep me"


def test_draft_verification_failure_preserves_existing_draft(draft_inputs, monkeypatch):
    material, out, font = draft_inputs
    out.mkdir()
    old = {name: name.encode() for name in draft.OUTPUTS}
    for name, value in old.items():
        (out / name).write_bytes(value)

    def fake_encode(filename, frames, *args, **kwargs):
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
    replace = draft_files.os.replace

    def locked_report(source, target):
        if source == staged / draft.REPORT:
            raise OSError("report is locked")
        replace(source, target)

    monkeypatch.setattr(draft_files.os, "replace", locked_report)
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


def test_auto_place_minimizes_changes_without_crossing_manual_or_review_rows():
    from mv_pipeline.fx.draft_placement import _join

    rows = [
        {"status": "manual", "first": "bottom", "last": "top"},
        {"status": "selected", "eligible": ["bottom", "top"]},
        {"status": "selected", "eligible": ["bottom", "top"]},
        {"status": "review", "first": "top", "last": "vertical-left"},
        {"status": "selected", "eligible": ["top", "vertical-left"]},
    ]
    _join(rows)
    assert [r.get("placement") for r in rows] == [None, "top", "top", None, "vertical-left"]


def test_corner_fallback_preserves_the_reported_reading_direction():
    from mv_pipeline.fx.draft_placement import _join

    rows = [
        {"status": "manual", "first": "bottom", "last": "top"},
        {"status": "selected", "eligible": ["bottom-left", "top-left"]},
        {"status": "selected", "eligible": ["top"]},
    ]
    _join(rows)
    assert rows[1]["placement"] == "top-left"


def test_corner_join_matches_exhaustive_small_sequences():
    from itertools import pairwise, product

    from mv_pipeline.fx.draft_placement import ORDER, _join

    def cost(layout):
        adjacent = [(left[1], right[0]) for left, right in pairwise(layout)]
        return (
            sum(draft._anchor(a) != draft._anchor(b) for a, b in adjacent),
            sum(a != b for a, b in adjacent),
            sum(ORDER.index(start) for start, _ in layout),
        )

    choices = [
        {"status": "manual", "first": "bottom", "last": "top"},
        {"status": "review", "first": "top", "last": "vertical-right"},
        {"status": "selected", "eligible": ["bottom", "top", "vertical-right"]},
        {"status": "selected", "eligible": ["bottom-left", "top-right"]},
        {"status": "selected", "eligible": ["bottom-right", "top-left", "top-right"]},
        {"status": "selected", "eligible": ["top-pair", "bottom-pair-left"]},
    ]
    for sequence in product(choices, repeat=3):
        rows = [row.copy() for row in sequence]
        options = [[(p, p) for p in row["eligible"]] if "eligible" in row
                   else [(row["first"], row["last"])] for row in rows]
        _join(rows)
        actual = [(r["placement"], r["placement"]) if "eligible" in r else (r["first"], r["last"]) for r in rows]
        assert all(pair in possible for pair, possible in zip(actual, options, strict=True))
        assert cost(actual) == min(map(cost, product(*options)))


def test_auto_place_prefetch_matches_serial_and_propagates_read_errors(draft_inputs, tmp_path, monkeypatch):
    from mv_pipeline.fx import draft_placement

    material, out, font = draft_inputs
    layout = tmp_path / "marked.json"
    atomic_json(layout, {"source_avoid": {k: [[0.4, 0.5, 0.7, 0.8]] for k in ("first", "second")}})
    opts = dict(font=font, layout=layout, auto_place=True, sheet_only=True)
    monkeypatch.setattr(draft_placement.os, "cpu_count", lambda: 1)
    draft.render(material, out, **opts)
    other = tmp_path / "parallel"
    monkeypatch.setattr(draft_placement.os, "cpu_count", lambda: 4)
    draft.render(material, other, **opts)
    for name in ("placement.json", "auto-layout.json", draft.PREVIEW):
        assert sha256(out / name) == sha256(other / name)

    def broken(cut, expected):
        raise PipelineError("test decode error")

    monkeypatch.setattr(draft, "_plate", broken)
    with pytest.raises(PipelineError, match="test decode error"):
        draft.render(material, tmp_path / "bad", **opts)
    assert not (tmp_path / "bad/auto-layout.json").exists()


def test_auto_place_preserves_manual_layout_and_requires_evidence(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    result = draft.render(material, out, font=font, auto_place=True, sheet_only=True)
    report = json.loads((out / "placement.json").read_text("utf8"))
    assert result["auto_placement"]["review"] == 1
    assert result["auto_placement"]["review_ids"] == ["line"]
    assert report["lines"][0]["missing"] == ["first", "second"]
    assert report["lines"][0]["reason"] == "missing_geometry"
    layout = tmp_path / "base.json"
    pinned = {"placements": {"first": "bottom-left"}, "avoid": {"second": [[0, 0, 1, 1]]}}
    atomic_json(layout, pinned)
    second = tmp_path / "manual"
    res = draft.render(material, second, font=font, auto_place=True, sheet_only=True,
                       layout=layout, place_lines=[["top", "line"]])
    assert res["auto_placement"]["manual"] == 1
    data = json.loads((second / "auto-layout.json").read_text("utf8"))
    assert data == {**pinned, "source_avoid": {}, "line_placements": {"line": "top"}}
    with pytest.raises(PipelineError, match="コントラスト"):
        draft.render(material, tmp_path / "bad", font=font, auto_place=True, sheet_only=True, min_contrast=22)
    assert not (tmp_path / "bad/auto-layout.json").exists()


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_auto_place_respects_source_alpha_outgoing_fade_and_contrast(draft_inputs, tmp_path, motion):
    material, out, font = draft_inputs
    # The line starts inside the dissolve. The outgoing plate still covers the bottom.
    plate = Image.new("RGBA", (144, 96))
    plate.paste((45, 20, 80, 1), (0, 57, 144, 96))
    plate.save(material / "images/red.png")
    atomic_json(material / "lyrics.json", {"lines": [{"id": "line", "text": "D", "start_s": 1, "end_s": 1.8}]})
    layout = tmp_path / "layout.json"
    atomic_json(layout, {"source_avoid": {"second": [[0.0, 0.4, 0.2, 0.6]]}})
    result = draft.render(material, out, font=font, auto_place=True, layout=layout, motion=motion,
                          placement_pages=True, sheet_only=True)
    info = result["auto_placement"]
    assert info["selected"] == 1 and result["line_layouts"][0]["placement"] == "top"
    detail = json.loads((out / info["report"]).read_text("utf8"))["lines"][0]
    assert 10 in detail["samples"]
    assert detail["candidates"]["bottom"]["max_overlap"] > 0
    assert detail["candidates"]["top"]["max_overlap"] == 0
    assert detail["candidates"]["top"]["min_contrast"] >= 4.5
    again = draft.prepare(material, font=font, layout=out / info["layout"], motion=motion)
    assert again.lines[0].placement == "top" and again.cuts[1].source_avoid
    white = tmp_path / "bright"
    Image.new("RGB", (144, 96), "white").save(material / "images/blue.png")
    result = draft.render(material, white, font=font, auto_place=True, layout=layout, motion=motion, sheet_only=True)
    assert result["auto_placement"]["review"] == 1
    detail = json.loads((white / "placement.json").read_text("utf8"))["lines"][0]
    assert detail["reason"] == "no_candidate" and detail["candidates"]["top"]["min_contrast"] < 2


def test_auto_place_measurement_and_encoder_use_same_layout(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_placement import _luminance

    material, out, font = draft_inputs
    assert _luminance(np.array([[[0, 0, 0], [255, 255, 255]]])) == pytest.approx(0.5)
    assert _luminance(np.array([[[128, 128, 128]]])) == pytest.approx(0.21586, abs=1e-5)
    layout = tmp_path / "faces.json"
    atomic_json(layout, {"avoid": {k: [[0, 0.65, 1, 1], [0, 0.65, 1, 1]] for k in ("first", "second")}})
    result = draft.render(material, out, font=font, auto_place=True, layout=layout)
    assert result["technical_pass"] and result["auto_placement"]["selected"] == 1
    assert all(x["placement"] == "top" for x in result["lyrics"][0]["cuts"].values())
    info = json.loads((out / "placement.json").read_text("utf8"))
    assert 0 < info["lines"][0]["candidates"]["bottom"]["max_overlap"] <= 1
    assert json.loads((out / draft.EVIDENCE).read_text("utf8")) == result


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_rescue_panel_replays_only_inside_protected_geometry(draft_inputs, tmp_path, motion):
    from mv_pipeline.fx.draft_captions import motion_box, paint, typesetter
    from mv_pipeline.fx.draft_placement import _luminance, _panel, _shade

    material, out, font = draft_inputs
    for name in ("red", "blue"):
        Image.new("RGB", (144, 96), "white").save(material / f"images/{name}.png")
    layout = tmp_path / "faces.json"
    atomic_json(layout, {"avoid": {key: [[0, 0.43, 1, 1]] for key in ("first", "second")}})
    opts = dict(font=font, layout=layout, motion=motion, auto_place=True)
    old = draft.render(material, tmp_path / "plain", **opts, sheet_only=True)
    assert old["auto_placement"]["review"] == 1
    blocked = json.loads((tmp_path / "plain/placement.json").read_text("utf8"))["lines"][0]
    where = blocked["candidates"]["top"]["review_at"]["contrast"]
    assert where["cut"] == "first" and where["frame"] in blocked["samples"]
    result = draft.render(material, out, **opts, caption_rescue="panel")
    assert result["technical_pass"] and result["auto_placement"]["selected"] == 1
    row = json.loads((out / "placement.json").read_text("utf8"))["lines"][0]
    assert row["style"] == "panel" and row["panel_contrast_floor"] >= 4.5
    assert row["candidates"][row["placement"]]["min_contrast"] < 2
    plan = draft.prepare(material, font=font, layout=out / "auto-layout.json", motion=motion)
    line = plan.lines[0]
    assert line.style == "panel" and line.placement.startswith("top")
    glyph = typesetter(plan)(line)
    l, t, r, b = motion_box(line.placement, glyph, plan)
    record = {"cuts": {}, "drawn_frames": 0, "first_frame": None}
    white = np.full((96, 144, 3), 255, np.uint8)
    for index in range(line.start, line.end):
        frame = white.copy()
        paint(frame, index, line, plan.cuts[int(index >= 10)], glyph, plan, record)
        assert np.all(frame[int(0.43 * 96):] == 255)
        assert np.any(frame[t:b, l:r] < 100)
        frame[t:b, l:r] = 255
        assert np.array_equal(frame, white)
    assert (_luminance(_shade(line)) + 0.05) / (_luminance(_panel(white)) + 0.05) >= 4.5
    again = tmp_path / "replay"
    draft.render(material, again, font=font, layout=out / "auto-layout.json", motion=motion)
    assert sha256(out / draft.VIDEO) == sha256(again / draft.VIDEO)
    high = draft.render(material, tmp_path / "high", **opts, caption_rescue="fit-panel", min_contrast=21, sheet_only=True)
    assert high["auto_placement"]["review"] == 1


@pytest.mark.parametrize("mode", ["manual", "missing", "blocked", "plain"])
def test_rescue_does_not_overrule_the_author_or_invent_geometry(draft_inputs, tmp_path, mode):
    material, out, font = draft_inputs
    if mode == "manual":
        data = {"line_placements": {"line": "bottom-right"}, "line_styles": {"line": "panel"}}
    else:
        area = [] if mode == "missing" else [[0, 0, 1, 1]] if mode == "blocked" else [[0, 0.46, 1, 0.54]]
        data = {"avoid": {k: area for k in ("first", "second")}}
    layout = tmp_path / "protected.json"
    atomic_json(layout, data)
    result = draft.render(material, out, font=font, layout=layout, sheet_only=True, auto_place=True, caption_rescue="fit-panel")
    key = {"manual": "manual", "plain": "selected"}.get(mode, "review")
    assert result["auto_placement"][key] == 1
    replay = json.loads((out / "auto-layout.json").read_text("utf8"))
    if mode == "manual":
        assert replay["line_styles"] == data["line_styles"] and replay["line_placements"] == data["line_placements"]
    else:
        assert "line_styles" not in replay


def test_rescue_corner_is_only_used_after_all_four_anchors_fail(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    layout = tmp_path / "corner.json"
    atomic_json(layout, {"avoid": {k: [[0.4, 0, 1, 1], [0, 0.3, 1, 1]] for k in ("first", "second")}})
    opts = dict(layout=layout, font=font, sheet_only=True, auto_place=True)
    assert draft.render(material, tmp_path / "normal", **opts)["auto_placement"]["review"] == 1
    result = draft.render(material, out, **opts, caption_rescue="fit")
    assert result["auto_placement"]["selected"] == 1
    replay = json.loads((out / "auto-layout.json").read_text("utf8"))
    assert replay["line_placements"] == {"line": "top-left"} and "line_styles" not in replay


def test_rescue_portrait_short_edge_is_opt_in_and_round_trips(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [144, 320]
    for cut in cuts["cuts"]:
        cut["avoid"] = [[0, 0.17, 1, 1]]
    atomic_json(material / "cuts.json", cuts)
    options = dict(font=font, auto_place=True, sheet_only=True)
    plain = draft.render(material, tmp_path / "plain", **options)
    assert plain["auto_placement"]["review"] == 1
    fit = draft.render(material, out, **options, caption_rescue="fit", placement_pages=True)
    assert fit["auto_placement"]["selected"] == 1
    placement = json.loads((out / "auto-layout.json").read_text("utf8"))
    assert placement["line_styles"] == {"line": "portrait"}
    replay = draft.render(material, tmp_path / "replay", font=font, sheet_only=True, layout=out / "auto-layout.json")
    actual = replay["line_layouts"][0]
    assert not actual["overlaps_avoid"] and actual["style"] == "portrait"
    assert 144 * 0.12 <= actual["ink_height_px"] < 320 * 0.12
    assert actual["motion_boxes_px"][actual["placement"]][3] <= 320 * 0.17
    cuts["size"] = [320, 144]
    atomic_json(material / "cuts.json", cuts)
    with pytest.raises(PipelineError, match="縦画面"):
        draft.prepare(material, font=font, layout=out / "auto-layout.json")


@pytest.mark.parametrize("opts,added", [
    ({"panel_section": True}, 1), ({"panel_gap_s": 0.2}, 1), ({"panel_gap_s": 0.1999}, 0), ({}, 0),
])
def test_panel_grouping_uses_display_gaps_and_round_trips(draft_inputs, tmp_path, opts, added):
    material, out, font = draft_inputs
    Image.new("RGB", (144, 96), "white").save(material / "images/blue.png")
    layout = tmp_path / "faces.json"
    atomic_json(layout, {"avoid": {key: [[0, 0.43, 1, 1]] for key in ("first", "second")}})
    # 10 fps. 0.21 seconds of input gap leave exactly two blank frames.
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "a", "text": "Hi", "start_s": 0, "end_s": 0.5, "section": "verse"},
        {"id": "b", "text": "Hi", "start_s": 0.51, "end_s": 0.99, "section": "hook"},
        {"id": "c", "text": "Hi", "start_s": 1.2, "end_s": 2, "section": "hook"},
    ]})
    result = draft.render(material, out, font=font, layout=layout, auto_place=True,
                          caption_rescue="fit-panel", sheet_only=True, **opts)
    report = json.loads((out / "placement.json").read_text("utf8"))
    assert report["counts"] == {"selected": 3, "manual": 0, "review": 0}
    if opts:
        assert result["auto_placement"]["panel_grouping"] == report["panel_grouping"]
        assert report["panel_grouping"]["added"] == added
    else:
        assert "panel_grouping" not in report and "panel_grouping" not in result["auto_placement"]
    assert report["lines"][1].get("panel_from") == ("c" if added else None)
    plan = draft.prepare(material, font=font, layout=out / "auto-layout.json")
    assert [line.style for line in plan.lines] == [None, "panel" if added else None, "panel"]
    assert [line.placement for line in plan.lines] == ["top"] * 3
    assert [(line.start, line.end) for line in plan.lines] == [(0, 5), (6, 10), (12, 20)]


def test_grouping_is_local_and_retains_typesetting_across_repeated_names():
    from fractions import Fraction
    from types import SimpleNamespace

    from mv_pipeline.fx.draft_input import Line
    from mv_pipeline.fx.draft_placement import _unify_panels

    def run(gap):
        names = ["s", "s", "s", "s", "s", "s", "s", "s", "s", None, None, "s"]
        lines = [Line(str(i), "Test", 0, 1, 2 * i, 2 * i + 1, i == 7, section=name) for i, name in enumerate(names)]
        rows = [dict(id=line.id, status="selected") for line in lines]
        for i in (1, 6, 9):
            rows[i].update(style="panel", panel_contrast_floor=7.07)
        rows[0].update(style="third")
        rows[2].update(status="manual", style="panel")
        rows[4].update(status="review")
        rows[5].update(style="portrait")
        plan = SimpleNamespace(lines=lines, motion="flow", fps=Fraction(30000, 1001))
        return rows, _unify_panels(plan, rows, 6, gap)

    rows, stats = run(None)
    assert stats == {"mode": "section", "groups": 2, "added": 2, "unlabelled": 2, "low_contrast": 1}
    assert [r.get("style") for r in rows] == [
        "third-panel", "panel", "panel", None, None, "portrait-panel", "panel", None, None, "panel", None, None,
    ]
    assert rows[7]["panel_skip"] == "low_contrast" and rows[9]["panel_skip"] == "unlabelled"
    assert run(0.03336)[1]["added"] == 0
    rows, stats = run(0.03337)
    assert stats["added"] == 3 and rows[10]["panel_from"] == "9"
    assert "style" not in rows[11]


@pytest.mark.parametrize("opts", [
    {"panel_section": True, "caption_rescue": "fit"}, {"panel_section": True, "panel_gap_s": 1},
    {"panel_gap_s": -0.1}, {"panel_gap_s": float("nan")}, {"panel_gap_s": float("inf")}, {"panel_gap_s": True},
])
def test_panel_grouping_rejects_invalid_options_before_publication(draft_inputs, opts):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="--panel-|--caption-rescue"):
        draft.render(material, out, font=font, auto_place=True, **{"caption_rescue": "panel", **opts})
    assert not (out / "placement.json").exists()


def test_rescue_requires_explicit_selection_and_known_styles(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="--auto-place"):
        draft.render(material, out, font=font, caption_rescue="fit")
    for data in ({"line_styles": {"line": "panel"}},
                 {"line_styles": {"line": "bad"}, "line_placements": {"line": "top"}}):
        atomic_json(tmp_path / "layout.json", data)
        with pytest.raises(PipelineError, match="line_styles"):
            draft.prepare(material, font=font, layout=tmp_path / "layout.json")


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_rescue_uses_two_explicit_phrases_and_protects_the_middle_on_every_frame(draft_inputs, tmp_path, motion):
    from mv_pipeline.fx.draft_captions import motion_regions, paint, typesetter

    material, out, font = draft_inputs
    for name in ("red", "blue"):
        Image.new("RGB", (180, 320), "white").save(material / f"images/{name}.png")
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [180, 320]
    for cut in cuts["cuts"]:
        cut["avoid"] = [[0.35, 0, 0.65, 1], [0, 0.52, 1, 1]]
    atomic_json(material / "cuts.json", cuts)
    lyrics = {"lines": [{"id": "line", "text": "BOOK TEST", "start_s": 0.15, "end_s": 1.4}]}
    atomic_json(material / "lyrics.json", lyrics)
    opts = dict(font=font, auto_place=True, motion=motion, caption_rescue="fit-panel")
    trial = tmp_path / "trial"
    sheet = draft.render(material, trial, sheet_only=True, placement_pages=True, **opts)
    assert sheet["auto_placement"]["selected"] == 1
    row = sheet["line_layouts"][0]
    assert row["placement"] == "top-pair" and row["style"] == "portrait-panel" and not row["overlaps_avoid"]
    assert sheet["placement_map"]["line"]["pair_boxes_px"]["top-pair"] == row["motion_regions_px"]
    assert sheet["placement_pages"][0]["rows"][0]["selected_column"] == "top-pair"
    with Image.open(trial / "layout.01.jpg") as page:
        assert page.width == 5 * 236
        assert np.std(np.asarray(page)[:288, -180:-48]) > 15
    movie = draft.render(material, out, review=True, **opts)
    assert movie["technical_pass"] and movie["lyrics"][0]["drawn_frames"] == 12
    assert movie["lyrics"][0]["style"] == "portrait-panel"
    assert all(v["motion_regions_px"] == row["motion_regions_px"] for v in movie["lyrics"][0]["cuts"].values())
    placement = json.loads((out / "placement.json").read_text("utf8"))["lines"][0]
    columns = placement["candidates"]["top-pair"]["columns"]
    assert len(columns) == 2 and all(c["max_overlap"] == 0 and c["min_contrast"] < 2 for c in columns)
    assert sha256(out / "auto-layout.json") == sha256(trial / "auto-layout.json")
    plan = draft.prepare(material, font=font, layout=out / "auto-layout.json", motion=motion)
    line = plan.lines[0]
    glyph = typesetter(plan)(line)
    boxes = motion_regions(line.placement, glyph, plan)
    assert [list(r) for r in boxes] == row["motion_regions_px"]
    record = {"cuts": {}, "drawn_frames": 0, "first_frame": None}
    for i in range(line.start, line.end):
        frame = np.full((320, 180, 3), 255, np.uint8)
        paint(frame, i, line, plan.cuts[int(i >= 10)], glyph, plan, record)
        assert np.all(frame[:, 63:117] == 255) and np.all(frame[166:] == 255)
        for l, t, r, b in boxes:
            assert np.any(frame[t:b, l:r] < 120)
    # One covered column rules out the entire pair, even on the outgoing plate.
    cuts["cuts"][0]["avoid"].append([0, 0, 0.32, 0.48])
    atomic_json(material / "cuts.json", cuts)
    blocked = draft.render(material, tmp_path / "blocked", sheet_only=True, **opts)
    assert blocked["auto_placement"]["review"] == 1
    detail = json.loads((tmp_path / "blocked/placement.json").read_text("utf8"))["lines"][0]
    left, right = detail["portrait_candidates"]["top-pair"]["columns"]
    assert left["review_at"]["overlap"]["cut"] == "first" and "overlap" not in right["review_at"]
    lyrics["lines"][0]["text"] = "BOOKTEST"
    atomic_json(material / "lyrics.json", lyrics)
    with pytest.raises(PipelineError, match="2句"):
        draft.render(material, tmp_path / "invalid", layout=out / "auto-layout.json", font=font, sheet_only=True)


@pytest.mark.parametrize("motion", ["flow", "slide"])
@pytest.mark.parametrize("shade", [10, 255])
@pytest.mark.parametrize("wide_left", [False, True])
def test_three_phrases_keep_order_and_the_middle_column(draft_inputs, tmp_path, motion, shade, wide_left):
    from mv_pipeline.fx.draft_captions import motion_regions, paint, typesetter

    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [180, 320]
    for cut in cuts["cuts"]:
        l, r = (0.4, 0.8) if wide_left else (0.35, 0.65)
        cut["avoid"] = [[l, 0, r, 1], [0, 0.52, 1, 1]]
        Image.new("RGB", (180, 320), (shade,) * 3).save(material / cut["image"])
    atomic_json(material / "cuts.json", cuts)
    words = {"id": "line", "text": "BOOK TEST MOON", "start_s": 0.15, "end_s": 1.4}
    atomic_json(material / "lyrics.json", {"lines": [words]})
    opts = dict(font=font, motion=motion, sheet_only=True, auto_place=True, caption_rescue="fit-panel")
    preview = draft.render(material, out, placement_pages=True, **opts)
    assert preview["auto_placement"]["selected"] == 1
    plan = draft.prepare(material, font=font, motion=motion, layout=out / "auto-layout.json")
    line = plan.lines[0]
    assert line.text == words["text"] and line.placement == ("top-pair-left" if wide_left else "top-pair")
    assert preview["placement_pages"][0]["rows"][0]["selected_column"] == line.placement
    assert line.style == ("portrait" if shade == 10 else "portrait-panel")
    glyph = typesetter(plan)(line)
    left, right = motion_regions(line.placement, glyph, plan)
    assert (left[2] - left[0] > right[2] - right[0]) == wide_left
    assert preview["line_layouts"][0]["motion_regions_px"] == [list(left), list(right)]
    letters = glyph.mask > 0
    boundary = 4 if wide_left else 8
    assert set(glyph.order[:, :glyph.split][letters[:, :glyph.split]]) == set(range(boundary, 12))
    assert set(glyph.order[:, glyph.split:][letters[:, glyph.split:]]) == set(range(boundary))
    centers = [np.where(letters & (glyph.order == k))[1].mean() for k in (0, 4, 8)]
    assert centers[0] > centers[1] > centers[2]
    alpha = np.asarray(glyph.image)[:, :, 3]
    start, end = (centers[2], centers[1]) if wide_left else (centers[1], centers[0])
    assert (~alpha[:, int(start):int(end)].any(axis=0)).any()  # Clear space between the two outlines.
    record = {"cuts": {}, "drawn_frames": 0, "first_frame": None}
    for i in range(line.start, line.end):
        frame = np.full((320, 180, 3), shade, np.uint8)
        paint(frame, i, line, plan.cuts[int(i >= 10)], glyph, plan, record)
        protected = frame[:, 72:144] if wide_left else frame[:, 63:117]
        assert np.all(protected == shade) and np.all(frame[166:] == shade)
        for x, y, r, b in (left, right):
            assert np.any(frame[y:b, x:r] != shade)
    # Never reinterpret an explicit line break as an extra column.
    words["text"] = "BOOK TEST\nMOON"
    atomic_json(material / "lyrics.json", {"lines": [words]})
    with pytest.raises(PipelineError, match="3句"):
        draft.render(material, tmp_path / "break", layout=out / "auto-layout.json", font=font, sheet_only=True)


def test_histogram_contrast_matches_direct_calculation_and_threshold_ties():
    from mv_pipeline.fx.draft_placement import _contrast, _luminance

    pixels = np.random.default_rng(45).integers(0, 256, size=(270, 320, 3), dtype=np.uint8)
    for patch in (pixels, pixels[2:227, 4:301], pixels[:10, :20]):
        bg = _luminance(patch)
        for fg in (0.03, 0.97):
            expected = float((max(bg, fg) + 0.05) / (min(bg, fg) + 0.05))
            assert _contrast(patch, fg, 4.5) == pytest.approx(expected, abs=1e-12)
            assert _contrast(patch, fg, expected) == expected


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
    assert preview["unsampled_lines"] == [] and 6 in preview["sample_frames"]
    assert preview["warning_count"] == 1 and preview["warnings"][0].startswith("b:")
    assert not (out / draft.VIDEO).exists() and not (out / draft.EVIDENCE).exists()
    result = draft.render(material, out, font=font, layout=layout)
    assert 6 in result["sample_frames"]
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


def test_normal_rgb_can_be_sampled_directly_while_other_formats_are_normalized():
    from mv_pipeline.fx.draft_input import draft_plate

    rgb = Image.new("RGB", (12, 8), (23, 45, 67))
    assert draft_plate(rgb) is rgb
    gray = Image.new("L", (12, 8), 42)
    assert draft_plate(gray).getpixel((0, 0)) == (42, 42, 42)
    rgb.info["transparency"] = (23, 45, 67)
    assert draft_plate(rgb).getpixel((0, 0)) == (0, 0, 0)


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


def test_unsampled_lines_beyond_36_tile_cap_still_report_warnings_and_switches(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    atomic_json(material / "cuts.json", {
        "size": [144, 96], "fps": 20, "frames": 40,
        "cuts": [
            {"id": "first", "image": "images/red.png", "start_s": 0.0},
            {"id": "second", "image": "images/blue.png", "start_s": 1.0},
        ],
    })
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": f"l{i:02d}", "text": "A", "start_s": i / 20, "end_s": (i + 1) / 20}
        for i in range(40)
    ]})
    skipped = sorted(set(range(40)) - set(np.linspace(0, 39, 36, dtype=int).tolist()))
    assert len(skipped) == 4
    target_idx = skipped[0]
    target_id = f"l{target_idx:02d}"
    target_cut = "first" if target_idx < 20 else "second"
    layout = tmp_path / "cap_positions.json"
    atomic_json(layout, {
        "line_placements": {target_id: "top"},
        "avoid": {target_cut: [[0, 0, 1, 0.45]]},
    })
    preview = draft.render(material, out, font=font, layout=layout, sheet_only=True)
    assert len(preview["sample_frames"]) == 36 and preview["sampled_cuts"] == 2
    assert target_idx not in preview["sample_frames"]
    assert target_id in preview["unsampled_lines"] and len(preview["unsampled_lines"]) == 4
    assert any(w.startswith(f"{target_id}:") for w in preview["warnings"])
    by_id = {row["id"]: row for row in preview["line_layouts"]}
    assert by_id[target_id]["overlaps_avoid"] is True


def test_default_sheet_samples_fade_only_lines_and_lyric_free_cuts(draft_inputs):
    material, out, font = draft_inputs
    atomic_json(material / "cuts.json", {
        "size": [144, 96], "fps": 10, "frames": 20,
        "cuts": [
            {"id": "intro", "image": "images/red.png", "start_s": 0.0},
            {"id": "dissolve", "image": "images/blue.png", "start_s": 1.0, "in": "xfade", "in_dur_s": 0.4},
        ],
    })
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "during_fade", "text": "Fade", "start_s": 1.0, "end_s": 1.3},
    ]})
    preview = draft.render(material, out, font=font, sheet_only=True)
    assert preview["sampled_cuts"] == 2 and preview["unsampled_lines"] == []
    assert [row["line"] for row in preview["sampled_items"]] == [None, "during_fade"]
    preview_sha = sha256(out / draft.PREVIEW)
    full = draft.render(material, out, font=font)
    assert preview_sha == full["sheet_sha256"]


def test_source_avoid_projects_aspect_crop_and_ignores_cropped_out_margins(draft_inputs):
    material, out, font = draft_inputs
    Image.new("RGB", (200, 200), (145, 25, 25)).save(material / "images/square.png")
    Image.new("RGB", (300, 96), (25, 25, 145)).save(material / "images/wide.png")
    # square 200x200 into 144x96 crops top/bottom 33.3px (source y 0.167..0.833 fills screen y 0..1).
    # Source y 0.62..0.80 maps to screen y ~0.68..0.95 (collides with bottom caption!).
    # wide 300x96 into 144x96 crops left/right 78px (source x 0..0.26 is completely off-screen!).
    atomic_json(material / "cuts.json", {
        "size": [144, 96], "fps": 10, "frames": 20,
        "cuts": [
            {"id": "sq", "image": "images/square.png", "start_s": 0.0,
             "source_avoid": [[0.35, 0.62, 0.65, 0.80]]},
            {"id": "wd", "image": "images/wide.png", "start_s": 1.0,
             "source_avoid": [[0.0, 0.65, 0.20, 0.98]]},
        ],
    })
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "l1", "text": "CropA", "start_s": 0.1, "end_s": 0.9},
        {"id": "l2", "text": "CropB", "start_s": 1.1, "end_s": 1.9},
    ]})
    preview = draft.render(material, out, font=font, sheet_only=True)
    by_id = {row["id"]: row for row in preview["line_layouts"]}
    assert by_id["l1"]["placement"] == "top" and not by_id["l1"]["overlaps_avoid"]
    assert by_id["l2"]["placement"] == "bottom" and not by_id["l2"]["overlaps_avoid"]


def test_source_avoid_sweeps_camera_pan_zoom_and_outgoing_xfade(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    # Tall 144x200 image with pan_up: source y 0.50..0.66 starts mid-screen and sweeps down into bottom zone,
    # or with push_in zooms outward into bottom zone; also test outgoing xfade projection and EXIF rotation.
    Image.new("RGB", (144, 240), (90, 40, 40)).save(material / "images/tall.png")
    exif_im = Image.new("RGB", (200, 144), (40, 40, 90))
    exif = exif_im.getexif()
    exif[0x0112] = 6  # 90 deg CW -> post-EXIF dimensions become 144x200
    exif_im.save(material / "images/rotated.jpg", exif=exif.tobytes())

    atomic_json(material / "cuts.json", {
        "size": [144, 96], "fps": 10, "frames": 20,
        "cuts": [
            {"id": "pan", "image": "images/tall.png", "start_s": 0.0, "move": "pan_up",
             "source_avoid": [[0.30, 0.56, 0.70, 0.70]]},
            {"id": "rot", "image": "images/rotated.jpg", "start_s": 1.0, "move": "push_in",
             "in": "xfade", "in_dur_s": 0.3},
        ],
    })
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "early", "text": "Sweep", "start_s": 0.0, "end_s": 0.9},
        {"id": "diss", "text": "Xfade", "start_s": 1.0, "end_s": 1.8},
    ]})
    sidecar = tmp_path / "sidecar.json"
    atomic_json(sidecar, {"source_avoid": {"rot": [[0.25, 0.58, 0.75, 0.72]]}})
    cuts_hash = sha256(material / "cuts.json")
    side_hash = sha256(sidecar)

    plan = draft.prepare(material, font=font, layout=sidecar)
    assert plan.cuts[1].source_size == (144, 200)
    preview = draft.render(material, out, font=font, layout=sidecar, sheet_only=True)
    by_id = {row["id"]: row for row in preview["line_layouts"]}
    assert by_id["early"]["placement"] == "top" and not by_id["early"]["overlaps_avoid"]
    assert by_id["diss"]["placement"] == "top" and not by_id["diss"]["overlaps_avoid"]
    assert sha256(material / "cuts.json") == cuts_hash and sha256(sidecar) == side_hash


@pytest.mark.parametrize("bad_layout", [
    {"source_avoid": {"unknown_cut": [[0.1, 0.1, 0.5, 0.5]]}},
    {"source_avoid": {"first": None}},
    {"source_avoid": {"first": [[0, 0, True, 0.5]]}},
    {"source_avoid": {"first": [[0, 0, 1.1, 0.5]]}},
    {"source_avoid": {"first": [[0.6, 0.2, 0.4, 0.8]]}},
    {"source_avoid": []},
])
def test_invalid_source_avoid_is_rejected_before_creating_output(draft_inputs, tmp_path, bad_layout):
    material, out, font = draft_inputs
    layout = tmp_path / "bad_source_avoid.json"
    atomic_json(layout, bad_layout)
    with pytest.raises(PipelineError):
        draft.render(material, out, font=font, layout=layout, sheet_only=True)
    assert not out.exists()


def test_compare_layouts_evaluates_all_lines_and_candidates_in_one_pass(
    draft_inputs, tmp_path, monkeypatch, capsys,
):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    cuts["cuts"][0]["avoid"] = [[0, 0.5, 1, 1]]
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "a", "text": "Open", "start_s": 0.0, "end_s": 0.6},
        {"id": "b", "text": "Short", "start_s": 0.6, "end_s": 0.7},
        {"id": "c", "text": "Bridge", "start_s": 0.8, "end_s": 1.6},
    ]})
    custom = tmp_path / "custom.json"
    atomic_json(custom, {"line_placements": {"c": "top-right"}})
    monkeypatch.setattr(draft.encode, "write_video", lambda *args: pytest.fail("compare encoded video"))
    monkeypatch.setattr(media, "ffmpeg", lambda: pytest.fail("compare looked up ffmpeg"))

    code = main([
        "fx", "draft", str(material), str(out), "--font", str(font),
        "--sheet-only", "--compare-layouts", "auto", "bottom", "top", "slide", str(custom), "--guides",
    ])
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["compared"] is True and summary["guides"] is True and summary["encoded"] is False
    assert summary["checked_lines"] == 3 and 6 in summary["sample_frames"]
    by_name = {row["candidate"]: row for row in summary["candidates"]}
    assert by_name["auto"]["avoid_overlap_count"] == 0
    assert by_name["bottom"]["avoid_overlap_count"] >= 3
    assert by_name["top"]["avoid_overlap_count"] == 0 and by_name["top"]["within_line_count"] == 0
    assert by_name["slide"]["lyric_motion"] == "slide"
    assert by_name["custom"]["line_placements"]["c"] == "top-right"
    assert set(p.name for p in out.iterdir()) == {draft.PREVIEW, ".lock"}


def test_compare_layouts_disambiguates_duplicate_labels_and_handles_unicode_ids(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    atomic_json(material / "cuts.json", {
        "size": [144, 96], "fps": 10, "frames": 20,
        "cuts": [
            {"id": "導入", "image": "images/red.png", "start_s": 0.0, "avoid": [[0, 0.55, 1, 1]]},
            {"id": "サビ前", "image": "images/blue.png", "start_s": 1.0, "in": "xfade", "in_dur_s": 0.2},
        ],
    })
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "行1", "text": "Hello", "start_s": 0.1, "end_s": 0.8},
        {"id": "行2", "text": "World", "start_s": 1.0, "end_s": 1.8},
    ]})
    c1 = tmp_path / "sub_a" / "same.json"
    c2 = tmp_path / "sub_b" / "same.json"
    c1.parent.mkdir()
    c2.parent.mkdir()
    atomic_json(c1, {"line_placements": {"行1": "top"}})
    atomic_json(c2, {"line_placements": {"行1": "bottom"}})

    result = draft.render(
        material, out, font=font, sheet_only=True,
        compare_layouts=["top", "top", str(c1), str(c2)], guides=True,
    )
    names = [row["candidate"] for row in result["candidates"]]
    assert names == ["top", "top#2", "same", "same#2"]
    assert "行1" in result["candidates"][0]["line_placements"]


def test_guided_sheet_draws_grid_and_reports_safe_placements(draft_inputs):
    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    cuts["cuts"][0]["avoid"] = [[0, 0.5, 1, 1]]
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "a", "text": "Open", "start_s": 0.0, "end_s": 0.6},
        {"id": "b", "text": "Short", "start_s": 0.6, "end_s": 0.7},
        {"id": "c", "text": "Bridge", "start_s": 0.8, "end_s": 1.6},
    ]})
    plain = draft.render(material, out, font=font, sheet_only=True)
    plain_digest = sha256(out / draft.PREVIEW)
    assert plain["unsampled_lines"] == [] and 6 in plain["sample_frames"]
    layouts = {row["id"]: row for row in plain["line_layouts"]}
    assert set(layouts) == {"a", "b", "c"}
    assert "top" in layouts["b"]["safe_placements"]
    assert "bottom" not in layouts["b"]["safe_placements"]

    guided = draft.render(material, out, font=font, sheet_only=True, guides=True, force=True)
    assert guided["guides"] is True and guided["unsampled_lines"] == []
    assert sha256(out / draft.PREVIEW) != plain_digest
    assert {item["line"] for item in guided["sampled_items"]} >= {"a", "b", "c"}


def test_compare_and_guided_modes_roll_back_if_inputs_mutate_mid_render(draft_inputs, tmp_path, monkeypatch):
    material, out, font = draft_inputs
    out.mkdir()
    existing = out / draft.PREVIEW
    existing.write_bytes(b"keep-me")
    cand = tmp_path / "cand.json"
    atomic_json(cand, {"placements": {"first": "top"}})

    orig_cmp = draft._render_comparison

    def mutate_during_cmp(*args, **kwargs):
        res = orig_cmp(*args, **kwargs)
        cand.write_text('{"placements":{"first":"bottom"}}', encoding="utf-8")
        return res

    monkeypatch.setattr(draft, "_render_comparison", mutate_during_cmp)
    with pytest.raises(PipelineError, match="入力が変わりました"):
        draft.render(material, out, font=font, sheet_only=True, compare_layouts=[str(cand)], force=True)
    assert existing.read_bytes() == b"keep-me"

    orig_guided = draft._render_guided_sheet

    def mutate_during_guided(*args, **kwargs):
        res = orig_guided(*args, **kwargs)
        font.write_bytes(b"corrupted")
        return res

    monkeypatch.setattr(draft, "_render_guided_sheet", mutate_during_guided)
    with pytest.raises(PipelineError, match="入力が変わりました"):
        draft.render(material, out, font=font, sheet_only=True, guides=True, force=True)
    assert existing.read_bytes() == b"keep-me"


def test_compare_and_guides_require_sheet_only_and_protect_inputs(draft_inputs):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="--sheet-only"):
        draft.render(material, out, font=font, compare_layouts=["auto", "top"])
    with pytest.raises(PipelineError, match="--sheet-only"):
        draft.render(material, out, font=font, guides=True)
    with pytest.raises(PipelineError, match="1〜6"):
        draft.render(material, out, font=font, sheet_only=True, compare_layouts=[])
    with pytest.raises(PipelineError, match="1〜6"):
        draft.render(material, out, font=font, sheet_only=True, compare_layouts=["auto"] * 7)
    with pytest.raises(PipelineError, match="空の候補"):
        draft.render(material, out, font=font, sheet_only=True, compare_layouts=["   "])
    with pytest.raises(PipelineError, match="配置候補"):
        draft.render(material, out, font=font, sheet_only=True, compare_layouts=["no-such-layout.json"])
    out.mkdir()
    collide = out / draft.PREVIEW
    atomic_json(collide, {"placements": {"first": "top"}})
    before = sha256(collide)
    with pytest.raises(PipelineError, match="入力と重なります"):
        draft.render(material, out, font=font, sheet_only=True, compare_layouts=[str(collide)], force=True)
    assert sha256(collide) == before


@pytest.mark.parametrize("bad_bitrate", ["64k", "96k", "512k", ""])
def test_invalid_audio_bitrate_is_rejected_without_touching_output(draft_inputs, bad_bitrate):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="--audio-bitrate"):
        draft.render(material, out, font=font, audio_bitrate=bad_bitrate)
    assert not out.exists()


def test_all_audio_bitrates_encode_monotonically_and_cli_verified_matches_evidence(
    draft_inputs, tmp_path, capsys,
):
    from mv_pipeline.cli import main

    material, _, font = draft_inputs
    rng = np.random.default_rng(7)
    noise = rng.integers(-18_000, 18_000, size=(48_000 * 2, 2), dtype="<i2")
    with wave.open(str(material / "audio.wav"), "wb") as stream:
        stream.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        stream.writeframes(noise.tobytes())
    cuts = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    cuts["cuts"][0]["avoid"] = [[0, 0.5, 1, 1]]
    cuts["cuts"][0]["placement"] = "bottom"
    atomic_json(material / "cuts.json", cuts)

    sizes: dict[str, int] = {}
    for bitrate in ("128k", "192k", "256k", "320k"):
        out_dir = tmp_path / f"out_{bitrate}"
        code = main(["fx", "draft", str(material), str(out_dir), "--font", str(font), "--audio-bitrate", bitrate])
        assert code == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["audio_bitrate"] == bitrate
        verified = summary["verified"]
        assert verified["decode_ok"] is True
        assert verified["video"].startswith("h264/yuv420p/bt709/")
        assert verified["audio"] == f"aac/48000Hz/2ch/{bitrate}"
        assert verified["audio_origin_s"] == 0.0 and verified["audio_fades_added"] is False
        assert verified["audio_source_s"] == 2.0 and abs(verified["audio_decoded_s"] - 2.0) < 0.1
        assert verified["cuts"] == 2 and verified["cut_boundaries"] == 1
        assert verified["lines_drawn"] == 1 and verified["avoid_overlaps"] == 1
        assert summary["repositioned_lines"] == ["line"]
        assert set(verified["frame_rounding"]) == {"total_frames", "cut_start", "lyric_span"}
        evidence = json.loads((out_dir / draft.EVIDENCE).read_text(encoding="utf-8"))
        assert evidence["audio_bitrate"] == bitrate
        sizes[bitrate] = (out_dir / draft.VIDEO).stat().st_size

    assert sizes["128k"] < sizes["192k"] < sizes["256k"] < sizes["320k"]


def test_cut_sheet_decodes_the_combined_request_once_and_preserves_original_reviews(draft_inputs, monkeypatch, capsys):
    from mv_pipeline.cli import main
    from mv_pipeline.fx import probe
    from mv_pipeline.fx.draft_review import CutSheet

    material, work, font = draft_inputs
    args = ["fx", "draft", str(material), str(work), "--font", str(font), "--review"]
    assert main(args) == 0
    before = json.loads(capsys.readouterr().out)
    assert "cut_sheet" not in before["review"] and not (work / draft.CUT_SHEET).exists()
    kept = {name: sha256(work / name) for name in (draft.SHEET, draft.LYRIC_SHEET, draft.REPORT)}
    calls = []
    decode = probe._sampled_decode

    def check_once(path, width, height, picks, collect):
        seen = []
        calls.append(seen)

        def capture(index, frame):
            seen.append(index)
            collect(index, frame)

        return decode(path, width, height, picks, capture)

    monkeypatch.setattr(probe, "_sampled_decode", check_once)
    assert main([*args, "--cut-sheet", "--force"]) == 0
    summary = json.loads(capsys.readouterr().out)["review"]
    doc = json.loads((work / draft.EVIDENCE).read_bytes())
    review = doc["review"]
    assert doc["technical_pass"] and doc["verification"]["frames"] == 20
    assert review["source"] == "decoded_mp4" and doc["human_review"] == "pending"
    assert summary["cut_sheet"] == str(work / draft.CUT_SHEET)
    assert summary["unsampled_cuts"] == review["unsampled_cuts"] == 0
    assert summary["sampled_cut_frames"] == 6
    assert sha256(work / draft.CUT_SHEET) == review["cuts_sha256"]
    assert {name: sha256(work / name) for name in kept} == kept
    points = review["cut_samples"]
    assert [(p["frame"], p["points"]) for p in points] == [
        (0, ["IN"]), (9, ["END"]), (10, ["IN"]), (11, ["MIX", "FADE"]), (12, ["CLEAR"]), (19, ["END"]),
    ]
    assert [p["cut"] for p in points] == ["first"] * 2 + ["second"] * 4
    assert [p["tile"] for p in points] == list(range(1, 7))
    wanted = set(doc["sample_frames"]) | set(review["lyric_samples"][0]["frames"])
    assert calls == [sorted(wanted | {p["frame"] for p in points})]
    sheet = CutSheet(draft.prepare(material, font=font))
    with Image.open(work / draft.CUT_SHEET) as img:
        def red_minus_blue(slot):
            y, x = divmod(slot - 1, sheet.columns)
            pixel = img.getpixel((x * sheet.cell[0] + sheet.cell[0] // 2, y * sheet.cell[1] + 10))
            return pixel[0] - pixel[2]

        assert red_minus_blue(2) > 80 and red_minus_blue(3) > 80
        assert abs(red_minus_blue(4)) < 20
        assert red_minus_blue(5) < -80 and red_minus_blue(6) < -80


def test_cut_sheet_confirms_every_frame_and_limits_only_the_grid(draft_inputs, capsys):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    data = json.loads((material / "cuts.json").read_bytes())
    first, fade = data["cuts"]
    cuts = [first] + [dict(fade, start_s=i / 20, in_dur_s=0.03, id=f"shot-{i}") for i in range(1, 40)]
    atomic_json(material / "cuts.json", dict(data, fps=100, frames=200, cuts=cuts))
    args = ["fx", "draft", str(material), str(out), "--font", str(font), "--review", "--cut-sheet", "--brief"]
    assert main(args) == 0
    msg = capsys.readouterr().out
    assert "draft.cuts.jpg" in msg and "省略4カット" in msg
    data = json.loads((out / draft.EVIDENCE).read_bytes())
    assert data["technical_pass"] and data["verification"]["frames"] == 200
    assert len(data["cuts"]) == 40 and data["review"]["unsampled_cuts"] == 4
    assert any("切り替え" in w for w in data["warnings"])
    samples = data["review"]["cut_samples"]
    assert len(samples) == 2 + 35 * 5
    assert [i["frame"] for i in samples] == sorted({i["frame"] for i in samples})
    assert len({p["cut"] for p in samples}) == 36
    assert samples[0]["number"] == 1 and samples[-1]["number"] == 40 and samples[-1]["frame"] == 199


def test_cut_sheet_collapses_short_spans_without_claiming_a_blended_frame(draft_inputs):
    from mv_pipeline.fx.draft_review import CutSheet

    material, _, font = draft_inputs
    data = json.loads((material / "cuts.json").read_bytes())
    first, fade = data["cuts"]
    cuts = [first, dict(fade, start_s=0.1, in_dur_s=0.1), dict(first, start_s=0.3, id="three")]
    atomic_json(material / "cuts.json", dict(data, cuts=cuts))
    sheet = CutSheet(draft.prepare(material, font=font))
    assert list(sheet.samples) == [0, 1, 2, 3, 19]
    assert sheet.samples[0]["points"] == ["IN", "END"]
    assert sheet.samples[1]["points"] == ["IN", "FADE"]
    assert sheet.samples[2]["points"] == ["CLEAR", "END"]


@pytest.mark.parametrize("extra", [{}, {"sheet_only": True}, {"review": True, "sheet_only": True}])
def test_cut_sheet_needs_an_encoded_review(draft_inputs, extra):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="--review"):
        draft.render(material, out, font=font, cut_sheet=True, **extra)
    assert not out.exists()


def test_cut_sheet_refuses_stale_replacement_and_changed_copy(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_copy import copy_draft

    material, out, font = draft_inputs
    record = draft.render(material, out, font=font, review=True, cut_sheet=True)
    old = {name: sha256(out / name) for name in (*draft.OUTPUTS, draft.LYRIC_SHEET, draft.CUT_SHEET)}
    with pytest.raises(PipelineError, match="--cut-sheet"):
        draft.render(material, out, font=font, review=True, force=True)
    assert old == {name: sha256(out / name) for name in old}
    copy_draft(out, tmp_path / "view")
    assert {p.name for p in (tmp_path / "view").iterdir()} == {draft.VIDEO, draft.REPORT}
    conflict = tmp_path / "conflict"
    for k in ("cuts_sha256", "cut_sheet"):
        atomic_json(out / draft.EVIDENCE, {**record, "review": {
            field: v for field, v in record["review"].items() if field != k
        }})
        with pytest.raises(PipelineError):
            copy_draft(out, conflict)
    atomic_json(out / draft.EVIDENCE, record)
    (out / draft.CUT_SHEET).write_bytes(b"changed")
    with pytest.raises(PipelineError, match="一致しません"):
        copy_draft(out, conflict)
    assert not (conflict / draft.VIDEO).exists() and not (conflict / draft.REPORT).exists()


def test_review_uses_decoded_video_and_never_draws_labels_over_captions(draft_inputs, capsys, monkeypatch):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    # Only the encoder sees the green strip. Neither sheet can pass with pre-encode RGB.
    original = draft.encode.write_video

    def encode_with_marker(path, frames, *args, **kwargs):
        def marked():
            for frame in frames:
                marked_frame = frame.copy()
                marked_frame[:16] = (0, 250, 0)
                yield marked_frame
        return original(path, marked(), *args, **kwargs)

    monkeypatch.setattr(draft.encode, "write_video", encode_with_marker)
    assert main(["fx", "draft", str(material), str(out), "--font", str(font), "--review"]) == 0
    summary = json.loads(capsys.readouterr().out)
    evidence = json.loads((out / draft.EVIDENCE).read_text(encoding="utf-8"))
    assert evidence["technical_pass"] and summary["human_review"] == "pending"
    review = evidence["review"]
    assert review["source"] == "decoded_mp4"
    assert review["lyric_samples"] == [{"line": "line", "frames": [2, 7, 13]}]
    assert review["min_ink_height_px"]["normal"] is None and review["min_ink_height_px"]["chorus"] >= 12
    assert review["audio"]["zero_lag_correlation"] > .99
    assert review["audio"]["compared_samples_per_channel"] == 96_000
    assert summary["review"]["audio"] == review["audio"]
    assert review["lyrics_sha256"] == sha256(out / draft.LYRIC_SHEET)
    assert Path(summary["review"]["lyrics_sheet"]) == out / draft.LYRIC_SHEET
    assert sha256(out / draft.SHEET) == evidence["sheet_sha256"]
    with Image.open(out / draft.LYRIC_SHEET) as image:
        # Test actual decoded positions (red first cut, blue second cut).
        assert image.getpixel((35, 20))[1] > 210
        assert image.getpixel((35, 95))[0] > 115 and image.getpixel((image.width - 35, 95))[2] > 115
    with Image.open(out / draft.SHEET) as image:
        assert image.getpixel((15, 10))[1] > 210 and image.getpixel((image.width - 15, 10))[1] > 210
    report = json.loads((out / draft.REPORT).read_text(encoding="utf-8"))
    assert set(report) == {"tools", "skipped", "notes"} and report["skipped"]
    assert not any(str(material) in note for note in report["notes"])


def test_review_silence_and_one_frame_keep_all_three_cells(draft_inputs):
    material, out, font = draft_inputs
    with wave.open(str(material / "audio.wav"), "wb") as stream:
        stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(44100 * 2 * 2))
    atomic_json(material / "lyrics.json", {"lines": [{"id": "一", "text": "Short", "start_s": .2, "end_s": .3}]})
    r = draft.render(material, out, font=font, review=True)["review"]
    assert r["lyric_samples"] == [{"line": "一", "frames": [2, 2, 2]}]
    assert r["audio"]["zero_lag_correlation"] is None and r["audio"]["rms_ratio"] is None
    with Image.open(out / draft.LYRIC_SHEET) as image:
        for x in range(3):
            assert image.getpixel((image.width * x // 3 + 45, 20))[0] > 115


def test_force_does_not_mix_an_earlier_lyric_sheet_with_a_fresh_mp4(draft_inputs):
    material, out, font = draft_inputs
    out.mkdir()
    old = out / draft.LYRIC_SHEET
    old.write_bytes(b"other draft")
    with pytest.raises(PipelineError, match="--review"):
        draft.render(material, out, font=font, force=True)
    assert not (out / draft.VIDEO).exists()
    assert old.read_bytes() == b"other draft"


def test_review_failure_and_input_protection_are_atomic(draft_inputs, monkeypatch):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="review"):
        draft.render(material, out, font=font, review=True, sheet_only=True)
    assert not out.exists()
    out.mkdir()
    old = {name: name.encode() for name in (*draft.OUTPUTS, draft.LYRIC_SHEET)}
    for name, value in old.items():
        (out / name).write_bytes(value)
    with pytest.raises(PipelineError, match="入力"):
        draft.render(material, out, font=out / draft.LYRIC_SHEET, review=True, force=True)

    def broken(*args):
        raise PipelineError("bad review")

    monkeypatch.setattr(draft, "collect", broken)
    with pytest.raises(PipelineError, match="bad review"):
        draft.render(material, out, font=font, review=True, force=True)
    assert {name: (out / name).read_bytes() for name in old} == old
    assert set(p.name for p in out.iterdir()) == {*old, ".lock"}


def test_review_reports_unsampled_rows_without_skipping_verification(draft_inputs):
    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_bytes())
    cuts.update(fps=20, frames=40)
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": f"line-{i}", "text": "OK", "start_s": i / 20, "end_s": (i + 1) / 20} for i in range(40)
    ]})
    result = draft.render(material, out, font=font, review=True)
    assert all(line["drawn_frames"] == 1 for line in result["lyrics"])
    samples = result["review"]["lyric_samples"]
    missing = result["review"]["unsampled_lines"]
    assert len(samples) == 36 and len(missing) == 4 and any("一覧" in w for w in result["warnings"])
    assert samples[0]["line"] == "line-0" and samples[-1]["line"] == "line-39"
    assert set(missing).isdisjoint(x["line"] for x in samples)


def test_review_compares_actual_pcm_over_multiple_blocks(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_review import _audio_comparison

    material, _, _ = draft_inputs
    original = material / "audio.wav"
    opposite = tmp_path / "opposite.wav"
    with wave.open(str(original)) as src, wave.open(str(opposite), "wb") as dst:
        dst.setparams(src.getparams())
        dst.writeframes((-np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")).astype("<i2").tobytes())
    metrics = _audio_comparison(original, opposite)
    assert metrics["zero_lag_correlation"] == -1.0 and metrics["rms_ratio"] == 1.0
    assert metrics["compared_samples_per_channel"] == 96_000


@pytest.mark.parametrize("side", ["vertical-right", "vertical-left"])
@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_vertical_is_an_explicit_line_layout_with_protected_motion(draft_inputs, tmp_path, side, motion):
    material, out, font = draft_inputs
    layout = tmp_path / "line.json"
    atomic_json(layout, {"line_placements": {"line": side}, "placements": {"first": "top"},
                         "avoid": {"first": [[0, 0, .5, 1]]}})
    plan = draft.prepare(material, font=font, layout=layout, motion=motion)
    line = plan.lines[0]
    glyph = draft.typesetter(plan)(line)
    assert glyph.order is not None and glyph.min_ink_height >= 12
    drawn = {"line": {"cuts": {}, "drawn_frames": 0, "first_frame": None, "last_frame": None}}
    frames = list(draft._frame_stream(plan, draft._Sheet(plan), drawn, False))
    assert drawn["line"]["drawn_frames"] == line.end - line.start
    assert {r["placement"] for r in drawn["line"]["cuts"].values()} == {side}
    assert drawn["line"]["cuts"]["first"]["overlaps_avoid"] == (side == "vertical-left")
    for i, frame in enumerate(frames):
        ys, xs = np.nonzero(frame[:, :, 1] > 150)
        if not line.start <= i < line.end:
            assert not xs.size
            continue
        assert 0 < min(ys) <= max(ys) < 95
        if side == "vertical-left":
            assert 0 < min(xs) <= max(xs) < 72
        else:
            assert 72 < min(xs) <= max(xs) < 143
    result = draft.render(material, out, font=font, sheet_only=True, layout=layout, motion=motion)
    assert result["line_layouts"][0]["safe_placements"] == ["vertical-right"]


def test_vertical_reading_order_crosses_columns_right_to_left(draft_inputs, tmp_path):
    from mv_pipeline.fx import draft_captions

    material, _, font = draft_inputs
    layout = tmp_path / "layout.json"
    atomic_json(layout, {"line_placements": {"line": "vertical-right"}})
    atomic_json(material / "lyrics.json", {"lines": [{"id": "line", "text": "AB\nCD", "start_s": .2, "end_s": 1.9}]})
    plan = draft.prepare(material, font=font, layout=layout)
    line = plan.lines[0]
    glyph = draft.typesetter(plan)(line)
    ink = glyph.mask > 0
    centers = [np.nonzero((glyph.order == n) & ink) for n in range(4)]
    assert centers[0][0].mean() < centers[1][0].mean()
    assert centers[1][1].mean() > centers[2][1].mean()
    assert centers[2][0].mean() < centers[3][0].mean()
    entry, dx, dy = draft_captions._flow(glyph, line, line.start + 1, plan)
    assert dx == 0 and dy > 0
    assert np.array_equal(np.asarray(entry)[:, :, 3], np.asarray(glyph.image)[:, :, 3])
    assert np.asarray(entry)[centers[0]][:, 1].max() > np.asarray(entry)[centers[3]][:, 1].max()


def test_vertical_balances_columns_and_keeps_small_marks_with_their_phrase():
    from mv_pipeline.fx.draft_vertical import _columns

    assert _columns("あいうえおかきくけ", 6) == ["あいうえお", "かきくけ"]
    for text in ("あい、う", "あいっう", "あ「いう"):
        right, left = _columns(text, 3)
        assert right + left == text and left[0] not in "、っ" and right[-1] != "「"
    assert _columns("あいう\nえお", 4) == ["あいう", "えお"]


def test_vertical_comparison_is_opt_in_and_reports_anchor_changes(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    layout = tmp_path / "layout.json"
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "a", "text": "AB", "start_s": 0, "end_s": .6},
        {"id": "b", "text": "CD", "start_s": .6, "end_s": 1.2},
        {"id": "c", "text": "EF", "start_s": 1.2, "end_s": 2},
    ]})
    atomic_json(layout, {"line_placements": {"a": "vertical-right", "b": "vertical-left"}})
    rows = draft.render(material, out, font=font, sheet_only=True,
                        compare_layouts=["auto", "vertical-right", layout])["candidates"]
    assert set(rows[0]["line_placements"].values()) == {"bottom"}
    assert set(rows[1]["line_placements"].values()) == {"vertical-right"}
    assert [r["frame"] for r in rows[2]["review_points"]] == [6, 12]
    result = draft.render(material, out, font=font, layout=layout, review=True)
    assert result["technical_pass"] and result["review_points"] == rows[2]["review_points"]
    atomic_json(layout, {"placements": {"second": "vertical-right"}})
    with pytest.raises(PipelineError, match="字幕位置"):
        draft.prepare(material, font=font, layout=layout)


def test_place_lines_overrides_sidecar_without_editing_material(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    layout = tmp_path / "layout.json"
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "L1", "text": "AB", "start_s": 0.0, "end_s": 0.5},
        {"id": "L2", "text": "CD", "start_s": 0.6, "end_s": 1.5},
        {"id": "L3", "text": "EF", "start_s": 1.5, "end_s": 2},
    ]})
    atomic_json(layout, {"line_placements": {"L2": "bottom"}, "placements": {"first": "top"},
                         "avoid": {"second": [[0.6, 0, 1, 1]]}})
    inputs = {p: sha256(p) for p in (material / "lyrics.json", material / "cuts.json", layout)}
    result = draft.render(material, out, layout=layout, font=font, sheet_only=True,
                          place_lines=[["vertical-right", "L1", "L2"], ["top-left", "L3"]])
    first, second, third = result["line_layouts"]
    assert first["placement"] == second["placement"] == "vertical-right" and third["placement"] == "top-left"
    assert not first["overlaps_avoid"] and second["overlaps_avoid"] and not third["overlaps_avoid"]
    assert second["safe_placements"] == ["vertical-left"]
    assert all(sha256(p) == digest for p, digest in inputs.items())


@pytest.mark.parametrize(("groups", "compare", "error"), [
    ([["top"]], None, "--place-lines"), ([["no", "line"]], None, "--place-lines"),
    ([["top", "x"]], None, "未知"), ([["top", "line"], ["bottom", "line"]], None, "同じ行"),
    ([["top", "line"]], ["top", "bottom"], "候補比較"),
])
def test_bad_place_lines_fails_before_staging(draft_inputs, groups, compare, error):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match=error):
        draft.render(material, out, font=font, place_lines=groups, compare_layouts=compare, sheet_only=True)
    assert not out.exists()


def test_brief_cli_keeps_review_information_and_does_not_change_preview(draft_inputs, capsys, tmp_path):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    layout = tmp_path / "layout.json"
    atomic_json(layout, {"avoid": {"second": [[0.6, 0, 1, 1]]}})
    args = ["fx", "draft", str(material), str(out), "--font", str(font), "--layout", str(layout)]
    lines = ["--place-lines", "vertical-right", "line"]
    assert main([*args, "--sheet-only", *lines]) == 0
    full = json.loads(capsys.readouterr().out)
    digest = sha256(out / "layout.jpg")
    assert main([*args, "--sheet-only", *lines, "--brief", "--force"]) == 0
    preview = capsys.readouterr().out
    assert sha256(out / "layout.jpg") == digest
    assert "line [2,14) first,second vertical-right" in preview
    assert "保護枠" in preview and "vertical-left" in preview and "注意 1 件" in preview
    assert ",".join(map(str, full["line_layouts"][0]["motion_boxes_px"]["vertical-right"])) in preview
    assert main([*args, "--sheet-only", "--compare-layouts", "vertical-right", "bottom", "--brief", "--force"]) == 0
    compare = capsys.readouterr().out
    assert "1 vertical-right" in compare and "2 bottom" in compare and "注意" in compare
    assert main([*args, *lines, "--brief", "--review"]) == 0
    summary = capsys.readouterr().out
    assert "全編復号済み" in summary and "波形相関" in summary and "draft.lyrics.jpg" in summary
    assert "全1行" in summary and "注意 1 件" in summary and "採否未決" in summary
    evidence = json.loads((out / draft.EVIDENCE).read_bytes())
    assert evidence["review"]["source"] == "decoded_mp4" and len(evidence["lyrics"]) == 1
    assert str(evidence["review"]["audio"]["zero_lag_correlation"]) in summary


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_preview_motion_bounds_cover_every_frame_including_outline(draft_inputs, motion):
    from mv_pipeline.fx import draft_captions, draft_input

    material, out, font = draft_inputs
    for place in (*draft_input.POSITIONS, *draft_input.VERTICAL):
        groups = [[place, "line"]]
        plan = draft.prepare(material, font=font, motion=motion, place_lines=groups)
        line = plan.lines[0]
        glyph = draft.typesetter(plan)(line)
        left, top, right, bottom = draft_captions.motion_box(place, glyph, plan)
        assert 0 <= left < right <= plan.size[0] and 0 <= top < bottom <= plan.size[1]
        row = {"cuts": {}, "first_frame": None, "last_frame": None, "drawn_frames": 0}
        for i in range(line.start, line.end):
            canvas = np.zeros((96, 144, 3), np.uint8)
            cut = plan.cuts[0 if i < 10 else 1]
            draft_captions.paint(canvas, i, line, cut, glyph, plan, row)
            y, x = np.nonzero(canvas.any(axis=2))
            assert left <= x.min() <= x.max() < right and top <= y.min() <= y.max() < bottom


@pytest.mark.parametrize("mode", ["plain", "guides", "compare"])
def test_focus_before_sampling_reaches_short_omitted_lines_without_hiding_warnings(draft_inputs, tmp_path, mode):
    from mv_pipeline.fx import draft_summary

    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_bytes())
    cuts.update(fps=20, frames=40)
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": f"part{i}", "text": "A", "start_s": i / 20, "end_s": (i + 1) / 20} for i in range(40)
    ]})
    layout = tmp_path / "avoid.json"
    atomic_json(layout, {"avoid": {"first": [[0, 0, 1, 1]]}})
    options = {"sheet_only": True, "font": font, "layout": layout, "guides": mode != "plain",
               "compare_layouts": ["bottom", "top"] if mode == "compare" else None}
    full = draft.render(material, out, **options)
    omitted = next(key for key in full["unsampled_lines"] if int(key[4:]) > 25)
    assert len(full["unsampled_lines"]) == 4
    assert "--show-lines" in draft_summary.preview(full)
    focused = draft.render(material, out, force=True, show_lines=[omitted], **options)
    assert focused["show_lines"] == [omitted]
    assert focused["sample_frames"] == [int(omitted[4:])]
    assert focused["sampled_items"][0]["line"] == omitted
    assert focused["checked_lines"] == 40 and len(focused["unsampled_lines"]) == 39
    assert focused["warning_count"] == full["warning_count"] > 0
    assert omitted in draft_summary.preview(focused)
    assert "一覧にない行" not in draft_summary.preview(focused)
    assert not (out / draft.VIDEO).exists()
    with Image.open(out / draft.PREVIEW) as single:
        assert single.width > 500 and single.height > 360


def test_show_lines_includes_every_intersecting_cut_and_rejects_typos(draft_inputs):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="--sheet-only"):
        draft.render(material, out, font=font, show_lines=["line"])
    good = draft.render(material, out, font=font, sheet_only=True, show_lines=["line", "line"])
    assert [x["cut"] for x in good["sampled_items"]] == ["first", "second"]
    before = sha256(out / draft.PREVIEW)
    with pytest.raises(PipelineError, match="unknown"):
        draft.render(material, out, font=font, sheet_only=True, show_lines=["line", "unknown"], force=True)
    assert sha256(out / draft.PREVIEW) == before


def test_placement_prefetch_keeps_sample_order_pixels_and_errors(draft_inputs, monkeypatch):
    material, _, font = draft_inputs
    plan = draft.prepare(material, font=font)
    rows = [(7, 0, None), (11, 1, "line"), (12, 1, "line")]
    normal = list(draft._sheet_backgrounds(plan, rows))
    monkeypatch.setattr(draft.os, "cpu_count", lambda: 4)
    with draft._placement_pool(plan, True) as pool:
        assert pool is not None
        early = list(draft._sheet_backgrounds(plan, rows, pool))
    assert [row for row, _ in early] == rows
    for (_, expected), (_, actual) in zip(normal, early, strict=True):
        assert np.array_equal(actual, expected)

    original = draft._background_at
    visited = []

    def broken(plan, cut, frame, cache):
        visited.append(frame)
        if frame == 11:
            raise PipelineError("source changed")
        return original(plan, cut, frame, cache)

    monkeypatch.setattr(draft, "_background_at", broken)
    with draft._placement_pool(plan, True) as pool, pytest.raises(PipelineError, match="source changed"):
        list(draft._sheet_backgrounds(plan, rows, pool))
    assert visited == [7, 11]


def test_placement_workers_match_serial_pages_and_propagate_tile_errors(draft_inputs, monkeypatch):
    from dataclasses import replace

    from mv_pipeline.fx import draft_pages

    material, out, font = draft_inputs
    plan = draft.prepare(material, font=font)
    monkeypatch.setattr(draft.os, "cpu_count", lambda: 1)
    with draft._placement_pool(plan, True) as pool:
        assert pool is None
    opts = dict(font=font, sheet_only=True, placement_pages=True)
    serial = draft.render(material, out, **opts)
    monkeypatch.setattr(draft.os, "cpu_count", lambda: 8)
    with draft._placement_pool(replace(plan, size=(3840, 2160)), True) as pool:
        assert pool is None
    other = out.with_name("parallel")
    parallel = draft.render(material, other, **opts)
    assert serial["placement_pages"] and {**serial, "sheet": parallel["sheet"]} == parallel
    for path in out.glob("*.jpg"):
        assert sha256(path) == sha256(other / path.name)

    def broken(*_args):
        raise PipelineError("resize failed")

    monkeypatch.setattr(draft_pages, "_resize", broken)
    failed = out.with_name("failed")
    with pytest.raises(PipelineError, match="resize failed"):
        draft.render(material, failed, **opts)
    assert not list(failed.glob("*.jpg")) and not list(failed.glob(".draft-*"))


def test_preview_holds_only_current_plate_and_a_live_dissolve(draft_inputs):
    material, _, font = draft_inputs
    plan = draft.prepare(material, font=font)
    first, second = plan.cuts
    cache = {}
    a = draft._background_at(plan, 0, 7, cache)
    assert set(cache) == {first.image}
    fading = draft._background_at(plan, 1, 11, cache)
    assert set(cache) == {first.image, second.image}
    b = draft._background_at(plan, 1, 12, cache)
    assert set(cache) == {second.image}
    assert np.array_equal(fading, (a.astype(int) + b.astype(int)) // 2)
    assert np.array_equal(fading, draft._background_at(plan, 1, 11, {}))


def test_preview_reuses_rasterizer_across_placements_and_keeps_directions(draft_inputs, monkeypatch):
    material, out, font = draft_inputs
    builds = []
    original = draft.typesetter

    def count(plan):
        builds.append(plan.font)
        return original(plan)

    monkeypatch.setattr(draft, "typesetter", count)
    for options in ({}, {"guides": True},
                    {"compare_layouts": ["top", "bottom", "vertical-right", "vertical-left"]}):
        builds.clear()
        result = draft.render(material, out, font=font, force=True, sheet_only=True, **options)
        assert builds == [font]
        if "compare_layouts" in options:
            assert [c["line_placements"]["line"] for c in result["candidates"]] == options["compare_layouts"]


def test_review_report_summarizes_decisions_without_quoting_private_material(draft_inputs):
    material, out, font = draft_inputs
    private = "Only"
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "B", "text": "Now", "start_s": 1.0, "end_s": 1.5, "section": "chorus"},
        {"id": "private_A", "text": private, "start_s": 0.1, "end_s": 0.5},
        {"id": "private_B", "text": "We", "start_s": 0.5, "end_s": 1.0},
    ]})
    evidence = draft.render(material, out, font=font, review=True, place_lines=[["top", "private_A", "private_B"]])
    report = json.loads((out / draft.REPORT).read_bytes())
    text = " ".join(report["notes"])
    assert "1〜2行目 上中央、3行目 下中央" in text and "計14コマ" in text and "各2コマ" in text
    assert str(evidence["review"]["audio"]["rms_ratio"]) in text
    assert "96000サンプル" in text and "サビ" in text and "通常" in text
    assert all(value not in text for value in (private, "private_A", "private_B", str(material)))
    assert report["skipped"] and evidence["human_review"] == "pending"
    assert evidence["report_sha256"] == sha256(out / draft.REPORT)


def test_force_never_leaves_a_new_movie_beside_a_stale_review_sheet(draft_inputs):
    material, out, font = draft_inputs
    draft.render(material, out, font=font, review=True)
    old = {name: sha256(out / name) for name in (*draft.OUTPUTS, draft.LYRIC_SHEET)}
    draft.render(material, out, font=font, force=True, sheet_only=True)
    with pytest.raises(PipelineError, match="--review"):
        draft.render(material, out, font=font, force=True)
    assert old == {name: sha256(out / name) for name in old}
    updated = draft.render(material, out, font=font, review=True, force=True, place_lines=[["top", "line"]])
    digest = sha256(out / draft.LYRIC_SHEET)
    assert digest != old[draft.LYRIC_SHEET] and digest == updated["review"]["lyrics_sha256"]


def test_review_summary_fits_long_sequences_and_handles_missing_signal(draft_inputs):
    from mv_pipeline.fx import draft_summary

    rows = [{"cuts": {"c": {"placement": "bottom" if n % 2 else "top"}}} for n in range(80)]
    summary = draft_summary._placement_run(rows)
    assert "ほか72区間" in summary and len(summary) < 160
    assert draft_summary._measurement(None) == "算出不可"
    assert draft_summary._height_text({"normal": None, "chorus": 44}) == "サビ 44px"


def test_opt_in_x264_presets_keep_default_command_and_verify_each_actual_output(draft_inputs, capsys, monkeypatch):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    calls = []
    original = draft.encode.write_video

    def trace(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result["command"])
        return result

    monkeypatch.setattr(draft.encode, "write_video", trace)
    args = ["fx", "draft", str(material), str(out), "--font", str(font)]
    for preset in draft.encode.VIDEO_PRESETS:
        options = [] if preset == "medium" else ["--encode-preset", preset, "--crf", "15"]
        assert main([*args, "--review", "--force", *options]) == 0
        cli = json.loads(capsys.readouterr().out)
        evidence = json.loads((out / draft.EVIDENCE).read_bytes())
        assert cli["encode_preset"] == evidence["encode_preset"] == preset
        assert evidence["crf"] == (17 if preset == "medium" else 15)
        assert calls[-1][calls[-1].index("-preset") + 1] == preset
        assert evidence["verification"]["frames"] == 20 and evidence["verification"]["pass"]
    default = draft.encode.ffmpeg_command("clip.mp4", (144, 96), 10, 17, 20)
    faster = draft.encode.ffmpeg_command("clip.mp4", (144, 96), 10, 17, 20, preset="faster")
    assert ["faster" if t == "medium" else t for t in default] == faster
    with pytest.raises(PipelineError, match="圧縮"):
        draft.encode.ffmpeg_command("clip.mp4", (144, 96), 10, 17, 20, preset="unsupported")
    with pytest.raises(PipelineError, match="--encode-preset"):
        draft.render(material, out, font=font, encode_preset="unsupported", force=True)
    assert len(calls) == 3


def test_sheet_aliases_are_unambiguous_and_labels_fit_narrow_tiles(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_review import fit_label, label_id

    material, out, font = draft_inputs
    assert label_id("L01", "L", 1) == "L01"
    assert label_id("原文", "L", 0) == "@L01"
    assert label_id("@L01", "L", 2) == "@L03"
    assert label_id("-", "C", 1) == "@C02"
    assert label_id("C01", "C", 0) == "C01"
    face = ImageFont.load_default(size=14)
    long = "W" * 12
    for width in (140, 169, 216, 352):
        result = fit_label(f"{long}  /  {long}  70.7s   f2121", face, width)
        assert result.endswith("...") and face.getbbox(result)[2] <= width
    assert fit_label("a\nb", face, 80) == "a b"

    cuts = json.loads((material / "cuts.json").read_bytes())
    cuts["size"] = [108, 192]
    cuts["cuts"][0]["id"] = long
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [{"id": long, "text": "OK", "start_s": .1, "end_s": 1.8}]})
    for options in ({}, {"guides": True}, {"compare_layouts": ["vertical-right", "bottom"]}):
        result = draft.render(material, out, font=font, sheet_only=True, force=True, **options)
        assert len(result["sample_frames"]) == 2
        assert all(row["line"] == long for row in result["sampled_items"])
        with Image.open(out / draft.PREVIEW) as image:
            assert image.width >= 2 * 228
    sheet = draft._Sheet(draft.prepare(material, font=font))
    canvas = np.zeros((192, 108, 3), dtype=np.uint8)
    sheet.add(min(sheet.samples), canvas, 10)
    # Neighbour tile remains empty before it is drawn.
    assert np.all(np.asarray(sheet.image)[:, sheet.cell:] == (19, 20, 30))


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_position_map_matches_every_real_layout(draft_inputs, motion):
    from mv_pipeline.fx.draft_summary import preview

    material, out, font = draft_inputs
    base = dict(font=font, sheet_only=True, motion=motion)
    check = draft.render(material, out, placement_map=True, **base)
    actual = check["placement_map"]["line"]
    assert not actual["unavailable"] and not check["guides"]
    assert set(actual["boxes_px"]) == {"bottom", "top", "vertical-left", "vertical-right"}
    assert check["checked_lines"] == 1 and not check["encoded"]
    assert "太枠" in preview(check) and "不可" not in preview(check)
    for position, box in actual["boxes_px"].items():
        trial = draft.render(material, out.parent / position, **base, place_lines=[[position, "line"]])
        assert trial["line_layouts"][0]["motion_boxes_px"] == {position: box}
    detail = draft.render(material, out.parent / "選択", placement_map=True, show_lines=["line"],
                          place_lines=[["top-left", "line"]], guides=True, **base)
    assert detail["guides"] and "top-left" in detail["placement_map"]["line"]["boxes_px"]
    assert detail["line_layouts"][0]["placement"] == "top-left"


def test_position_map_does_not_paint_lyrics_or_swallow_errors_in_the_selected_layout(draft_inputs, monkeypatch):
    from mv_pipeline.fx.draft_summary import preview

    material, out, font = draft_inputs
    real = draft.typesetter

    def no_vertical(plan):
        glyph = real(plan)

        def horizontal_only(line):
            if line.placement in draft.VERTICAL:
                raise PipelineError("vertical too wide")
            return glyph(line)

        return horizontal_only

    monkeypatch.setattr(draft, "typesetter", no_vertical)
    monkeypatch.setattr(draft, "paint", lambda *_: pytest.fail("map must leave backgrounds visible"))
    check = draft.render(material, out, placement_map=True, sheet_only=True, font=font)
    options = check["placement_map"]["line"]
    assert "縦書き不可" in preview(check)
    assert options["unavailable"][0]["reason"] == "vertical too wide"
    assert set(options["boxes_px"]) == {"top", "bottom"}
    before = sha256(out / draft.PREVIEW)
    with pytest.raises(PipelineError, match="vertical too wide"):
        draft.render(material, out, placement_map=True, sheet_only=True, font=font, force=True,
                     place_lines=[["vertical-right", "line"]])
    assert sha256(out / draft.PREVIEW) == before


def test_position_map_limits_and_color_contrast(draft_inputs):
    from mv_pipeline.fx.draft_map import HORIZONTAL_COLOR, VERTICAL_COLOR, draw_map

    material, out, font = draft_inputs
    for kwargs in ({}, {"sheet_only": True, "compare_layouts": ["top", "bottom"]}):
        with pytest.raises(PipelineError, match="placement-map"):
            draft.render(material, out, placement_map=True, font=font, **kwargs)
        assert not out.exists()
    image = Image.new("RGB", (50, 50), "white")
    draw_map(image, (100, 100), {"top": [11, 11, 85, 31], "vertical-right": [71, 40, 94, 87]}, "top")
    assert image.getpixel((5, 5)) == image.getpixel((6, 6)) == HORIZONTAL_COLOR
    assert image.getpixel((46, 43)) == VERTICAL_COLOR
    assert image.getpixel((24, 10)) == (255, 255, 255)
    assert image.getpixel((24, 4)) == (11, 18, 30)


def test_position_map_measures_each_direction_once_per_line(draft_inputs, monkeypatch):
    from mv_pipeline.fx import draft_captions

    material, out, font = draft_inputs
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": f"L{i}", "text": "Art", "start_s": .4 * i, "end_s": .4 * (i + 1)} for i in range(5)
    ]})
    measured = []
    real = draft_captions._glyph

    def count(line, *args):
        measured.append((line.id, line.placement in draft.VERTICAL))
        return real(line, *args)

    monkeypatch.setattr(draft_captions, "_glyph", count)
    view = draft.render(material, out, placement_map=True, sheet_only=True, font=font, show_lines=["L2", "L4"])
    assert set(view["placement_map"]) == {"L2", "L4"}
    assert len(view["line_layouts"]) == 5
    assert len(measured) == len(set(measured)) == 7


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_placement_pages_match_four_individual_layouts_without_a_second_read(draft_inputs, monkeypatch, motion):
    from mv_pipeline.fx import draft_pages, draft_summary

    material, out, font = draft_inputs
    opts = dict(font=font, sheet_only=True, motion=motion)
    capture = {}
    paint = draft.paint
    loads = []
    plate = draft._plate

    def record(frame, index, line, cut, *args):
        paint(frame, index, line, cut, *args)
        capture[index, line.placement] = frame.copy()

    def count(cut, *args):
        loads.append(cut.id)
        return plate(cut, *args)

    monkeypatch.setattr(draft, "_plate", count)
    monkeypatch.setattr(draft_pages, "paint", record)
    info = draft.render(material, out, placement_pages=True, **opts)
    calls = loads.copy()
    loads.clear()
    plain = out.parent / "plain"
    other = draft.render(material, plain, placement_map=True, **opts)
    assert loads == calls and loads
    assert sha256(out / "layout.jpg") == sha256(plain / "layout.jpg")
    assert info["placement_map"] == other["placement_map"]
    assert len(capture) == len(info["sample_frames"]) * 4
    expected = capture.copy()
    capture.clear()
    monkeypatch.setattr(draft, "paint", record)
    for pos in draft_pages.POSITIONS:
        draft.render(material, out.parent / pos, place_lines=[[pos, "line"]], **opts)
    assert capture.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(capture[key], expected[key])
    assert "layout.01.jpg  line" in draft_summary.preview(info)
    assert {p.name for p in out.iterdir()} == {"layout.jpg", "layout.01.jpg", ".lock"}
    with Image.open(out / "layout.01.jpg") as image:
        image.verify()


def test_placement_pages_bound_work_preserve_non_lyrics_and_keep_adjacent_cuts_together(draft_inputs):
    from mv_pipeline.fx.draft_pages import page_sizes

    material, out, font = draft_inputs
    assert page_sizes([(0, 0, None)]) == []
    assert page_sizes([(i, i, i // 4) for i in range(36)]) == [8, 8, 8, 8, 4]
    assert page_sizes([(i, i, str(i)) for i in range(36)]) == [6] * 6
    assert page_sizes([(i, i, "held") for i in range(36)]) == [8, 8, 8, 8, 4]
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": f"L{i}", "text": "A", "start_s": i / 10, "end_s": (i + 1) / 10} for i in range(9)
    ]})
    result = draft.render(material, out, placement_pages=True, sheet_only=True, font=font)
    pages = result["placement_pages"]
    assert [page["file"] for page in pages] == ["layout.01.jpg", "layout.02.jpg"]
    assert [r["line"] for p in pages for r in p["rows"]] == [f"L{i}" for i in range(9)]
    assert len(result["sampled_items"]) == 10 and result["sampled_items"][-1]["line"] is None
    before = {p: sha256(p) for p in out.glob("*.jpg")}
    for args in ({"placement_pages": True, "show_lines": ["L0"]}, {"placement_map": True}, {}):
        with pytest.raises(PipelineError, match="以前の比較画像"):
            draft.render(material, out, sheet_only=True, font=font, force=True, **args)
    assert before == {p: sha256(p) for p in out.glob("*.jpg")}


def test_placement_pages_skip_only_unavailable_orientation_and_warn_on_overlap(draft_inputs, monkeypatch):
    from mv_pipeline.fx import draft_summary

    material, out, font = draft_inputs
    real = draft.typesetter

    def horizontal_only(plan):
        fn = real(plan)

        def glyph(line):
            if line.placement in draft.VERTICAL:
                raise PipelineError("too tall")
            return fn(line)
        return glyph

    monkeypatch.setattr(draft, "typesetter", horizontal_only)
    data = json.loads((material / "cuts.json").read_text(encoding="utf-8"))
    data["cuts"][0]["avoid"] = [[0, .75, 1, 1]]
    atomic_json(material / "cuts.json", data)
    info = draft.render(material, out, font=font, sheet_only=True, placement_pages=True, guides=True)
    assert "縦書き不可" in draft_summary.preview(info)
    assert info["placement_pages"][0]["rows"][0]["overlaps_avoid"] == ["bottom"]
    assert (out / "layout.01.jpg").is_file()


def test_placement_pages_check_target_and_cli(draft_inputs, capsys):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    for kwargs in ({}, {"sheet_only": True, "compare_layouts": ["top", "bottom"]}):
        with pytest.raises(PipelineError, match="placement-pages"):
            draft.render(material, out, placement_pages=True, font=font, **kwargs)
        assert not out.exists()
    out.mkdir()
    (out / "layout.01.jpg").write_bytes(b"unrelated")
    with pytest.raises(PipelineError, match="layout.01.jpg"):
        draft.render(material, out, sheet_only=True, placement_pages=True, font=font)
    assert (out / "layout.01.jpg").read_bytes() == b"unrelated"
    assert not (out / "layout.jpg").exists()
    assert main(["fx", "draft", str(material), str(out), "--font", str(font), "--force", "--brief",
                 "--sheet-only", "--placement-pages", "--show-lines", "line"]) == 0
    assert "layout.01.jpg" in capsys.readouterr().out


def test_draft_copy_receipt_matches_the_final_files_and_keeps_operator_details_out_of_stdout(
    draft_inputs, tmp_path, capsys,
):
    from mv_pipeline.cli import main

    material, work, font = draft_inputs
    origin = draft.render(material, work, font=font, review=True, cut_sheet=True)
    dest = tmp_path / "receipt"
    args = ["fx", "draft-copy", str(work), str(dest), "--receipt", "--note", "見本を確認",
            "--tool", "波形ビューワー", "--tool", "別のプレーヤー",
            "--skipped", " 端末での再生 ", "--skipped", "会場での試聴"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert not any(s in text for s in ("見本を確認", "波形ビューワー", "会場での試聴", tmp_path.name))
    receipt = json.loads(text)
    assert receipt["matched_output_files"] == ["draft.mp4", "report.json"]
    assert {p.name for p in dest.iterdir()} == set(receipt["matched_output_files"])
    assert receipt["video_sha256"] == sha256(dest / draft.VIDEO) == origin["video_sha256"]
    assert receipt["report_sha256"] == sha256(dest / draft.REPORT) != origin["report_sha256"]
    assert sha256(work / draft.REPORT) == origin["report_sha256"]
    expected = json.loads((work / draft.REPORT).read_bytes())
    expected["tools"] += ["Orpheus mv fx draft-copy", "作業者申告 波形ビューワー", "作業者申告 別のプレーヤー"]
    expected["skipped"] += ["未実施（作業者） 端末での再生", "未実施（作業者） 会場での試聴"]
    expected["notes"].append("確認メモ（作業者） 見本を確認")
    assert json.loads((dest / draft.REPORT).read_bytes()) == expected
    assert receipt["report_counts"] == {k: len(v) for k, v in expected.items()}
    assert receipt["notes_added"] == 1 and receipt["matched_review_files"] is True
    assert receipt["human_review"] == "pending"


def test_draft_copy_additions_without_receipt_leave_the_existing_response_intact(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    original = draft.render(material, work, font=font)
    baseline = tmp_path / "baseline"
    marked = tmp_path / "marked"
    a = copy_draft(work, baseline)
    b = copy_draft(work, marked, tools=["viewer"], skipped=["sync"])
    assert set(a) == set(b) == {"video", "report", "video_sha256", "notes_added", "matched_review_files",
                                "human_review"}
    assert original["report_sha256"] == sha256(baseline / draft.REPORT)
    expected = json.loads((baseline / draft.REPORT).read_bytes())
    expected["tools"].append("作業者申告 viewer")
    expected["skipped"].append("未実施（作業者） sync")
    assert expected == json.loads((marked / draft.REPORT).read_bytes())


@pytest.mark.parametrize("field,bad", [("tools", [" "]), ("tools", "tool"), ("skipped", [1]), ("skipped", [""])])
def test_draft_copy_rejects_malformed_operator_additions_before_writing(tmp_path, field, bad):
    from mv_pipeline.fx.draft_copy import copy_draft

    dest = tmp_path / "view"
    with pytest.raises(PipelineError, match="空でない"):
        copy_draft(tmp_path / "work", dest, receipt=True, **{field: bad})
    assert not dest.exists()


@pytest.mark.parametrize("changed", ["draft.mp4", "report.json", "unrelated.txt"])
def test_draft_copy_receipt_checks_the_installed_files_and_leaves_foreign_edits_alone(
    draft_inputs, tmp_path, monkeypatch, changed,
):
    from mv_pipeline import creation
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    original = draft.render(material, work, font=font)
    dest = tmp_path / "view"
    install = creation._install_file
    marker = b"changed by another writer"

    def install_and_change(src, dst):
        install(src, dst)
        if (dest / draft.VIDEO).exists() and (dest / draft.REPORT).exists():
            (dest / changed).write_bytes(marker)

    monkeypatch.setattr(creation, "_install_file", install_and_change)
    with pytest.raises(PipelineError, match="コピー先の照合に失敗"):
        copy_draft(work, dest, receipt=True)
    assert (dest / changed).read_bytes() == marker
    assert sha256(work / draft.VIDEO) == original["video_sha256"]
    assert sha256(work / draft.REPORT) == original["report_sha256"]


@pytest.mark.parametrize("review", [False, True])
def test_draft_copy_preserves_verified_originals_and_adds_optional_notes(draft_inputs, tmp_path, capsys, review):
    from mv_pipeline.cli import main

    material, work, font = draft_inputs
    result = draft.render(material, work, font=font, review=review)
    dest = tmp_path / "試写"
    dest.mkdir()
    original = {p.name: sha256(p) for p in work.iterdir() if p.name != ".lock"}
    notes = ["--note", "配置を確認", "--note", "同期は試聴待ち"] if review else []
    assert main(["fx", "draft-copy", str(work), str(dest), *notes]) == 0
    copied = json.loads(capsys.readouterr().out)
    assert copied["matched_review_files"] is review
    assert copied["notes_added"] == len(notes) // 2
    assert copied["human_review"] == "pending"
    assert sha256(dest / draft.VIDEO) == copied["video_sha256"] == result["video_sha256"]
    assert {p.name for p in dest.iterdir()} == {draft.VIDEO, draft.REPORT}
    assert (dest / draft.VIDEO).stat().st_nlink == 1
    expected = json.loads((work / draft.REPORT).read_bytes())
    expected["notes"].extend(f"確認メモ（作業者） {note}" for note in notes[1::2])
    assert json.loads((dest / draft.REPORT).read_bytes()) == expected
    assert str(work) not in (dest / draft.REPORT).read_text(encoding="utf-8")
    if not notes:
        assert sha256(dest / draft.REPORT) == result["report_sha256"]
    assert original == {p.name: sha256(p) for p in work.iterdir() if p.name != ".lock"}
    assert main(["fx", "draft-copy", str(work), str(dest)]) != 0
    assert sha256(dest / draft.VIDEO) == result["video_sha256"]


@pytest.mark.parametrize("name", [draft.VIDEO, draft.SHEET, draft.LYRIC_SHEET, draft.REPORT])
def test_draft_copy_rejects_changed_artifacts(draft_inputs, tmp_path, name):
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    draft.render(material, work, font=font, review=True)
    dest = tmp_path / "view"
    (work / name).write_bytes(b"changed")
    with pytest.raises(PipelineError, match="一致しません"):
        copy_draft(work, dest)
    assert not (dest / draft.VIDEO).exists() and not (dest / draft.REPORT).exists()


def test_draft_copy_ignores_evidence_paths_and_refuses_invalid_records(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    original = draft.render(material, work, font=font, review=True)
    dest = tmp_path / "view"
    for fields in ({"technical_pass": False}, {"verification": {"pass": False}},
                   {"review": []}, {"schema_version": "unknown"}):
        atomic_json(work / draft.EVIDENCE, {**original, **fields})
        with pytest.raises(PipelineError):
            copy_draft(work, dest)
    atomic_json(work / draft.EVIDENCE, {**original, "video": str(material / "audio.wav"), "report": "missing"})
    copied = copy_draft(work, dest)
    assert sha256(dest / draft.VIDEO) == copied["video_sha256"] == original["video_sha256"]


def test_draft_copy_protects_source_lock_and_destination(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    result = draft.render(material, work, font=font)
    dest = tmp_path / "view"
    for output in (work, work / "nested", tmp_path):
        with pytest.raises(PipelineError, match="重ならない"):
            copy_draft(work, output)
    with pytest.raises(PipelineError, match="確認メモ"):
        copy_draft(work, dest, notes=[" "])
    with draft.project_lock(dest), pytest.raises(PipelineError, match="使用中"):
        copy_draft(work, dest)
    (dest / "unrelated.txt").write_bytes(b"keep")
    with pytest.raises(PipelineError, match="空のフォルダー"):
        copy_draft(work, dest)
    assert (dest / "unrelated.txt").read_bytes() == b"keep"
    assert sha256(work / draft.VIDEO) == result["video_sha256"]


def test_draft_copy_rolls_back_both_files_on_publish_failure(draft_inputs, tmp_path, monkeypatch):
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    result = draft.render(material, work, font=font)
    dest = tmp_path / "view"
    from mv_pipeline import creation

    install = creation._install_file
    committed = []

    def fail_on_second(src, dst):
        if committed:
            raise OSError("publish second")
        install(src, dst)
        committed.append(dst)

    monkeypatch.setattr(creation, "_install_file", fail_on_second)
    with pytest.raises(OSError, match="publish second"):
        copy_draft(work, dest, notes=["次の試写で確認"])
    assert not (dest / draft.REPORT).exists() and not (dest / draft.VIDEO).exists()
    assert sha256(work / draft.VIDEO) == result["video_sha256"]


def test_draft_copy_needs_no_optional_packages_or_subprocesses(draft_inputs, tmp_path):
    import sys

    material, work, font = draft_inputs
    draft.render(material, work, font=font, review=True)
    dest = tmp_path / "without-extras"
    program = """
import sys
sys.path.insert(0, sys.argv[1])
from mv_pipeline.cli import main
assert main(["fx", "draft-copy", sys.argv[2], sys.argv[3]]) == 0
assert main(["fx", "draft-copy", sys.argv[2], sys.argv[3] + "-receipt", "--receipt", "--tool", "viewer"]) == 0
assert not {"cv2", "numpy", "PIL"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-IBS", "-X", "utf8", "-c", program,
                    str(Path(draft.__file__).resolve().parents[2]), str(work), str(dest)],
                   check=True, capture_output=True, timeout=30)
    assert sha256(dest / draft.VIDEO) == sha256(work / draft.VIDEO)


def test_draft_copy_refuses_changed_evidence_during_copy(draft_inputs, tmp_path, monkeypatch):
    from mv_pipeline.fx import draft_copy

    material, work, font = draft_inputs
    result = draft.render(material, work, font=font)
    dest = tmp_path / "view"
    copy = draft_copy.shutil.copyfile

    def edit_after_copy(source, output):
        copy(source, output)
        if Path(source).name == draft.VIDEO:
            atomic_json(work / draft.EVIDENCE, {**result, "technical_pass": False})

    monkeypatch.setattr(draft_copy.shutil, "copyfile", edit_after_copy)
    with pytest.raises(PipelineError, match="一致しません"):
        draft_copy.copy_draft(work, dest)
    assert not (dest / draft.REPORT).exists() and not (dest / draft.VIDEO).exists()


def test_draft_copy_does_not_follow_existing_lock_hardlink(draft_inputs, tmp_path):
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    draft.render(material, work, font=font)
    dest = tmp_path / "view"
    dest.mkdir()
    marker = tmp_path / "external"
    marker.write_bytes(b"")
    try:
        (dest / ".lock").hardlink_to(marker)
    except OSError:
        pytest.skip("ハードリンクを作れない環境")
    with pytest.raises(PipelineError, match="空のフォルダー"):
        copy_draft(work, dest)
    assert marker.read_bytes() == b""


@pytest.mark.parametrize("new_name", [draft.REPORT, draft.VIDEO])
def test_draft_copy_never_replaces_a_file_created_during_publication(draft_inputs, tmp_path, monkeypatch, new_name):
    from mv_pipeline import creation
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    draft.render(material, work, font=font, review=True)
    dest = tmp_path / "view"
    install = creation._install_file

    def concurrent_create(src, dst):
        if dst.name == new_name:
            dst.write_bytes(b"other writer")
        return install(src, dst)

    monkeypatch.setattr(creation, "_install_file", concurrent_create)
    with pytest.raises(PipelineError):
        copy_draft(work, dest)
    assert list(dest.iterdir()) == [dest / new_name]
    assert (dest / new_name).read_bytes() == b"other writer"


def test_draft_copy_second_writer_cannot_interrupt_the_first(draft_inputs, tmp_path, monkeypatch):
    from mv_pipeline.fx import draft_copy

    material, work, font = draft_inputs
    original = draft.render(material, work, font=font)
    dest = tmp_path / "view"
    copy = draft_copy.shutil.copyfile

    def compete(src, dst):
        if Path(src).name == draft.REPORT:
            with pytest.raises(PipelineError, match="使用中"):
                draft_copy.copy_draft(work, dest, notes=["別の処理"])
        return copy(src, dst)

    monkeypatch.setattr(draft_copy.shutil, "copyfile", compete)
    draft_copy.copy_draft(work, dest)
    assert {p.name for p in dest.iterdir()} == {draft.VIDEO, draft.REPORT}
    assert sha256(dest / draft.REPORT) == original["report_sha256"]


def test_draft_copy_with_linkless_destination_has_only_two_files(draft_inputs, tmp_path, monkeypatch):
    from mv_pipeline import creation
    from mv_pipeline.fx.draft_copy import copy_draft

    material, work, font = draft_inputs
    original = draft.render(material, work, font=font)
    dest = tmp_path / "view"

    def unavailable(*args):
        raise OSError("no hard links")

    monkeypatch.setattr(creation.os, "link", unavailable)
    copy_draft(work, dest, notes=["手動で同期を確認"])
    assert {p.name for p in dest.iterdir()} == {draft.VIDEO, draft.REPORT}
    assert sha256(dest / draft.VIDEO) == original["video_sha256"]
    assert sha256(work / draft.REPORT) == original["report_sha256"]


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_motion_sheet_matches_full_compositor_before_compression(draft_inputs, motion, monkeypatch):
    from io import BytesIO

    from mv_pipeline.fx.draft_review import ReviewSheets

    material, out, font = draft_inputs
    # The middle sample of the first line falls in an incoming dissolve.
    data = {"lines": [
        {"id": "a", "text": "Yes", "start_s": 0.8, "end_s": 1.3},
        {"id": "b", "text": "No", "start_s": 1.3, "end_s": 1.9},
    ]}
    atomic_json(material / "lyrics.json", data)
    positions = [["vertical-right", "b"]]
    plan = draft.prepare(material, font=font, motion=motion, place_lines=positions)
    drawn = {line.id: {"cuts": {}, "drawn_frames": 0, "first_frame": None} for line in plan.lines}
    grid = ReviewSheets(plan, draft._Sheet(plan))
    for index, frame in enumerate(draft._frame_stream(plan, None, drawn, False)):
        grid.add(index, frame)
    expected = BytesIO()
    grid.image.save(expected, "JPEG", quality=93, subsampling=0)
    monkeypatch.setattr(draft, "_encode", lambda *args, **kwargs: pytest.fail("preview encoded a movie"))
    info = draft.render(material, out, font=font, motion=motion, place_lines=positions,
                        sheet_only=True, motion_sheet=True)
    assert (out / draft.PREVIEW).read_bytes() == expected.getvalue()
    assert info["motion_samples"] == grid.samples == [
        {"line": "a", "frames": [8, 10, 12]},
        {"line": "b", "frames": [13, 15, 18]},
    ]
    assert info["sample_frames"] == [8, 10, 12, 13, 15, 18]
    assert info["sampled_cuts"] == 2 and not info["encoded"]
    assert not any((out / name).exists() for name in (draft.VIDEO, draft.REPORT, draft.EVIDENCE, draft.LYRIC_SHEET))


def test_motion_sheet_filters_in_timeline_order_before_sampling_and_checks_unseen_lines(draft_inputs):
    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_bytes())
    cuts.update(fps=40, frames=80)
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": f"l{i}", "start_s": i / 40, "end_s": (i + 1) / 40, "text": "A"}
        for i in range(80)
    ]})
    args = dict(font=font, sheet_only=True, motion_sheet=True)
    info = draft.render(material, out, **args)
    assert len(info["motion_samples"]) == 36 and len(info["unsampled_lines"]) == 44
    assert info["motion_samples"][-1] == {"line": "l79", "frames": [79] * 3}
    assert len(info["line_layouts"]) == 80
    missed = info["unsampled_lines"][0]
    subset = draft.render(material, out, **args, show_lines=["l79", missed], force=True)
    assert [s["line"] for s in subset["motion_samples"]] == [missed, "l79"]
    assert subset["checked_lines"] == 80 and len(subset["unsampled_lines"]) == 78


def test_motion_sheet_samples_one_frame_once_and_keeps_all_checks(draft_inputs, capsys):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "one", "start_s": 0, "end_s": 0.1, "text": "A"},
        {"id": "two", "start_s": 1, "end_s": 1.2, "text": "B"},
    ]})
    opts = ["fx", "draft", str(material), str(out), "--font", str(font), "--sheet-only", "--motion-sheet"]
    assert main(opts) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["sample_frames"] == [0, 10, 11]
    assert [s["frames"] for s in doc["motion_samples"]] == [[0, 0, 0], [10, 10, 11]]
    assert [s["tile"] for s in doc["sampled_items"]] == [1, 4, 6]
    assert main([*opts, "--show-lines", "two", "--force", "--brief"]) == 0
    brief = capsys.readouterr().out
    assert "圧縮前" in brief and "開始・中央・最後 1 行（2 コマ）" in brief
    assert "全2行" in brief and "未検査" in brief and "全編復号済み" not in brief
    selected = draft.render(material, out, font=font, sheet_only=True, motion_sheet=True,
                            show_lines=["two", "two"], force=True)
    assert selected["motion_samples"] == [{"line": "two", "frames": [10, 10, 11]}]
    assert selected["unsampled_lines"] == ["one"] and selected["checked_lines"] == 2
    assert len(selected["line_layouts"]) == 2
    digest = sha256(out / draft.PREVIEW)
    for value in (["missing"], []):
        with pytest.raises(PipelineError, match="--show-lines"):
            draft.render(material, out, font=font, sheet_only=True, motion_sheet=True, show_lines=value, force=True)
        assert sha256(out / draft.PREVIEW) == digest


@pytest.mark.parametrize("options", [
    {"sheet_only": False}, {"guides": True}, {"compare_layouts": ["top"]},
    {"placement_pages": True}, {"placement_map": True}, {"review": True},
])
def test_motion_sheet_keeps_previews_separate(draft_inputs, options):
    material, out, font = draft_inputs
    with pytest.raises(PipelineError, match="--motion-sheet"):
        draft.render(material, out, font=font, motion_sheet=True, **{"sheet_only": True, **options})
    assert not out.exists()


@pytest.mark.parametrize("flags", [[], ["--motion-sheet"], ["--placement-pages"], ["--compare-layouts", "bottom", "top"]])
def test_cue_list_is_opt_in_uses_rendered_intervals_and_preserves_previews(draft_inputs, capsys, flags):
    from mv_pipeline.cli import main

    material, out, font = draft_inputs
    table = json.loads((material / "cuts.json").read_bytes())
    table["notes"] = ["全体のメモ", 10, "OK", "注意", "長い一覧の最後"]
    table["cuts"][0]["focus"] = "見せ場は中央"
    table["cuts"][1]["focus"] = {"unsupported": "隠し情報"}
    atomic_json(material / "cuts.json", table)
    args = ["fx", "draft", str(material), str(out), "--font", str(font)]
    assert main([*args, "--show-cues"]) != 0
    assert "--sheet-only" in capsys.readouterr().err
    assert not out.exists()
    args.extend(["--sheet-only", *flags])
    assert main([*args, "--brief"]) == 0
    plain = capsys.readouterr().out
    assert "見せ場は中央" not in plain and '"Draft"' not in plain and "全体のメモ" not in plain
    images = {f.name: sha256(f) for f in out.glob("*.jpg")}
    assert images and main([*args, "--force", "--show-cues"]) == 0
    cues = capsys.readouterr().out
    assert '"first" [0,10) hold 0 "images/red.png" "見せ場は中央"' in cues
    assert '"second" [10,20) hold 2 "images/blue.png" -' in cues
    assert '"line" [2,14) ＊"Draft"' in cues
    assert "隠し情報" not in cues and str(material) not in cues
    assert 'cuts.notes "全体のメモ"' in cues and "ほか2件省略" in cues and "長い一覧の最後" not in cues
    assert set(plain.splitlines()) <= set(cues.splitlines())
    assert {f.name: sha256(f) for f in out.glob("*.jpg")} == images
    assert not (out / draft.VIDEO).exists() and not (out / draft.REPORT).exists()


def test_cues_pair_source_seconds_with_rounded_frames_without_reopening_files(draft_inputs):
    from mv_pipeline.fx.draft_cues import cue_list

    material, _, font = draft_inputs
    cuts, lyrics = material / "cuts.json", material / "lyrics.json"
    cut_data, lyric_data = json.loads(cuts.read_bytes()), json.loads(lyrics.read_bytes())
    cut_data["cuts"][1].update(start_s=1.04, in_dur_s=0.25)
    lyric_data["lines"][0].update(start_s=0.20000000000000004, end_s=1.401)
    atomic_json(cuts, cut_data)
    atomic_json(lyrics, lyric_data)
    plan = draft.prepare(material, font=font)

    # The preview must agree with the inputs already used by the renderer.
    atomic_json(cuts, {})
    atomic_json(lyrics, {})
    table = cue_list(plan, ["line"])
    assert '"first" [0,10) hold 0 "images/red.png" - 0 0' in table
    assert '"second" [10,20) hold 2 "images/blue.png" - 1.04 0.25' in table
    assert '"line" [3,15) ＊"Draft" [0.20000000000000004,1.401)' in table


def test_cue_list_follows_selected_intersections_and_escapes_untrusted_text(draft_inputs):
    from dataclasses import replace

    from mv_pipeline.fx.draft_cues import cue_list

    material, _, font = draft_inputs
    plan = draft.prepare(material, font=font)
    text = '改行\n"台詞"\t\x1b[1m\u202e\u2028終わり'
    first = replace(plan.cuts[0], focus="長" * 200)
    second = replace(plan.cuts[1], focus="テスト")
    a = replace(plan.lines[0], id="a", start=0, end=10, text="One")
    b = replace(plan.lines[0], id="b", start=10, end=20, text=text)
    plan = replace(plan, cuts=[first, second], lines=[a, b], cue_notes=(("lyrics", "全体のメモ"),))
    table = "\n".join(cue_list(plan, ["b"]))
    assert "One" not in table and "red.png" not in table and "テスト" in table
    assert "全体のメモ" not in table and table.count("\n") == 4
    assert r'改行\n\"台詞\"\t\u001b[1m\u202e\u2028終わり' in table
    assert "長" * 63 + "…" in "\n".join(cue_list(plan, ["a"]))
    assert "テスト" not in "\n".join(cue_list(plan, ["a"]))


def test_cue_list_caps_each_section_and_can_select_a_late_line(draft_inputs):
    from dataclasses import replace

    from mv_pipeline.fx.draft_cues import cue_list

    material, _, font = draft_inputs
    plan = draft.prepare(material, font=font)
    cuts = [replace(plan.cuts[0], id=f"c{i}", start=i, end=i+1) for i in range(80)]
    lines = [replace(plan.lines[0], id=f"l{i}", start=i, end=i+1) for i in range(80)]
    plan = replace(plan, cuts=cuts, lines=lines)
    text = "\n".join(cue_list(plan))
    assert "80カット・80行" in text and "36件" in text
    assert '"l35"' in text and '"l36"' not in text and '"c36"' not in text
    brief = "\n".join(cue_list(plan, ["l79"]))
    assert '"c79"' in brief and '"l79"' in brief and '"l78"' not in brief
    assert "省略" not in brief


@pytest.mark.parametrize("position", ["top-pair", "bottom-pair"])
@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_unequal_lyric_columns_protect_only_ink_and_full_motion(draft_inputs, tmp_path, position, motion):
    from mv_pipeline.fx.draft_captions import motion_regions, paint, typesetter

    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [180, 320]
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "line", "text": "CANDLE UP", "start_s": 0.15, "end_s": 1.4},
    ]})
    layout = tmp_path / "layout.json"
    atomic_json(layout, {"line_placements": {"line": position}, "line_styles": {"line": "portrait-panel"}})
    plan = draft.prepare(material, layout=layout, font=font, motion=motion)
    line = plan.lines[0]
    glyph = typesetter(plan)(line)
    boxes = motion_regions(position, glyph, plan)
    assert boxes[0][3] < boxes[1][3]
    covered = np.zeros((320, 180), dtype=bool)
    for x, y, r, b in boxes:
        covered[y:b, x:r] = True
    record = {"cuts": {}, "drawn_frames": 0, "first_frame": None}
    for i in range(line.start, line.end):
        frame = np.full((320, 180, 3), 242, np.uint8)
        paint(frame, i, line, plan.cuts[int(i >= 10)], glyph, plan, record)
        assert (frame[~covered] == 242).all()
    # A protected area below the shorter column must stay untouched.
    x, y, r, b = boxes[0]
    zone = [x / 180, (b + 1) / 320, r / 180, boxes[1][3] / 320]
    atomic_json(layout, {**json.loads(layout.read_text("utf8")), "avoid": {k: [zone] for k in ("first", "second")}})
    sheet = draft.render(material, out, sheet_only=True, placement_pages=True, font=font, layout=layout, motion=motion)
    assert not sheet["line_layouts"][0]["overlaps_avoid"]
    assert sheet["placement_pages"][0]["rows"][0]["selected_column"] == position


def test_portrait_only_prefers_a_fitting_phrase_break_then_avoids_leading_small_kana():
    from mv_pipeline.caption_layout import split_caption

    assert split_caption("カメラ カメラ 光る道へ", len, 8, prefer_phrases=True) == ["カメラ カメラ", "光る道へ"]
    assert split_caption("花が咲くっぽい朝", len, 5, prefer_phrases=True)[1][0] != "っ"
    assert split_caption("花が咲くっぽい朝", len, 5)[1][0] == "っ"
    assert split_caption("あ あいうえおかきくけ", len, 6, prefer_phrases=True)[0] != "あ"


@pytest.mark.parametrize("motion", ["flow", "slide"])
def test_portrait_travel_uses_the_same_short_edge_as_ink(draft_inputs, tmp_path, motion):
    from dataclasses import replace

    from mv_pipeline.fx.draft_captions import motion_regions, paint, typesetter

    material, _, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [180, 480]
    atomic_json(material / "cuts.json", cuts)
    plan = draft.prepare(material, font=font, motion=motion)
    glyph = typesetter(plan)
    line = replace(plan.lines[0], placement="top", style="portrait")
    compact = glyph(line)
    assert compact.slide == 3
    assert glyph(replace(line, style=None)).slide == 8
    x, y, r, b = motion_regions("top", compact, plan)[0]
    assert y == round(0.04 * 480)
    record = {"cuts": {}, "drawn_frames": 0, "first_frame": None}
    for i in range(line.start, line.end):
        frame = np.zeros((480, 180, 3), np.uint8)
        paint(frame, i, line, plan.cuts[int(i >= 10)], compact, plan, record)
        assert np.any(frame[y:b, x:r])
        frame[y:b, x:r] = 0
        assert not np.any(frame)


@pytest.mark.parametrize("protected", [None, [0, 0, 1, 1], [0.4, 0.47, 0.61, 0.53]])
def test_fit_tries_other_sizes_when_standard_ink_cannot_render(draft_inputs, tmp_path, protected):
    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [180, 320]
    if protected:
        for cut in cuts["cuts"]:
            cut["avoid"] = [protected]
    atomic_json(material / "cuts.json", cuts)
    line = {"id": "line", "text": "Draft your own story today", "start_s": 0, "end_s": 1.4, "section": "chorus"}
    atomic_json(material / "lyrics.json", {"lines": [line]})
    opts = dict(font=font, sheet_only=True, placement_pages=True, auto_place=True)
    for forbidden in ({}, {"caption_rescue": "panel"}, {"caption_rescue": "fit", "place_lines": [["top", "line"]]}):
        with pytest.raises(PipelineError, match="line"):
            draft.render(material, out, **opts, **forbidden)
    sheet = draft.render(material, out, caption_rescue="fit", **opts)
    row = json.loads((out / "placement.json").read_text("utf8"))["lines"][0]
    layout = out / "auto-layout.json"
    assert json.loads(layout.read_text("utf8"))["line_styles"] == {"line": "portrait"}
    if protected and protected[0] > 0:
        assert row["status"] == "selected" and "preview" not in row
        assert sheet["auto_placement"]["selected"] == 1
    else:
        assert row["status"] == "review" and row["placement"] is None
        assert row["reason"] == ("no_candidate" if protected else "missing_geometry")
        assert row["preview"] == {"placement": "bottom", "style": "portrait"}
        assert sheet["auto_placement"]["review_ids"] == ["line"]
    replay = draft.render(material, tmp_path / "replay", font=font, layout=layout, sheet_only=True, placement_pages=True)
    assert replay["line_layouts"] == sheet["line_layouts"]


def test_fit_cannot_turn_unrenderable_text_into_a_preview(draft_inputs):
    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    atomic_json(material / "cuts.json", {**cuts, "size": [180, 320]})
    line = {"id": "line", "text": "W" * 110, "start_s": 0, "end_s": 1.4, "section": "chorus"}
    atomic_json(material / "lyrics.json", {"lines": [line]})
    with pytest.raises(PipelineError, match="line"):
        draft.render(material, out, font=font, sheet_only=True, auto_place=True, caption_rescue="fit-panel")
    assert not (out / "auto-layout.json").exists()


def test_extra_placement_column_only_for_saved_line_choices(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    layout = tmp_path / "corners.json"
    # An implicit corner while avoiding a centre strip, and the same corner
    # saved explicitly on the entire line. Only the second needs a new column.
    area = [[0.45, 0.0, 0.55, 1.0]]
    atomic_json(layout, {"avoid": {k: area for k in ("first", "second")}})
    params = dict(font=font, layout=layout, sheet_only=True, placement_pages=True)
    preview = draft.render(material, out, **params)
    position = preview["line_layouts"][0]["placement"]
    assert position in ("bottom-left", "bottom-right", "top-left", "top-right")
    assert all("selected_column" not in row for row in preview["placement_pages"][0]["rows"])
    target = tmp_path / "saved"
    explicit = draft.render(material, target, place_lines=[[position, "line"]], **params)
    assert all(row["selected_column"] == position for row in explicit["placement_pages"][0]["rows"])
    with Image.open(out / "layout.01.jpg") as before, Image.open(target / "layout.01.jpg") as after:
        assert before.width * 5 == after.width * 4


@pytest.mark.parametrize("motion", ["flow", "slide"])
@pytest.mark.parametrize("color,style", [("black", "third"), ("white", "third-panel")])
def test_last_resort_two_phrases_replay_at_full_height(draft_inputs, tmp_path, motion, color, style):
    from mv_pipeline.fx.draft_captions import typesetter

    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [400, 224]
    for cut in cuts["cuts"]:
        cut["avoid"] = [[0.41, 0, 1, 1], [0, 0, 1, 0.64]]
        Image.new("RGB", (400, 224), color).save(material / cut["image"])
    atomic_json(material / "cuts.json", cuts)
    lyrics = {"lines": [{"id": "line", "text": "SMOOTH VOCAL", "start_s": 0.15, "end_s": 1.4}]}
    atomic_json(material / "lyrics.json", lyrics)
    opts = dict(font=font, motion=motion, sheet_only=True, auto_place=True)
    assert draft.render(material, tmp_path / "ordinary", **opts)["auto_placement"]["review"] == 1
    assert draft.render(material, tmp_path / "backing", **opts, caption_rescue="panel")["auto_placement"]["review"] == 1
    fit = draft.render(material, out, **opts, caption_rescue="fit-panel", placement_pages=True)
    assert fit["auto_placement"]["selected"] == 1
    layout = out / "auto-layout.json"
    plan = draft.prepare(material, layout=layout, font=font, motion=motion)
    line, = plan.lines
    assert (line.placement, line.style, line.text) == ("bottom-left", style, "SMOOTH VOCAL")
    assert (line.start, line.end) == (2, 14)
    glyph = typesetter(plan)(line)
    assert glyph.min_ink_height >= 224 * 0.08 and glyph.image.width <= 400 // 3
    replay = draft.render(material, tmp_path / "replay", layout=layout, **opts, placement_pages=True)
    assert replay["auto_placement"]["manual"] == 1 and replay["line_layouts"] == fit["line_layouts"]
    assert sha256(out / "layout.01.jpg") == sha256(tmp_path / "replay/layout.01.jpg")
    record = {"line": {"cuts": {}, "drawn_frames": 0, "first_frame": None}}
    for index, frame in enumerate(draft._frame_stream(plan, None, record, False)):
        changed = np.any(frame != (0 if color == "black" else 255), axis=2)
        assert changed.any() == (line.start <= index < line.end)
        assert not changed[:, 164:].any() and not changed[:144].any()
    vertical = draft.prepare(material, font=font, layout=layout, place_lines=[("vertical-left", "line")])
    assert vertical.lines[0].style == ("panel" if color == "white" else None)
    candidates = draft.prepare_candidates(material, ["top-left", "vertical-left"], font=font, layout=layout)
    assert candidates[0][1].lines[0].style == style and candidates[1][1].lines == vertical.lines


def test_two_row_style_requires_two_horizontal_phrases_and_keeps_author_breaks(draft_inputs, tmp_path):
    material, out, font = draft_inputs
    layout = tmp_path / "layout.json"
    lyrics = material / "lyrics.json"
    for text, pos in [("BLUE", "bottom"), ("A B C", "bottom"), ("A\nB", "bottom"), ("A B", "vertical-left")]:
        atomic_json(lyrics, {"lines": [{"id": "line", "text": text, "start_s": 0, "end_s": 1}]})
        atomic_json(layout, {"line_placements": {"line": pos}, "line_styles": {"line": "third"}})
        with pytest.raises(PipelineError, match="third"):
            draft.prepare(material, font=font, layout=layout)
    # No geometry. Even a valid two-phrase split must remain unresolved.
    trial = draft.render(material, out, font=font, auto_place=True, caption_rescue="fit-panel", sheet_only=True)
    assert trial["auto_placement"]["review"] == 1
    row = json.loads((out / "placement.json").read_text("utf8"))["lines"][0]
    assert row["missing"] and "third_candidates" not in row


@pytest.mark.parametrize("width,expected", [(0.23, "portrait"), (0.35, "third")])
def test_square_keeps_height_and_prefers_one_corner_before_separate_columns(draft_inputs, width, expected):
    from mv_pipeline.fx.draft_captions import motion_regions, typesetter

    material, out, font = draft_inputs
    cuts = json.loads((material / "cuts.json").read_text("utf8"))
    cuts["size"] = [224, 224]
    for cut in cuts["cuts"]:
        cut["avoid"] = [[width, 0, 1 - width, 1], [0, 0.42, 1, 0.58]]
    atomic_json(material / "cuts.json", cuts)
    atomic_json(material / "lyrics.json", {"lines": [
        {"id": "line", "text": "AA BB", "start_s": 0, "end_s": 2, "section": "chorus"}
    ]})
    report = draft.render(material, out, font=font, auto_place=True, caption_rescue="fit", sheet_only=True)
    assert report["auto_placement"]["selected"] == 1
    plan = draft.prepare(material, layout=out / "auto-layout.json", font=font)
    line, = plan.lines
    assert line.style == expected
    glyph = typesetter(plan)(line)
    assert glyph.min_ink_height >= 224 * 0.12
    regions = motion_regions(line.placement, glyph, plan)
    assert len(regions) == (2 if expected == "portrait" else 1)
    for x, y, r, b in regions:
        assert (r <= width * 224 or x >= (1 - width) * 224) and (b <= 0.42 * 224 or y >= 0.58 * 224)
