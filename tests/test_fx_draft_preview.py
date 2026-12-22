"""`mv fx draft`: 下見の一覧（配置図・ページ・出入り・歌詞の表）と縦書き。"""
import json

import numpy as np
import pytest
from PIL import Image, ImageFont

pytest.importorskip("cv2")

from fx_draft_inputs import draft_inputs as draft_inputs

from mv_pipeline.fx import draft
from mv_pipeline.io import PipelineError, atomic_json, sha256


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
