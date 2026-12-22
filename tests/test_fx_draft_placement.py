"""`mv fx draft`: 歌詞の自動配置（保護範囲・句の分割・縦横の組み替え）。"""
import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from fx_draft_inputs import draft_inputs as draft_inputs

from mv_pipeline.fx import draft
from mv_pipeline.io import PipelineError, atomic_json, sha256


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
