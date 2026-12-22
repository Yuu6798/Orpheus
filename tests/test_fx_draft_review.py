"""`mv fx draft`: 書き出した動画の検査（--review・--cut-sheet）と受け渡し（draft-copy）。"""
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from fx_draft_inputs import draft_inputs as draft_inputs

from mv_pipeline import media
from mv_pipeline.fx import draft
from mv_pipeline.io import PipelineError, atomic_json, sha256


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
