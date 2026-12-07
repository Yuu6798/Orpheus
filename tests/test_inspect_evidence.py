"""証拠の画素・コマ番号・未実施からの閲覧導線。合成素材だけで、実素材の検出性能は測らない。"""
import hashlib
import json
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from mv_pipeline.inspection import demo, evidence, report, run, video  # noqa: E402
from mv_pipeline.io import PipelineError, read_json, sha256  # noqa: E402


def _event(region, frame=0):
    return {"id": "clip-F01", "clip": "clip", "frames": [frame, frame + 1], "peak": frame, "region": region,
            "signals": [{"check": "fragment", "peak": frame, "region": region}]}


def _clip(path, width, height, count=1):
    return {"id": "clip", "path": path, "rel": path.name, "sha256": sha256(path), "fps": 24.0,
            "frames_total": count, "inspected": [0, count], "analysis_size": [320, 180],
            "info": {"width": width, "height": height, "matrix": "bt709"}}


def test_small_evidence_crop_keeps_source_pixels_and_records_information(tmp_path):
    """320pxの解析絵では消える1pxの模様を、元の1920px画像から拡大なしで残す。"""
    y, x = np.indices((1080, 1920))
    source = np.stack(((x % 2) * 255, (y % 2) * 255, ((x + y) % 2) * 255), axis=2).astype(np.uint8)
    path = tmp_path / "detail.png"
    Image.fromarray(source).save(path)
    event = _event([0.25, 0.25, 0.3125, 0.3125])
    out = tmp_path / "out"
    assert evidence.write(out, [_clip(path, 1920, 1080)], [event], {"segments": []}, {}, []) == []
    row = event["evidence_frames"][0]
    crop = row["crop"]
    assert crop["analysis_box_px"] == [80, 45, 100, 56.25]
    assert crop["source_box_px"] == [468, 262, 612, 346]
    assert crop["source_size"] == [1920, 1080] and crop["source_crop_size"] == crop["size"] == [144, 84]
    assert crop["source_pixels"] == crop["output_pixels"] == 144 * 84
    assert crop["scale"] == [1.0, 1.0] and crop["upscaled"] is False
    assert np.array_equal(video.load_rgb(out / crop["path"]), source[262:346, 468:612])
    assert row["full"]["size"] == [640, 360]
    assert row["source_frame_sha256"] == hashlib.sha256(source.tobytes()).hexdigest()
    assert all(sha256(out / row[k]["path"]) == row[k]["sha256"] for k in ("crop", "full"))
    links = report._evidence_links(event)
    assert f"]({crop['path']})" in links and "crop 144×84" in links and row["full"]["path"] in links


def test_margin_clips_to_source_and_large_crops_are_bounded_without_upscaling():
    geometry = evidence.crop_geometry([0.0, 0.0, 0.5, 0.5], [320, 180], [1920, 1080])
    assert geometry["source_box_px"] == [0, 0, 1056, 594]
    assert evidence.bounded(np.zeros((1080, 1920, 3), np.uint8), evidence.CROP_EDGE).shape == (720, 1280, 3)
    assert evidence.bounded(np.zeros((1600, 400, 3), np.uint8), evidence.CROP_EDGE).shape == (1280, 320, 3)
    assert evidence.bounded(np.zeros((9, 7, 3), np.uint8), evidence.CROP_EDGE).shape == (9, 7, 3)


def test_original_frames_are_written_as_they_arrive_and_vlm_boxes_stay_on_the_pointed_frame(tmp_path, monkeypatch):
    """元のコマを全部ためてから書かない。VLMの箱を前後の別のコマへ延ばさない。"""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"synthetic iterator below")
    out = tmp_path / "out"
    event = _event([0.25, 0.25, 0.3125, 0.3125], frame=1)
    event["signals"][0]["check"] = "vlm"

    def original_frames(*args, **kwargs):
        for frame in range(3):
            if frame:
                assert (out / "evidence" / f"clip-F01_f{frame - 1:06d}_crop.png").is_file()
            yield frame, np.full((1080, 1920, 3), frame * 60, np.uint8)

    monkeypatch.setattr(video, "selected_frames", original_frames)
    evidence.write(out, [_clip(path, 1920, 1080, 3)], [event], {"segments": []}, {}, [])
    rows = event["evidence_frames"]
    assert [r["frame"] for r in rows] == [0, 1, 2]
    assert [r["crop"]["region_kind"] for r in rows] == ["full_frame_no_region", "signal", "full_frame_no_region"]
    assert rows[0]["crop"]["size"] == rows[2]["crop"]["size"] == [1280, 720]
    assert rows[1]["crop"]["size"] == [144, 84]


@pytest.fixture(scope="module")
def motion_clip(tmp_path_factory):
    root = tmp_path_factory.mktemp("evidence-video")
    demo.create(root, width=144, height=256, anomalies=[])
    return root


@pytest.mark.parametrize("select_limit", [200, 2])
def test_streaming_selection_keeps_exact_decoded_frame_numbers_and_color(motion_clip, monkeypatch, select_limit):
    path = motion_clip / "clip.mp4"
    info = video.describe(path)
    wanted = [0, 11, 55, 95]
    original = video.grab(path, wanted, info, total=96)
    monkeypatch.setattr(video, "SELECT_LIMIT", select_limit)
    with closing(video.selected_frames(path, [*wanted, -1, 96, 11], info, total=96)) as frames:
        got = dict(frames)
    assert list(got) == wanted
    assert all(np.array_equal(got[index], original[index]) for index in wanted)


@pytest.mark.parametrize("select_limit", [200, 1])
def test_missing_source_frame_is_an_error_not_a_neighbor(motion_clip, monkeypatch, select_limit):
    path = motion_clip / "clip.mp4"
    monkeypatch.setattr(video, "SELECT_LIMIT", select_limit)
    with closing(video.selected_frames(path, [0, 200], video.describe(path), total=201)) as frames:
        assert next(frames)[0] == 0
        with pytest.raises(PipelineError, match="証拠のコマ"):
            list(frames)


def test_sample_selection_stays_in_the_inspected_window_and_adds_separated_motion_peaks():
    flow = np.full(120, np.nan)
    flow[21], flow[22], flow[91] = 20.0, 19.0, 18.0
    found = SimpleNamespace(count=120, flow=flow, frame=lambda index: 300 + index)
    rows = evidence.sample_frames(found, 24.0)
    assert [row["frame"] for row in rows if "spaced" in row["reasons"]] == [310, 330, 350, 370, 390, 410]
    assert [row["frame"] for row in rows if "motion_peak" in row["reasons"]] == [321, 391]
    assert all(300 <= row["frame"] < 420 for row in rows)


def test_zero_events_with_skipped_checks_still_has_a_manual_sheet_and_hashes(motion_clip, tmp_path):
    config = read_json(motion_clip / "inspect.json")
    config.update(foreground="none", reference=[])
    config["clips"][0].update(path=str(motion_clip / "clip.mp4"), frames=[12, 84])
    path = tmp_path / "inspect.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    result, out = run.run(path)
    assert not result["events"] and result["overall"] == "clean_with_skips"
    item = result["manual_sheets"][0]
    assert {"shape", "costume", "motion.position"} <= set(item["skipped"])
    record = read_json(out / item["record"])
    assert record["purpose"] == "manual_review_only" and record["inspected"] == [12, 84]
    assert 6 <= item["frames"] <= 8 and all(12 <= row["frame"] < 84 for row in record["frames"])
    assert len([row for row in record["frames"] if "spaced" in row["reasons"]]) == 6
    assert sha256(out / item["path"]) == item["sha256"] and sha256(out / item["record"]) == item["record_sha256"]
    assert record["source_sha256"] == result["clips"][0]["sha256"]
    assert all(sha256(out / row["full"]["path"]) == row["full"]["sha256"] for row in record["frames"])
    text = (out / "inspect_report.md").read_text(encoding="utf-8")
    assert "未実施の検査を目視する" in text and f"]({item['path']})" in text
    assert "目視シート: " + str(out / item["path"]) in run.brief(result, out)
    assert run.summarize(result, out)["manual_sheets"] == [{"clip": "demo", "path": str(out / item["path"])}]
    config["foreground"] = read_json(motion_clip / "inspect.json")["foreground"]
    path.write_text(json.dumps(config), encoding="utf-8")
    complete, _ = run.run(path)
    assert not complete["skipped"] and not complete["manual_sheets"]
    assert not (out / "manual").exists() and not (out / "evidence").exists()  # 前の実行の閲覧物を残さない


def test_failed_evidence_write_preserves_last_report_images_and_ledger(motion_clip, tmp_path, monkeypatch):
    config = read_json(motion_clip / "inspect.json")
    config.update(foreground="none", reference=[])
    config["clips"][0]["path"] = str(motion_clip / "clip.mp4")
    path = tmp_path / "inspect.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    result, out = run.run(path)
    before = {str(p.relative_to(out)): sha256(p) for p in out.rglob("*") if p.is_file() and p.name not in (run.RUNS, run.MARKER, ".lock")}
    original = evidence._image

    def broken(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("証拠を書く途中で止まった")

    monkeypatch.setattr(evidence, "_image", broken)
    with pytest.raises(RuntimeError, match="証拠を書く途中"):
        run.run(path)
    after = {str(p.relative_to(out)): sha256(p) for p in out.rglob("*") if p.is_file() and p.name not in (run.RUNS, run.MARKER, ".lock")}
    assert after == before and read_json(out / "inspect_report.json")["run"]["id"] == result["run"]["id"]
    assert [row["status"] for row in run.runs(out)] == ["succeeded", "failed"]
    assert not list(out.glob(".staging-*"))
