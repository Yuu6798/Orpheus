"""検品範囲の表示の回帰。合成動画・ローカル応答だけで、VLMや実素材の精度は測らない。"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from mv_pipeline.inspection import CATEGORIES, config, demo, report, run, video, vlm  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402


@pytest.mark.parametrize("kind", ["box", "key"])
def test_a_fixed_roi_does_not_claim_to_measure_person_geometry(monkeypatch, kind):
    info = {"width": 160, "height": 120, "fps": 24.0, "matrix": "bt709", "codec": "raw"}
    frames = []
    for index in range(30):
        image = np.full((120, 160, 3), (0, 255, 0), np.uint8)
        if index == 15:
            image[15:105, 40:120] = (255, 0, 0)
        else:
            image[35:85, 60:100] = (255, 0, 0)
        frames.append(image)
    monkeypatch.setattr(video, "frames", lambda path, size, info, start=0, end=None:
                        ((index, frames[index]) for index in range(start, end)))
    foreground = ({"kind": "box", "box": [0.1, 0.1, 0.9, 0.9]} if kind == "box" else
                  {"kind": "key", "key": {"color": [0, 255, 0], "tolerance": 0.22, "softness": 0.12}})
    clip = {"id": "test", "path": Path("synthetic.mp4"), "rel": "synthetic.mp4", "info": info,
            "inspected": [0, 30], "foreground": foreground, "fps": 24.0}
    cfg = SimpleNamespace(analysis_width=160, checks=CATEGORIES, thresholds=config.THRESHOLDS, extras=())
    skipped = []
    found, signals = run._measure(clip, cfg, [], skipped, lambda _: None, None, None)
    checks = {item["check"] for item in signals}
    missing = {item["check"] for item in skipped}
    assert found.has_foreground and np.nanmax(found.flow) > 0
    if kind == "box":
        assert {"shape", "motion.position", "continuity.vanish"} <= missing
        assert not {"area_pop", "silhouette_pop", "fragment", "teleport", "jitter", "vanish"} & checks
        assert "costume" not in missing and "costume_pop" in checks
        assert "motion_spike" in checks
        assert all(item["unit"] == "指定枠の高さ/コマ" for item in signals if item["check"] == "motion_spike")
        assert clip["present_frames"] is None and not found.has_person_mask
    else:
        assert not missing and found.has_person_mask and clip["present_frames"] == 30
        assert any(item["check"] == "area_pop" and item["frames"] == [15, 16] for item in signals)


@pytest.fixture(scope="module")
def clean_packet(tmp_path_factory):
    directory = tmp_path_factory.mktemp("inspect_coverage")
    demo.create(directory, anomalies=[])
    result, out = run.run(directory / "inspect.json", directory / "packet", vlm_packet=True)
    request_bytes = (out / "vlm" / "request.json").read_bytes()
    return directory, result, out, json.loads(request_bytes), hashlib.sha256(request_bytes).hexdigest()


def test_vlm_packet_waits_for_a_response_and_does_not_claim_completed_review(clean_packet):
    _, result, out, request, _ = clean_packet
    coverage = result["vlm"]["coverage"]
    assert coverage["requested"] == coverage["unreviewed"] == len(request["frames"]) == 4
    assert coverage["reviewed"] == 0 and not coverage["complete"] and coverage["basis"] == "awaiting_response"
    assert coverage["scope"] == "selected_frames" and result["overall"] == "clean_with_skips"
    assert {item["check"] for item in result["skipped"]} == {"vlm"}
    assert result["manual_sheets"] and "未確認 4" in run.brief(result, out)


@pytest.mark.parametrize("unreviewed", [0, 1, 4])
def test_vlm_response_coverage_reaches_overall_text_and_json(clean_packet, tmp_path, unreviewed):
    directory, _, _, request, request_hash = clean_packet
    response = {"schema_version": vlm.RESPONSE_SCHEMA, "tool": {"name": "local-test"},
                "request_sha256": request_hash, "findings": [],
                "x_unreviewed": [{"frame_id": item["id"], "reason": "local synthetic refusal"}
                                 for item in request["frames"][:unreviewed]]}
    path = tmp_path / "response.json"
    path.write_text(json.dumps(response), encoding="utf-8")
    result, out = run.run(directory / "inspect.json", tmp_path / "out", vlm_response=path)
    coverage = result["vlm"]["coverage"]
    assert (coverage["requested"], coverage["reviewed"], coverage["unreviewed"]) == (4, 4 - unreviewed, unreviewed)
    assert coverage["complete"] is (unreviewed == 0) and coverage["basis"] == "response_contract"
    assert result["overall"] == ("clean_with_skips" if unreviewed else "clean")
    assert len(result["skipped"]) == bool(unreviewed)
    assert coverage == run.summarize(result, out)["vlm_coverage"]
    assert f"未確認 {unreviewed}" in run.brief(result, out)
    assert f"未確認 {unreviewed}" in (out / "inspect_report.md").read_text(encoding="utf-8")
    assert bool(result["manual_sheets"]) is bool(unreviewed)
    if unreviewed:
        assert "vlm" in result["manual_sheets"][0]["skipped"]
        assert coverage["unreviewed_frames"][0]["reason"] == "local synthetic refusal"


def test_vlm_not_requested_does_not_create_a_missing_check(clean_packet, tmp_path):
    directory, *_ = clean_packet
    result, out = run.run(directory / "inspect.json", tmp_path / "out")
    assert result["overall"] == "clean" and not result["skipped"]
    assert result["vlm"] == {"status": "not_run"}
    assert run.summarize(result, out)["vlm_coverage"] is None


def test_legacy_unbound_response_keeps_findings_without_claiming_coverage(clean_packet, tmp_path):
    directory, _, _, request, _ = clean_packet
    response = {"schema_version": vlm.RESPONSE_SCHEMA, "tool": {"name": "legacy"},
                "findings": [{"frame_id": request["frames"][0]["id"], "category": "shape", "description": "synthetic finding"}]}
    path = tmp_path / "response.json"
    path.write_text(json.dumps(response), encoding="utf-8")
    result, out = run.run(directory / "inspect.json", tmp_path / "out", vlm_response=path, vlm_legacy=True)
    assert result["events"] and result["vlm"]["legacy_response"]
    coverage = run.summarize(result, out)["vlm_coverage"]
    assert coverage["reviewed"] == 0 and coverage["unreviewed"] == 4 and not coverage["complete"]
    assert coverage["basis"] == "legacy_unbound_response" and result["skipped"][0]["check"] == "vlm"


@pytest.mark.parametrize("missing,findings,message", [
    ("all", [], "形が違います"),
    ([{"frame_id": "other@0", "reason": "unseen"}], [], "依頼に無い"),
    ([{"frame_id": "c@0", "reason": "unseen"}] * 2, [], "重複"),
    ([{"frame_id": "c@0", "reason": 1}], [], "形が違います"),
    ([{"frame_id": "c@0", "reason": "unseen"}],
     [{"frame_id": "c@0", "category": "shape", "description": "seen"}], "両方"),
])
def test_invalid_or_contradictory_vlm_coverage_is_rejected(tmp_path, missing, findings, message):
    request = {"frames": [{"id": "c@0", "clip": "c", "frame": 0}]}
    response = {"schema_version": vlm.RESPONSE_SCHEMA, "tool": {"name": "test"},
                "request_sha256": "f" * 64, "findings": findings, "x_unreviewed": missing}
    path = tmp_path / "response.json"
    path.write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises(PipelineError, match=message):
        vlm.read_response(path, request, "f" * 64)


def test_missing_color_priority_increases_with_the_deficit_and_keeps_zero():
    def event(name, value):
        return {"id": name, "clip": "c", "frames": [0, 1],
                "signals": [{"check": "reference_missing", "value": value, "threshold": 0.05}],
                "cue_context": {"status": "unexplained", "unexplained_signals": [0]}}
    absent = event("absent", 0.0)
    partial = [event(f"partial-{i}", 0.04) for i in range(30)]
    assert report.review_priority(absent) > report.review_priority(event("half", 0.025)) > report.review_priority(partial[0])
    first = report.review_first([absent, *partial])
    assert len(first) == 30 and first[0]["id"] == "absent"
