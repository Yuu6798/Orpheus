"""Generated imagery only. No reference footage, audio or signatures in the repository."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from fx_synth import run_cli  # noqa: E402

from mv_pipeline import encode  # noqa: E402
from mv_pipeline.decompile import ledger, segment, stage_recipe  # noqa: E402
from mv_pipeline.io import PipelineError, read_json, sha256  # noqa: E402


def scene(value):
    image = np.full((90, 160, 3), value, np.uint8)
    image[12:76, 56:104] = (178, 124, 57)
    return image


def test_supplied_and_detected_are_distinct_and_replay(tmp_path):
    frames = []
    starts = list(range(0, 360, 30))
    for i in range(360):
        v = scene((21, 30, 203) if i // 30 % 2 else (236, 121, 25))
        if i in (6, 69, 70):
            v[:] = 255
        frames.append(v)
    src = tmp_path / "input.mp4"
    encode.write_video(src, iter(frames), (160, 90), 24, 15, 360)
    outs = [tmp_path / name for name in ("one", "two", "edit")]
    args = ["decompile", src, "--category", "self_rendered", "--creator-signature", "test"]
    for root in outs:
        extra = ["--starts", 0, 10, 90, 359] if root == outs[-1] else []
        code, res, err = run_cli(*args, "--out", root, *extra)
        assert code == 0, err
        record = read_json(root / "video_ledger.json")
        assert res["accepted"] is record["accepted"] is False
        assert record["segmentation"]["detected_starts"] == starts
        assert record["source_provenance"] == dict(
            creator_signature="test",
            source_sha256=sha256(src),
            category="self_rendered",
            fps=24,
            total_frames=360,
            resolution=[160, 90],
        )
        assert [e["frame_range"] for e in record["events"]] == [[6, 6], [69, 70]]
        assert record["beat_origin"] == "silent"
        assert record["anchors_sha256"] == sha256(root / "key_anchors.npz")
        assert all(1 <= len(s["key_anchors"]) <= 3 for s in record["shots"])
        with np.load(root / "key_anchors.npz", allow_pickle=False) as f:
            assert f["frame"].tolist() == [k["frame"] for s in record["shots"] for k in s["key_anchors"]]
            assert f["flow_xy"].shape == (len(f["frame"]), 2)
        if extra:
            assert record["segmentation"]["origin"] == "supplied"
            assert record["shots"][-1]["frame_range"] == [359, 359]
        else:
            assert res["starts"] == starts and res["origin"] == "detected"
    assert {p.name: sha256(p) for p in outs[0].iterdir()} == {p.name: sha256(p) for p in outs[1].iterdir()}
    code, _, _ = run_cli(*args, "--out", outs[0])
    assert code != 0


def test_provenance_gate_and_publication(tmp_path):
    for kind, signature in [("stock", "x"), ("self_rendered", "  "), ("licensed_reference", "a\nb")]:
        with pytest.raises(PipelineError):
            ledger.provenance(kind, signature)
    for kind in ledger.CATEGORIES:
        assert ledger.provenance(kind, " source ")["creator_signature"] == "source"
    with pytest.raises(ValueError), ledger.new_folder(tmp_path / "pending") as folder:
        (folder / "partial.json").write_text("{}", encoding="utf-8")
        raise ValueError("stop")
    assert not list(tmp_path.iterdir())
    for supplied in [[], [1], [0, 0], [0, 11], [0, 3, 2], [0, True], [0, 1.5]]:
        with pytest.raises(PipelineError):
            segment.ranges(supplied, 11)
    for times in [[0.3, 0.2], [-1, 1], [0, 0], [1.1], ["x"], [True], [float("nan")]]:
        beats = tmp_path / "beats.json"
        beats.write_text(json.dumps(times), encoding="utf8")
        with pytest.raises(PipelineError):
            ledger._beats(None, beats, False, 1.0)


def test_sparse_extrema_and_short_shots():
    energy = np.array([2.0, 1.0, 1.0, 0.0, 1.0, 2.0, 2.0, 0.2, 2.0, 2.0, 1.0, 1.0])
    assert segment.keys(0, 11, energy, [0.7], 10, []) == [1, 7, 10]
    assert segment.keys(0, 11, energy, [], 10, []) == [1, 3, 10]
    assert segment.keys(0, 0, energy, [], 10, []) == [0]
    assert segment.keys(3, 4, energy, [], 10, []) == [3]
    assert segment.keys(0, 11, energy, [0.7], 10, [{"frame_range": [6, 7]}]) == [1, 3, 10]


def test_background_recipes_and_vision_state():
    image = scene([250, 245, 246])
    y, x = np.indices(image.shape[:2])
    image[x + 2 * y > 173] = [10, 200, 201]
    threads = cv2.getNumThreads()
    with ledger.vision():
        split = stage_recipe.estimate([image], 160)
        assert split["kind"] == "graphic_split" and split["angle_deg"] is not None
        rim = scene([136, 0, 0])
        rim[5:85, 24:136] = 0
        rim[36:40, 65:94] = [255, 235, 101]
        assert stage_recipe.estimate([rim], 160)["kind"] == "chiaroscuro_rim"
        dots = scene(0)
        dots[::12, :10] = 255
        assert stage_recipe.estimate([dots], 160)["kind"] == "volumetric_bokeh"
    assert cv2.getNumThreads() == threads
