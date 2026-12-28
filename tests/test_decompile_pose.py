"""No media fixtures. An independently projected 29×29 boot and a 10×10 reference."""

import json

import numpy as np
import pytest
from fx_synth import run_cli

from mv_pipeline import encode
from mv_pipeline.decompile import marks, pose_pnp
from mv_pipeline.io import PipelineError, read_json, sha256

pytest.importorskip("scipy")


def boot():
    rest = pose_pnp.template(1.65)
    joints = {
        n: [160 + 200 * x / (2 + y), 90 + 200 * (0.85 - z) / (2 + y)]
        for n, (x, y, z) in rest.items()
        if n.split(".")[0] in ("Head", "UpperArm", "Thigh", "Chest", "Hips", "Foot", "Shin")
    }
    image = np.zeros((180, 320, 3), np.uint8)
    image[149:178, 135:164, 0] = 255
    mark = dict(
        frame=1,
        joints_px=joints,
        focal_px=200,
        reference_area_m2={"Foot.R": 0.01},
        area_px2={"Foot.R": int(np.count_nonzero(image[..., 0]))},
        contacts=["L"],
    )
    return image, mark


def test_area_is_not_a_length_or_a_camera_constraint():
    _, mark = boot()
    a, pose, confidence = pose_pnp.solve_anchored_pose(mark, [320, 180])
    b, plain, _ = pose_pnp.solve_anchored_pose({**mark, "area_px2": {"Foot.R": 100}}, [320, 180])
    assert a["camera"] == b["camera"]
    assert np.array_equal(plain, pose)
    assert a["core_rms_px"] < 1e-5
    assert np.allclose(np.array(a["camera"]["matrix"])[:3, 3], [0, -2, 0.85], atol=1e-5)
    assert a["foreshortening"]["Foot.R"] == pytest.approx(2.9, abs=1e-5)
    assert not b["foreshortening"]
    rest = pose_pnp.template(1.65)
    assert confidence[list(rest).index("Hand.R")] == 0
    mark["joints_px"]["Foot.R"] = [302, 90, 0.92]
    _, kick, _ = pose_pnp.solve_anchored_pose(mark, [320, 180])
    named = dict(zip(rest, kick, strict=True))
    for start, end in (("Thigh.R", "Shin.R"), ("Shin.R", "Foot.R")):
        assert abs(np.linalg.norm(named[start] - named[end]) - np.linalg.norm(rest[start] - rest[end])) < 1e-12


def test_two_modes_one_portable_camera_track(tmp_path):
    pytest.importorskip("cv2")
    image, mark = boot()
    movie = tmp_path / "check.mp4"
    encode.write_video(movie, iter([image] * 12), (320, 180), 24, 0.5, 12)
    near = {**mark, "area_px2": {}, "frame": 7, "face_height_ratio": 0.61, "head_yaw_deg": -6}
    table = tmp_path / "marks.json"
    data = {"source_sha256": sha256(movie), "anchors": [mark, near, {**near, "frame": 10, "expression": "smirk"}]}
    table.write_text(json.dumps(data), encoding="utf8")
    args = [
        "decompile",
        movie,
        "--category",
        "self_rendered",
        "--creator-signature",
        "test",
        "--starts",
        0,
        6,
        "--marks",
        table,
        "--out",
    ]
    hashes = []
    for suffix in ("a", "b"):
        folder = tmp_path / suffix
        code, res, err = run_cli(*args, folder)
        assert code == 0, err
        record = read_json(folder / "video_ledger.json")
        assert not res["accepted"]
        assert record["landmarks"]["sha256"] == sha256(table)
        assert record["cameras_sha256"] == sha256(folder / "cameras.json")
        assert [s["render_mode"] for s in record["shots"]] == ["foreshortened_3d", "closeup_25d"]
        frames = read_json(folder / "cameras.json")["frames"]
        assert [r["x_shot_id"] for r in frames] == [1] * 6 + [2] * 6
        assert [r["T"] for r in frames] == list(range(1, 13))
        assert frames[1]["matrix"] == record["shots"][0]["key_anchors"][0]["camera"]["matrix"]
        with np.load(folder / "key_anchors.npz", allow_pickle=False) as f:
            assert f["frame"].tolist() == [1, 7, 10]
            assert f["joints_m"].shape == (3, len(f["joint_names"]), 3)
            assert f["confidence"].shape == f["joints_m"].shape[:2]
        hashes.append({p.name: sha256(p) for p in folder.iterdir()})
    assert hashes[0] == hashes[1]
    table.write_text(json.dumps({**data, "source_sha256": "0" * 64}), encoding="utf8")
    assert run_cli(*args, tmp_path / "bad")[0] != 0 and not (tmp_path / "bad").exists()


def test_reject_ambiguous_or_incomplete_data(tmp_path):
    _, row = boot()
    for error in (dict(joints_px={"Head": [2, 4]}), dict(area_px2={"Shin.R": 23}), dict(focal_px=-5)):
        with pytest.raises(PipelineError):
            pose_pnp.solve_anchored_pose({**row, **error}, [320, 180])
    path = tmp_path / "key.json"
    source = dict(source_sha256="1" * 64, total_frames=8)
    for frames in ((0, 0), (2,), (0, 3, 5, 8), (0, 1, 2, 3, 4)):
        path.write_text(json.dumps({**source, "anchors": [dict(frame=i) for i in frames]}), encoding="utf8")
        with pytest.raises(PipelineError):
            marks.load(path, source, [(0, 3), (4, 7)])
    key: dict = dict(
        foreshortening={},
        face_height_ratio=0.46,
        head_yaw_deg=12,
        camera=dict(yaw_deg=-179, pitch_deg=0, roll_deg=0),
    )
    assert marks._mode([key, {**key, "camera": {**key["camera"], "yaw_deg": 179}}]) == "closeup_25d"
    assert marks._mode([key, {**key, "head_yaw_deg": 16}]) == "full_3d"
    assert marks._mode([key, {**key, "body_yaw_deg": 28}]) == "full_3d"
