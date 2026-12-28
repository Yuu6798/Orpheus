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
        frame=0,
        face_height_ratio=0.46,
        head_yaw_deg=12,
        camera=dict(yaw_deg=0, pitch_deg=0, roll_deg=-179),
    )
    matrix = np.eye(4)
    matrix[:3, :3] = pose_pnp._basis(0, 0, np.deg2rad(-179))
    matrix[:3, 3] = [0, -2, 0]
    cameras = [dict(T=1, matrix=matrix, dancer=[0, 0, 0])]
    after = dict(key, frame=1)
    assert marks._mode([key, {**after, "camera": {**key["camera"], "roll_deg": 179}}], cameras) == "closeup_25d"
    assert marks._mode([key, {**after, "head_yaw_deg": 16}], cameras) == "full_3d"
    assert marks._mode([key, {**after, "body_yaw_deg": 28}], cameras) == "full_3d"


def test_portrait_follows_camera_translation_but_allows_reframing():
    angles = dict(yaw_deg=0, pitch_deg=0, roll_deg=0)
    key = dict(
        frame=0,
        camera=angles,
        head_yaw_deg=0,
        face_height_ratio=0.62,
        foreshortening={},
    )
    m = np.eye(4)
    m[:3, :3] = pose_pnp._basis(0, 0, 0)
    camera = dict(T=1, matrix=m, dancer=[0.2, 0, 1.2])
    for point in ([0.8, -2, 1.2], [0.2, -2, 1.8], [0.2, 0, 1.2], [0.2, 2, 1.2]):
        m[:3, 3] = point
        assert marks._mode([key], [camera]) == "full_3d"
    m[:3, 3] = [0.2, -2, 1.2]
    angles["yaw_deg"] = 20
    m[:3, :3] = pose_pnp._basis(np.deg2rad(20), 0, 0)
    assert marks._mode([key], [camera]) == "closeup_25d"


def test_interior_portrait_view_can_exceed_both_ends():
    keys = []
    for t, yaw in [(0, 0), (10, 14)]:
        m = np.eye(4)
        m[:3, :3] = pose_pnp._basis(np.deg2rad(yaw - 14.5), 0, 0)
        m[:3, 3] = 2 * m[:3, 2]
        cam = dict(yaw_deg=yaw - 14.5, pitch_deg=0, roll_deg=0, matrix=m.tolist(), focal_px=180, distance_m=2)
        keys.append(dict(frame=t, camera=cam, head_yaw_deg=yaw, face_height_ratio=0.62, foreshortening={}))
    shot = dict(frame_range=[0, 10], key_anchors=keys, shot_id=1)
    frames = list(marks._cameras(shot, np.zeros((2, 1, 3)), 0, [320, 180]))
    assert marks._mode(keys, [frames[0], frames[-1]]) == "closeup_25d"
    assert marks._mode(keys, frames) == "full_3d"


def test_body_yaw_is_applied_once_and_the_camera_stays_in_world_space():
    rest = pose_pnp.template(1.65)
    yaw = 42.0
    s, c = np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    names = ("Head", "Hips", "Chest", "Thigh.R", "Thigh.L", "UpperArm.R", "UpperArm.L", "Shin.R", "Foot.R")
    pixels = {}
    for name in names:
        x, y, z = turn @ rest[name]
        pixels[name] = [160 + 200 * x / (2 + y), 90 + 200 * (0.85 - z) / (2 + y)]
    row = dict(joints_px=pixels, focal_px=200, yaw_deg=0, body_yaw_deg=yaw)
    fit, local, _ = pose_pnp.solve_anchored_pose(row, [320, 180])
    observed, _ = pose_pnp.project(local @ turn.T, fit["camera"])
    seen = np.array([observed[list(rest).index(n)] for n in names])
    np.testing.assert_allclose(seen, list(pixels.values()), atol=1e-5)
    np.testing.assert_allclose(np.array(fit["camera"]["matrix"])[:3, 3], [0, -2, 0.85], atol=1e-5)
    assert abs(fit["camera"]["yaw_deg"]) < 1e-5
    assert np.max(abs(local - np.array(list(rest.values())))) < 1e-5


def test_portrait_stays_within_its_view_for_every_exposure(tmp_path):
    _, mark = boot()

    def mode(theta, body=0, head=0, pitch=0):
        row = dict(
            mark,
            frame=1,
            area_px2={},
            face_height_ratio=0.65,
            body_yaw_deg=body,
            head_yaw_deg=head,
            head_pitch_deg=pitch,
        )
        # Independently synthesize the relative perspective of a rigid turn.
        angle = np.deg2rad(body - theta)
        mark2 = {}
        for n, p in pose_pnp.template(1.65).items():
            if n in mark["joints_px"]:
                x, y, z = p
                u = x * np.cos(angle) - y * np.sin(angle)
                v = x * np.sin(angle) + y * np.cos(angle)
                mark2[n] = [160 + 200 * u / (2 + v), 90 + 200 * (0.85 - z) / (2 + v)]
        row.update(joints_px=mark2, yaw_deg=theta)
        shot = dict(frame_range=[0, 4], shot_id=1, key_anchors=[dict(frame=1)])
        record = dict(source_provenance=dict(resolution=[320, 180], fps=24), shots=[shot])
        marks.fit(tmp_path, record, ({"height_m": 1.65}, [[row]]))
        return shot["render_mode"]

    assert mode(0, body=9, head=3) == "closeup_25d"
    assert mode(0, body=8, head=9) == "full_3d"
    assert mode(-10, head=8) == "full_3d"
    assert mode(174) == "full_3d"
    assert mode(0, pitch=16) == "full_3d"
