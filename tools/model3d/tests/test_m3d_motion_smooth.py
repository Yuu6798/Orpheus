"""固定点つき平滑化と、IK 後に実際に書き戻した点の照合。"""
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np
import pytest
from model3d import executor, motion
from model3d.io import ToolError, read_json
from model3d.motion_smooth import fair_path, smooth
from model3d.ops import get

DEMO = Path(__file__).resolve().parents[3] / "examples" / "model3d_dance_anchors" / "demo.py"
ARGS = {"frames": [0, 9], "parts": ["right_arm"]}


@pytest.mark.parametrize("size", [1, 2, 3, 4, 11, 39])
@pytest.mark.parametrize("acc,jerk", [(0, 0), (0, 1), (2, 0), (1.25, 13)])
def test_solve_agrees_with_dense_least_squares(size, acc, jerk):
    rng = np.random.default_rng(20 + size)
    x = rng.normal(size=(size, 6))
    fixed = rng.random(size) < .35
    eye = np.eye(size)
    a = np.vstack((eye, np.sqrt(acc) * np.diff(eye, 2, axis=0), np.sqrt(jerk) * np.diff(eye, 3, axis=0)))
    rhs = np.zeros((len(a), 6))
    rhs[:size] = x
    expected = x.copy()
    expected[~fixed] = np.linalg.lstsq(a[:, ~fixed], rhs - a[:, fixed] @ x[fixed], rcond=None)[0]
    got = fair_path(x, fixed, acc, jerk)
    np.testing.assert_allclose(got, expected, atol=1e-11)
    np.testing.assert_array_equal(got[fixed], x[fixed])


@pytest.fixture
def clip():
    return runpy.run_path(str(DEMO))["synthetic"]()


def test_only_one_arm_and_only_inside_phrase(clip):
    p, stance = clip
    original = p.copy()
    y, summary = smooth(p, stance, parts=["right_arm"], frames=[12, 84], anchors=[41], protect=[[25, 32], [28, 37]],
                        max_shift_mm=3)
    keep = np.ones(len(p), bool)
    keep[13:83] = False
    keep[25:37] = keep[41] = True
    untouched = sorted(set(range(70)) - {8, *range(21, 42)})
    assert original.tobytes() == p.tobytes()
    assert p[keep].tobytes() == y[keep].tobytes()
    assert p[:, untouched].tobytes() == y[:, untouched].tobytes()
    movement = np.linalg.norm(y - p, axis=-1)
    assert 0 < movement.max() < .003001
    assert summary["parts"]["right_arm"]["max_shift_mm"] <= 3.001


def test_contact_includes_both_edges_but_not_the_other_side(clip):
    p, stance = clip
    stance[:] = 0
    p[11, motion.FEET[1], 0] += .003  # 左足を止める最中に右足だけが跳ねる
    stance[10:13, 0] = .25
    stance[14:19, 1] = 1
    y, _ = smooth(p, stance, parts=["left_leg", "right_leg"], frames=[0, len(p)])
    for side, (_, k, _, foot) in enumerate(motion.LEGS):
        ground = stance[:, side] > 0
        guard = np.convolve(ground, [1, 1, 1], mode="same") > 0
        assert np.array_equal(p[guard][:, [k, *foot]], y[guard][:, [k, *foot]])
        assert np.any(p[~guard][:, foot] != y[~guard][:, foot])
        assert np.array_equal(p[:, foot, 2], y[:, foot, 2])
    assert np.any(p[11, 14] != y[11, 14])
    assert np.any(p[16, 13] != y[16, 13])


def test_demo_reports_match_written_floats_and_original_contact_checks(tmp_path):
    demo = runpy.run_path(str(DEMO))
    case = tmp_path / "demo"
    demo["build"](case)
    result = executor.run_recipe(case / "recipe.json", tmp_path / "runs")
    assert result["status"] == "succeeded"
    steps = result["steps"]
    data = steps["smooth"]["artifacts"]
    with np.load(case / "original.npz") as old, np.load(data["points"]) as new:
        p, y = old["points"], new["points"]
        assert y.dtype == p.dtype == np.float32
        assert np.array_equal(old["stance"], new["stance"])
        assert np.isnan(new["focal"])
    for key in ("skate", "floor"):
        assert read_json(steps["before"]["artifacts"]["report"])[key] == read_json(steps["after"]["artifacts"]["report"])[key]
    for a, b in motion.SEGMENTS.values():
        def lengths(z, a=a, b=b):
            return np.linalg.norm(z[:, a].astype(float) - z[:, b], axis=1)
        np.testing.assert_allclose(lengths(p), lengths(y), atol=2e-7, rtol=0)
    for group in (range(21, 42), range(42, 63), *motion.FEET):
        offsets = (y[:, group] - p[:, group]).astype(float)
        assert np.max(np.abs(offsets - offsets[:, :1])) < 2e-7
    report = read_json(data["report"])
    start, stop = report["frames"]
    for name, end in (("right_arm", 41), ("left_arm", 62), ("left_leg", 13), ("right_leg", 14)):
        part = report["parts"][name]
        d3 = part["end_d3_rms_mm_per_frame3"]
        delta = np.diff(y[start:stop, end].astype(float), 3, axis=0)
        assert d3["after"] == pytest.approx(1000 * np.linalg.norm(delta) / np.sqrt(len(delta)))
        assert d3["after"] < d3["before"]  # この合成例だけの期待値
        assert 0 < part["changed_frames"] <= stop - start - part["fixed_frames"]


@pytest.mark.blender
@pytest.mark.skipif(not os.getenv("MODEL3D_TEST_BLENDER"), reason="set MODEL3D_TEST_BLENDER to the Blender executable")
def test_forearm_does_not_flip_when_crossing_a_right_angle(tmp_path):
    blender = os.environ["MODEL3D_TEST_BLENDER"]
    case = tmp_path / "rig"
    runpy.run_path(str(DEMO))["build"](case)
    subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(DEMO.with_name("rig.py")), "--", str(case)], check=True, timeout=90)
    result = executor.run_recipe(case / "compare.json", tmp_path / "runs", tools={"blender": blender})
    assert result["status"] == "succeeded", result["steps"]

    def turns(name):
        files = result["steps"][name]["artifacts"]
        report = read_json(files["report"])
        assert report["info"]["focal"] is None
        assert report.get("transport_forearm", False) == (name == "swing_arm")
        with np.load(files["pose"]) as data:
            names = data["names"].tolist()
            forearms = [names.index("mixamorig:" + side + "ForeArm") for side in ("Left", "Right")]
            pose = data["pose"]
            assert pose.shape == (120, 52, 4, 4) and np.isfinite(pose).all()
            rot = pose[:, forearms, :3, :3]
        trace = (rot[1:] * rot[:-1]).sum(axis=(-1, -2))
        return np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1))).max(axis=0)

    assert np.all(turns("default_arm") > 120)  # 問題を再現した同じ入力を両方に渡す
    assert np.all(turns("swing_arm") < 15)


def test_prepare_to_smooth_and_preserve_metadata(tmp_path, clip):
    p, _ = clip
    camera = p[..., [0, 2, 1]] * [1, -1, 1]
    np.savez(tmp_path / "camera.npz", pred_keypoints_3d=camera, pred_cam_t=np.zeros((len(p), 3)), focal_length=[900])
    get("motion.prepare_keypoints").function({"keypoints": tmp_path / "camera.npz"}, {"pitch_deg": 0},
                                              {"points": tmp_path / "prepared.npz"}, None)
    get("motion.smooth_keypoints").function({"points": tmp_path / "prepared.npz"}, ARGS, {"points": tmp_path / "out"}, None)
    with np.load(tmp_path / "out") as data, np.load(tmp_path / "prepared.npz") as original:
        assert data["focal"] == 900
        assert np.array_equal(data["stance"], original["stance"])
        assert np.any(data["points"] != original["points"])


def test_straight_folded_and_short_tracks_do_not_invent_bends(clip):
    p, stance = clip
    p[1, 8] = p[1, 6]
    p[2, 41] = p[2, 6]
    p[3, [6, 8, 41]] = [[0, 0, 0], [.25, 0, 0], [.5, 0, 0]]
    y, _ = smooth(p, stance, **ARGS)
    np.testing.assert_array_equal(y[:4], p[:4])
    for n in (1, 2, 3):
        y, info = smooth(p[:n], stance[:n], parts=["left_arm"], frames=[0, n], acceleration=0)
        np.testing.assert_array_equal(y, p[:n])
        assert info["parts"]["left_arm"]["end_d3_rms_mm_per_frame3"]["after"] is None


@pytest.mark.parametrize("settings", [
    {"parts": []}, {"parts": ["legs"]}, {"parts": ["right_arm"] * 2}, {"frames": [4, 4]}, {"frames": [0, 121]},
    {"frames": [1., 7]}, {"protect": [[3, 2]]}, {"protect": [[3, 10]]}, {"anchors": [9]}, {"anchors": [True]},
    {"jerk": np.nan}, {"acceleration": -1}, {"max_shift_mm": np.inf}, {"max_shift_mm": 0}, {"fps": 30},
])
def test_invalid_request_does_not_write(tmp_path, clip, settings):
    src = tmp_path / "p.npz"
    np.savez(src, points=clip[0], stance=clip[1])
    out = tmp_path / "new.npz"
    with pytest.raises(ToolError):
        get("motion.smooth_keypoints").function({"points": src}, {**ARGS, **settings}, {"points": out}, None)
    assert not out.exists()


@pytest.mark.parametrize("issue", ["missing", "too_short", "too_big", "nan", "infinite", "int", "object", "shape", "npy"])
def test_bad_points(tmp_path, clip, issue):
    p, stance = clip
    values = {"points": p, "stance": stance}
    if issue == "missing":
        del values["stance"]
    elif issue == "too_short":
        values["stance"] = stance[:-1]
    elif issue == "too_big":
        stance[1, 0] = 2
    elif issue == "nan":
        p[7, 12, 0] = np.nan
    elif issue == "infinite":
        stance[5, 1] = np.inf
    elif issue == "int":
        values["points"] = p.astype(int)
    elif issue == "object":
        values["notes"] = np.array([object()])
    elif issue == "shape":
        values["points"] = p[:, :50]
    src = tmp_path / "p.npz"
    if issue == "npy":
        with src.open("wb") as f:
            np.save(f, p)
    else:
        np.savez(src, **values)
    with pytest.raises(ToolError):
        get("motion.smooth_keypoints").function({"points": src}, ARGS, {"points": tmp_path / "out"}, None)
