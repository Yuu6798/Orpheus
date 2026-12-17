from fractions import Fraction

import numpy as np
import pytest
from scipy.linalg import solveh_banded

from terpsichore.camera import Camera
from terpsichore.jobs import JOB, Job, read, write
from terpsichore.motion import arrays, mv, sha256, state_hash
from terpsichore.observe import OBSERVE, observe, verify_observations
from terpsichore.pipeline import run, verify
from terpsichore.temporal import lower_band, normal, residuals
from terpsichore.tracking import fuse, guide_curve, sample, velocity
from terpsichore.video import check_clock, unmirror


def test_banded_solver_agrees_with_dense_normal_equations():
    rng = np.random.default_rng(213)
    n, d = 8, 3
    w1, w2 = rng.random((n - 1, 3)), rng.random((n - 2, 3))
    matrix = rng.normal(size=(n, 9, d))
    offset = rng.normal(size=(n, 9))
    x = rng.normal(size=(n, d))

    def evaluate(z):
        return np.split(mv(matrix, z) - offset, 3, axis=1)

    def terms(z):
        return np.concatenate([a.ravel() for a in residuals(evaluate(z), w1, w2)])

    y = terms(x)
    dense = np.array([terms(x + e.reshape(n, d)) - y for e in np.eye(n * d)])
    reference = np.linalg.solve(dense @ dense.T, -dense @ y)
    a, b = normal(evaluate(x), np.split(matrix, 3, axis=1), w1, w2)
    actual = solveh_banded(lower_band(a), -b.ravel(), lower=True)
    np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-8)


def test_bidirectional_field_recovers_translation_and_rejects_disagreement():
    flow = np.zeros((8, 2, 14, 8, 2), np.int16)
    flow[:, 0] = [64, -32]
    flow[:, 1] = [-64, 32]
    path = np.zeros((9, 2)) + [15.0, 25.0]
    assert np.all(sample(flow, 0, path[:-1]) == [2.0, -1.0])
    movement, confidence = velocity(flow, path, 1.0)
    np.testing.assert_allclose(movement, np.tile([2, -1], (8, 1)))
    np.testing.assert_allclose(confidence, 1.0)
    flow[:, 1] = flow[:, 0]
    assert np.max(velocity(flow, path, 1.0)[1]) < 0.1


@pytest.mark.parametrize("count", [17, 133])
def test_mirror_of_body_and_hands_is_involutive(count):
    pose = np.arange(count * 4).reshape(count, 4).astype(float)
    mirror = unmirror(pose, 720)
    assert mirror[9, 0] == 719 - pose[10, 0]
    if count == 133:
        assert mirror[91, 0] == 719 - pose[112, 0]
        assert mirror[17, 1] == pose[20, 1]
    assert np.array_equal(unmirror(mirror, 720), pose)


def test_native_video_clock_uses_pts_and_aspect_ratio():
    def clock(pts, pixels=(540, 960)):
        return check_clock(
            ["[showinfo] config in time_base: 1/60000, frame_rate: 60000/1001"]
            + [f"[showinfo] n: {i} pts: {stamp} fmt:rgb24 sar:1/1 s:1080x1920" for i, stamp in enumerate(pts)],
            3,
            pixels,
            Fraction(60000, 1001),
        )

    assert clock([300, 1301, 2302])["first_pts"] == 300
    for pts in [[0, 1001], [0, 1001, 2000], [0, 1001, 1001]]:
        with pytest.raises(ValueError):
            clock(pts)
    with pytest.raises(ValueError, match="aspect"):
        clock([0, 1001, 2002], (720, 480))


def test_observe_from_cached_detections_then_solve_with_no_production_inputs(tmp_path, dancer):
    n = 21
    camera = Camera(390.0, 0.85, 319.0, 179.5, 2.0, (360, 640))
    points = camera.landmarks(dancer)[:n]
    np.testing.assert_allclose(
        camera.inverse(camera.project(dancer.points), dancer.points[..., 1]), dancer.points, atol=1e-10
    )
    raw = np.ones((4, n, 17, 4))
    raw[..., :2] = points
    raw[..., 2] = 0
    full = np.zeros((2, n, 133, 4))
    full[:, :, :17] = raw[2:]
    np.savez(tmp_path / "observed.npz", raw=raw, full=full)
    flow = np.zeros((n - 1, 2, 160, 90, 2), np.int16)
    np.save(tmp_path / "flow.npy", flow)
    np.savez(tmp_path / "guides.npz", body=np.column_stack((np.arange(n), points[:, 0])))
    settings = {
        "schema_version": OBSERVE,
        "pixels": [360, 640],
        "fps": [30, 1],
        "frames": n,
        "inputs": {"detections": "observed.npz", "flow": "flow.npy", "guides": "guides.npz"},
    }
    write(tmp_path / "obs.json", settings)
    result = observe(tmp_path / "obs.json", tmp_path / "tracks")
    assert verify_observations(tmp_path / "tracks")["state_sha256"] == result["state_sha256"]
    m = arrays(tmp_path / "tracks/marks.npz")
    assert state_hash(m) == result["state_sha256"]
    assert read(tmp_path / "tracks/observations.json")["flow_sha256"] == sha256(tmp_path / "flow.npy")
    settings["expected_marks"] = "0" * 64
    write(tmp_path / "drift.json", settings)
    with pytest.raises(ValueError, match="state mismatch"):
        observe(tmp_path / "drift.json", tmp_path / "bad")
    assert not (tmp_path / "bad/observations.json").exists()
    config = {
        "schema_version": JOB,
        "mode": "solve",
        "fps": [30, 1],
        "pixels": [360, 640],
        "camera": camera.parameters.tolist(),
        "inputs": {"marks": "tracks/marks.npz", "observations": "tracks/observations.json"},
    }
    write(tmp_path / "solve.json", config)
    take = tmp_path / "take"
    for field, value in (("fps", [60, 1]), ("pixels", [720, 1280])):
        altered = tmp_path / (field + ".json")
        write(altered, {**config, field: value})
        with pytest.raises(ValueError, match="clock or resolution"):
            run(Job(altered), take)
    result = run(Job(tmp_path / "solve.json"), take)
    assert result == verify(take)
    assert set(result["arrays"]) == {"motion", "fit", "arms"}
    solve = read(take / "report.json")["solve"]
    assert not solve["warm_started"]
    for key in ("body_objective_per_frame", "arm_objective_per_frame"):
        assert len(solve[key]) > 1 and np.all(np.diff(solve[key]) < 0)
    assert arrays(take / "motion.npz")["points"].shape == (n, 42, 3)
    config["mode"] = "capture"
    config["inputs"].update(fit="take/fit.npz", arms="take/arms.npz")
    write(tmp_path / "capture.json", config)
    shortcut = run(Job(tmp_path / "capture.json"), tmp_path / "short")
    assert shortcut["state_sha256"] == result["state_sha256"]
    np.savez(tmp_path / "tracks/marks.npz", **{**m, "xy": m["xy"] + 1})
    with pytest.raises(ValueError, match="marks changed"):
        verify_observations(tmp_path / "tracks")


def test_invalid_guides_and_inconsistent_observations():
    with pytest.raises(ValueError, match="indices"):
        guide_curve(np.zeros((3, 3)), 5, 2)
    raw = np.ones((4, 4, 17, 4))
    full = np.zeros((2, 4, 133, 4))
    with pytest.raises(ValueError, match="inconsistent"):
        fuse({"raw": raw, "full": full}, np.zeros((3, 2, 10, 10, 2), np.int16), {}, (40, 40))
