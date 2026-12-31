"""Tests for forward SO(3) angular-velocity and kinetic-energy constraint projection in Terpsichore."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from terpsichore.jobs import Job, read, write
from terpsichore.kinematics import project_motion_limits
from terpsichore.motion import arrays
from terpsichore.pipeline import replay, run
from terpsichore.retarget import retarget, retarget_parents


def test_project_motion_limits_eliminates_12_angular_and_energy_spikes_on_so3():
    fps = 60.0
    t_count, j_count = 40, 8
    parent = np.array([-1, 0, 1, 2, 3, 2, 5, 6], dtype=np.int64)
    rest = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.90],
            [0.0, 0.0, 1.15],
            [0.0, 0.0, 1.45],
            [0.0, 0.0, 1.62],
            [0.18, 0.0, 1.38],
            [0.44, 0.0, 1.38],
            [0.68, 0.0, 1.38],
        ],
        dtype=np.float64,
    )

    matrices = np.broadcast_to(np.eye(4, dtype=np.float64), (t_count, j_count, 4, 4)).copy()
    # Inject 12 severe single-frame IK rotation flips (110 deg in 1/60s = 6600 deg/s > 2160 deg/s)
    spike_frames = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
    flip = Rotation.from_euler("z", 110.0, degrees=True).as_matrix()
    for f in spike_frames:
        joint = 6 if (f % 2 == 0) else 4
        matrices[f, joint, :3, :3] = flip
        matrices[f, joint, :3, 3] = rest[joint] - flip @ rest[joint]

    # Also inject a high-energy root lunge at frame 15 (> 100 J/kg)
    matrices[15:, :, 0, 3] += 0.35

    proj_mat, proj_pts, report = project_motion_limits(
        matrices,
        rest,
        parent,
        fps,
        max_deg_s=2160.0,
        max_energy=50.0,
    )

    assert report["clamped_intervals"] >= 12
    assert report["peak_deg_s"] <= 2160.0
    assert report["max_mean_energy_j_kg"] <= 50.0

    # Verify rigid SO(3) orthogonality and det == +1 across every frame & bone
    r = proj_mat[:, :, :3, :3]
    assert np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=1e-10)
    assert np.all(np.linalg.det(r) > 0.999999)
    reconstructed_pts = np.einsum("tnij,nj->tni", r, rest) + proj_mat[:, :, :3, 3]
    assert np.allclose(reconstructed_pts, proj_pts, atol=1e-10)

    # Already-valid smooth motion passes through with 0 clamped intervals
    clean_mat, _clean_pts, clean_rep = project_motion_limits(
        np.broadcast_to(np.eye(4, dtype=np.float64), (10, j_count, 4, 4)),
        rest,
        parent,
        fps,
    )
    assert clean_rep["clamped_intervals"] == 0
    assert np.allclose(clean_mat, np.eye(4))


@pytest.mark.parametrize("mode", ["rotation", "translation"])
def test_full_safety_uses_unrounded_limits_on_the_returned_matrices(mode):
    mat = np.tile(np.eye(4), (13, 1, 1, 1))
    if mode == "rotation":
        angles = np.arange(len(mat))[:, None] * 90.0
        mat[:, 0, :3, :3] = Rotation.from_euler("z", angles, degrees=True).as_matrix()
    else:
        mat[:, 0, 0, 3] = np.arange(len(mat)) * 0.35
    actual, _, _ = project_motion_limits(mat, np.zeros((1, 3)), [-1], 60, max_energy=0.35, safety=1)
    rotations = actual[:, 0, :3, :3]
    cosine = (np.einsum("tij,tij->t", rotations[:-1], rotations[1:]) - 1) * 0.5
    speed = np.rad2deg(np.arccos(np.clip(cosine, -1, 1))) * 60
    velocity = np.diff(actual[:, 0, :3, 3], axis=0) * 60
    energy = 0.5 * np.sum(velocity * velocity, axis=1)
    assert speed.max() <= 2160 and energy.max() <= 0.35
    assert speed.max() > 2100 if mode == "rotation" else energy.max() > 0.34


def test_curved_step_keeps_a_feasible_energy_bound_even_when_the_first_estimate_overshoots():
    # The first joint rotates the second one's offset. A linear displacement
    # estimate alone (even with eight damped retries) can exceed this limit.
    mat = np.tile(np.eye(4), (2, 2, 1, 1))
    mat[1, :, :3, :3] = Rotation.from_euler("z", [[130.0], [260.0]], degrees=True).as_matrix()
    rest = np.array([[0, 0, 0], [1, 0, 0]])
    original = mat.copy()
    result, points, _ = project_motion_limits(mat, rest, [-1, 0], 30, max_deg_s=6000, max_energy=517.478)
    delta = (points[1] - points[0]) * 30
    energy = 0.5 * np.sum(delta * delta, axis=1).mean()
    assert 0 < energy <= 0.98 * 517.478
    assert np.array_equal(mat, original)
    # The same hierarchy, supplied out of order, must not read an uninitialized parent.
    reverse, _, _ = project_motion_limits(mat[:, ::-1], rest[::-1], [1, -1], 30, max_deg_s=6000, max_energy=517.478)
    assert np.allclose(result, reverse[:, ::-1])


@pytest.mark.parametrize("parent", [[0, 0], [1, 0], [-1, 2], [-2, 0], [-1, 0.5]])
def test_invalid_hierarchy_rejected_even_for_a_single_frame(parent):
    with pytest.raises(ValueError):
        project_motion_limits(np.tile(np.eye(4), (1, 2, 1, 1)), np.zeros((2, 3)), parent, 30)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 0, True])
def test_invalid_or_non_rigid_input_cannot_claim_zero_violations(bad):
    mat = np.tile(np.eye(4), (1, 1, 1, 1))
    rest = np.zeros((1, 3))
    for key in ("fps", "max_energy", "max_deg_s", "safety"):
        with pytest.raises(ValueError):
            project_motion_limits(mat, rest, [-1], **{"fps": 30, key: bad})
    mat[0, 0, 0, 0] = 2 if bad is True else bad
    with pytest.raises(ValueError):
        project_motion_limits(mat, rest, [-1], 30)


def test_opt_in_profile_matches_keywords_and_measures_the_written_poses(fitted, dancer):
    bind = arrays(fitted.parent / "bind.npz")
    profile = read(fitted.parent / "profile.json")
    parent = retarget_parents(bind["names"], profile["followers"], profile["panels"])
    plain, baseline = retarget(dancer, bind, profile)
    assert "motion_limits" not in baseline
    unchanged, report = retarget(dancer, bind, {**profile, "motion_limits": {}})
    assert report["motion_limits"]["clamped_intervals"] == 0
    assert all(np.array_equal(value, unchanged[key]) for key, value in plain.items())

    limits = dict(max_deg_s=260, max_energy=0.15)
    target, stats = retarget(dancer, bind, {**profile, "motion_limits": limits})
    direct, _ = retarget(dancer, {**bind, "parent": parent}, profile, **limits)
    assert np.array_equal(target["mat"], direct["mat"])
    assert stats["motion_limits"]["clamped_intervals"] > 0
    assert stats["max_ankle_goal_error_m"] > baseline["max_ankle_goal_error_m"]
    matrices = target["mat"].astype(float)
    points = np.einsum("tnij,nj->tni", matrices[..., :3, :3], bind["rest"]) + matrices[..., :3, 3]
    assert np.allclose(target["points"], points, atol=1e-6)
    velocity = np.diff(points, axis=0) * float(dancer.fps)
    energy = 0.5 * np.sum(velocity**2, axis=2).mean(1).max()
    assert energy <= limits["max_energy"]
    assert stats["motion_limits"]["max_mean_energy_j_kg"] == round(float(energy), 4)
    # A rotation exactly on the boundary can round above it in a float32 take.
    _, boundary = retarget(dancer, bind, {**profile, "motion_limits": {"max_deg_s": 300, "safety": 1}})
    assert 0 < boundary["motion_limits"]["peak_deg_s"] <= 300


def test_profile_reaches_job_runner_and_replay(fitted, tmp_path):
    profile = read(tmp_path / "profile.json")
    write(tmp_path / "limited.json", {**profile, "motion_limits": {"max_deg_s": 200, "max_energy": 1}})
    settings = read(fitted)
    settings["inputs"]["profile"] = "limited.json"
    write(tmp_path / "job.json", settings)
    job = Job(tmp_path / "job.json")
    out = tmp_path / "take"
    record = run(job, out)
    report = read(out / record["outputs"]["report"]["file"])["retarget"]["motion_limits"]
    assert report["clamped_intervals"] > 0
    assert report["peak_deg_s"] <= 200 and report["max_mean_energy_j_kg"] <= 1
    assert replay(job, out, tmp_path / "again")["state_sha256"] == record["state_sha256"]
