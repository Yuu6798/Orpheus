"""Tests for forward SO(3) angular-velocity and kinetic-energy constraint projection in Terpsichore."""
import numpy as np
from scipy.spatial.transform import Rotation

from terpsichore.kinematics import project_motion_limits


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
