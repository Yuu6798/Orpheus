"""Check the solved joints by forward kinematics with an independent rotation implementation."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus.physics.drape import free_elbow, turn_patch
from daedalus.rig import quaternion as Q


def leg_data(side):
    n = 7
    sign = 1 if side == "L" else -1
    x = 0.118 * sign
    rest = np.array([(0.0, 0.0, 0.98), (x, 0.0, 0.9), (x, -0.042, 0.48), (x, 0.0, 0.08), (x, -0.14, 0.03)])
    vertices = np.array(
        [(x + dx, y, 0.0) for dx in (-0.018, 0.0, 0.018) for y in (-0.18, -0.15, -0.145, -0.14, -0.13, 0.03)]
    )
    local = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (n, 4, 4)).copy()
    z = np.zeros(n)
    sign = 1.0 if side == "L" else -1.0
    gain = np.array([0.0, 0.4, 1.0, 1.0, 1.0, 0.4, 0.0])
    cfg = dict(
        side=side,
        spin=gain * 17.0 * sign,
        pivot=np.array([x, -0.14, 0.0]),
        offset=np.column_stack((z, z, -0.055 * gain)),
        hip=np.zeros((n, 3)),
        yaw=z,
        knee=z,
        ankle=np.zeros((n, 3)),
        envelope=gain,
    )
    mix = (vertices[:, 1] < -0.14).astype(float)
    return local, rest, vertices, mix, cfg


def arms(side):
    sign = 1 if side == "L" else -1
    joints = np.array(
        [(0.09 * sign, 0.0, 1.35), (0.16 * sign, 0.0, 1.35), (0.16 * sign, -0.02, 1.09), (0.16 * sign, -0.06, 0.86)]
    )
    n = 20
    local = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), (n, 4, 4)).copy()
    local[:, 1] = Q.about([1.0, 0.0, 0.0], np.linspace(0.0, -45.0, n))
    local[:, 2] = Q.about([1.0, 0.0, 0.0], -np.linspace(4.0, 65.0, n))
    return local, joints


@pytest.mark.parametrize("side", ["L", "R"])
def test_load_stays_on_the_sole_patch(side):
    q, rest, sole, mix, config = leg_data(side)
    result, audit = turn_patch(q, rest, sole, mix, **config)
    assert np.array_equal(result[[0, -1]], q[[0, -1]])
    assert np.allclose(np.linalg.norm(result, axis=2), 1.0, rtol=0, atol=1e-14)
    active = audit["active"]
    g = Rotation.from_quat(result[active].reshape(-1, 4)).as_matrix().reshape(len(active), 4, 3, 3)
    T = g[:, 0]
    points = rest[1] + config["offset"][active]
    R = T
    for k in (2, 3):
        points += R @ (rest[k] - rest[k - 1])
        R = R @ g[:, k - 1]
    after = R @ g[:, 3]
    heel = points[:, None] + (sole - rest[3]) @ R.transpose(0, 2, 1)
    toe = points[:, None] + (R @ (rest[4] - rest[3]))[:, None] + (sole - rest[4]) @ after.transpose(0, 2, 1)
    local = heel + (toe - heel) * mix[:, None]
    yaw = Rotation.from_euler("z", config["spin"][active, None], degrees=True).as_matrix()
    posed = (local - config["pivot"]) @ yaw.transpose(0, 2, 1) + config["pivot"]
    anchor = posed[:, audit["loaded"], :2].mean(1)
    intended = sole[audit["loaded"], :2].mean(0)
    np.testing.assert_allclose(posed[:, :, 2].min(1), 0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(anchor, np.broadcast_to(intended, anchor.shape), atol=1e-10, rtol=0)


@pytest.mark.parametrize("side", ["L", "R"])
def test_elbow_moves_without_retargeting_the_hand(side):
    q, x = arms(side)
    result, notice = free_elbow(q, x, side=side)
    idx = notice["active"]
    assert 0 < len(idx) < len(q)
    assert np.array_equal(q[: idx.min()], result[: idx.min()])

    def endpoints(keys):
        R = Rotation.from_quat(keys.reshape(-1, 4)).as_matrix().reshape(len(keys), 4, 3, 3)
        pos = x[0] + R[:, 0] @ (x[1] - x[0])
        a = R[:, 0] @ R[:, 1]
        elbow = pos + a @ (x[2] - x[1])
        b = a @ R[:, 2]
        return elbow, elbow + b @ (x[3] - x[2]), b @ R[:, 3]

    j, w, r = endpoints(q)
    moved, target, kept = endpoints(result)
    np.testing.assert_allclose(target, w, atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(kept, r, atol=1.0e-10, rtol=0)
    assert np.linalg.norm(moved - j, axis=-1).max() > 0.01


def test_bad_support_and_arm_inputs():
    q, rest, sole, mix, config = leg_data("R")
    with pytest.raises(ValueError):
        turn_patch(q, rest, sole, np.ones(len(sole)) * 1.1, **config)
    with pytest.raises(ValueError):
        turn_patch(q, rest, sole, mix, **dict(config, envelope=np.zeros(len(q))))
    q, arm = arms("L")
    with pytest.raises(ValueError):
        free_elbow(q, arm, side="N")
    with pytest.raises(ValueError):
        free_elbow(q * 2, arm, side="L")
