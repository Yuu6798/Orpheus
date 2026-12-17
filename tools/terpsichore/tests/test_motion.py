from fractions import Fraction

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from terpsichore import biomechanics as bio
from terpsichore.exchange import verify_bvh, write_bvh
from terpsichore.generation import generate
from terpsichore.kinematics import X, Z, norm, swing, two_link
from terpsichore.motion import Motion, arrays, fingerprint, rate
from terpsichore.skeleton import Body
from terpsichore.validation import anchors


def test_exact_clock_and_support(dancer):
    m = generate(Body(), Fraction(60000, 1001), beats=32)
    assert m.count == 959
    assert m.times[0] == 0 and m.times[-1] == 958 * 1001 / 60000
    assert m.fk_error_m < 1e-12
    assert np.all((m.support > 0).any(1))
    rows = anchors(m, m.points, m.names)
    assert len(rows) >= 16 and max(a["max_ankle_drift_mm"] for a in rows) < 1e-9
    assert np.ptp(m.point("Foot.R")[:, 2]) > 0.2
    assert np.ptp(m.point("Hand.R")[:, 2]) > 0.6
    assert np.ptp(m.point("Hips")[:, 0]) > 0.2
    assert fingerprint(dancer.data) == fingerprint(generate(Body(), Fraction(30)).data)


@pytest.mark.parametrize("value", [[0, 1], [2401, 10], [60, 0], [-24, 1], [24.0, 1.0], 24, "30"])
def test_bad_clock(value):
    with pytest.raises(ValueError):
        rate(value)


def test_unreachable_and_antiparallel():
    start = np.zeros((4, 3))
    mid, end = two_link(start, np.array([X * 7, -Z, Z, np.zeros(3)]), 0.4, 0.3, Z)
    assert np.allclose(norm(mid), 0.4)
    assert np.allclose(norm(end - mid), 0.3)
    assert np.allclose(swing(X, -X) @ X, -X)
    assert np.allclose(swing(X, Z) @ X, Z)


@pytest.mark.parametrize("field", ["names", "rotations", "parent", "points", "support"])
def test_invalid_motion(dancer, field):
    data = dancer.data
    if field == "names":
        data[field][0] = data[field][1]
    if field == "rotations":
        data[field][1, 1] = np.diag([1, 1, -1])
    if field == "parent":
        data[field][-1] = len(dancer.names)
    if field == "points":
        data[field][0, 5] += 0.001
    if field == "support":
        data[field][0, 0] = -1
    with pytest.raises(ValueError):
        Motion(data)


def test_bvh_round_trip_and_modified_hierarchy(dancer, tmp_path):
    p = tmp_path / "motion.bvh"
    result = write_bvh(dancer, p)
    assert result["max_joint_or_end_site_mm"] < 1e-4
    p.write_text(p.read_text().replace("Zrotation Xrotation", "Xrotation Zrotation", 1))
    with pytest.raises(ValueError, match="channel"):
        verify_bvh(dancer, p)


def test_numpy_pickle_disabled(tmp_path):
    p = tmp_path / "data.npz"
    np.savez(p, x=np.array([{}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        arrays(p)


def test_static_load_and_support_balance(dancer):
    n = 12
    x = np.repeat(dancer.points[:1], n, axis=0)
    q = np.repeat(dancer.rotations[:1], n, axis=0)
    d = bio.balance(x, q, dancer.names, 60.0, 55.0)
    assert np.allclose(d.force, [0.0, 0.0, 55.0 * bio.G])
    centers = d.com[:, None, None, :] + np.array([[[-0.1, 0, 0]], [[0.1, 0, 0]]])
    patch = centers + np.array([[-0.03, -0.06, 0], [0.03, -0.06, 0], [-0.03, 0.06, 0], [0.03, 0.06, 0]])
    patch[..., 2] = 0
    shares = np.full((n, 2), 0.5)
    c = bio.contacts(d, patch, shares)
    assert np.allclose(c["force_residual"], 0)
    assert np.allclose(c["moment_residual"], 0)
    assert np.allclose(c["forces"][:, :, 2], 55 * bio.G / 2)
    a = bio.effort(d, c, x, q, dancer.names)
    b = bio.effort(d, c, x, q, dancer.names, strength=2)
    assert np.allclose(a["demand"], 2 * b["demand"]) and a["demand"].max() > 0
    with pytest.raises(ValueError):
        bio.contacts(d, patch, shares * 2)
    d.force[:, 0] = 2000.0
    assert np.all(bio.contacts(d, patch, shares)["force_residual"][:, 0] > 1000)


def test_endpoints_are_not_periodic(dancer):
    p = dancer.points.copy()
    q = dancer.rotations.copy()
    a = bio.balance(p, q, dancer.names, 30.0, 50.0)
    p[-1, 0, 0] += 2
    q[-1, 0] = Rotation.from_rotvec([0, 0, 0.5]).as_matrix()
    b = bio.balance(p, q, dancer.names, 30.0, 50.0)
    assert np.array_equal(a.force[:2], b.force[:2]) and np.array_equal(a.moment[:2], b.moment[:2])
    assert not np.array_equal(a.force[-1], b.force[-1])
