"""Tests for secondary and primary bone SO(3) motion_limits projection in Daedalus."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus import api, preflight
from daedalus.contract import read, write
from daedalus.physics import contact
from daedalus.physics.motion_limits import motion_peaks, parse_motion_limits, project_motion_limits


def _synthetic_chain(frames=16, fps=30.0, spike_deg=180.0):
    rest = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.9], [0.0, 0.0, 0.8]], dtype=float)
    parent = np.array([-1, 0, 1], dtype=np.int64)
    matrices = np.tile(np.eye(4), (frames, 3, 1, 1))
    for t in range(frames):
        angle1 = 5.0 * np.sin(0.3 * t)
        angle2 = spike_deg if t == 7 else 6.0 * np.cos(0.25 * t)
        r0 = np.eye(3)
        r1 = r0 @ Rotation.from_euler("x", angle1, degrees=True).as_matrix()
        r2 = r1 @ Rotation.from_euler("y", angle2, degrees=True).as_matrix()
        p0 = rest[0]
        p1 = p0 + r0 @ (rest[1] - rest[0])
        p2 = p1 + r1 @ (rest[2] - rest[1])
        for j, (rot, pt) in enumerate(((r0, p0), (r1, p1), (r2, p2))):
            matrices[t, j, :3, :3] = rot
            matrices[t, j, :3, 3] = pt - rot @ rest[j]
    return matrices, rest, parent, fps


def test_parse_motion_limits_is_opt_in_and_validates():
    assert parse_motion_limits(None) is None
    assert parse_motion_limits(False) is None
    defaults = parse_motion_limits(True)
    assert defaults == {"max_deg_s": 2160.0, "max_energy": 50.0, "safety": 0.995}
    override = parse_motion_limits({"max_deg_s": 1800}, max_energy=40)
    assert override == {"max_deg_s": 1800.0, "max_energy": 40.0, "safety": 0.995}
    with pytest.raises(ValueError, match="unknown motion_limits"):
        parse_motion_limits({"unknown": 1})


def test_projection_is_exact_noop_when_within_limits():
    matrices, rest, parent, fps = _synthetic_chain(spike_deg=20.0)
    bounded, _, summary = project_motion_limits(matrices, rest, parent, fps, max_deg_s=2160.0, max_energy=50.0)
    assert summary["clamped_intervals"] == 0
    assert np.array_equal(bounded, matrices)


@pytest.mark.parametrize("bad", [False, 0, -1, "60", float("nan"), float("inf")])
def test_limits_and_frame_clock_reject_invalid_numbers(bad):
    matrices, rest, parent, _ = _synthetic_chain()
    for key in ("max_deg_s", "max_energy", "safety"):
        with pytest.raises(ValueError, match="motion_limits"):
            parse_motion_limits({key: bad})
    for fps in (bad, [bad, 1], [60, bad]):
        with pytest.raises(ValueError, match="fps"):
            project_motion_limits(matrices, rest, parent, fps)


def test_rigid_skinning_and_hierarchy_are_checked_even_with_one_frame():
    matrices, rest, parent, fps = _synthetic_chain(frames=1)
    for bad in ([1, 0, 1], [-1, 1, 1], [-1, 0.5, 1], [-1, -2, 1], [-1, 0, 3]):
        with pytest.raises(ValueError):
            project_motion_limits(matrices, rest, bad, fps)
    for i, j, value in ((3, 1, 1), (0, 0, -1), (2, 2, 1.1), (0, 3, np.nan)):
        bad = matrices.copy()
        bad[0, 0, i, j] = value
        with pytest.raises(ValueError):
            project_motion_limits(bad, rest, parent, fps)
    for config in ({"safety": 0.01}, {"safety": 1.1}, 0, 1):
        with pytest.raises(ValueError):
            parse_motion_limits(config)
    with pytest.raises(ValueError, match="disabled"):
        parse_motion_limits(False, max_energy=10)


def test_legal_intervals_keep_original_matrices_even_inside_the_safety_margin():
    source = np.tile(np.eye(4), (3, 1, 1, 1))
    source[:, 0, :3, :3] = Rotation.from_euler("z", [[0], [35.9], [160]], degrees=True).as_matrix()
    original = source.copy()
    out, _, stats = project_motion_limits(source, np.zeros((1, 3)), [-1], [60, 1])
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(out[:2], original[:2])
    assert stats["clamped_intervals"] == 1
    assert stats["peak_deg_s"] <= 2160


def test_energy_limit_preserves_a_turning_link_with_child_first():
    # The child is carried to the opposite side. Linear interpolation would shrink it.
    source = np.tile(np.eye(4), (3, 2, 1, 1))
    rest = np.array([[1, 0, 0], [0, 0, 0]], float)
    source[1:, 0, 0, 3] = -2
    out, points, stats = project_motion_limits(source, rest, [1, -1], [30, 1], max_energy=10, safety=1)
    peak, energy = motion_peaks(out, points, [1, -1], [30, 1])
    assert stats["raw_max_mean_energy_j_kg"] == 900
    assert stats["clamped_intervals"] == 2 and peak == 0 and 9.99 < energy <= 10
    np.testing.assert_allclose(np.linalg.norm(points[:, 0] - points[:, 1], axis=1), 1, atol=1e-12, rtol=0)


def test_projection_bounds_secondary_chain_angular_spike_and_preserves_rigidity():
    matrices, rest, parent, fps = _synthetic_chain(spike_deg=140.0)
    pts_raw = np.einsum("tnij,nj->tni", matrices[..., :3, :3], rest) + matrices[..., :3, 3]
    raw_peak, _ = motion_peaks(matrices, pts_raw, parent, fps)
    assert raw_peak > 4000.0

    bounded, pts, summary = project_motion_limits(matrices, rest, parent, fps, max_deg_s=2160.0, max_energy=50.0)
    assert summary["clamped_intervals"] >= 1
    peak, energy = motion_peaks(bounded, pts, parent, fps)
    assert peak <= 2160.0
    assert energy <= 50.0
    rot = bounded[..., :3, :3]
    assert np.allclose(rot.swapaxes(-2, -1) @ rot, np.eye(3), atol=1e-10)
    assert np.all(np.linalg.det(rot) > 0.999999)
    # Chain head-to-tail link offsets remain exact (no stretching).
    link_lengths = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=-1)
    assert np.allclose(link_lengths, 0.1, atol=1e-12)


def test_contact_motion_limits_clears_both_surface_contacts_and_angular_spikes(tmp_path):
    take = tmp_path / "take"
    spec = Path(__file__).resolve().parents[1] / "examples/move_spec.json"
    api.execute("build", spec=spec, target=take)
    sk = read(take / "skeleton.json")
    with np.load(take / "poses.npz", allow_pickle=False) as z:
        poses = z["matrices"][:12].copy()
        fps = z["fps"]
    # Spike a joint of the very strand used by the surface plan.
    names = sk["names"]
    parent = np.asarray(sk["parent"])
    rest = np.asarray(sk["rest"], float)
    leaf = names.index("yarn.0.04")
    p_idx = int(parent[leaf])
    spin = Rotation.from_euler("z", 155.0, degrees=True).as_matrix()
    p_rot = poses[2, p_idx, :3, :3]
    p_pt = p_rot @ rest[p_idx] + poses[2, p_idx, :3, 3]
    offset_local = poses[2, p_idx, :3, :3].T @ (
        (poses[2, leaf, :3, :3] @ rest[leaf] + poses[2, leaf, :3, 3]) - p_pt
    )
    new_rot = poses[2, leaf, :3, :3] @ spin
    new_pt = p_pt + p_rot @ offset_local
    poses[2, leaf, :3, :3] = new_rot
    poses[2, leaf, :3, 3] = new_pt - new_rot @ rest[leaf]
    spiked_poses = tmp_path / "spiked_poses.npz"
    np.savez(spiked_poses, matrices=poses, names=names, fps=fps)

    plan_path = tmp_path / "contact_plan.json"
    plan_doc = {
        "schema_version": "daedalus-contact/0.1",
        "receivers": {"body": {"bone": "Head", "parts": ["head"], "enclosure": "outer_shell"}},
        "groups": {"moving": {"parts": ["yarn.0"], "receivers": ["body"]}},
    }
    write(plan_path, plan_doc)

    # Without motion_limits, preflight fails on motion_limits.
    raw_out = tmp_path / "contact_raw"
    contact.contact(take, plan_path, raw_out, poses=spiked_poses)
    raw_pre = preflight.preflight(
        take,
        tmp_path / "pre_raw.json",
        poses=raw_out / "poses.npz",
        cloth=raw_out / "cloth.npz",
        surface_plan=plan_path,
    )
    checks_raw = {c["check"]: c for c in json.loads((tmp_path / "pre_raw.json").read_text("utf-8"))["checks"]}
    assert checks_raw["motion_limits"]["status"] == "fail"
    assert checks_raw["motion_limits"]["metrics"]["peak_deg_s"] > 4000
    assert not raw_pre["technical_pass"]

    # With opt-in max_deg_s=2160, both surface_contacts and motion_limits pass.
    bounded_out = tmp_path / "contact_bounded"
    res = contact.contact(take, plan_path, bounded_out, poses=spiked_poses, max_deg_s=2160.0)
    assert res["motion_limits"]["clamped_intervals"] >= 1
    assert res["motion_limits"]["peak_deg_s"] <= 2160.0
    pre = preflight.preflight(
        take,
        tmp_path / "pre_bounded.json",
        poses=bounded_out / "poses.npz",
        cloth=bounded_out / "cloth.npz",
        surface_plan=plan_path,
    )
    checks_bounded = {
        c["check"]: c for c in json.loads((tmp_path / "pre_bounded.json").read_text("utf-8"))["checks"]
    }
    assert checks_bounded["motion_limits"]["status"] == "pass"
    assert checks_bounded["surface_contacts"]["status"] == "pass"
    assert pre["accepted"] is False
