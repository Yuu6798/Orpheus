"""The closing sleeve edge can miss every vertex and still cut the forearm."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR, Solver, Sway, body_of
from daedalus.physics.lookahead import Options, SwayState
from daedalus.recast.clearance import SurfaceCheck, intrusion
from daedalus.recast.portrait import act
from daedalus.recast.response import correct, fades, refine
from daedalus.recast.rig import restore, snapshot
from daedalus.recast.solve import enforce, inspect, retime, retry, safeguard
from daedalus.rig.skeleton import humanoid
from daedalus.rig.skinning import LEVELS


def test_interior_edge_and_taper_on_whole_triangles():
    triangle = np.array([[[-2.0, -1, 0], [2.0, -1, 0], [0.0, 2, 0]]])
    a, b = np.array([0, 0, -1.0]), np.array([0, 0, 1.0])
    assert intrusion(triangle, a, b, 0.2, 0.4) == pytest.approx(0.3)
    assert intrusion(triangle, b, a, 0.4, 0.2) == pytest.approx(0.3)
    assert intrusion(triangle, a, a, 0.3, 0.4) == 0
    left = np.array([0, -1.05, -2.0])
    right = np.array([0, -1.05, 2.0])
    assert intrusion(triangle, left, right, 0.1, 0.1) == pytest.approx(0.05)
    # The closest point of a growing sphere is not at the perpendicular projection.
    p = np.array([0.18, 0.0, 0.0])
    expected = 0.3 - 0.18 * np.sqrt(1 - 0.1**2)
    assert intrusion(np.tile(p, (1, 3, 1)), a, b, 0.2, 0.4) == pytest.approx(expected)
    assert intrusion(triangle, a, a, 1.04, 1.1) == pytest.approx(0.1)


def fixture():
    coords = Coords(0.005, 346)
    sw = Sway(Frame(coords), rate=240, settle=0)
    sw.chain("lock", [[0, 0, 100], [0, 0, 130], [0, 0, 156]], "Head", LONG_HAIR)
    sw.bar("body", "Head", (0, 0, 156), (0, 0, 145), 3.0)
    body = sw.grow(humanoid(coords, {}))
    return sw, body


def sheet(sw, sk, dx=0.04):
    center = np.array([dx, 0, 0.98])
    t = np.array([[0, -0.02, 0], [0, 0.02, 0], [0, 0, 0.025]])
    mesh = dict(
        vertices=center + t,
        faces=np.array([[0, 1, 2]]),
        part_names=np.array(["panel"]),
        part=np.zeros(3, int),
        joints=np.full((3, 1), len(sk.names) - 1),
        weights=np.full((3, 1), LEVELS),
    )
    return SurfaceCheck(mesh, sk, sw, [dict(cloth=["panel"], bar="body")])


def track(sk):
    return np.tile(np.eye(4), (13, len(sk.names), 1, 1))


def test_frozen_rig_and_half_step_state_match(tmp_path):
    sw, sk = fixture()
    snapshot(tmp_path, sk, sw)
    other = restore(tmp_path, sk.record(), {}, None)
    a = track(sk)
    a[:, :, 0, 3] = 0.02 * np.sin(np.arange(len(a)) * 0.5)[:, None]
    expected = sw.run(sk, a, (24, 1))[0]
    actual = other.run(sk, a, (24, 1))[0]
    assert np.array_equal(expected, actual)
    initial = SwayState(np.array([[2.0]]), np.array([[1.8]]), np.array([[0.0]]))
    half = retime(initial, 1 / 240, 1 / 480)
    assert half.old[0, 0] == pytest.approx(1.9)
    assert retime(half, 1 / 480, 1 / 240).old == pytest.approx(initial.old)
    refined, steps = retry(other, sk, (24, 1), a, np.arange(len(a)) == 6)
    assert steps[6] in (20, 40) and len([k for k in steps if k == 10]) == 12
    assert np.array_equal(refined[:6, -2:], expected[:6])
    sw.bars[0]["solid"] = lambda points: points[:, 0]
    with pytest.raises(ValueError, match="numeric"):
        snapshot(tmp_path, sk, sw)


def test_control_rebuilds_only_the_offending_chain_and_preserves_links():
    sw, sk = fixture()
    check = sheet(sw, sk)
    tape = track(sk)
    i, idx = 6, len(sk.names) - 1
    rot = Rotation.from_rotvec([0, 0.40, 0]).as_matrix()
    tape[i, idx, :3, :3] = rot
    tape[i, idx, :3, 3] = sk.rest[idx] - rot @ sk.rest[idx]
    initial = inspect(check, tape)
    assert initial[i, 0] > 5
    assert np.count_nonzero(initial) == 1
    result, report = correct(sk, sw, check, tape, tape, initial)
    assert report[0]["coarse_candidates"] == 27 and report[0]["fine_candidates"] == 3
    assert inspect(check, result).max() == 0
    assert np.array_equal(result[:, :-2], tape[:, :-2])
    assert np.array_equal(result[[0, 12]], tape[[0, 12]])
    for k in (idx - 1, idx):
        pivot = np.append(sk.rest[k], 1)
        assert np.allclose(result[:, k] @ pivot, result[:, sk.parent[k]] @ pivot, rtol=0, atol=1e-12)
    assert np.allclose(fades(np.arange(13) == 6, 4)[[2, 4, 6, 8, 10]], [0, 0.5, 1, 0.5, 0])


def test_extend_the_hold_when_a_fade_brings_clear_triangles_into_the_bar():
    sw, sk = fixture()
    check = sheet(sw, sk)
    tape = track(sk)
    idx = len(sk.names) - 1
    # The middle pose crosses the bar. At full swing the adjacent poses
    # clear it on the other side, but a partial return hits it again.
    for frame, angle in ((4, 0.73), (6, 0.40), (8, 0.73)):
        rot = Rotation.from_rotvec([0, angle, 0]).as_matrix()
        tape[frame, idx, :3, :3] = rot
        tape[frame, idx, :3, 3] = sk.rest[idx] - rot @ sk.rest[idx]
    initial = inspect(check, tape)
    assert np.flatnonzero(initial[:, 0]).tolist() == [6]
    result, report = correct(sk, sw, check, tape, tape, initial)
    assert inspect(check, result).max() == 0
    assert report[0]["frames"] == [6]
    assert report[0]["expanded_frames"] == [4, 8]
    assert np.array_equal(result[:, :-2], tape[:, :-2])


def test_detect_unresolvable_intersection_instead_of_publishing():
    sw, sk = fixture()
    impossible = sheet(sw, sk, dx=0)
    tape = track(sk)
    with pytest.raises(ValueError, match=r"garment penetrates.*frame 100, bar body, bone Head"):
        safeguard(sk, sw, impossible, (24, 1), tape, tape, first_frame=100)


def test_recast_preserves_the_chain_margin_even_if_the_triangle_is_clear():
    sw, sk = fixture()
    sw.lookahead = Options(limit_mm=0.5)
    for bone in sw.bones:
        bone["avoid"] = ("body",)
    for end in ("a", "b"):
        sw.bars[0][end][0] = 0.03
    surface = sheet(sw, sk, dx=-0.05)
    tape = track(sk)
    rotation = Rotation.from_rotvec([0, -0.225, 0]).as_matrix()
    tape[6, -1, :3, :3] = rotation
    tape[6, -1, :3, 3] = sk.rest[-1] - rotation @ sk.rest[-1]
    fps = (24, 1)
    probe = Solver(sw, sk, fps)

    def depth(pose):
        links = pose[-len(sw.bones) :]
        probe.x = (links[:, :3, :3] @ probe.tail0[..., None])[..., 0] + links[:, :3, 3]
        return probe.look(*body_of(sk, pose))["inside_mm"]

    assert inspect(surface, tape).max() == 0
    assert depth(tape[6]) > 10
    result, audit = safeguard(sk, sw, surface, fps, tape, tape)
    assert max(map(depth, result)) <= 0.5
    assert audit["before_chain_mm"] == pytest.approx(depth(tape[6]))
    assert audit["max_chain_inside_mm"] == pytest.approx(max(map(depth, result)), abs=1e-9)
    assert audit["affected_frames"] == 0 and audit["chain_affected_frames"] == 1
    assert audit["max_mesh_inside_mm"] == inspect(surface, result).max() == 0


def test_bounded_phase_refinement_handles_an_inactive_column():
    fine = SimpleNamespace(poses=lambda c, m: np.array([[c[1]]]))
    check = SimpleNamespace(depths=lambda row, g: np.maximum(0, 0.73 - row))
    tuned, steps, residual = refine(fine, check, [0], np.array([True]), (0.0, 0.65, 4), np.array([0]))
    assert 0 < steps <= 3 and residual == 0 and 0.73 <= tuned[1] <= 1


def test_margin_gate_reports_the_absolute_frame_and_rejects_invalid_samples():
    check = SimpleNamespace(limit_mm=0.2, rows=[(None, None, {"name": "arm", "bone": "Forearm.R"})])
    mesh = np.zeros((2, 1))
    enforce(check, mesh, np.array([[0.0], [0.2]]), 25)
    with pytest.raises(ValueError, match=r"chain exceeds.*frame 26, bar arm, bone Forearm.R"):
        enforce(check, mesh, np.array([[0.0], [0.45]]), 25)
    with pytest.raises(ValueError, match="non-finite"):
        enforce(check, mesh, np.full_like(mesh, np.nan), 25)


def test_blink_is_a_pulse_even_when_the_next_key_is_far_away():
    shot: dict = dict(
        frame_range=[10, 99], key_anchors=[dict(frame=14, blink=1), dict(frame=80, blink=0, head_yaw_deg=15)]
    )
    motion, angles = act(shot, 24)
    assert motion[4, 0] == 1 and motion[20, 0] == 0 and angles["yaw_deg"][-1] == 15
    shot["key_anchors"][1]["head_yaw_deg"] = 16
    with pytest.raises(ValueError, match="angle"):
        act(shot, 24)
