"""Three-dimensional continuous Sway runs and the constrained endpoint correction."""

from types import SimpleNamespace

import numpy as np
import pytest

from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR, Solver, Sway
from daedalus.physics import anticipation as shoot
from daedalus.physics.coupled import _gradient
from daedalus.physics.lookahead import Options
from daedalus.rig.skeleton import humanoid


def model(options, laps=1, settle=0.0, obstacle=False):
    coords = Coords(0.005, 346)
    sw = Sway(Frame(coords), rate=240, settle=settle, laps=laps, lookahead=options)
    if obstacle:
        sw.bar("body", "Hips", (0, 0, 42), (0, 0, 106), 23)
    sw.chain("lock", [[0, 30, 25], [0, 32, 60], [0, 36, 100]], "Head", LONG_HAIR, avoid="body" if obstacle else ())
    return sw, sw.grow(humanoid(coords, {}))


@pytest.mark.parametrize(
    "settings",
    [
        dict(solver="unknown"),
        dict(solver="shooting", warmup_s=0),
        dict(solver="shooting", lead_s=1),
        dict(solver="shooting", jobs=9),
        dict(solver="shooting", jobs=True),
        dict(solver="shooting", jobs=0),
        dict(solver="shooting", limit_mm=-1),
        dict(solver="shooting", limit_mm=float("nan")),
        dict(solver="shooting", hair_wave={}),
    ],
)
def test_no_mixing_partitioned_and_continuous_parameters(settings):
    with pytest.raises(ValueError):
        Options.parse(settings, 1)


def test_one_settle_for_all_laps_even_at_ntsc_rates(monkeypatch):
    sw, sk = model(None, laps=2, settle=0.1)
    poses = np.tile(np.eye(4), (73, len(sk.names), 1, 1))
    poses[:, sk.index("Head"), 0, 3] = np.sin(np.arange(len(poses)) / 12) * 0.01
    way = np.sin(np.arange(3 * len(poses)).reshape(-1, 3) * 0.01) * 0.03
    fps = (30000, 1001)
    direct, _ = sw.run(sk, poses, fps, air=(0.3, 0.002), way=way)
    calls = []
    original = Solver.frame

    def record(self, *args, **kwargs):
        calls.append(kwargs.get("index"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Solver, "frame", record)
    sw.lookahead = Options.parse({"solver": "shooting", "jobs": 2}, 2)
    out, report = sw.run(sk, poses, fps, air=(0.3, 0.002), way=way)
    audit = report["lookahead"]
    assert calls == [-3, -2, -1] + list(range(73)) * 2
    np.testing.assert_array_equal(out, direct)
    assert audit["chunk_start_frames"] == [1, 61, 121] and audit["warmup_s"] == 0
    assert audit["settle_frames"] == 3 and audit["laps"] == 2
    assert audit["technical_pass"] and not audit["accepted"] and not audit["contacts_tested"]
    assert audit["proposed_links"] == 0 and audit["lap_position_mm"] > 0


def test_true_contact_replay_preserves_bone_lengths_and_is_worker_invariant():
    sw, sk = model(dict(solver="shooting"), laps=2, obstacle=True)
    poses = np.tile(np.eye(4), (135, len(sk.names), 1, 1))
    t = np.arange(135) % 120
    poses[(t >= 10) & (t < 48), sk.index("Head"), 1, 3] = -0.105
    raw = poses.copy()
    first, record = sw.run(sk, poses, (60, 1))
    sw.lookahead = Options.parse(dict(solver="shooting", jobs=2), 2)
    repeated, other = sw.run(sk, poses, (60, 1))
    np.testing.assert_array_equal(poses, raw)
    np.testing.assert_array_equal(first, repeated)
    assert record == other
    audit = record["lookahead"]
    assert audit["solver"] == "shooting" and audit["schema_version"] == "lookahead-audit/1.0"
    assert audit["before_mm"] > 0.5 >= audit["after_mm"]
    assert audit["events"] and audit["remaining"] == [] and audit["worsened_frames"] == []
    assert audit["controlled_links"] and audit["action_scale"] > 0
    assert audit["chunk_start_frames"] == [1, 121, 241] and audit["technical_pass"]

    def point(key):
        initial = np.array([bone[key] for bone in sw.bones])
        return np.einsum("fnij,nj->fni", first[:, :, :3, :3], initial) + first[:, :, :3, 3]

    head, tail = point("head"), point("tail")
    np.testing.assert_allclose(head[:, 1], tail[:, 0], atol=1e-12, rtol=0)
    lengths = np.linalg.norm(tail - head, axis=-1)
    np.testing.assert_allclose(lengths, np.broadcast_to(lengths[0], lengths.shape), atol=1e-12, rtol=0)


def test_residual_pressure_is_integrated_and_logged():
    sw, sk = model(dict(solver="shooting"), obstacle=True)
    base = np.tile(np.eye(4), (20, len(sk.names), 1, 1))
    base[10:, sk.index("Head"), 1, 3] = -0.13
    _, report = sw.run(sk, base, (60, 1))
    audit = report["lookahead"]
    assert audit["before_mm"] > 1.0 and audit["after_mm"] <= 0.5
    assert audit["residual_frames"] and audit["max_residual_step_mm"] > 0
    assert audit["after_apart_mm"] <= audit["before_apart_mm"] + 1e-6


def test_do_not_hide_unresolved_breach_when_controls_cannot_help(monkeypatch):
    sw, sk = model(dict(solver="shooting"), obstacle=True)
    base = np.tile(np.eye(4), (20, len(sk.names), 1, 1))
    base[10:, sk.index("Head"), 1, 3] = -0.13
    monkeypatch.setattr(shoot, "_actions", lambda *args: ({}, 0))
    monkeypatch.setattr(shoot, "resolve", lambda *args: 0.0)
    _, report = sw.run(sk, base, (60, 1))
    audit = report["lookahead"]
    assert audit["remaining"] and audit["before_mm"] == audit["after_mm"] > 0.5
    assert not audit["technical_pass"] and not audit["accepted"]


def test_middle_of_link_has_fractional_leverage_and_uses_full_parent_motion():
    row = {}
    s = SimpleNamespace(above=[-1, 0, 1])
    axis = np.eye(3)
    _gradient(s, axis, 2, 0.5, np.array([2.0, 4.0, 6.0]), row)
    np.testing.assert_array_equal(row[0], [0, 4, 6])
    np.testing.assert_array_equal(row[1], [2, 0, 6])
    np.testing.assert_array_equal(row[2], [1, 2, 0])


def test_no_trading_peak_for_a_new_breach_an_open_seam_or_greater_total_pressure():
    def clip(peak, apart=1.0):
        return SimpleNamespace(depths=np.array(peak), notes=[dict(apart_mm=apart)])

    original = clip([0.1, 3.0, 0.6, 0.5])
    assert shoot._improves(original, clip([0.2, 2, 0.5, 0.5]), original, 4, 0.5)
    assert not shoot._improves(original, clip([0.2, 0.3, 0.5, 0.6]), original, 4, 0.5)
    assert not shoot._improves(original, clip([0.2, 2, 0.5, 0.5], 2), original, 4, 0.5)
    assert not shoot._improves(original, clip([0.2, 2, 2, 0.5]), original, 4, 0.5)
    assert not shoot._improves(original, clip([0.2, 1, 0.7, 0.5]), original, 4, 0.5)
    assert not shoot._improves(original, clip([0.6, 0.4, 0.5, 0.5]), original, 3, 0.5)
