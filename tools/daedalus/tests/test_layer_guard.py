"""Two sheets sharing a root driver, acted on by a moving leg."""

import numpy as np
import pytest

from daedalus.build import build
from daedalus.contract import hashes, read, write
from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import SKIRT, Solver, Sway, body_of
from daedalus.demo import doll
from daedalus.physics.layer_guard import LayerViolation, audit, tips
from daedalus.physics.lookahead import FIRST, REST, Rollout, choose
from daedalus.rig.skeleton import humanoid
from daedalus.verify import replay, verify

PAIR = dict(inner="lining", outer="hem", outward=[0, -1, 0])


def model(pairs, *, lookahead=None, gap=10, driver="Hips", extra=False):
    coords = Coords(0.001, 1730)
    sw = Sway(Frame(coords), rate=240, settle=0, layers=pairs, lookahead=lookahead)
    sw.bar("knee", "Thigh.L", [0, 0, 970], [0, 0, 1150], 115)

    def chain(name, y, at, avoid=()):
        sw.chain(name, [[0, y, z] for z in (810, 890, 970)], at, SKIRT, avoid=avoid)

    chain("lining", -145, "Hips", "knee")
    chain("hem", -145 - gap, driver)
    if extra:
        chain("second", -141, "Hips", "knee")
        chain("other", -250, "Head")
    sk = sw.grow(humanoid(coords, {}))
    track = np.tile(np.eye(4), (16, len(sk.names), 1, 1))
    track[:, sk.index("Thigh.L"), 1, 3] = -0.065 * np.sin(np.arange(len(track)) * np.pi / 16) ** 2
    return sw, sk, track


def endpoints(sw, mat, key):
    points = [b[key] for b in sw.bones]
    return np.einsum("fbij,bj->fbi", mat[:, :, :3, :3], points) + mat[:, :, :3, 3]


@pytest.mark.parametrize("lookahead", [None, {}, {"solver": "shooting"}])
def test_moving_leg_carries_outer_chain_without_changing_keys_or_lengths(lookahead):
    plain, sk, base = model([])
    original, _ = plain.run(sk, base, (60, 1))
    free = endpoints(plain, original, "tail")
    assert (free[:, :2, 1] - free[:, 2:, 1]).min() < -0.002

    sw, sk, track = model([PAIR], lookahead=lookahead)
    mat, report = sw.run(sk, track, (60, 1))
    assert track.tobytes() == base.tobytes()
    assert report["inside_mm"] <= 0.5
    if lookahead is not None:
        assert not report["lookahead"]["accepted"]
    head, tail = (endpoints(sw, mat, k) for k in ("head", "tail"))
    assert (tail[:, :2, 1] - tail[:, 2:, 1]).min() >= 0.0015 - 1e-10
    assert tail[:, 3, 1].min() < -0.17
    np.testing.assert_allclose(head[:, 1::2], tail[:, ::2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(tail - head, axis=-1), 0.08, atol=1e-12, rtol=0)


def test_many_to_one_order_and_repeated_runs_are_byte_identical():
    second = dict(PAIR, inner="second", gap_mm=3.0)
    results = []
    for pairs in ([PAIR, second], [second, PAIR], [PAIR, second]):
        sw, sk, track = model(pairs, extra=True, lookahead={})
        mat, report = sw.run(sk, track, (60, 1))
        tail = endpoints(sw, mat, "tail")
        assert (tail[:, 4:6, 1] - tail[:, 2:4, 1]).min() >= 0.003 - 1e-10
        assert (tail[:, :2, 1] - tail[:, 2:4, 1]).min() >= 0.0015 - 1e-10
        results.append((mat.tobytes(), report))
    assert results[0] == results[1] == results[2]
    plain, _, _ = model([], extra=True)
    assert mat[:, -2:].tobytes() == plain.run(sk, track, (60, 1))[0][:, -2:].tobytes()


@pytest.mark.parametrize(
    "pairs",
    [
        None,
        [PAIR, PAIR],
        [dict(PAIR, inner="hem")],
        [dict(PAIR, gap_mm=True)],
        [dict(PAIR, gap_mm=0)],
        [dict(PAIR, gap_mm=float("nan"))],
        [dict(PAIR, outward=[0, 0, 0])],
        [dict(PAIR, outward=[1, 0, float("inf")])],
        [dict(PAIR, outward=[0, -1])],
        [dict(PAIR, inner="missing")],
        [dict(PAIR, unknown=0)],
        [PAIR, dict(PAIR, inner="second", outward=[0, 1, 0])],
    ],
)
def test_invalid_layers(pairs):
    with pytest.raises(ValueError):
        sw, sk, track = model(pairs)
        sw.run(sk, track, (60, 1))


def test_inverted_rest_incompatible_root_and_inverted_reset_are_rejected():
    for gap in (-2, 0, 1):
        sw, sk, track = model([PAIR], gap=gap)
        with pytest.raises(LayerViolation, match="rest"):
            sw.run(sk, track, (60, 1))
    sw, sk, track = model([PAIR], driver="Head")
    with pytest.raises(ValueError, match="driver"):
        sw.run(sk, track, (60, 1))
    sw, sk, track = model([PAIR])
    sw.bones[2]["follow"] = "Head"
    track[0, sk.index("Head"), :3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    with pytest.raises(LayerViolation, match="reset"):
        sw.run(sk, track, (60, 1))


def test_roundoff_tolerance_never_accepts_touching_layers():
    sw, sk, track = model([dict(PAIR, gap_mm=1e-9)], gap=0)
    with pytest.raises(LayerViolation, match="rest"):
        sw.run(sk, track, (60, 1))


def test_output_audit_rejects_stretched_links_even_when_layers_are_separate():
    sw, sk, track = model([PAIR])
    track[:, -4:] = sw.run(sk, track, (60, 1))[0]
    rig, ends = sk.record(), tips(sw)
    assert audit(sw.layers, rig, track, ends)["pairs"][0]["min_mm"] >= 1.5 - 1e-7
    # Scale only the last bone about its head, keeping every joint attached.
    rest = np.array(rig["rest"][-1])
    bone = track[0, -1, :3]
    bone[:, 3] -= bone[:, :3] @ rest
    bone[:, :3] *= 2
    with pytest.raises(LayerViolation, match="stretched"):
        audit(sw.layers, rig, track, ends)


def test_final_cut_preserves_tangent_and_rebuilds_the_child_at_full_length():
    sw, sk, track = model([PAIR])
    s = Solver(sw, sk, (60, 1))
    turns, places = body_of(sk, track)
    s.reset(turns[0], places[0])
    assert s.guard is not None and s.root is not None
    normal = s.guard.normals(turns[0])
    s.x[2] = s.root[2] + [0.048, 0.0384, -0.0512]
    s.x[3] = s.x[2] + [0, 0, -0.08]
    before = s.x.copy()
    touched = np.zeros(len(s.x), bool)
    s.guard.truncate(s, s.x, s.root, normal, touched)
    np.testing.assert_array_equal(s.x[:2], before[:2])
    np.testing.assert_array_equal(touched, [False, False, True, True])
    assert s.x[2, 1] == pytest.approx(-0.1465)
    assert s.x[2, 0] / (s.x[2, 2] - s.root[2, 2]) == pytest.approx(-0.048 / 0.0512)
    np.testing.assert_allclose(np.linalg.norm(s.x[2] - s.root[2]), 0.08, atol=1e-12, rtol=0)
    np.testing.assert_allclose(s.x[3] - s.x[2], [0, 0, -0.08], atol=1e-12, rtol=0)
    s.x[0, 1] = -1
    with pytest.raises(LayerViolation, match="reach"):
        s.guard.truncate(s, s.x, s.root, normal, touched)


def test_closed_skirt_measures_the_enclosed_bar_before_repairing_a_quiet_seam():
    coords = Coords(0.001, 1730)
    a = np.arange(6) * np.pi / 3
    axes = np.column_stack((np.sin(a), -np.cos(a), np.zeros_like(a)))
    pairs = [dict(inner=f"in{i}", outer=f"out{i}", outward=n.tolist()) for i, n in enumerate(axes)]
    sw = Sway(Frame(coords), rate=240, settle=0, layers=pairs)
    sw.bar("leg", "Thigh.L", [0, 0, 800], [0, 0, 1050], 145)
    for name, r in (("in", 145), ("out", 155)):
        ring = [
            sw.chain(f"{name}{i}", [[x * r, y * r, z] for z in (810, 890)], "Hips", SKIRT, avoid="leg")
            for i, (x, y, _) in enumerate(axes)
        ]
        sw.sheet(ring, ring=True)
    sk = sw.grow(humanoid(coords, {}))
    s = Solver(sw, sk, (60, 1))
    assert s.guard is not None and s.guard.enclosed
    base = np.tile(np.eye(4), (2, len(sk.names), 1, 1))
    base[:, sk.index("Thigh.L"), 1, 3] = [-0.00001, -0.012]
    turns, places = body_of(sk, base)
    for i in range(2):
        s.reset(turns[i], places[i])
        assert s.root is not None
        bars = s._placed(turns[i], places[i])
        # The fast distance query returns zero for an enclosed bar in both poses.
        assert not s._free(s.x, s.root, bars).any()
        before, hit = s.x.copy(), np.zeros(len(s.x), bool)
        s.guard.finish(s, s.x, s.root, s.guard.normals(turns[i]), hit, bars)
        if i == 0:
            np.testing.assert_array_equal(s.x, before)
            assert not hit.any()
        else:
            assert hit[0] and hit[6]
            assert s.x[0, 1] < before[0, 1] - 0.01
            assert s.x[0, 1] - s.x[6, 1] >= 0.0015 - 1e-10


def test_invalid_trial_does_not_contaminate_the_next_candidate(monkeypatch):
    sw, sk, track = model([PAIR], lookahead={})
    turn, place = body_of(sk, track)
    roll = Rollout(sw, sk, (60, 1), turn, place, np.zeros((len(track), 2)), 240)
    score = roll.trials((0, 0, 3), [])
    reference = score(REST)
    step = roll.step

    def fail(index, warm, plan):
        if index == 1 and plan:
            roll.solver.x.fill(np.nan)
            raise LayerViolation("unreachable")
        return step(index, warm, plan)

    monkeypatch.setattr(roll, "step", fail)
    assert score(FIRST[1]) == np.inf
    assert score(REST) == reference


def test_infeasible_warmups_leave_the_available_exact_scores_intact(monkeypatch):
    sw, sk, track = model([PAIR], lookahead={})
    turn, place = body_of(sk, track)
    args = sw, sk, (60, 1), turn, place, np.zeros((len(track), 2))
    fine, cheap = Rollout(*args, 240), Rollout(*args, 120)

    def fail(*args):
        raise LayerViolation("unreachable")

    monkeypatch.setattr(cheap, "prepare", fail)
    # A negative threshold forces a coarse pass even on the quiet first frame.
    assert choose(fine, lambda: cheap, (0, 0, 1), [], -1) == (REST, len(FIRST), [])
    monkeypatch.setattr(fine, "prepare", fail)
    assert choose(fine, lambda: cheap, (0, 0, 1), [], -1) == (REST, 0, [])


def test_build_verify_and_replay_check_actual_output_without_the_recipe(tmp_path):
    data = doll()
    data["parts"] = [p for p in data["parts"] if p["id"] == "head"]
    data["views"] = {"front": {"size": [120, 180], "origin": [60, 6]}}
    data["recipe"] = "make.py"
    data.setdefault("rig", {})["sway_layers"] = [PAIR]
    spec = tmp_path / "spec.json"
    write(spec, data)
    recipe = """
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import SKIRT

def assemble(ctx):
    sw = ctx.sway(Frame(ctx.coords), settle=0, lookahead={})
    for name, y in [("lining", -30), ("hem", -33)]:
        sw.chain(name, [[0,y,150],[0,y,170],[0,y,190]], "Hips", SKIRT)
    yield from ctx.spec["parts"]
"""
    script = tmp_path / "make.py"
    script.write_text(recipe.replace("-33", "-29"), encoding="utf8")
    with pytest.raises(LayerViolation, match="rest"):
        build(spec, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    script.write_text(recipe, encoding="utf8")
    take = tmp_path / "take"
    build(spec, take)
    guard = read(take / "sway.json")["layer_guard"]
    assert not guard["accepted"] and guard["pairs"][0]["min_mm"] >= 1.5 - 1e-7
    assert verify(take, spec)["technical_pass"]
    assert replay(spec, take, tmp_path / "again")["identical"]

    # Rotate the outer chain about the pinned root. All links remain attached
    # and at full length. Even resealing the bytes must not hide the inversion.
    path = take / "poses.npz"
    with np.load(path) as z:
        m, fps = z["matrices"], z["fps"]
    rig = read(take / "skeleton.json")
    start = rig["names"].index("hem.00")
    pivot = m[0, start, :3, :3] @ rig["rest"][start] + m[0, start, :3, 3]
    rotate = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    m[0, start:, :3, :3] = rotate @ m[0, start:, :3, :3]
    m[0, start:, :3, 3] = (m[0, start:, :3, 3] - pivot) @ rotate.T + pivot
    np.savez(path, matrices=m, fps=fps)
    manifest = read(take / "manifest.json")
    manifest["files"]["poses.npz"] = hashes(take)["poses.npz"]
    write(take / "manifest.json", manifest)
    with pytest.raises(LayerViolation, match="output"):
        verify(take)
