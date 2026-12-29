"""Small rig with two independent chains. No image, external process or random input."""

import json

import numpy as np
import pytest

from daedalus.build import build
from daedalus.contract import read, write
from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR, Relief, Sway
from daedalus.demo import doll
from daedalus.recast.adjust import Check, Excursions, MotionBudget, Relax, Tilt, Window, fit
from daedalus.recast.links import LinkSpacing
from daedalus.recast.probes import BendLimits, Contacts
from daedalus.rig.skeleton import humanoid
from daedalus.verify import replay, verify


@pytest.fixture()
def rig():
    coords = Coords(0.005, 346)
    sw = Sway(Frame(coords), settle=0, lookahead={})
    sw.bar("body", "Hips", (0, 0, 42), (0, 0, 106), 23)
    for i, name in enumerate(("lock", "neighbour")):
        sw.chain(name, [[i, 30, 25], [i, 32, 60], [i, 36, 100]], "Head", LONG_HAIR, avoid="body")
    sk = sw.grow(humanoid(coords, {}))
    poses = np.tile(np.eye(4), (13, len(sk.names), 1, 1))
    return sk, sw, (30, 1), poses


def wall(poses):
    # The left lock needs to move towards the back. Unit is mm.
    a = poses[:, -4, :3, :3]
    return {"hem": np.maximum(0, 10 - 40 * a[:, 2, 1])}


def window(*moves):
    return Window("hem", 7, 7, 4, moves or (tilt(20),))


def tilt(degrees):
    return Tilt({"lock": 1.0}, (1, 0, 0), degrees)


def test_bar_groups_are_independent_and_share_the_same_solver_contract(rig):
    sk, sw, fps, tape = rig

    def groups(kind, chain, carrier):
        assert kind == "bar" and carrier == "Hips"
        return ("all", chain)

    contact = Contacts(sk, sw, fps, groups)
    assert contact.names == ("all", "lock", "neighbour")
    tape[3, -4:-2, 1, 3] = -0.08
    tape[7, -2:, 1, 3] = -0.08
    observed = contact(tape)
    assert observed["lock"][3] > 1 and observed["neighbour"][3] == 0
    assert observed["neighbour"][7] > 1 and observed["lock"][7] == 0
    np.testing.assert_array_equal(observed["all"], np.maximum(observed["lock"], observed["neighbour"]))
    np.testing.assert_array_equal(contact(tape[3:4])["all"], observed["all"][3:4])
    assert Contacts(sk, sw, fps)(tape)["bar"].tolist() == observed["all"].tolist()
    with pytest.raises(ValueError):
        Contacts(sk, sw, fps, lambda *_: "all")
    with pytest.raises(ValueError):
        Contacts(sk, sw, fps, lambda *_: ())


def test_relief_probe_compares_against_the_rest_depth_in_the_moving_frame(rig):
    sk, sw, fps, poses = rig
    sw.face("body", Relief(np.zeros((2, 2)), -1.0, 2.0, 2.0), [("Hips", None, None)])
    probe = Contacts(sk, sw, fps, lambda kind, chain, bone: (chain,) if kind == "relief" else ())
    poses[2:5, -4:-2, 1, 3] = 0.011
    poses[3, :, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ poses[3, :, :3]
    poses[4, :, 1, 3] += 0.02
    reading = probe(poses)
    np.testing.assert_allclose(reading["neighbour"], 0.0, atol=1e-10)
    expected = np.zeros(len(poses))
    expected[2:5] = 11.0
    np.testing.assert_allclose(reading["lock"], expected, atol=1e-10)
    np.testing.assert_array_equal(probe(poses[::-1])["lock"], reading["lock"][::-1])


def test_cosine_fades_keep_roots_links_body_and_other_chains(rig):
    sk, sw, _, old = rig
    saved = old.copy()
    checks = [Check({"hem": 0.5}, wall)]
    choices = [window(tilt(-20), tilt(10), tilt(20), tilt(20))]
    new, report = fit(*rig, checks, choices)
    again, repeated = fit(*rig, checks, choices)
    assert new.tobytes() == again.tobytes()
    assert json.dumps(report, allow_nan=False) == json.dumps(repeated, allow_nan=False)
    assert not report["accepted"] and not report["all_clear"]
    assert report["windows"][0]["chosen"] == 3  # stable tie
    hem = report["checks"]["hem"]
    assert hem["before"]["over"] == 13 and hem["after"]["over"] < 13
    assert hem["after"]["peak"] == 10 and len(hem["frames"]) == 13
    assert new[:3].tobytes() == old[:3].tobytes() and new[10:].tobytes() == old[10:].tobytes()
    assert new[:, :-4].tobytes() == old[:, :-4].tobytes()
    assert new[:, -2:].tobytes() == old[:, -2:].tobytes()
    assert not np.shares_memory(new, old) and old.tobytes() == saved.tobytes()
    expected = 10 * (1 + np.cos(np.minimum(abs(np.arange(13) - 6), 4) * np.pi / 4))
    np.testing.assert_allclose(new[:, -4, 2, 1], np.sin(np.deg2rad(expected)), atol=1e-14)
    for joint in sw.chains["lock"].bones:
        i = sk.index(joint)
        p = sk.rest[i]
        parent = new[:, sk.parent[i]]
        here = new[:, i]
        np.testing.assert_allclose(
            here[:, :3, :3] @ p + here[:, :3, 3],
            parent[:, :3, :3] @ p + parent[:, :3, 3],
            atol=1e-14,
        )
        np.testing.assert_allclose(np.linalg.det(here[:, :3, :3]), 1)


def test_only_the_requested_distal_links_move_and_each_bend_can_veto(rig):
    sk, sw, fps, original = rig
    bend = BendLimits(sk, sw, fps)
    assert list(bend.limits) == ["bend_joint_1", "bend_joint_3"]
    assert 24 < bend.limits["bend_joint_1"] < 30

    def clearance(poses):
        return {"hem": np.maximum(0, 0.5 - poses[:, -3, 2, 1])}

    shallow = Tilt({"lock": 1.0}, (1, 0, 0), 18, from_level=1)
    deep = Tilt({"lock": 1.0}, (1, 0, 0), 70, from_level=1)
    primary = Check({"hem": 0.0}, clearance)
    raw, _ = fit(*rig, [primary], [window(deep)])
    observed = bend(raw)
    assert observed["bend_joint_1"][6] > 60 and observed["bend_joint_3"].max() < 5
    checks = [primary, Check(bend.limits, bend)]
    new, report = fit(*rig, checks, [window(deep, shallow)])
    assert report["windows"][0]["blocked_by"] == ["bend_joint_1", None]
    assert report["windows"][0]["chosen"] == 2
    assert report["windows"][0]["selected"]["from_level"] == 1
    assert new[:, :-3].tobytes() == original[:, :-3].tobytes()
    assert new[:, -2:].tobytes() == original[:, -2:].tobytes()
    assert new[6, -3, 2, 1] == pytest.approx(np.sin(np.deg2rad(18)))
    rest = sk.rest[-3]
    np.testing.assert_allclose(new[6, -3, :3, :3] @ rest + new[6, -3, :3, 3], rest, atol=1e-14)
    np.testing.assert_array_equal(bend(new)["bend_joint_1"], report["checks"]["bend_joint_1"]["after"]["values"])
    assert bend(new[6:7])["bend_joint_1"][0] <= bend.limits["bend_joint_1"]


def test_bend_measurement_uses_relative_directions_and_rejects_bad_inputs(rig):
    sk, sw, fps, poses = rig
    bend = BendLimits(sk, sw, fps, prefix="cloth")
    expected = bend(poses)
    turned, _ = fit(*rig, [Check({"hem": 0.5}, wall)], [window(tilt(65))])
    for name, result in bend(turned).items():
        np.testing.assert_array_equal(result, expected[name])
    with pytest.raises(ValueError):
        bend(poses[:, :-1])
    with pytest.raises(ValueError):
        BendLimits(sk, sw, fps, prefix="")
    for bone in sw.bones:
        bone["bend"] = np.nan
    with pytest.raises(ValueError, match="no limited"):
        BendLimits(sk, sw, fps)


@pytest.mark.parametrize("level", [-1, 2, True, 0.5])
def test_reject_invalid_start_level_even_on_a_quiet_shot(rig, level):
    for move in [Tilt({"lock": 1.0}, (1, 0, 0), 10, from_level=level), Relax(("lock",), 1, from_level=level)]:
        with pytest.raises(ValueError, match="starting link"):
            fit(*rig, [Check({"hem": 100}, wall)], [Excursions("hem", 4, (move,))])


def test_edges_at_the_boundary_anchor_a_moving_column_and_veto_tearing(rig):
    sk, sw, _, old = rig
    sw.sheet(list(sw.chains.values()))
    spacing = LinkSpacing(sw, ("lock",), individual=True, floor=0.0)
    assert len(spacing.columns) == 2
    plain = [Check({"hem": 0.5}, wall)]
    checks = [*plain, Check(spacing.limits, spacing)]
    raw, _ = fit(*rig, plain, [window(tilt(20))])
    assert spacing(raw)["links_apart"].max() > 50
    assert spacing(raw)["links_count"][6] == 2
    assert spacing(raw)["links_below"].max() == 0
    blocked, log = fit(*rig, checks, [window(tilt(20))])
    assert old.tobytes() == blocked.tobytes()
    assert log["windows"][0]["blocked_by"] == ["links_apart"]
    repair = Tilt({"lock": 1.0}, (1, 0, 0), 20, link_passes=48)
    fixed, log = fit(*rig, checks, [window(tilt(20), repair)])
    assert log["windows"][0]["chosen"] == 2
    assert log["windows"][0]["selected"]["link_passes"] == 48
    assert fixed.tobytes() == fit(*rig, checks, [window(repair)])[0].tobytes()
    assert fixed[:, :-4].tobytes() == old[:, :-4].tobytes()
    assert fixed[:, -2:].tobytes() == old[:, -2:].tobytes()
    assert fixed[:3].tobytes() == old[:3].tobytes()
    assert fixed[-3:].tobytes() == old[-3:].tobytes()
    assert np.max(spacing(fixed)["links_apart"]) <= 0.5
    for joint in sw.chains["lock"].bones:
        i = sk.index(joint)
        p = sk.rest[i]
        parent = fixed[:, sk.parent[i]]
        child = fixed[:, i]
        np.testing.assert_allclose(
            child[:, :3, :3] @ p + child[:, :3, 3], parent[:, :3, :3] @ p + parent[:, :3, 3], atol=1e-13
        )
        np.testing.assert_allclose(np.linalg.det(child[:, :3, :3]), 1)


def test_rejoining_a_distal_column_respects_the_fixed_root_and_bend_cone(rig):
    sk, sw, fps, initial = rig
    sw.sheet(list(sw.chains.values()))
    sw.links[:] = [(a, b, 1.0) for a, b, _ in sw.links]
    bends = BendLimits(sk, sw, fps)

    def unfold(batch):
        return {"hem": np.maximum(0, 0.8 - batch[:, -3, 2, 1])}

    # Wide seams leave the correction entirely to the angular limit.
    move = Tilt({"lock": 1.0}, (1, 0, 0), 80, from_level=1, link_passes=3)
    new, report = fit(*rig, [Check(bends.limits, bends), Check({"hem": 0.0}, unfold)], [window(move)])
    assert report["windows"][0]["chosen"] == 1
    assert new[:, :-3].tobytes() == initial[:, :-3].tobytes()
    assert new[:, -2:].tobytes() == initial[:, -2:].tobytes()
    peak = bends(new)["bend_joint_1"].max()
    assert 0 <= bends.limits["bend_joint_1"] - peak < 1e-6
    assert new[6, -3, 2, 1] > 0.15


def test_antiparallel_bend_fallback_keeps_length_and_has_a_stable_direction():
    from daedalus.recast.links import _within_bend

    parent = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    length = np.array([0.125, 0.25])
    segment = -parent * length[None, :, None]
    limit = np.deg2rad([[0.0, 60.0]])
    result = _within_bend(parent, segment.copy(), length, limit)
    np.testing.assert_allclose(np.linalg.norm(result, axis=-1)[0], length, atol=1e-15)
    np.testing.assert_allclose((result * parent).sum(axis=-1) / length, np.cos(limit), atol=1e-15)
    assert result.tobytes() == _within_bend(parent, segment.copy(), length, limit).tobytes()


def test_previous_stretch_cannot_pay_for_opening_another_seam(rig):
    _, sw, _, tape = rig
    with pytest.raises(ValueError, match="no sewn"):
        LinkSpacing(sw, ("lock",))
    sw.sheet(list(sw.chains.values()))
    spacing = LinkSpacing(sw, ("lock", "neighbour"), individual=True)
    tape[6, -4, 0, 3] = -0.1
    alt = tape.copy()
    alt[6, -4, 0, 3] = 0
    alt[6, -3, 0, 3] = -0.1
    a, b = spacing(tape), spacing(alt)
    assert a["links_count"][6] == b["links_count"][6] == 1
    assert a["links_apart"][6] == pytest.approx(b["links_apart"][6])
    assert a["links_edge_1"][6] == 0 < b["links_edge_1"][6]
    for names, options in [
        (("missing",), {}),
        ("lock", {}),
        (("lock",), {"floor": np.inf}),
        (("lock",), {"tolerance_mm": -1}),
    ]:
        with pytest.raises(ValueError):
            LinkSpacing(sw, names, **options)
    with pytest.raises(ValueError, match="batch"):
        spacing(tape[0])


def test_link_passes_apply_only_to_sewn_neighbours_and_are_validated(rig):
    checks = [Check({"hem": 0.5}, wall)]
    move = Tilt({"lock": 1.0}, (1, 0, 0), 20, link_passes=5)
    x = fit(*rig, checks, [window(move)])[0]
    assert x.tobytes() == fit(*rig, checks, [window(tilt(20))])[0].tobytes()


@pytest.mark.parametrize("bad", [-1, False, 0.1])
def test_invalid_link_passes(rig, bad):
    checks = [Check({"hem": 0.5}, wall)]
    with pytest.raises(ValueError, match="link passes"):
        fit(*rig, checks, [window(Relax(("lock",), 1, link_passes=bad))])


def test_link_recovery_reduces_existing_stretch_separately_from_the_contact_blend(rig):
    sk, sw, fps, _ = rig
    sw.sheet(list(sw.chains.values()))
    spacing = LinkSpacing(sw, ("lock",))
    raw, _ = fit(*rig, [Check({"hem": 0.5}, wall)], [window(tilt(20))])

    def peak(fraction, passes=48):
        change = Tilt({"lock": 1.0}, (1, 0, 0), 0, link_passes=passes, link_recovery=fraction)
        plan = Window("links_apart", 7, 7, 4, (change,))
        result, _ = fit(sk, sw, fps, raw, [Check(spacing.limits, spacing)], [plan])
        return spacing(result)["links_apart"][6]

    assert peak(1) <= 0.5 < peak(0.25) < spacing(raw)["links_apart"][6]
    for amount, passes in [(False, 3), (1.1, 4), (-0.1, 5), (0.5, 0), (np.inf, 2)]:
        with pytest.raises(ValueError, match="link recovery"):
            peak(amount, passes)


def test_motion_budget_checks_both_ramps_and_cumulative_offsets(rig):
    sk, sw, fps, old = rig
    checks = [Check({"hem": 0.5}, wall)]
    peak = Window("hem", 7, 7, 1, (tilt(10),))
    unrestricted, report = fit(*rig, checks, [peak])
    assert report["windows"][0]["chosen"] == 1
    length = np.linalg.norm(sw.bones[1]["tail"] - sw.bones[0]["head"])
    shift = float(2 * length * np.sin(np.deg2rad(5.0)))
    rate = fps[0] / fps[1]
    for budget in (
        MotionBudget(shift * 999, 10, 1000),
        MotionBudget(500, rate * shift * 0.99, 1000),
        MotionBudget(500, 10, 2 * shift * rate**2 * 0.99),
    ):
        safe, blocked = fit(*rig, checks, [peak], budget=budget)
        assert safe.tobytes() == old.tobytes()
        assert blocked["windows"][0]["blocked_by"] == ["motion_budget"]
    budget = MotionBudget(shift * 1100, 10, 1000)
    result, log = fit(*rig, checks, [peak, peak], budget=budget)
    assert result.tobytes() == unrestricted.tobytes()
    assert log["windows"][1]["blocked_by"] == ["motion_budget"]
    measured = log["motion"]["measured"]
    assert measured["offset_mm"] == pytest.approx(shift * 1000)
    assert measured["speed_m_s"] == pytest.approx(shift * rate)
    assert measured["accel_m_s2"] == pytest.approx(2 * shift * rate**2)
    assert log["motion"]["budget"]["offset_mm"] == budget.offset_mm


def test_motion_budget_respects_the_rational_fps_and_a_single_frame(rig):
    sk, sw, fps, old = rig
    checks = [Check({"hem": 0.5}, wall)]
    budget = MotionBudget(2000, 2000, 2000)
    _, one = fit(sk, sw, fps, old[:1], checks, [Window("hem", 1, 1, 1, (tilt(4),))], budget=budget)
    assert one["motion"]["measured"]["speed_m_s"] == one["motion"]["measured"]["accel_m_s2"] == 0

    def motion(rate):
        return fit(sk, sw, rate, old, checks, [window()], budget=budget)[1]["motion"]["measured"]

    a = motion((30000, 1001))
    b = motion((15000, 1001))
    assert a["speed_m_s"] == pytest.approx(2 * b["speed_m_s"])
    assert a["accel_m_s2"] == pytest.approx(4 * b["accel_m_s2"])
    with pytest.raises(ValueError):
        fit(*rig, checks, [window()], budget=MotionBudget(np.nan, 1, 1))


def test_one_eye_worsens_on_a_ramp_although_the_peak_and_bad_frame_count_improve(rig):
    def eyes(poses):
        t = poses[:, -4, 2, 1]
        return {"left": np.maximum(0, 1 - 5 * t), "right": np.where((t > 0.10) & (t < 0.20), 1, 0)}

    checks = [Check({"hem": 0.5}, wall), Check({"left": 0, "right": 0}, eyes, frames=(5, 7))]
    new, report = fit(*rig, checks, [window()])
    assert new.tobytes() == rig[-1].tobytes()
    assert report["windows"][0]["chosen"] is None
    assert report["windows"][0]["blocked_by"] == ["right"]
    assert report["checks"]["right"]["frames"] == [5, 7]
    assert report["checks"]["left"]["after"]["over"] == 2


def test_no_trading_one_bad_frame_for_another_or_relaxing_the_limit(rig):
    for value in (np.nextafter(0.5, 1.0), 2.0):

        def monitor(poses, value=value):
            a = poses[:, -4, 2, 1]
            return {"face": np.where(a > 0.1, value, value - 0.1)}

        checks = [Check({"hem": 0.5}, wall), Check({"face": 0.5}, monitor)]
        new, report = fit(*rig, checks, [window()])
        assert new.tobytes() == rig[-1].tobytes()
        assert report["windows"][0]["blocked_by"] == ["face"]


def test_sparse_checks_dont_assume_the_other_frames_pass(rig):
    check = Check({"hem": 0.5}, wall, frames=(7,))
    _, report = fit(*rig, [check], [window()])
    assert report["checks"]["hem"]["frames"] == [7]
    assert report["checks"]["hem"]["after"]["over"] == 0
    assert report["observed_clear"] and not report["all_clear"]
    assert report["checks"]["hem"]["unobserved"] == 12
    assert not report["accepted"]
    with pytest.raises(ValueError, match="target"):
        fit(*rig, [Check({"hem": 0.5}, wall, frames=(1,))], [window()])


def test_automatically_separate_unobserved_and_cleared_frames(rig):
    spec = Excursions("hem", 3, (tilt(20),))
    check = Check({"hem": 0.5}, wall, frames=(1, 2, 8, 9, 13))
    result, report = fit(*rig, [check], [spec])
    assert [(w["first"], w["last"]) for w in report["windows"]] == [(1, 2), (8, 9), (13, 13)]
    assert report["checks"]["hem"]["after"]["over"] == 0
    assert report["windows"][0]["selected"]["degrees"] == 20
    unchanged, empty = fit(*rig[:-1], result, [check], [spec])
    assert not empty["windows"] and result.tobytes() == unchanged.tobytes()


def test_peak_trigger_uses_the_first_tie_and_the_threshold_is_only_for_selection(rig):
    spec = Excursions("hem", 3, (tilt(20),), above=9.0, peak_only=True)
    _, log = fit(*rig, [Check({"hem": 0.5}, wall)], [spec])
    assert [(w["first"], w["last"]) for w in log["windows"]] == [(1, 1)]
    assert log["checks"]["hem"]["limit"] == 0.5
    for bad in (Excursions("hem", 3, (tilt(20),), above=0.3), Excursions("nope", 3, (tilt(20),))):
        with pytest.raises(ValueError):
            fit(*rig, [Check({"hem": 0.5}, wall)], [bad])


def test_a_quiet_cut_still_validates_all_controls_and_timing(rig):
    for spec in (Excursions("hem", 0, (tilt(20),)), Excursions("hem", 3, (tilt(-181),))):
        with pytest.raises(ValueError):
            fit(*rig, [Check({"hem": 100}, wall)], [spec])
    with pytest.raises(ValueError):
        fit(*rig[:2], (30, 0), rig[-1], [Check({"hem": 100}, wall)], [])


def test_overlapping_windows_start_from_the_last_kept_tape(rig):
    checks = [Check({"hem": 0.5}, wall)]
    wide = Window("hem", 4, 8, 3, (tilt(8),))
    at_end = Window("hem", 9, 11, 3, (tilt(15),))
    joined, log = fit(*rig, checks, [wide, at_end])
    first, _ = fit(*rig, checks, [wide])
    last, _ = fit(*rig[:-1], first, checks, [at_end])
    assert joined.tobytes() == last.tobytes()
    assert [row["chosen"] for row in log["windows"]] == [1, 1]


@pytest.mark.parametrize("frames", [(), (7, 7), (0,), (14,), (3, 2), (True,)])
def test_bad_frame_selection(rig, frames):
    with pytest.raises(ValueError, match="frames"):
        fit(*rig, [Check({"hem": 0.5}, wall, frames=frames)], [window()])


@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan, "1", True])
def test_missing_or_invalid_observations_are_never_zeros(rig, bad):
    with pytest.raises(ValueError):
        fit(*rig, [Check({"hem": 0.5}, lambda poses: {"hem": np.full(len(poses), bad)})], [window()])
    with pytest.raises(ValueError):
        fit(*rig, [Check({"hem": bad}, wall)], [window()])


def test_no_duplicate_or_unknown_measurement(rig):
    good = Check({"hem": 0.5}, wall)
    scalar = Check({"hem": 0.5}, lambda _: {"hem": np.array(0)})
    for checks in ([], [good, good], [Check({"iris": 0.5}, wall)], [scalar]):
        with pytest.raises(ValueError):
            fit(*rig, checks, [window()])


def test_inconsistent_batch_measurements_are_caught_on_replay(rig):
    def inconsistent(poses):
        if len(poses) == 13:
            return {"hem": np.full(len(poses), 10.0)}
        return wall(poses)

    with pytest.raises(ValueError, match="replay"):
        fit(*rig, [Check({"hem": 0.5}, inconsistent)], [window()])


@pytest.mark.parametrize(
    "move",
    [
        Tilt({"Hips": 1.0}, (1, 0, 0), 10),
        Tilt({"lock": 2.0}, (1, 0, 0), 10),
        Tilt({"lock": 1.0}, (0, 0, 0), 1),
        Tilt({}, (1, 0, 0), 2),
        Tilt({"lock": 1.0}, (1, np.nan, 0), 1),
        tilt(np.inf),
        tilt(181),
        Relax(("lock",), -1),
        Relax(("lock",), True),
        Relax(("lock",), 1, -0.1),
        Relax(("lock",), 1, 1.05),
        Relax(("lock",), 1, np.inf),
        Relax((), 2),
        Relax(("lock", "lock"), 1),
    ],
)
def test_unsafe_moves(rig, move):
    with pytest.raises(ValueError):
        fit(*rig, [Check({"hem": 0.5}, wall)], [window(move)])


def test_controls_require_a_window_and_finite_rigid_poses(rig):
    good = [Check({"hem": 0.5}, wall)]
    for first, last, span in [(0, 4, 3), (8, 1, 3), (5, 14, 3), (7, 7, 0), (5, 6, True)]:
        with pytest.raises(ValueError):
            fit(*rig, good, [Window("hem", first, last, span, (tilt(5),))])
    for bad in (np.nan, np.inf, 1.1, -1):
        broken = rig[-1].copy()
        broken[0, -1, 0, 0] = bad
        with pytest.raises(ValueError):
            fit(*rig[:-1], broken, good, [window()])


def test_relax_always_computes_a_fresh_proposal_without_moving_the_body(rig):
    sk, sw, fps, m = rig
    m[6:, sk.index("Head"), 1, 3] = -0.14
    sw.lookahead = None
    p, _ = sw.run(sk, m, fps)
    m[:, -4:] = p
    saved = m.copy()
    check = Check({"hem": 0}, lambda poses: {"hem": np.linalg.norm(poses[:, -1, :3, 3], axis=1)})
    move = window(Relax(("neighbour",), 4))
    result, audit = fit(*rig, [check], [move])
    again, log = fit(*rig, [check], [move])
    assert result.tobytes() == again.tobytes() and log == audit
    assert result[:, :-2].tobytes() == saved[:, :-2].tobytes()
    assert saved.tobytes() == m.tobytes()


def test_fractional_relaxation_preserves_the_pose_at_the_window_boundary(rig):
    from daedalus.recast.adjust import _propose

    sk, sw, fps, m = rig
    m = _propose(sk, sw, fps, m, np.ones(len(m)), tilt(-25))
    weights = np.zeros(len(m))
    weights[4:8] = 1
    partial = _propose(sk, sw, fps, m, weights, Relax(("lock",), 2, 0.4))
    ramp = _propose(sk, sw, fps, m, weights * 0.4, Relax(("lock",), 2))
    complete = _propose(sk, sw, fps, m, weights, Relax(("lock",), 2))
    np.testing.assert_array_equal(partial, ramp)
    assert np.any(partial[6] != complete[6])
    np.testing.assert_allclose(partial[weights == 0], m[weights == 0], atol=1e-12)
    assert np.array_equal(partial[:, :-4], m[:, :-4])
    assert np.array_equal(partial[:, -2:], m[:, -2:])


def test_build_registers_the_checks_only_on_the_main_cut_and_replays(tmp_path):
    data = doll()
    data["parts"] = [p for p in data["parts"] if p["id"] == "head"]
    data["views"] = {"front": {"size": [120, 180], "origin": [60, 6]}}
    data["recipe"] = "make.py"
    spec = tmp_path / "spec.json"
    write(spec, data)
    recipe = """
import numpy as np
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR
from daedalus.recast.adjust import Check, Excursions, MotionBudget, Tilt

def evaluate(sk, sw, mesh, fps):
    assert len(mesh["vertices"]) and sw.chains["lock"].bones == sk.sway["lock"]
    index = sk.index(sk.sway["lock"][0])
    def wall(poses):
        return {"depth": np.maximum(0, .25 - poses[:, index, 2, 1])}
    moves = (Tilt({"lock": 1.}, (1,0,0), 30),)
    return [Check({"depth": 0}, wall)], [Excursions("depth", 3, moves)]

def assemble(ctx):
    sw = ctx.sway(Frame(ctx.coords),settle=0,laps=1,lookahead={})
    sw.chain("lock", [[0,30,25],[0,32,60],[0,36,100]], "Head", LONG_HAIR)
    ctx.sway_clearance(evaluate, budget=MotionBudget(1000, 1000, 1000))
    yield from ctx.spec["parts"]
"""
    script = tmp_path / "make.py"
    script.write_text(recipe, encoding="utf8")
    take = tmp_path / "checked"
    build(spec, take)
    log = read(take / "clearance.json")
    assert not log["accepted"] and log["windows"][0]["chosen"] == 1
    assert log["motion"]["measured"]["offset_mm"] > 0
    assert read(take / "lookahead_audit.json")["accepted"] is False
    assert verify(take, spec)["technical_pass"]
    assert replay(spec, take, tmp_path / "again")["identical"]
    script.write_text(
        recipe.replace("ctx.sway_clearance(evaluate, budget=MotionBudget(1000, 1000, 1000))", "pass"),
        encoding="utf8",
    )
    plain = tmp_path / "plain"
    build(spec, plain)
    assert not (plain / "clearance.json").exists()
    for name in ("sway.json", "lookahead_audit.json"):
        assert (plain / name).read_bytes() == (take / name).read_bytes()
    with np.load(take / "poses.npz") as a, np.load(plain / "poses.npz") as b:
        assert a["matrices"][:, :-2].tobytes() == b["matrices"][:, :-2].tobytes()
        assert a["matrices"][:, -2:].tobytes() != b["matrices"][:, -2:].tobytes()
        readings = np.maximum(0, 0.25 - a["matrices"][:, -2, 2, 1])
        assert readings.tolist() == log["checks"]["depth"]["after"]["values"]
        before = np.maximum(0, 0.25 - b["matrices"][:, -2, 2, 1])
        assert before.tolist() == log["checks"]["depth"]["before"]["values"]
    assert (take / "contact.json").read_bytes() == (plain / "contact.json").read_bytes()
