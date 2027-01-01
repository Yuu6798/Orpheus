"""Every gate has to notice the one thing it is there for. Each test damages a good take in one place."""

import numpy as np
import pytest
from bodies import Files, posed

from athena import ActionScore, api, gates
from athena.geometry import about, mv, norm, rotvec, turn
from athena.skeleton import Rig


@pytest.fixture
def files(built):
    return Files(built("demo")[0])


def frames_of(files, test):
    return np.flatnonzero(test(files.props["draw_fraction"]))


def test_bones_notice_a_joint_that_has_moved(files):
    assert gates.bones(files.take())["pass"] is True
    files.points[40, files.rig.index["Forearm.L"], 0] += 2e-5
    found = gates.bones(files.take())
    assert found["pass"] is False
    assert found["frame"] == 40


def test_bones_notice_a_turn_that_does_not_fit_the_places(files):
    i = files.rig.index["Shin.R"]
    files.turns[77, i] = files.turns[77, i] @ turn("x", 0.01)
    assert gates.bones(files.take())["pass"] is False


def test_pins_notice_a_foot_that_slips_and_say_which(files):
    assert gates.pins(files.take())["pass"] is True
    contact = files.contact("Foot.L")
    files.points[contact["last"], files.rig.index["Foot.L"]] += [1e-4, 0, 0]  # a tenth of a millimetre
    found = gates.pins(files.take())
    assert (found["pass"], found["frame"], found["part"]) == (False, contact["last"], "Foot.L")
    assert found["worst"] == pytest.approx(0.1, abs=1e-6)


def test_pins_notice_a_foot_that_stands_still_in_the_wrong_place(files):
    contact = files.contact("Foot.R")
    contact["point_m"] = (np.array(contact["point_m"]) + [0, 0.001, 0]).tolist()
    assert gates.pins(files.take())["pass"] is False


def test_skating_notices_a_foot_that_nobody_has_mentioned(files):
    assert gates.skating(files.take())["pass"] is True
    contact = files.contact("Foot.L", least=12)
    files.notes["contacts"].remove(contact)
    rows = np.arange(contact["first"], contact["last"] + 1)
    files.points[rows, :, 0] += np.linspace(0, 0.03, len(rows))[:, None]
    found = gates.skating(files.take())
    assert found["pass"] is False
    assert found["worst"] > 12


def test_the_way_of_a_declared_slide_is_added_up(built):
    take = Files(built("demo")[0]).take()
    slides = [c for c in take.contacts if c["kind"] == "slide"]
    assert slides  # the demo brakes on both feet
    assert gates.skating(take)["declared_slides_mm"] > 200
    take.contacts = [c for c in take.contacts if c["kind"] != "slide"]
    found = gates.skating(take)
    assert found["declared_slides_mm"] == 0
    assert found["pass"] is False  # what is not declared is not forgiven


def test_floor_notices_a_sole_and_a_tip_below_it(files):
    assert gates.floor(files.take())["pass"] is True
    files.points[200, :, 2] -= 0.006
    found = gates.floor(files.take())
    assert (found["pass"], found["frame"]) == (False, 200)
    assert found["part"].startswith("sole")
    files.points[200, :, 2] += 0.006
    out = frames_of(files, lambda drawn: drawn == 1)[3]
    low = files.take().blade(1.0)[out, 0, 2]
    files.props["weapon_matrices"][out, 2, 3] -= low + 0.02
    found = gates.floor(files.take())
    assert (found["pass"], found["frame"], found["part"]) == (False, out, "tip")


def test_a_planted_tip_may_be_in_the_ground_but_not_be_dragged_through_it(built):
    files = Files(built("spear_arena")[0])
    assert gates.floor(files.take())["pass"] is True
    contact = files.contact("Weapon", least=3)
    files.notes["contacts"].remove(contact)
    files.props["attachment_state"][contact["first"] : contact["last"] + 1] = gates.HELD
    assert gates.floor(files.take())["pass"] is False  # nobody has said that it is planted there


@pytest.mark.parametrize(
    "name, joint, bent",
    [
        ("elbow", "Forearm.L", turn("z", 25.0)),
        ("knee", "Shin.R", turn("x", 25.0)),
        ("neck", "Head", turn("z", 70.0)),
        ("hip_twist", "Thigh.L", turn("z", 80.0)),
        ("to_palm", "Hand.R", turn("y", 100.0)),
        ("to_thumb", "Hand.L", turn("z", 80.0)),
        ("palm_up", "Hand.L", turn("x", 175.0)),
    ],
)
def test_joints_name_the_one_that_goes_too_far(name, joint, bent):
    rig = Rig.default()
    fine = gates.joints(gates.Take("hero", rig, posed(rig), [], []))
    assert fine["pass"] is True
    wrong = [
        {k for k, v in gates.joints(gates.Take("hero", rig, posed(rig, {joint: m}), [], []))["angles"].items() if "over_deg" in v}
        for m in (bent, bent.T)
    ]  # fmt: skip
    assert {
        name
    } in wrong  # one of both directions is one that this joint does not have, and no other joint complains


def test_smooth_notices_a_limb_that_flips(files):
    assert gates.smooth(files.take())["pass"] is True
    i = files.rig.index["Forearm.R"]
    files.turns[100:, i] = files.turns[100:, i] @ turn("x", 120.0)
    found = gates.smooth(files.take())
    assert (found["pass"], found["joint"], found["frame"]) == (False, "Forearm.R", 99)
    assert found["worst"] > 7000


def test_only_a_warp_may_jump(built):
    files = Files(built("spear_arena")[0])
    jump = norm(np.diff(files.points[:, 0], axis=0))
    assert jump.max() > 0.2  # the blink steps are in there
    assert gates.smooth(files.take())["pass"] is True
    files.notes["warps"] = []
    for gate in (gates.skating, gates.smooth):
        gate(files.take())
    spun = files.turns.copy()
    i = files.rig.index["Hips"]
    spun[300:, i] = spun[300:, i] @ turn("z", 170.0)
    files.motion["rotations"] = spun
    assert gates.smooth(files.take())["pass"] is False


def test_palms_notice_a_handle_that_is_not_in_the_hand(files):
    assert gates.palms(files.take())["pass"] is True
    k = np.flatnonzero(files.props["holding"].all(axis=1) & (files.props["draw_fraction"] == 1))[5]
    files.props["weapon_matrices"][k, 0, 3] += 0.006
    found = gates.palms(files.take())
    assert (found["pass"], found["frame"]) == (False, k)
    assert found["worst"] == pytest.approx(6.0, abs=0.01)


def test_the_scabbard_notices_a_blade_that_leaves_through_its_side(files):
    found = gates.scabbard(files.take())
    assert found["pass"] is True
    assert found["moving"] > 100
    k = frames_of(files, lambda drawn: (drawn > 0.1) & (drawn < 0.9))[0]
    files.props["weapon_matrices"][k, :3, 3] += 0.0015 * files.props["weapon_matrices"][k, :3, 0]
    found = gates.scabbard(files.take())
    assert (found["pass"], found["frame"]) == (False, k)


def test_the_scabbard_notices_a_curved_blade_that_is_pulled_out_straight(files):
    rows = frames_of(files, lambda drawn: (drawn > 0.1) & (drawn < 0.9))
    out, sheath = files.props["weapon_matrices"], files.props["scabbard_matrices"]
    for k in rows:
        out[k] = sheath[k]
        out[k, :3, 3] -= files.props["draw_fraction"][k] * files.weapon.length_m * sheath[k, :3, 2]
    assert gates.scabbard(files.take())["worst"] > 2


def test_the_edge_notices_a_blade_that_is_turned_about_itself(files):
    cuts = files.notes["cuts"]
    assert gates.edge(files.take(), cuts, 2)["pass"] is True
    first, last, _ = cuts[1]
    m = files.props["weapon_matrices"]
    m[first : last + 1, :3, :3] = m[first : last + 1, :3, :3] @ turn("z", 5.0)
    found = gates.edge(files.take(), cuts, 2)
    assert found["pass"] is False
    assert found["worst"] == pytest.approx(5.0, abs=0.3)
    assert first < found["frame"] < last


def test_a_cut_that_is_missing_in_the_notes_does_not_pass_unseen(files):
    _, wanted = gates.asked(files.spec, "hero")
    assert wanted == 2
    found = gates.edge(files.take(), files.notes["cuts"][:1], wanted)
    assert found["pass"] is False
    assert "asks for 2 cuts" in found["reason"]


def test_a_cut_between_two_frames_is_not_called_good(files):
    first, _, kind = files.notes["cuts"][1]
    found = gates.edge(files.take(), [files.notes["cuts"][0], [first, first + 1, kind]], 2)
    assert found["pass"] is None
    assert "too short" in found["reason"]


def test_a_cut_that_cannot_be_measured_does_not_hide_one_that_is_wrong(files):
    (first, last, _), (start, _, kind) = files.notes["cuts"]
    m = files.props["weapon_matrices"]
    m[first : last + 1, :3, :3] = m[first : last + 1, :3, :3] @ turn("z", 5.0)
    found = gates.edge(files.take(), [files.notes["cuts"][0], [start, start + 1, kind]], 2)
    assert found["pass"] is False
    assert found["worst"] == pytest.approx(5.0, abs=0.3)
    report = dict(actors=dict(hero=dict(edge=found)), hits=[], clashes=[], strays=[], technical_pass=False)
    summary = api._summary(report)
    assert summary["failed"] == ["hero.edge"]
    assert "too short" in summary["not_measured"][0]


def test_clearance_notices_a_blade_in_the_own_body(files):
    assert gates.clearance(files.take())["pass"] is True
    k = frames_of(files, lambda drawn: drawn == 1)[10]
    files.props["weapon_matrices"][k, :3, 3] = files.points[k, files.rig.index["Spine"]] + [0, 0.3, 0]
    files.props["weapon_matrices"][k, :3, :3] = turn("x", 90.0)
    found = gates.clearance(files.take())
    assert (found["pass"], found["frame"]) == (False, k)
    assert found["part"] in ("Hips", "Spine", "Chest")


def test_a_stop_is_really_still(files):
    wanted, _ = gates.asked(files.spec, "hero")
    assert [held for _, held in wanted] == [4, 3]
    assert gates.stops(files.take(), wanted)["pass"] is True
    files.points[wanted[0][0] + 2, files.rig.index["Hand.R"]] += 1e-8
    assert gates.stops(files.take(), wanted)["pass"] is False


def test_what_the_score_wants_is_read_from_the_score(built):
    spec = Files(built("spear_arena")[0]).spec
    hero, cuts = gates.asked(spec, "hero")
    dummy, none = gates.asked(spec, "dummy")
    assert (cuts, none) == (2, 0)
    assert set(dummy) <= set(hero)  # whoever is hit stands still together with the one who strikes
    assert (round(2.15 * 60), 3) in dummy


@pytest.mark.parametrize("held", [(2, 5), (5, 2)])
def test_everybody_in_the_same_blow_stands_still_for_the_longest_stop(held, tmp_path):
    score = ActionScore(duration_s=1.4, fps=30)
    score.add_actor("hero").aerial_slam((0.1, 0.6), hitstop_frames=3)
    for name, x, frames in (("left", 0.9, held[0]), ("right", -0.9, held[1])):
        score.add_actor(name, origin_xy=(x, 0))
        score.add_causal_hit("hero", name, 0.6, cause="shock", hitstop_frames=frames)
    summary = api.build(score, tmp_path / "take")
    assert summary["technical_pass"], summary
    for name in ("hero", "left", "right"):
        files = Files(tmp_path / "take", name)
        assert gates.asked(files.spec, name)[0] == [(18, 5)]
        assert gates.stops(files.take(), [(18, 5)])["pass"] is True
        assert gates.stops(files.take(), [(18, 6)])["pass"] is False


def pair(built, name="spear_arena", other="dummy"):
    folder = built(name)[0]
    return Files(folder), Files(folder, other)


def test_a_hit_that_does_not_reach_is_no_hit_and_says_how_far_to_go(built):
    hero, dummy = pair(built)
    hit = hero.spec["hits"][0]
    frame = round(hit["impact_s"] * 60)
    assert gates.blow(hero.take(), dummy.take(), hit, frame)["pass"] is True
    away = gates.blow(hero.take(), dummy.take(), hit, frame)["gap_mm"]
    dummy.points[:, :, 1] -= 1.0
    found = gates.blow(hero.take(), dummy.take(), hit, frame)
    assert found["pass"] is False
    assert found["gap_mm"] > away + 300
    hero.points[:, :, :2] += found["move_attacker_by_m"]
    hero.props["weapon_matrices"][:, :2, 3] += found["move_attacker_by_m"]
    assert gates.blow(hero.take(), dummy.take(), hit, frame)["gap_mm"] < 60


def test_a_field_and_a_shock_have_to_be_where_the_victim_is(built):
    hero, dummy = pair(built)
    by_field = next(h for h in hero.spec["hits"] if h["cause"] == "field")
    frame = round(by_field["impact_s"] * 60)
    x, y = dummy.points[frame, 0, :2]
    around = dict(frame=frame, vertices_xyz_m=[[x - 1, y - 1, 0], [x + 1, y - 1, 0], [x, y + 1, 0]])
    aside = dict(frame=frame, vertices_xyz_m=[[x + 1, y, 0], [x + 2, y, 0], [x + 2, y + 1, 0]])
    a, b = hero.take(), dummy.take()
    assert gates.blow(a, b, by_field, frame, around)["pass"] is True
    assert gates.blow(a, b, by_field, frame, aside)["pass"] is False
    assert gates.blow(a, b, by_field, frame, around | dict(frame=frame + 5))["pass"] is False
    assert gates.blow(a, b, by_field, frame)["pass"] is False
    shock = by_field | dict(cause="shock")
    assert gates.blow(a, b, shock, frame, None, dict(frame=frame, origin_m=[x, y + 1.5, 0]))["pass"] is True
    assert gates.blow(a, b, shock, frame, None, dict(frame=frame, origin_m=[x, y + 2.5, 0]))["pass"] is False
    assert gates.blow(a, b, shock, frame)["pass"] is False


def test_blades_have_to_meet_in_the_frame_of_the_clash(built):
    hero, rival = pair(built, "duel", "rival")
    (clash,) = hero.spec["clashes"]
    frame = round(clash["clash_s"] * 60)
    found = gates.crossing(hero.take(), rival.take(), clash, frame)
    assert found["pass"] is True
    assert found["point_off_mm"] < 20
    assert gates.crossing(hero.take(), rival.take(), clash, frame + 1)["pass"] is False  # they touch before already
    rival.props["weapon_matrices"][:, 1, 3] -= 0.02
    assert gates.crossing(hero.take(), rival.take(), clash, frame)["pass"] is False
    rival.props["weapon_matrices"][:, 1, 3] += 0.04
    assert gates.crossing(hero.take(), rival.take(), clash, frame)["pass"] is False


def test_a_weapon_in_somebody_else_without_a_hit_is_found(built):
    hero, dummy = pair(built)
    hits = [(round(h["impact_s"] * 60), h["hitstop_frames"]) for h in hero.spec["hits"] if h["cause"] == "weapon"]
    assert gates.through(hero.take(), dummy.take(), hits) == []
    (unsaid,) = gates.through(hero.take(), dummy.take(), [])  # the first blow only touches, the second one cuts
    assert unsaid["first"] <= hits[1][0] <= unsaid["last"]
    assert unsaid["depth_mm"] > 5
    assert unsaid["part"].startswith("Thigh")


def test_a_warp_is_left_out_of_what_cannot_be_measured_there(built):
    files = Files(built("spear_arena")[0])
    take = files.take()
    first, last = files.notes["warps"][0][:2]
    assert take.warped[first - 1 : last + 2].all()
    assert take.warped.mean() < 0.1  # and that is not a way around the gates


def test_the_measure_of_a_twisted_thigh_does_not_depend_on_how_far_it_is_lifted():
    for lifted in (0.0, 60.0, 110.0):
        for spread in (-20.0, 25.0):
            local = turn("x", -lifted) @ turn("y", spread) @ turn("z", 33.0)
            assert gates._around(local[None])[0] == pytest.approx(33.0)


def test_a_few_frames_of_a_blade_are_what_all_of_them_say(files):
    take, shares = files.take(), np.linspace(-1, 1, 7)
    every = take.blade(shares)
    assert every.shape == (take.count, 7, 3)
    assert (take.blade(shares, 40) == every[40]).all()
    assert (take.blade(shares, np.array([3, 90, 91])) == every[[3, 90, 91]]).all()
    assert (take.blade(1.0, 40) == every[40, -1:]).all()


def test_the_capsules_follow_the_blade(files):
    take = files.take()
    k = frames_of(files, lambda drawn: drawn == 1)[0]
    ends = take.props["capsules_m"][k]
    assert ends[0, :3] == pytest.approx(take.blade(0.0)[k, 0])
    assert ends[2, 3:6] == pytest.approx(take.blade(1.0)[k, 0])
    assert norm(rotvec(about(np.array([0.0, 0, 1]), 10.0))) == pytest.approx(np.radians(10))
    assert mv(np.eye(3), ends[0, :3]) == pytest.approx(ends[0, :3])
