"""What a score, a weapon and a skeleton accept, and that they come back from JSON as they went in."""

import json

import numpy as np
import pytest
from bodies import doll

from athena import ActionScore, WeaponSpec
from athena.demo import build_score
from athena.geometry import mv, norm
from athena.score import EVENTS, load_score
from athena.skeleton import JOINTS, SIDES, TARGET, Rig


def duel():
    score = ActionScore(duration_s=4.0)
    for name, y in (("hero", 1.0), ("rival", -1.0)):
        score.add_actor(name, origin_xy=(0, y)).add_weapon(WeaponSpec.katana("sword"))
    return score


def test_a_score_survives_json_to_the_last_number():
    score = build_score()
    data = json.loads(json.dumps(score.to_spec_dict()))
    assert ActionScore.from_spec_dict(data).to_spec_dict() == data
    assert data["accepted"] is False


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(schema_version="athena-spec/0.1"), "schema_version"),
        (dict(accepted=True), "accepted"),
        (dict(extra=1), "exactly"),
        (dict(duration_s=0.0), "duration_s"),
        (dict(duration_s=float("nan")), "duration_s"),
        (dict(fps=29.97), "fps"),
        (dict(fps=True), "fps"),
        (dict(title=""), "title"),
        (dict(actors=[]), "actors"),
    ],
)
def test_a_score_says_what_is_wrong_with_it(change, message):
    with pytest.raises(ValueError, match=message):
        ActionScore.from_spec_dict(build_score().to_spec_dict() | change)


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda h: h.burst_dash(start_s=1.0, distance_m=99.0), "distance_m"),
        (lambda h: h.slash(impact_s=1.0, hitstop_frames=2.5), "whole number"),
        (lambda h: h.slash(impact_s=True), "impact_s"),
        (lambda h: h.iai_draw_slash(impact_s=1.0, cut_angle_deg=60.0), "cut_angle_deg"),
        (lambda h: h.iai_draw_slash(impact_s=1.0, arc_deg=(80.0, -80.0)), "arc_deg"),
        (lambda h: h.aerial_slam((0.2, 1.0), landing="on the head"), "three_point_fist_R"),
        (lambda h: h.blink_step(start_s=1.0, offset_xy_m=(1.0,)), "2 numbers"),
        (lambda h: h._add("slash", impact_s=1.0), "missing"),
    ],
)
def test_an_action_refuses_what_it_cannot_do(call, message):
    with pytest.raises(ValueError, match=message):
        call(ActionScore().add_actor("hero"))


def test_who_acts_has_to_be_there_and_to_carry_the_right_weapon():
    score = duel()
    score.add_blade_clash("hero", "nobody", 2.0, (0, 0, 1.2))
    with pytest.raises(ValueError, match="two different actors"):
        score.check()
    score = duel()
    score.add_causal_hit("hero", "hero", 2.0)
    with pytest.raises(ValueError, match="two different actors"):
        score.check()
    score = duel()
    score.actors[0].polearm_sweep(impact_s=2.0)
    with pytest.raises(ValueError, match="needs a spear"):
        score.check()
    score = duel()
    score.actors[0].slash(impact_s=2.0, weapon="other")
    with pytest.raises(ValueError, match="the sword it names"):
        score.check()
    score = duel()
    score.actors[1].burst_dash(start_s=5.0, distance_m=1.0)
    with pytest.raises(ValueError, match="past the end"):
        score.check()
    with pytest.raises(ValueError, match="already carries"):
        score.actors[0].add_weapon(WeaponSpec.spear())
    score = duel()
    score.add_actor("hero")
    with pytest.raises(ValueError, match="different names"):
        score.check()
    score = ActionScore()
    score.add_actor("../hero")
    with pytest.raises(ValueError, match="lower case"):
        score.check()


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda h: h.aerial_slam((1.0, 0.8)), "impact_s at least 0.1 s after start_s, not 0.8 after 1"),
        (lambda h: h.aerial_slam((0.2, 1.0), recover_end_s=0.9), "recover_end_s at least 0.1 s after impact_s"),
        (lambda h: h.vault_hover_dive(1.0, 0.8, 1.5, 2.0, (0, 0, 3), (0, -1)), "hover_start_s at least"),
        (lambda h: h.vault_hover_dive(0.5, 1.0, 1.05, 2.0, (0, 0, 3), (0, -1)), "dive_start_s at least"),
        (lambda h: h.throw_weapon_anchor(1.0, 0.9, 1.5, "a", (0, -3, 0)), "land_s at least"),
        (lambda h: h.throw_weapon_anchor(0.5, 1.0, 1.05, "a", (0, -3, 0)), "recall_s at least"),
        (lambda h: h.deploy_polygon_field(1.0, 0.5, (0, 0)), "detonate_s at least"),
        (
            lambda h: h.aerial_slam((2.0, 3.0)),
            "aerial_slam at 3 s runs past the end of the take, its last frame is 179",
        ),
        (lambda h: h.throw_weapon_anchor(0.5, 1.0, 3.5, "a", (0, -3, 0)), "throw_weapon_anchor at 3.5 s runs past"),
    ],
)
def test_what_happens_has_to_happen_in_order_and_before_the_end(call, message):
    score = ActionScore(duration_s=3.0)
    hero = score.add_actor("hero")
    hero.add_weapon(WeaponSpec.spear("spear"))
    call(hero)
    with pytest.raises(ValueError, match=message):
        score.check()


def test_the_way_back_to_the_feet_may_be_cut_off_by_the_end_but_no_hit_and_no_clash():
    score = duel()
    score.actors[0].aerial_slam((3.0, 3.9))
    score.check()
    score.add_causal_hit("hero", "rival", 4.0)
    with pytest.raises(ValueError, match="causal_hit at 4 s runs past the end of the take, its last frame is 239"):
        score.check()
    score = duel()
    score.add_blade_clash("hero", "rival", 4.5, (0, 0, 1.2))
    with pytest.raises(ValueError, match=r"blade_clash at 4.5 s runs past"):
        score.check()


def test_a_recipe_is_a_python_file_with_a_score_or_a_frozen_json(tmp_path):
    recipe = tmp_path / "譜面.py"
    recipe.write_text("from athena.demo import build_score\nSCORE = build_score()\n", encoding="utf-8")
    assert load_score(recipe).to_spec_dict() == build_score().to_spec_dict()
    frozen = tmp_path / "score.json"
    frozen.write_text(json.dumps(build_score().to_spec_dict()), encoding="utf-8")
    assert load_score(frozen).to_spec_dict() == build_score().to_spec_dict()
    recipe.write_text("SCORE = 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must define"):
        load_score(recipe)
    frozen.write_text('{"fps": 60, "fps": 30}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_score(frozen)
    with pytest.raises(ValueError, match="expected a recipe"):
        load_score(tmp_path / "score.yaml")


def test_every_action_of_the_score_has_a_move():
    from athena.direct import MOVES

    assert set(EVENTS) <= set(MOVES)


# Weapons


def test_a_curved_blade_leaves_its_scabbard_along_its_own_circle():
    sword = WeaponSpec.katana(length_m=0.9, sori_m=0.03)
    for drawn in (0.0, 0.3, 0.75, 1.0):
        slid = sword.slide(np.array(drawn))
        blade = mv(slid[:3, :3], sword.curve(np.linspace(0, 1, 50))) + slid[:3, 3]
        inside = blade[blade[:, 2] > 0]
        # Every point that is still inside lies on the circle that the scabbard is a part of.
        far = norm(inside[:, 1:] - [sword.bow, 0.0])
        assert np.abs(far - sword.bow).max(initial=0) < 1e-12
        assert len(inside) == pytest.approx(50 * (1 - drawn), abs=1)
    assert sword.curve(1.0)[1] == pytest.approx(0.03, rel=0.01)  # the tip is bent back as far as it says


def test_a_straight_blade_slides_straight_and_a_spear_has_its_hands_the_other_way_round():
    straight = WeaponSpec.katana(sori_m=0.0)
    assert straight.bow is None
    assert straight.slide(np.array(0.5))[2, 3] == pytest.approx(-0.5 * straight.length_m)
    spear = WeaponSpec.spear()
    assert spear.grip("L", 0.34) < spear.grip("R", 0.34)
    assert straight.grip("R", 0.175) < straight.grip("L", 0.175)


def test_weapons_that_nobody_could_hold_are_refused():
    for bad in (
        dict(length_m=9.0), dict(sori_m=0.11, length_m=0.4), dict(grip_span_m=0.5, tail_m=0.3), dict(radius_mm=0.1),
    ):  # fmt: skip
        with pytest.raises(ValueError):
            WeaponSpec.katana(**bad)
    with pytest.raises(ValueError):
        WeaponSpec.spear(grip_span_m=0.6)
    with pytest.raises(ValueError, match="takes only"):
        WeaponSpec.from_dict(dict(colour="red"))


def test_a_weapon_is_fitted_to_the_arms_of_its_owner():
    sword = WeaponSpec.katana()
    small = sword.fitted(0.7)
    assert small.length_m == pytest.approx(0.7 * sword.length_m)
    assert small.bow == pytest.approx(0.7 * sword.bow)
    assert small.grip_span_m >= 0.1


# Skeletons


def test_the_neutral_body_is_the_same_on_both_sides():
    rig = Rig.default()
    for name in JOINTS:
        if name.endswith(".R"):
            assert rig.at(name) * [-1, 1, 1] == pytest.approx(rig.at(name[:-1] + "L"))
    assert rig.height == pytest.approx(1.62)
    assert (rig.size, rig.reach) == pytest.approx((1.0, 1.0))
    assert Rig.default(1.3).size == pytest.approx(1.3 / 1.62)


def test_the_skeleton_of_a_character_is_read_from_its_folder(tmp_path):
    rig = Rig.load(doll(tmp_path / "take"))
    assert rig.stiff_chest
    assert rig.reach == pytest.approx(0.88 * 1.30 / 1.62)
    assert rig.reach < 0.9 * rig.size
    assert rig.at("UpperChest")[2] > rig.at("Chest")[2]
    for s in SIDES:  # boots that do not bend roll over their front edge, not over the joint inside
        assert rig.roll[s][1] < rig.offset(f"Toe.{s}")[1]
    assert np.array_equal(Rig.default().roll["L"], Rig.default().offset("Toe.L"))


def test_a_skeleton_survives_the_file_of_a_take(tmp_path):
    from athena.contract import BIND, write

    rig = Rig.load(doll(tmp_path / "take"))
    write(tmp_path / "bind.json", rig.record() | dict(schema_version=BIND))
    again = Rig.load(tmp_path / "bind.json")
    assert np.array_equal(again.rest, rig.rest)
    assert all(np.array_equal(again.soles[s], rig.soles[s]) for s in SIDES)
    assert again.stiff_chest


def test_a_skeleton_that_cannot_act_is_refused(tmp_path):
    rig = Rig.default()
    places = {n: rig.at(n) for n in TARGET[1:]}
    with pytest.raises(ValueError, match="lacks"):
        Rig.from_points({n: v for n, v in places.items() if n != "Hand.L"})
    with pytest.raises(ValueError, match="left hand"):
        Rig.from_points({n: v * [-1, 1, 1] for n, v in places.items()})
    with pytest.raises(ValueError, match="unusable length"):
        Rig.from_points(places | {"Foot.L": places["Shin.L"]})
    (tmp_path / "x.fbx").write_bytes(b"")
    with pytest.raises(ValueError, match="expected a bind.npz"):
        Rig.load(tmp_path / "x.fbx")
    with pytest.raises(ValueError, match="height_m"):
        Rig.default(9.0)
