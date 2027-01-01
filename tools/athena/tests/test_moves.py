"""What the score asks for is what happens. Measured on the finished bodies, one small score per action."""

import numpy as np
import pytest
from bodies import Files

from athena import ActionScore, WeaponSpec
from athena.api import build
from athena.direct import direct
from athena.gates import SWEET
from athena.geometry import angle, between, mv, norm, unit
from athena.moves.spear import _flight
from athena.solve import GRAVITY
from athena.weapons import FLYING, HELD, PLANTED, RECALLED


class Seen:
    """One fighter after the performance, with a few things that are easy to ask."""

    def __init__(self, score, name="hero"):
        self.fps, self.play = score.fps, direct(score.check())
        self.fighter = self.play.fighters[name]
        self.stage, self.plan = self.fighter.stage, self.fighter.plan

    def k(self, second):
        return round(second * self.fps)

    def at(self, name, second=None):
        return self.stage.at(name) if second is None else self.stage.at(name)[self.k(second)]

    def heading(self):
        """Degrees around +Z that the hips look, without jumps of a full turn. 0 is -Y, positive to the left."""
        ahead = -self.stage.turned("Hips")[:, :, 1]
        return np.degrees(np.unwrap(np.arctan2(ahead[:, 0], -ahead[:, 1])))

    def turning(self, name, k):
        """Degrees from one frame to the next."""
        m = self.stage.turned(name)
        return float(angle(m[k], m[k + 1]))

    def weapon(self, share):
        place, turned = self.stage.blade
        shares = np.full(len(place), float(share))
        return place + mv(turned, self.plan.weapon.curve(shares, self.stage.scale))

    def cues(self, kind):
        return [c for c in self.play.cues if c["kind"] == kind]


def score(seconds=3.0, weapon=None, **more):
    s = ActionScore(duration_s=seconds, title="test")
    hero = s.add_actor("hero", **more)
    if weapon:
        hero.add_weapon(weapon)
    return s, hero


SWORD, SPEAR = WeaponSpec.katana("sword"), WeaponSpec.spear("spear")


@pytest.mark.parametrize("yaw, aim", [(0.0, None), (90.0, None), (0.0, -60.0)])
def test_a_dash_goes_as_far_as_it_says_and_where_it_says(yaw, aim):
    s, hero = score(2.0, yaw_deg=yaw)
    hero.burst_dash(start_s=0.3, distance_m=3.0, duration_s=0.5, direction_deg=aim)
    seen = Seen(s)
    way = (seen.at("Hips")[-1] - seen.at("Hips")[0])[:2]
    a = np.radians(yaw if aim is None else aim)
    assert way == pytest.approx(3.0 * np.array([np.sin(a), -np.cos(a)]), abs=0.08)
    speed = norm(np.diff(seen.at("Hips")[:, :2], axis=0)) * 60
    assert 5 < speed.max() < 13
    assert norm(seen.at("Hips", 1.3)[:2] - seen.at("Hips", 0.3)[:2]) > 2.8  # and it arrives in time
    assert seen.at("Head", 0.5)[1] != pytest.approx(seen.at("Hips", 0.5)[1], abs=0.1) or yaw == 90.0  # leans


def test_a_brake_takes_over_from_a_dash():
    s, hero = score(2.5)
    hero.burst_dash(start_s=0.3, distance_m=2.0, duration_s=0.4)
    hero.slide_brake(start_s=0.84, skid_m=0.6, duration_s=0.25, turn_yaw_deg=-30.0)
    seen = Seen(s)
    assert seen.at("Hips", 0.84)[1] == pytest.approx(-2.0, abs=0.15)
    assert seen.at("Hips")[-1, 1] == pytest.approx(-2.6, abs=0.15)
    assert seen.heading()[-1] == pytest.approx(-30.0, abs=6)
    assert seen.cues("slide_brake_spray")


def test_a_blink_is_somewhere_else_after_its_travel():
    s, hero = score(2.0)
    hero.blink_step(start_s=0.5, offset_xy_m=(1.5, -2.0), travel_s=0.08, yaw_delta_deg=90.0)
    seen = Seen(s)
    assert seen.at("Hips", 0.5)[:2] == pytest.approx([0, 0], abs=0.05)
    assert seen.at("Hips", 0.75)[:2] == pytest.approx([1.5, -2.0], abs=0.15)
    assert seen.heading()[-1] == pytest.approx(90.0, abs=3)
    (cue,) = seen.cues("afterimage_window")
    assert seen.k(0.5) <= cue["frame"] <= cue["end_frame"] <= seen.k(0.8)


@pytest.mark.parametrize("landing", ["three_point_fist_R", "crouch"])
def test_a_slam_falls_faster_and_faster_and_lands_on_its_frame(landing):
    s, hero = score(3.5)
    hero.aerial_slam((0.0, 0.9), drop_height_m=6.0, landing=landing)
    seen = Seen(s)
    hips, hit = seen.at("Hips")[:, 2], seen.k(0.9)
    assert hips[0] > 5.5
    fall = -np.diff(hips[: hit + 1]) * 60
    assert (np.diff(fall[seen.k(0.6) :]) > -0.5).all()
    assert fall.max() > 12
    toes = np.minimum(seen.at("Toe.R")[:, 2], seen.at("Toe.L")[:, 2])
    assert toes[hit - 1] > 0.1
    assert toes[hit] < 0.06
    fist = seen.at("Middle1.R")[:, 2].min()
    assert (fist < 0.03) == (landing == "three_point_fist_R")
    assert hips[-1] > 0.8  # and up again
    assert seen.cues("aerial_slam_impact")[0]["frame"] == hit


@pytest.mark.parametrize("landing", ["three_point_fist_R", "crouch"])
def test_a_slam_right_after_the_sword_went_back_has_both_hands_free(landing, tmp_path):
    s, hero = score(5.0, SWORD)
    hero.iai_draw_slash(impact_s=0.6)
    hero.chiburi_noto(start_s=1.3, duration_s=1.0)
    hero.aerial_slam((2.5, 3.2), landing=landing)
    summary = build(s, tmp_path / "take")
    assert (summary["failed"], summary["not_measured"]) == ([], [])


@pytest.mark.parametrize("steep", [-45.0, -10.0, 8.0])
def test_a_draw_cuts_at_the_angle_and_the_moment_it_says(steep):
    s, hero = score(3.0, SWORD)
    hero.iai_draw_slash(impact_s=1.0, windup_s=0.5, cut_angle_deg=steep)
    seen = Seen(s)
    hit, drawn = seen.k(1.0), seen.stage.drawn
    assert (drawn[: seen.k(0.5)] == 0).all()
    assert (drawn[hit:] == 1).all()
    assert ((drawn > 0) & (drawn < 1)).sum() >= 4  # it is drawn, not switched on
    sweet = seen.weapon(SWEET)
    way = sweet[hit] - sweet[hit - 2]
    assert way[0] < 0  # from the left hip to the right
    assert np.degrees(np.arctan2(-way[2], -way[0])) == pytest.approx(steep, abs=8)
    ahead = sweet[hit] - seen.at("UpperChest")[hit]
    assert ahead[1] < -0.65  # in front, as far as arm and blade allow
    assert abs(ahead[0]) < 0.25


@pytest.mark.parametrize(
    "first, last, steep, two", [(72.0, -76.0, 30.0, 1.0), (-72.0, 76.0, 30.0, 1.0), (70.0, -70.0, -35.0, 0.0), (60.0, -60.0, 85.0, 1.0)]
)  # fmt: skip
def test_a_cut_goes_the_way_of_its_arc(first, last, steep, two):
    s, hero = score(3.5, SWORD)
    hero.iai_draw_slash(impact_s=0.9)
    hero.slash(impact_s=2.2, windup_s=0.35, cut_angle_deg=steep, arc_deg=(first, last), two_handed=two)
    seen = Seen(s)
    hit, sweet = seen.k(2.2), seen.weapon(SWEET)
    way = unit(sweet[hit] - sweet[hit - 2])
    across, down = way[0], -way[2]
    assert np.sign(across) == (1.0 if last < first else -1.0)  # positive is the right, and that is -X
    assert np.degrees(np.arctan2(down, abs(across))) == pytest.approx(steep, abs=10)
    speed = norm(np.diff(sweet, axis=0)) * 60
    assert speed[hit - 3 : hit + 1].max() > 10
    held = seen.k(2.2) + 4
    from athena.export import holding

    assert holding(seen.fighter)[held].tolist() == [True, two == 1.0]


def test_the_sword_goes_back():
    s, hero = score(4.0, SWORD)
    hero.iai_draw_slash(impact_s=0.9)
    hero.chiburi_noto(start_s=1.8, duration_s=1.4)
    seen = Seen(s)
    assert seen.stage.drawn[seen.k(1.8)] == 1
    assert (seen.stage.drawn[seen.k(3.25) :] == 0).all()
    assert np.diff(seen.stage.drawn).min() > -0.2  # it slides in
    assert seen.cues("blade_flick")


def test_five_cuts_in_a_row_each_end_before_the_next_one_takes_the_blade(tmp_path):
    s, hero = score(4.0, SWORD)
    hero.iai_draw_slash(impact_s=0.6)
    for k, steep in enumerate((28.0, -20.0, 60.0, 5.0)):
        left = k % 2 == 0
        hero.slash(impact_s=1.0 + 0.4 * k, cut_angle_deg=steep, arc_deg=(72.0, -76.0) if left else (-72.0, 76.0))
    hero.chiburi_noto(start_s=2.5)
    summary = build(s, tmp_path / "take")
    assert (summary["failed"], summary["not_measured"]) == ([], [])
    spans = Files(tmp_path / "take").notes["cuts"]
    hits = [c["frame"] for c in Seen(s).cues("sword_slash_apex")]
    assert [kind for _, _, kind in spans] == ["iai", *["slash"] * 4]
    for (first, last, _), hit, follow in zip(spans, hits, [*spans[1:], (999, 0, "")], strict=True):
        assert (
            first < hit < hit + 5 <= last < follow[0]
        )  # it cuts through what it hits, and then the next one begins


def test_a_short_rest_does_not_end_a_cut_in_the_middle(tmp_path):
    s, hero = score(3.0, SWORD)
    hero.iai_draw_slash(impact_s=0.6)
    hero.slash(
        impact_s=1.5, windup_s=0.6, zanshin_s=0.1
    )  # a slow cut takes longer than it is to rest after the hit
    summary = build(s, tmp_path / "take")
    assert (summary["failed"], summary["not_measured"]) == ([], [])
    _, last, _ = Files(tmp_path / "take").notes["cuts"][1]
    assert last > 1.6 * 60 + 3


def test_a_windup_is_shorter_when_there_is_less_time(tmp_path):
    s, hero = score(1.6, SWORD)
    hero.iai_draw_slash(impact_s=0.05, zanshin_s=0.1)  # would like to begin long before the take does
    hero.slash(impact_s=0.75, windup_s=3.0)  # and this one long before the cut that comes first
    summary = build(s, tmp_path / "take")
    assert (summary["failed"], summary["not_measured"]) == ([], [])


@pytest.mark.parametrize("spin, tilt", [(360.0, 60.0), (-360.0, 8.0), (200.0, 8.0)])
def test_a_sweep_turns_the_body_as_often_as_it_says_and_stays_above_the_ground(spin, tilt):
    s, hero = score(3.0, SPEAR)
    hero.polearm_sweep(impact_s=1.4, duration_s=0.7, spin_yaw_deg=spin, cut_tilt_deg=tilt)
    seen = Seen(s)
    turned = seen.heading()
    full = spin if abs(spin) >= 270 else 0.0  # a shorter one turns shoulders and spear, not the feet
    assert turned[-1] - turned[0] == pytest.approx(full, abs=3)
    tip, hit = seen.weapon(1.0), seen.k(1.4)
    way = tip[hit] - tip[hit - 1]
    assert np.sign(way[0]) == np.sign(spin)
    assert norm(way) * 60 > 8
    assert tip[hit, 1] - seen.at("Hips")[hit, 1] < -1.2
    assert min(tip[:, 2].min(), seen.weapon(-1.0)[:, 2].min()) > 0
    remarks = [r for r in seen.play.remarks if "instead of 60 degrees" in r]
    assert len(remarks) == (tilt == 60.0)  # what the ground does not allow is said, not hidden


@pytest.mark.parametrize("mode, scale", [("helicopter_spin", 1.0), ("giant_javelin_aim", 2.5)])
def test_a_dive_strikes_its_target_in_its_frame(mode, scale):
    s, hero = score(4.5, SPEAR)
    hero.vault_hover_dive(
        0.5, 0.95, 1.8, 2.15, apex_offset_xyz_m=(0.0, 0.3, 3.0), target_xy_m=(0.3, -2.0), hover_mode=mode, construct_scale=scale
    )  # fmt: skip
    seen = Seen(s)
    hit, tip = seen.k(2.15), seen.weapon(1.0)
    assert tip[hit, :2] == pytest.approx([0.3, -2.0], abs=0.01)
    assert -0.07 < tip[hit, 2] < 0
    assert tip[:hit, 2].min() > -0.07
    assert seen.at("Hips")[seen.k(1.4), 2] == pytest.approx(0.88 + 3.0, abs=0.35)
    assert seen.stage.scale.max() == pytest.approx(scale)
    assert seen.stage.scale[-1] == 1
    assert seen.at("Hips")[-1, 2] > 0.7


@pytest.mark.parametrize("warp", [True, False])
def test_a_spear_flies_by_itself_and_comes_back(warp):
    s, hero = score(3.5, SPEAR)
    target = (-1.0, -4.0, 0.0)
    hero.throw_weapon_anchor(0.9, 1.25, 2.2, "pin", target, warp_to_weapon=warp)
    seen = Seen(s)
    state, tip = seen.stage.state, seen.weapon(1.0)
    go, land, back = seen.k(0.9), seen.k(1.25), seen.k(2.2)
    assert (state[:go] == HELD).all()
    assert (state[go + 1 : land] == FLYING).all()
    assert state[land] == PLANTED
    assert tip[land, :2] == pytest.approx(target[:2], abs=1e-6)
    assert np.ptp(tip[land : seen.k(1.8)], axis=0).max() < 1e-9
    place, turned = seen.stage.blade
    free = place[go + 1 : land]
    for k in range(go - 3, go + 8):  # the hand follows the spear when it lets go, it does not snap back
        assert seen.turning("Hand.R", k) < 75
    assert np.diff(free, 2, axis=0) * 3600 == pytest.approx(np.tile([0, 0, -GRAVITY], (len(free) - 2, 1)), abs=1e-6)
    path = unit(np.diff(free, axis=0))
    assert between(turned[land - 1, :, 2], path[-1]) < 4  # it arrives point first
    assert state[back + 2] == HELD
    assert (RECALLED in state) == (not warp)
    near = norm(seen.at("Hips")[back, :2] - np.array(target[:2])) < 2.2
    assert near == warp  # either the fighter goes there, or the spear comes here
    (cue,) = seen.cues("weapon_anchor_pinned")
    assert (cue["frame"], cue["anchor_id"]) == (land, "pin")


def test_a_throw_that_cannot_arrive_says_when_it_could():
    s, hero = score(4.0, SPEAR)
    hero.throw_weapon_anchor(0.9, 1.0, 2.2, "pin", (0.0, -2.0, 0.0))
    with pytest.raises(ValueError, match="no way to fly.* could land at 1"):
        direct(s)
    hand = np.array([0, 0, 1.6])
    with pytest.raises(ValueError, match="further away"):
        _flight(hand, 0.34, hand, 1.5, 0.0, 0.3)


def test_a_field_has_an_anchor_at_every_corner():
    s, hero = score(5.0, SPEAR)
    hero.deploy_polygon_field(0.6, 3.2, (0.0, -1.5), radius_m=1.8, vertices=4, rotation_deg=45.0)
    seen = Seen(s)
    planted = np.array([c["anchor_xyz_m"] for c in seen.cues("anchor_planted")])
    assert len(planted) == 4
    far = planted[:, :2] - [0.0, -1.5]
    assert norm(far) == pytest.approx([1.8] * 4)
    headings = np.sort(np.degrees(np.arctan2(far[:, 1], far[:, 0])) % 360)
    assert np.diff(headings) == pytest.approx([90] * 3)
    (bang,) = seen.cues("polygon_field_detonation")
    assert bang["frame"] == seen.k(3.2)
    assert np.allclose(np.sort(np.array(bang["vertices_xyz_m"])[:, :2], axis=0), np.sort(planted[:, :2], axis=0))


def struck(mode="stagger_slide", **more):
    """Somebody is hit. Who strikes does nothing here, what arrives is the business of the gates."""
    s = ActionScore(duration_s=4.0)
    s.add_actor("hero", origin_xy=(0.0, 1.6))
    s.add_actor("dummy", origin_xy=(0.0, -0.2), yaw_deg=180.0)
    s.add_causal_hit("hero", "dummy", impact_s=1.2, mode=mode, push_m=0.5, hitstop_frames=5, **more)
    return s


@pytest.mark.parametrize("mode", ["stagger_slide", "electric_convulse", "crater_knockdown"])
def test_a_victim_reacts_in_the_frame_of_the_hit_and_not_before(mode):
    seen = Seen(struck(mode), "dummy")
    hit, body = seen.k(1.2), seen.stage.points
    assert norm(np.diff(body[:hit, 0], axis=0)).max() < 0.0005  # only breathing
    assert np.abs(body[hit : hit + 6] - body[hit]).max() < 1e-12  # the blow holds it
    moved = norm(body[hit + 11, :] - body[hit]).max()
    assert moved > 0.05
    pushed = (body[-1, 0] - body[hit, 0])[:2]
    assert pushed[1] < -0.3  # away from the one who strikes
    if mode == "crater_knockdown":
        assert body[-1, seen.stage.rig.index["Head"], 2] < 0.35
    else:
        assert body[-1, seen.stage.rig.index["Head"], 2] > 1.2
        assert -pushed[1] == pytest.approx(0.5, abs=0.12)


def test_a_push_can_have_a_direction_of_its_own():
    seen = Seen(struck(direction_xy=(1.0, 0.0)), "dummy")
    way = (seen.at("Hips")[-1] - seen.at("Hips", 1.2))[:2]
    assert way[0] > 0.35
    assert abs(way[1]) < 0.15


def test_everybody_who_is_part_of_a_hit_stands_still_for_the_longest_stop():
    s = struck()
    s.actors[0].add_weapon(SWORD)
    s.actors[0].iai_draw_slash(impact_s=1.2, hitstop_frames=8)
    for fighter in direct(s).fighters.values():
        points = fighter.stage.points
        assert np.abs(points[72:81] - points[72]).max() < 1e-12
        assert np.abs(points[82] - points[72]).max() > 1e-4


@pytest.mark.parametrize(
    "events, message",
    [
        (lambda h: h.slash(impact_s=1.0), "needs a drawn sword"),
        (lambda h: h.chiburi_noto(start_s=1.0), "needs a drawn sword"),
        (lambda h: (h.iai_draw_slash(impact_s=1.0), h.iai_draw_slash(impact_s=2.4)), "already drawn"),
        (lambda h: (h.iai_draw_slash(impact_s=1.0), h.slash(impact_s=1.15)), "s later"),
    ],
)
def test_actions_that_do_not_fit_together_say_why(events, message):
    s, hero = score(4.0, SWORD)
    events(hero)
    with pytest.raises(ValueError, match=message):
        direct(s)


def test_nothing_can_be_done_without_the_spear_or_on_the_floor():
    s, hero = score(5.0, SPEAR)
    hero.throw_weapon_anchor(0.9, 1.2, 3.5, "pin", (0.0, -4.0, 0.0))
    hero.polearm_sweep(impact_s=2.5)
    with pytest.raises(ValueError, match="until recall_s"):
        direct(s)
    s = struck("crater_knockdown")
    s.actors[1].burst_dash(start_s=3.0, distance_m=1.0)
    with pytest.raises(ValueError, match="lies on the ground"):
        direct(s)


def test_a_step_that_is_too_long_for_the_legs_is_refused():
    s, hero = score(3.0, SWORD, height_m=1.2)
    hero.iai_draw_slash(impact_s=0.8)
    hero.slash(impact_s=1.8, step_m=1.5)
    with pytest.raises(ValueError, match="too far apart"):
        direct(s)


def test_the_same_score_gives_the_same_bits():
    def once():
        s, hero = score(2.5, SWORD)
        hero.iai_draw_slash(impact_s=0.9)
        stage = direct(s).fighters["hero"].stage
        return stage.points.tobytes(), stage.turns.tobytes(), stage.blade[1].tobytes()

    assert once() == once()


def test_the_frame_rate_does_not_change_what_happens():
    """Every second frame of a take with 120 frames per second is the take with 60."""

    def once(fps):
        s, hero = score(2.5, SWORD)
        s.fps = fps
        hero.burst_dash(start_s=0.2, distance_m=1.5)
        hero.iai_draw_slash(impact_s=1.5, hitstop_frames=0)
        return direct(s).fighters["hero"].stage.at("Hips")

    assert np.abs(once(120)[::2] - once(60)).max() < 1e-3
