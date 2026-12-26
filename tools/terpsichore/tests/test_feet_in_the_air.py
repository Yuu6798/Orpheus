"""Feet that leave the floor: they belong to their shin, they show the sole and the heel, and legs do not go through legs."""

from fractions import Fraction

import numpy as np
import pytest

from terpsichore.choreo import cast, pelvis, rehearse, sample, steps
from terpsichore.choreo.character import neutral_bind
from terpsichore.skeleton import Body

BPM, FPS = 120, 30
AIR = dict(point=4, heel_off=42, heel_on=28)
HIGH = dict(x=0.05, y=-0.1, height=0.52, reach=0.62, start=-0.66)


def written(*moves, beats=8.0, twist=(), **words):
    """A dance of these steps only, with a quiet body. ``twist``: beat and degrees by which the pelvis turns."""
    w = sample.Writer(title="air", bpm=BPM, beats=beats)
    w.sheet.update(words)
    for name, beat, foot, options in moves:
        w.step(name, beat, foot, **options)
    for beat, degrees in ((0, 0), *twist, (beats, 0)):
        w.hips(beat, -1.5, pitch=2, twist=degrees)
    w.chest(0)
    w.face(0)
    w.arm("RL", 0, "rest")
    return rehearse(w.sheet, cast(Body(), neutral_bind(Body())), Fraction(FPS))


def at(beat):
    return round(beat * 60 / BPM * FPS)


def bent(m, s):
    """Degrees between a foot and its shin: 0 as when standing, negative with the toes away from the shin."""
    q = np.einsum("nji,njk->nik", m.rotation(f"Shin.{s}"), m.rotation(f"Foot.{s}"))
    return np.degrees(np.arctan2(-q[:, 2, 1], q[:, 2, 2]))


def heel(m, s):
    """Degrees by which the heel is up against the floor."""
    return np.degrees(np.arcsin(m.rotation(f"Foot.{s}")[:, 2, 1]))


@pytest.fixture(scope="module")
def kicks():
    row = ("kick", 3, "R", HIGH)
    return written(row).planned().motion, written(("kick", 3, "R", dict(HIGH, point=-8)), ankle=AIR).planned().motion


def test_a_high_kick_shows_its_sole(kicks):
    """Written against the floor, the ankle of a high kick is stretched further than any ankle goes."""
    floor, shin = kicks
    top = at(2.4) + int(shin.point("Foot.R")[at(2.4) : at(3.6), 2].argmax())
    assert shin.point("Foot.R")[top, 2] > 0.45
    assert bent(floor, "R")[top] < -45  # so it was, and so it stays without the new words
    assert abs(bent(shin, "R")[top]) < 15
    assert shin.rotation("Foot.R")[top, 1, 2] > 0.6  # the sole looks to the front
    assert bent(shin, "R").min() > -45 and bent(shin, "R").max() < 40


def test_a_kicked_foot_does_not_pull_the_pelvis_down(kicks):
    _, m = kicks
    hips = m.points[:, 0, 2]
    assert hips[at(2.6) : at(3.4)].min() > hips[0] - 0.05
    for s in "RL":
        leg = np.linalg.norm(m.point(f"Thigh.{s}") - m.point(f"Foot.{s}"), axis=1)
        assert leg.max() < Body().thigh + Body().shank


def test_the_heel_leaves_first_and_lands_last():
    m = written(("step", 3, "R", dict(x=-0.1, y=-0.35, start=-0.8, lift=0.16)), ankle=AIR).planned().motion
    ankle, up = m.point("Foot.R")[:, 2], heel(m, "R")
    air = np.flatnonzero(m.support[:, 0] == 0)
    assert 20 < up[air[0]] < 60 and 15 < up[air[-1]] < 40
    assert ankle[air].max() > ankle[0] + 0.08
    assert abs(up[at(3.8) :]).max() < 1.0  # the weight has brought the heel down


def test_a_heel_comes_down_only_as_fast_as_it_can():
    """The other foot leaves right after the landing: then the heel lands low, and it does not slap on the floor."""
    quick = dict(x=0.1, y=-0.3, start=-0.36, land=0.0, lift=0.07, strike=0.4)
    around = dict(x=-0.1, y=-0.3, start=-0.8, lift=0.1), dict(x=-0.1, y=-0.45, start=-0.45, lift=0.09)
    steps_ = ("step", 3, "R", around[0]), ("step", 3.5, "L", quick), ("step", 4.05, "R", around[1])
    up = heel(written(*steps_, ankle=AIR).planned().motion, "L")[at(3.1) : at(4)]
    assert up.max() > 35 and np.diff(up).min() * FPS > -500
    assert np.diff(up[up.argmax() :]).max() < 1.0  # it goes over once, from leaving to landing


def test_a_heel_that_only_tapped_does_not_push_off():
    dig, away = dict(out=0.02, y=-0.3, toes=25, start=-0.6, lift=0.1), dict(x=-0.1, y=0.05, start=-0.36, lift=0.07)
    up = heel(written(("tap", 3, "R", dig), ("step", 3.5, "R", away), ankle=AIR).planned().motion, "R")
    assert up[at(3.05)] < -20 and 20 < up[at(3.1) : at(3.5)].max() < 30


def test_the_knee_of_a_kicked_leg_comes_round_little_by_little():
    """A knee that jumps from over the toes to over the leg jerks the whole body, which has to stay in balance."""
    row = dict(x=-0.1, y=-0.1, height=0.95, reach=0.8, inset=0.55, turned=30, start=-0.7, land=0.95, point=-8)
    m = written(("kick", 3, "R", row), ankle=AIR).planned().motion
    hip, knee, ankle = (m.point(f"{part}.R") for part in ("Thigh", "Shin", "Foot"))
    line = pelvis.unit(ankle - hip)
    side = pelvis.unit(knee - hip - pelvis.dot(knee - hip, line)[:, None] * line)
    about = pelvis.dot(np.cross(side[:-1], side[1:]), line[1:])  # only the turn about the leg, not the rise of the leg
    turned = np.degrees(np.arctan2(about, pelvis.dot(side[:-1], side[1:])))
    assert abs(turned[at(2.2) : at(4)]).max() < 11


def test_a_sheet_without_the_new_words_keeps_its_feet():
    d = written(("kick", 3, "R", HIGH), ("suzy_q", 6, "R", dict(count=1)), beats=9.0)
    assert not {"held", "point"} & set(d.feet()) and d.score["legs_apart"] is None
    assert "free" not in d.planned().motion.data


@pytest.mark.parametrize("words", [dict(point=80), dict(heel_off="up"), dict(toes=3), [4, 40, 20], dict(heel_on=True)])
def test_words_that_no_ankle_can_do_are_refused(words):
    with pytest.raises(ValueError, match="ankle|heel_|point"):
        written(("step", 2, "R", dict(x=-0.1)), ankle=words)


def test_a_row_says_it_otherwise_than_the_sheet():
    rows = [dict(step="step", beat=2, foot="R", x=-0.1), dict(step="step", beat=4, foot="L", x=0.1, point=-6, heel_off=20)]
    a, b = steps.walk(rows, 0.18, 4, AIR).swings
    assert (a["point"], a["heel_out"], a["heel_in"]) == (4, 42, 28)
    assert (b["point"], b["heel_out"], b["heel_in"]) == (-6, 20, 28)
    assert "point" not in steps.walk(rows[:1], 0.18, 4).swings[0]
    # A step on the heel stays one: nobody asked for a landing on the ball.
    dig = dict(step="tap", beat=2, foot="R", out=0.3, y=-0.25, toes=25)
    assert steps.walk([dig], 0.18, 4, AIR).swings[0]["heel_in"] == 0


def crossed(turn, twist=(), **words):
    """A left foot that crosses in front: metres between the legs, and degrees a planted foot is turned against its shin."""
    move = "suzy_q", 3, "L", dict(count=1, depth=0.25, cross=0.09, turn=turn)
    d = written(move, beats=6.0, ankle=AIR, twist=twist, **words)
    m = d.planned().motion
    assert m.support.sum(1).min() > 0
    turned = np.where(m.support > 0, abs(pelvis.Joints(m, d.who).estimate(m)[:, [1, 4]]), 0)
    return pelvis.between(d.who.pose(m)).min(), turned.max()


def test_legs_that_cross_go_round_each_other():
    """With the knees over the toes, the leg that crosses in front goes through the other one at the knee."""
    hips = (2.4, 0), (3.26, -14), (4.24, 4)
    assert crossed([20, 44], hips)[0] < -0.03
    gap, turned = crossed([20, 44], hips, legs_apart_m=0.004)
    assert gap > -0.01 and turned < 28


def test_the_knees_open_only_as_far_as_the_ankles_turn():
    """Toes that point far across leave no room: a leg that went round all the same would break the ankle, and the
    balance that comes afterwards would drop the pelvis to save it."""
    without = crossed([40, 28])[0]
    gap, turned = crossed([40, 28], legs_apart_m=0.004)
    assert turned < 28.95 and without + 0.01 < gap < 0


def test_the_first_running_step_can_go_round_the_standing_leg():
    rows = [
        dict(step="running_man", beat=2, foot="R", count=2, face=-35),
        dict(step="running_man", beat=4, foot="R", count=2, face=0, joined=True, wide=0.15),
    ]
    arcs = {r["name"]: r["arc"] for r in steps.walk(rows, 0.18, 4).swings}
    assert arcs["running_man 4 R"][0] == pytest.approx(-0.15) and arcs["running_man 5 L"][0] == pytest.approx(0)


def test_a_body_stands_through_a_kick_as_high_as_its_hips():
    """The solved dance: every frame stands, the leg goes nearly straight, and the pelvis is not drawn after the foot."""
    w = sample.Writer(title="high", bpm=BPM, beats=6.5)
    w.sheet.update(ankle=AIR)
    w.step("kick", 3, "R", x=-0.1, y=-0.1, height=0.95, reach=0.92, start=-0.7, land=0.95, point=-8)
    for beat, height in ((0, -1.5), (1.6, -5), (2.8, -1), (3.1, -1), (4.2, -5), (5.4, -2), (6.5, -1.5)):
        w.hips(beat, height, pitch=2)
    w.chest(0)
    w.face(0)
    w.arm("RL", 0, "rest")
    m, report = rehearse(w.sheet, cast(Body(), neutral_bind(Body())), Fraction(FPS)).solve()
    assert not report["support"]["failed_frames"] and report["support"]["checked"] == m.count
    foot, hips = m.point("Foot.R"), m.points[:, 0]
    top = at(2.4) + int(foot[at(2.4) : at(3.6), 2].argmax())
    assert foot[top, 2] > 0.70 and hips[at(2.6) : at(3.4), 2].min() > hips[0, 2] - 0.05
    thigh, shin = m.point("Shin.R") - m.point("Thigh.R"), foot - m.point("Shin.R")
    straight = (thigh * shin).sum(1) / np.linalg.norm(thigh, axis=1) / np.linalg.norm(shin, axis=1)
    assert np.degrees(np.arccos(straight[top])) < 40 and abs(bent(m, "R")[top]) < 15
