"""A short dance, solved once: it has to be the written one, and a body has to be able to do it."""

import json
from fractions import Fraction

import numpy as np
import pytest

from terpsichore import biomechanics
from terpsichore.choreo import balance, cast, footwork, poses, rehearse, sample, solve, stops
from terpsichore.choreo.character import MASS, neutral_bind
from terpsichore.choreo.character import SCHEMA as CHARACTER
from terpsichore.choreo.pelvis import Joints
from terpsichore.cli import main
from terpsichore.jobs import LEGACY_JOB, PHRASE_JOB, Job, version, write
from terpsichore.kinematics import mv, norm, unit
from terpsichore.motion import SIDES
from terpsichore.pipeline import run, verify
from terpsichore.retarget import neutral_pitch, standing_pitch
from terpsichore.skeleton import Body

FPS = Fraction(30)
STOP = 3.5, 4.5


def short():
    """A step to the right, a touch, a step to the left with both arms, and a stop."""
    w = sample.Writer(title="short", bpm=150, beats=4.8)
    w.step("step", 1, "R", out=0.32)
    w.step("touch", 2, "L")
    w.step("step", 3, "L", out=0.34, strike=0.4)
    deep = ((0, 0, 0), (0.4, -5, 0), (1.3, -6, -10), (1.75, -2, 0), (2.3, -5, 8), (2.75, -2, 0), (3.3, -7, -6))
    for beat, height, twist in deep:
        w.hips(beat, height, twist=twist, pitch=-height)
    w.chest(0)
    w.chest(1, -14, -8, how="hit")
    w.chest(2, 10, 4, -8)
    w.chest(3, 12, 6, 6, how="hit")
    w.face(0)
    w.face(1, -15)
    w.face(3, 10)
    w.arm("RL", 0, "rest")
    w.arm("R", 1, "side_high", "hit")
    w.arm("L", 1.05, "hip", "beat")
    w.arm("RL", 2, "gather_low", "beat")
    w.arm("L", 3, "point_up", "hit")
    w.arm("R", 3, "side_low", "hit")
    w.sheet["stops"].append(list(STOP))
    return w.sheet


@pytest.fixture(scope="module")
def build():
    """Another build than the dancer's: short arms, narrow shoulders, short legs, round shoes with their toes up."""
    bind = neutral_bind(Body(upper_arm=0.22, forearm=0.20, collar=0.14, thigh=0.38, shank=0.37))
    y = np.linspace(-0.15, 0.05, 41)
    sole = np.c_[y, -0.112 + 0.35 * (y + 0.04) ** 2 - 0.02 * (y + 0.04), np.clip((-0.075 - y) / 0.03, 0, 1)]
    return {**bind, "R": sole, "L": sole}


@pytest.fixture(scope="module")
def solved(build):
    dance = rehearse(short(), cast(Body(), build), FPS)
    motion, report = dance.solve()
    return dance, motion, report


def frame(dance, beat):
    return round(float(dance.seconds(beat)) * dance.rate)


def test_feet_land_when_and_where_they_are_written(solved):
    dance, m, report = solved
    assert m.count == 58 and [len([c for c in report["contacts"] if c["side"] == s]) for s in "RL"] == [2, 3]
    assert max(max(c["max_pad_drift_mm"], c["max_floor_mm"]) for c in report["contacts"]) < 1e-3
    for k, (side, beat) in enumerate((("R", 0.98), ("L", 1.98), ("L", 2.98))):
        landed = np.flatnonzero(np.diff((m.support[:, SIDES.index(side)] > 0).astype(int)) == 1) + 1
        assert abs(landed - float(dance.seconds(beat)) * dance.rate).min() < 1, k
    # The contact point of the last landing: 0.34 m beside the other foot, under the ball.
    ball = [(m.point("Toe." + s) + mv(m.rotation("Toe." + s), footwork.pad(dance.body)))[-1] for s in SIDES]
    assert ball[1][0] - ball[0][0] == pytest.approx(0.34 + 2 * 0.124 * np.sin(np.radians(4)), abs=1e-3)


def test_the_soles_of_the_character_carry_every_frame(solved):
    _, _, report = solved
    assert report["support"]["checked"] == 58 and not report["support"]["failed_frames"]
    low, high = report["vertical_force_body_weights"]
    assert 0.2 < low < 0.95 and 1.05 < high < 2.2


def test_narrower_soles_have_every_edge_moved_inwards(solved):
    dance, motion, _ = solved
    cloud = balance.soles(motion, dance.who)
    small = balance.narrower(cloud, 0.002)
    for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)):
        assert np.allclose(norm(small[..., a, :] - small[..., b, :]), norm(cloud[..., a, :] - cloud[..., b, :]) - 0.004)
    assert np.allclose(small.mean(-2), cloud.mean(-2))
    assert balance.narrower(cloud, 0.0) is cloud


@pytest.mark.parametrize(
    "failed,kept,asked",
    [
        ([[]], 0, []),
        ([[7, 8], []], 1, ["narrower"]),
        ([[7, 8], [30], []], 2, ["narrower", (1, [29])]),
        ([[7], [30, 31], []], 2, ["narrower", (0, [6])]),
        ([[7, 8], [30], [31], [30, 31]], 1, ["narrower", (1, [29]), (1, [29], "anew")]),
        ([[7, 8, 9], [30, 31], [31, 32], [30], []], 4, ["narrower", (1, [29, 30]), (1, [29, 30], "anew"), (3, [29])]),
        ([[7, 8, 9, 10, 11], [7, 8, 9, 10], [7, 8, 9], [7, 8], [7], []], 5,
         ["narrower", (1, [6, 7, 8, 9]), (2, [6, 7, 8]), (3, [6, 7]), (4, [6], "anew")]),
    ],
)  # fmt: skip
def test_a_dance_that_fails_is_solved_on(build, monkeypatch, failed, kept, asked):
    """First with narrower soles, because the solver ends on the very edge of one. Then only where it still fails,
    from the best solution so far and not for ever, and at last from the rough solution again. A dance that passes its
    test is never touched again."""
    calls, report = steps_taken(rehearse(short(), cast(Body(), build), FPS), monkeypatch, failed)
    assert calls == ["brief", "whole", *asked]
    assert report["support"]["failed_frames"] == failed[kept]


def steps_taken(dance, monkeypatch, failed):
    """How a dance is solved whose reports say ``failed``, one after the other."""
    calls = []

    def finish(m, who, accents, start=None, brief=False, inside=0.0):
        calls.append("narrower" if inside == balance.INSIDE else "brief" if brief else "whole")
        return m, dict(root="the rough path" if brief else None, number=len(calls) - 2)

    def mend(m, who, accents, zero, path, frames, anew=None):
        assert zero == "the rough path" and (anew is None or anew["root"] == "the rough path")
        calls.append((path["number"], [int(i) for i in frames], *([] if anew is None else ["anew"])))
        return m, dict(number=len(calls) - 2)

    monkeypatch.setattr(solve, "finish", finish)
    monkeypatch.setattr(solve, "mend", mend)
    monkeypatch.setattr(dance, "report", lambda before, m: dict(support=dict(failed_frames=failed[len(calls) - 2])))
    return calls, dance.solve()[1]


@pytest.mark.parametrize(
    "failed,kept,asked",
    [
        ([[7, 8], [8, 9], [7], []], 3, [(1, [6, 7]), (1, [6, 7], "anew"), (3, [6])]),
        # Small steps helped once: from the new place they are tried again, although the rough stage did not help.
        ([[7, 8], [8], [7, 8], []], 3, [(1, [6, 7]), (2, [7], "anew"), (2, [7])]),
        # Nothing helped: the same small steps are not taken twice.
        ([[7, 8], [8, 9], [7, 9]], 0, [(1, [6, 7]), (1, [6, 7], "anew")]),
    ],
)  # fmt: skip
def test_hands_that_touch_are_placed_again_before_the_rest_is_mended(build, monkeypatch, failed, kept, asked):
    dance = rehearse(short(), cast(Body(), build), FPS)
    dance.arms[1].touch[20:26] = 1.0
    calls, report = steps_taken(dance, monkeypatch, [None, *failed])
    near = calls[2][1]  # the frames around the touch: a third of a second more on both sides
    assert near == list(range(min(near), max(near) + 1)) and 9 <= min(near) <= 11 and 34 <= max(near) <= 36
    assert calls == ["brief", "whole", (0, near), *asked]
    assert report["support"]["failed_frames"] == failed[kept]


def test_only_the_stretch_that_fails_is_solved_again(solved, monkeypatch):
    dance, m, _ = solved
    monkeypatch.setattr(balance, "MEND", 0.3)
    at, zero, flat = 26, m.points[:, 0].astype(float), np.zeros((m.count, 4))
    pushed = zero + 0.02 * np.exp(-0.5 * ((np.arange(m.count) - at) / 2.5) ** 2)[:, None] * [1, 0, 0]

    def failing(motion):
        dance.who.fitted(motion)
        return dance.report(m, motion)["support"]["failed_frames"]

    dancer = balance.Dancer(m, dance.who)
    dancer.root[:] = pushed
    broken = balance.planted(m, dancer, np.zeros((m.count, 7)))
    frames = [k - 1 for k in failing(broken)]
    assert frames and at - 8 <= min(frames) and max(frames) <= at + 8
    path = dict(root=pushed, turn=flat)
    mended, after = balance.mend(m, dance.who, dance.accents(), zero, path, frames)
    assert not failing(mended)
    same = np.ones(m.count, bool)
    same[min(frames) - 9 : max(frames) + 10] = False
    assert 10 < same.sum() < m.count - 18
    assert np.array_equal(mended.points[same], broken.points[same]) and np.array_equal(after["root"][same], pushed[same])
    # No jump where the new stretch begins and ends.
    assert norm(np.diff(mended.points[:, 0], 2, axis=0)).max() < 1.5 * norm(np.diff(broken.points[:, 0], 2, axis=0)).max()
    assert np.array_equal(path["root"], pushed) and not flat.any()  # what was given stays as it was


def test_a_stretch_in_a_bad_place_starts_again_from_the_rough_solution(solved, monkeypatch):
    """The pelvis has dropped by 9 cm for a moment. Small steps may not lead out of there."""
    dance, m, _ = solved
    monkeypatch.setattr(balance, "MEND", 0.5)
    good, flat, n = m.points[:, 0].astype(float), np.zeros((m.count, 4)), m.count
    fallen = good - 0.09 * np.exp(-0.5 * ((np.arange(n) - 26) / 2.0) ** 2)[:, None] * [0, 0, 1]
    path = dict(root=fallen, turn=flat)
    mended, after = balance.mend(m, dance.who, dance.accents(), good, path, [26], anew=dict(root=good, turn=flat))
    dance.who.fitted(mended)
    assert not dance.report(m, mended)["support"]["failed_frames"]
    assert abs(after["root"] - good).max() < 0.02
    ends = np.r_[0:26 - 15, 26 + 16 : n]
    assert np.array_equal(after["root"][ends], fallen[ends])


def test_ankles_and_knees_of_the_character_stay_in_their_range(solved):
    dance, m, _ = solved
    fold, turned, side = (Joints(m, dance.who).estimate(m)[:, k::3] for k in range(3))
    planted = m.support > 0
    assert fold[planted].min() > -26 and abs(turned[planted]).max() < 32 and abs(side).max() < 6


def test_an_elbow_is_a_hinge(solved):
    """The upper arm turns with the bend: the forearm always folds to the same side of the upper arm."""
    _, m, _ = solved
    for s in SIDES:
        upper, fore = m.rotation("UpperArm." + s), m.rotation("Forearm." + s)
        rel = upper.swapaxes(1, 2) @ fore
        bone = unit(m.rest[m.index["Hand." + s]] - m.rest[m.index["Forearm." + s]])
        way = mv(rel, bone) - bone
        bent = np.degrees(np.arccos(np.clip((mv(rel, bone) * bone).sum(1), -1, 1))) > 12
        angle = np.unwrap(np.arctan2(way[bent, 2], way[bent, 1]))
        assert bent.sum() > 20 and np.degrees(np.ptp(angle)) < 75


def test_hands_are_where_the_pose_says_on_the_beat(solved):
    dance, m, _ = solved
    who, t = dance.who, dance.who.pose(m)
    names = t["names"].tolist()
    # The hit is there on its beat and settles within a tenth of a second.
    for side, beat, pose in (("R", 1.1, "side_high"), ("L", 3.2, "point_up"), ("R", 3.2, "side_low")):
        i, sign = frame(dance, beat), 1 if side == "L" else -1
        shoulder, wrist = (t["points"][i, names.index(k + side)] for k in ("UpperArm.", "Hand."))
        upper, fore = poses.directions(poses.POSES[pose], who)
        goal = (upper * who.upper + fore * who.fore) * [-sign, 1, 1]
        off = np.linalg.norm(t["mat"][i, names.index("Chest"), :3, :3].T @ (wrist - shoulder) - goal)
        assert off / (who.upper + who.fore) < 0.075, (side, beat, off)


def test_a_stop_is_a_stop_and_the_rest_is_not(solved):
    dance, m, _ = solved
    speed = norm(np.diff(m.points, axis=0)).max(1) * dance.rate
    a, b = (frame(dance, x) for x in STOP)
    assert speed[a + 5 : b].max() < 0.12  # m/s; an arm still settles for some hundredths of a second
    assert speed[: a - 6].max() > 1.0


def test_the_draft_already_has_steps_and_poses(solved, build):
    dance, m, _ = solved
    plan = rehearse(short(), cast(Body(), build), FPS).planned().motion
    assert np.array_equal(plan.support, m.support)
    assert norm(plan.points - m.points).max() < 0.12


@pytest.fixture(scope="module")
def leaning(build):
    """The solver at work on a short dance: the body somewhat off its planned path, and turned."""
    who = cast(Body(), build)
    fit = balance.Fit(rehearse(short(), who, FPS).planned().motion, who, [])
    fit.x[:, 3:] = np.random.default_rng(3).normal(0, 0.02, (len(fit.x), 4))
    fit.read()
    return fit


def test_the_bones_with_a_weight_say_the_same_as_the_whole_body(leaning):
    """While it solves, only the bones that weigh something are put together."""
    body = leaning.dancer
    moved, reach = body.build(leaning.x)
    d = biomechanics.balance(moved.points, moved.rotations, moved.names, float(FPS), MASS)
    whole = np.c_[d.moment - np.cross(body.spot, d.force), d.force, reach, body.joints.estimate(moved)]
    whole[:, :6] += body.beyond
    assert np.array_equal(body.need(leaning.x), whole)


def test_seven_poses_say_the_same_as_thirty_five(leaning):
    """Every fifth frame is moved at a time. The poses of the others are known already."""
    body, x, step = leaning.dancer, leaning.x, 1e-6
    base = body.need(x)
    slopes = balance.slopes(x, body, base, lambda r: r).toarray()
    n, width = base.shape
    body.joints.freeze = True
    for b, a in ((0, 4), (3, 6), (4, 3)):
        moved = x.copy()
        moved[b::5, a] += step
        slope = (body.need(moved) - base) / step
        for frame in (b, b + 5, n - 1 - (n - 1 - b) % 5):
            rows = range(max(0, frame - 2), min(n, frame + 3))
            assert np.array_equal(slopes[:, frame * balance.WIDTH + a].reshape(n, width)[rows], slope[rows])
    body.joints.freeze = False


def test_shoes_stand_flat_and_only_a_dance_asks_for_it(build, dancer):
    from terpsichore.retarget import retarget

    assert neutral_pitch(neutral_bind(Body())) == (0.0, 0.0)
    pitch = neutral_pitch(build)
    assert pitch[0] == standing_pitch(build["R"]) and 0.5 < abs(pitch[0]) < 6
    assert neutral_pitch({**build, "sole_neutral_deg": np.array([1.5, -2.0])}) == (1.5, -2.0)
    plain, _ = retarget(dancer, build, {})
    named, _ = retarget(dancer, {**build, "sole_neutral_deg": np.array([1.5, -2.0])}, {})
    assert np.array_equal(plain["mat"], named["mat"])


@pytest.mark.parametrize("legs,fitted", [((0.47, 0.45), True), ((0.28, 0.27), True), ((0.38, 0.37), False)])
def test_the_dancer_gets_legs_that_fit_a_tall_or_a_small_character(legs, fitted):
    """A dancer in too short or far too long legs cannot stand like the character: seen with these two builds."""
    who = cast(Body(), neutral_bind(Body(thigh=legs[0], shank=legs[1])))
    ours = Body(thigh=legs[0], shank=legs[1]) if fitted else Body()
    assert np.allclose([who.body.thigh, who.body.shank], [ours.thigh, ours.shank], atol=0.001)
    assert who.stand == pytest.approx(sum(legs) + Body().ankle_height - 0.03, abs=0.001)
    assert who.body.upper_arm == Body().upper_arm


def test_a_hand_rests_on_the_clothes_and_not_inside_them(build):
    wide = dict(z0=0.6, dz=0.1, da=30, r=[[0.27] * 12] * 9)
    notes = dict(
        schema_version=CHARACTER, clothes=dict(centre=[0, 0.02], top=wide, low=wide), collar_deg=[13, 19.5, 0.85, 0.55],
        keep_out=dict(torso=0.12, head=0.1, above=0.12, hair=0.08, margin=0.02),
    )  # fmt: skip
    away = []
    for n in (None, notes):
        dance = rehearse(short(), cast(Body(), build, {}, n), FPS)
        t = dance.who.pose(dance.planned().motion)
        hips, hand = (t["points"][frame(dance, 1.4), t["names"].tolist().index(k)] for k in ("Hips", "Hand.L"))
        away.append(np.hypot(*(hand - hips)[:2]))  # the left fist is on the hip
    assert away[0] < 0.26 and 0.27 < away[1] < 0.42
    for message, wrong in (
        ("schema_version", dict(hat=1)),
        ("schema_version", dict(schema_version="terpsichore-character/9")),
        ("clothes.top", dict(clothes=dict(centre=[0, 0], top=1, low=wide))),
        ("clothes.low", dict(clothes=dict(centre=[0, 0], top=wide, low={**wide, "da": 20}))),
        ("clothes needs centre", dict(clothes=dict(top=wide, low=wide))),
        ("clothes.air", dict(clothes=dict(centre=[0, 0], top=wide, low=wide, air=0.02))),
        ("keep_out needs", dict(keep_out=dict(torso=0.1))),
        ("collar_deg needs 4", dict(collar_deg=15)),
        ("press_m needs 2", dict(press_m=[0.05])),
        ("hand: every ball", dict(hand=[[0.1, 0, 0, 0.03]])),
        ("elbow table", dict(elbow=dict(start=[0, 0, 0], step=0.1, shape=[2, 2, 2], v=[0, 1]))),
    ):
        with pytest.raises(ValueError, match=message):
            cast(Body(), build, {}, {**notes, **wrong})
    with pytest.raises(ValueError, match="wrist_alignment"):
        cast(Body(), build, dict(wrist_alignment="direct"))
    with pytest.raises(ValueError, match="bind pose lacks"):
        cast(Body(), {**build, "names": np.array(["x" + n if n == "Neck" else n for n in build["names"]])})


def test_dances_that_do_not_fit_the_clock_or_the_legs(build):
    who = cast(Body(), build)
    with pytest.raises(ValueError, match="24 to 120"):
        rehearse(short(), who, Fraction(12))
    with pytest.raises(ValueError, match="6 to 6000 frames"):
        rehearse({**short(), "beats": 1900}, who, FPS)
    end = short()["beats"]
    for message, *moves in (
        ("out of the reach of the legs", dict(step="step", beat=1, foot="R", out=1.9)),
        ("over before the dance begins", dict(step="step", beat=0, foot="R", out=0.3)),
        ("step .* R: lands after the end of the dance", dict(step="step", beat=end + 0.3, foot="R", out=0.3)),
        ("swivel .* R: begins after the end", dict(step="swivel", beat=end + 0.1, foot="R", yaw=20)),
        ("runs into the end of the dance", dict(step="heel_up", beat=end - 0.1, foot="R", time=5)),
        ("runs into the next swing", *(dict(step=k, beat=1, foot="R", **o) for k, o in
                                       (("heel_up", {}), ("step", dict(out=0.3, start=0.2, land=0.6))))),
        ("load from .* lies outside", dict(step="load", beat=0, start=end + 1, end=end + 2, keys=[[end + 1.5, 0.5]])),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            rehearse({**short(), "steps": moves, "stops": []}, who, FPS).planned()


@pytest.mark.parametrize(
    "start,end,keys,moves",
    [
        (None, None, None, False),
        (4.02, 4.38, [[4.2, 0.4]], False),  # over before the stop
        (6.05, 6.25, [[6.15, 0.3]], False),  # after it
        (4.05, 6.25, [[4.5, 0.6], [5.5, 0.2]], True),  # written for the stop
    ],
)
def test_the_weight_rests_in_a_stop_between_two_steps(build, start, end, keys, moves):
    """The weight goes on to the next step only after the stop: no heel rises in it. A written load goes first."""
    w = sample.Writer(title="between", bpm=120, beats=8)
    for beat, foot in ((2, "R"), (4, "L"), (7, "R")):
        w.step("step", beat, foot, out=0.3)
    if keys:
        w.step("load", 4, None, start=start, end=end, keys=keys)
    w.sheet["stops"].append([4.4, 6])
    dance = rehearse(w.sheet, cast(Body(), build), FPS)
    feet = dance.feet()
    inside = slice(frame(dance, 4.4) + 1, frame(dance, 6))
    weight, heels = (np.ptp(feet[k][inside], axis=0).max() for k in ("weight", "roll"))
    assert weight > 0.3 if moves else weight < 1e-9 and heels < 1  # degrees
    if keys and not moves:  # what is written is still there
        assert abs(feet["weight"][frame(dance, keys[0][0])] - keys[0][1]) < 0.05
    assert abs(feet["weight"][frame(dance, 6.32)]) < 0.05  # and the right foot leaves without weight


def test_a_firm_load_frees_a_foot_right_after_a_stop(build):
    """Without ``firm`` the feet push as the stillness needs it, up to the moment one of them leaves."""

    def right(**more):
        w = sample.Writer(title="firm", bpm=120, beats=8)
        for beat, foot in ((2, "R"), (4, "L"), (7, "R")):
            w.step("step", beat, foot, out=0.3)
        w.step("load", 6, None, start=6.08, end=6.3, keys=[[6.12, 0.1], [6.29, 0.0]], **more)
        w.sheet["stops"].append([4.4, 6])
        dance = rehearse(w.sheet, cast(Body(), build), FPS)
        return dance.feet()["right"][frame(dance, 6.14) : frame(dance, 6.29) + 1]

    assert right(firm=True).max() < 0.12
    assert right().max() > 0.2


def test_a_stop_inside_a_firm_load_keeps_the_written_shares(build, monkeypatch):
    """There is nothing left to choose, and nobody is asked."""
    monkeypatch.setattr(stops, "lsq_linear", lambda *a, **k: pytest.fail("no share is free"))
    w = sample.Writer(title="firm", bpm=120, beats=8)
    w.step("load", 0, None, start=0.8, end=7.2, keys=[[1, 0.7], [4, 0.4], [7, 0.3]], firm=True)
    w.sheet["stops"].append([3, 4])
    dance = rehearse(w.sheet, cast(Body(), build), FPS)
    feet = dance.feet()
    assert np.array_equal(feet["right"], feet["weight"]) and feet["right"][frame(dance, 4)] == pytest.approx(0.4, abs=0.01)


def test_a_stop_is_worked_out_for_its_own_clock(build):
    """Twice the tempo at twice the frame rate: every frame has the same beat, but a body falls as fast as before."""
    who = cast(Body(), build)

    def right(*tempi):
        stops._solved.clear()
        return {bpm: rehearse({**short(), "bpm": bpm}, who, Fraction(bpm, 4)).feet()["right"] for bpm in tempi}

    one, other = right(96, 192), right(192, 96)
    assert all(np.array_equal(one[bpm], other[bpm]) for bpm in one)
    assert abs(one[96] - one[192]).max() > 0.01


def test_a_dance_goes_through_the_same_pipeline_as_every_motion(build, tmp_path, capsys):
    np.savez(tmp_path / "bind.npz", **build)
    write(tmp_path / "sheet.json", short())
    write(tmp_path / "character.json", dict(schema_version=CHARACTER))
    folder = tmp_path / "work"
    args = ["--sheet", "sheet.json", "--bind", "bind.npz", "--character", "character.json"]
    args = [a if a.startswith("--") else str(tmp_path / a) for a in args]
    assert main(["dance", "new", str(folder), "--fps", "30", *args]) == 0
    assert main(["dance", "draft", str(folder / "job.json"), str(tmp_path / "draft")]) == 0
    shown = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert shown["scope"] == "draft_without_balance" and shown["frames"] == 58
    assert sorted(p.name for p in (tmp_path / "draft").iterdir()) == ["declared.md", "review.html"]
    assert main(["verify", str(tmp_path / "draft")]) == 1  # a draft is never taken for a take
    job = Job(folder / "job.json")
    record = run(job, tmp_path / "take")
    assert verify(tmp_path / "take") == record and record["mode"] == "choreograph"
    assert set(record["inputs"]) == {"job", "dance", "bind", "character"}
    report = json.loads((tmp_path / "take" / "report.json").read_text("utf8"))
    assert not report["choreography"]["support"]["failed_frames"] and report["retarget"]["pelvis"] == "anticipated"
    assert "state" in record["arrays"]  # what the next version can go on from
    # The same sheet, body and machine give the same numbers.
    from terpsichore.pipeline import freeze, replay

    kit = freeze(job, tmp_path / "take", tmp_path / "kit")
    assert sorted(kit.spec["inputs"].values()) == ["bind.npz", "character.json", "dance.json"]
    again = replay(job, tmp_path / "take", tmp_path / "again")
    assert again["arrays"] == record["arrays"]


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(loop=True), "cannot loop"),
        (dict(schema_version=PHRASE_JOB), "0.3 job"),
        (dict(schema_version=LEGACY_JOB), "0.3 job"),
        (dict(score={}), "only generate"),
        (dict(inputs={}), "dance"),
        (dict(inputs=dict(dance="dance.json", character="dance.json")), "requires a bind"),
    ],
)
def test_jobs_that_make_no_sense(tmp_path, change, message):
    assert main(["dance", "new", str(tmp_path / "own")]) == 0
    spec = json.loads((tmp_path / "own" / "job.json").read_text("utf8"))
    path = tmp_path / "own" / "changed.json"
    write(path, {**spec, **change})
    with pytest.raises((ValueError, KeyError), match=message):
        Job(path)


def test_the_recorded_version_covers_the_whole_package(tmp_path, monkeypatch):
    from terpsichore import jobs

    before = version()["code_sha256"]
    seen = []
    original = jobs.sha256
    monkeypatch.setattr(jobs, "sha256", lambda p: (seen.append(p.name), original(p))[1])
    assert version()["code_sha256"] == before
    assert {"solve.py", "sheet.py", "retarget.py", "viewer.html"} <= set(seen)
