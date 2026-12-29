"""Hands that hold something, a glide that shows its heels, and a wave through both arms."""

from fractions import Fraction

import numpy as np
import pytest

from terpsichore.choreo import balance, cast, pelvis, rehearse, sample, steps, wave
from terpsichore.choreo.character import SCHEMA as CHARACTER
from terpsichore.choreo.character import neutral_bind
from terpsichore.kinematics import norm, turn
from terpsichore.skeleton import Body

BPM, FPS = 120, 30
WIDE = dict(count=4, side=0.42, slip=[-0.90, -0.10], swap=[-0.10, 0.07], ball=49, carry=0.60, swivel=[14, 26, 50], fold=31, push=0.85)
ROPE = dict(at=[0.80, 0.60, -0.10], about="middle", elbow=[0.3, -0.5, -1], elbow_share=0.6, wrist=[40, 8, 0], hand="fist")


def at(beat):
    return round(beat * 60 / BPM * FPS)


def dance(*moves, arms=(), poses=None, notes=None, beats=8.0, low=-4.0):
    w = sample.Writer(title="held", bpm=BPM, beats=beats)
    w.sheet["poses"] = poses or {}
    for name, beat, foot, options in moves:
        w.step(name, beat, foot, **options)
    for beat in (0, 1, beats - 1, beats):
        w.hips(beat, low if 0 < beat < beats else -1.5, pitch=3)
    w.chest(0)
    w.face(0)
    w.arm("RL", 0, "rest")
    w.sheet["arms"] += arms
    return rehearse(w.sheet, cast(Body(), neutral_bind(Body()), {}, notes), Fraction(FPS))


def held(**feel):
    """The left hand takes hold on beat 3 and lets go after beat 4."""
    return [dict(beat=3, arm="L", pose="rope", how="hit", until=4.1, **feel), dict(beat=5, arm="L", pose="rest", how="pass")]


def drift(m, a, b):
    """Metres the middle of the left hand moves in the room between two beats."""
    hand = m.point("Hand.L")[at(a) : at(b) + 1]
    return float(norm(hand - hand.mean(0)).max())


@pytest.fixture(scope="module")
def pulled():
    """A wide glide to the left, along a rope that is held in the left hand. Solved."""
    d = dance(("glide", 3, "L", WIDE), arms=held(room=1.0, high=1.15), poses=dict(rope=ROPE))
    draft = d.planned().motion
    return draft, *d.solve()


def test_a_hand_on_a_rope_stays_while_the_body_goes_on(pulled):
    draft, m, _ = pulled
    loose = dance(("glide", 3, "L", WIDE), arms=held(), poses=dict(rope=ROPE)).planned().motion
    assert drift(loose, 3.15, 4.05) > 0.06
    assert drift(draft, 3.15, 4.05) < 0.02
    # The balance moves the trunk once more, and the hand still stays where it is.
    assert drift(m, 3.15, 4.05) < 0.02
    went = m.points[[at(3.15), at(4.05)], 0, 0]
    assert went[1] - went[0] > 0.12
    assert abs(m.point("Hand.L")[at(3.2) : at(4.0), 2].mean() - 1.15) < 0.05


def test_only_the_hand_that_holds_is_placed_again():
    """The body has moved by two centimetres and turned by three degrees. Away from the rope the arms stay as they were."""
    waits = dict(beat=2, arm="L", pose="rest", how="pass")
    d = dance(("glide", 3, "L", WIDE), arms=[waits, *held(room=1.0, high=1.15)], poses=dict(rope=ROPE))
    plan = d.planned()
    curls, before = d.felt(plan, plan.motion), {n: plan.R[n].copy() for n in ("UpperArm.L", "Hand.L", "UpperArm.R")}
    m, way = plan.motion, turn(np.array([0.0, 0.0, 1.0]), np.array(3.0))
    root = m.points[:, :1]
    moved = dict(m.data, points=root + (m.points - root) @ way.T + [0.02, 0, 0], rotations=way @ m.rotations)
    now, near = d.touching(plan, curls, type(m)(moved))
    far = np.setdiff1d(np.arange(d.arms[0].t.size), near)
    # It sets out after beat 2 and is back on beat 5, with a third of a second more on both sides.
    assert at(1.1) < near.min() and near.max() <= at(5.8) and set(range(at(3), at(4.1))) <= set(near.tolist())
    assert np.array_equal(plan.R["UpperArm.R"], before["UpperArm.R"]) and np.array_equal(now[far], curls[far])
    for n in ("UpperArm.L", "Hand.L"):
        assert abs(plan.R[n][far] - before[n][far]).max() < 1e-9
        assert abs(plan.R[n][at(3.5)] - before[n][at(3.5)]).max() > 1e-3


def test_a_low_glide_floats_and_does_not_bob(pulled):
    """The balance has to know how far the ankles of this glide may fold, or it lifts the pelvis whenever the feet meet."""
    _, m, report = pulled
    assert report["support"]["failed_frames"] == []
    z = m.points[at(2.2) : at(5.9) + 1, 0, 2]
    assert z.max() - z.min() < 0.025
    speed = np.gradient(m.points[:, 0, 0]) * FPS
    assert speed[at(2.4) : at(5.6)].min() > 0.05


def test_the_feet_of_a_glide_swivel(pulled):
    _, m, _ = pulled

    def yaw(s):
        toes = -m.rotation(f"Foot.{s}")[:, :2, 1]
        return np.degrees(np.arctan2(toes[:, 0], -toes[:, 1]))  # to the dancer's left

    heel = m.data["roll"]
    # While the feet close (beat 4) the left foot in front stands on its ball and looks where the body goes.
    assert yaw("L")[at(3.7)] > 40 and np.degrees(heel[at(3.7), 1]) > 40
    assert yaw("R")[at(3.7)] > 12 and heel[at(3.7), 0] < 0.05  # the other one slides after it on its whole sole
    assert yaw("L")[at(4.95)] < 15  # and it is straight again when it opens the next step
    assert (m.support > 0).all()  # nothing leaves the floor


def test_only_a_sideways_glide_swivels():
    with pytest.raises(ValueError, match="sideways"):
        steps.walk([dict(step="glide", beat=3, foot="R", forward=-0.4, swivel=[10, 20, 40])], 0.18, 4)


def test_ankles_fold_further_only_where_a_glide_says_so():
    d = dance(("glide", 3, "L", WIDE), ("step", 7, "R", dict(out=0.3)), beats=9)
    m = d.planned().motion
    most = pelvis.allowed(m, 24.0)[:, 0]
    assert most[at(4)] == 31 and most[at(7.5)] == 24
    plain = dance(("glide", 3, "L", dict(count=4, side=0.24))).planned().motion
    assert "fold" not in plain.data and pelvis.allowed(plain, 24.0) == 24.0
    # What the balance pays for an ankle that is folded by 28 degrees.
    r = np.zeros((1, 14))
    r[:, 5], r[:, 8] = 500, -28.0
    dear, cheap = (np.sum(balance.residual(r, 0.9, 0.07, v) ** 2) for v in (24.0, 31.0))
    assert dear > cheap + 100


def test_a_hand_may_touch_the_body_it_is_laid_on():
    """The arms are kept out of the trunk. A hand that is written on the hip has to get there all the same."""
    notes = dict(schema_version=CHARACTER, keep_out=dict(torso=0.15, head=0.1, above=0.12, hair=0.08, margin=0.03))
    lies = dict(about="hip", at=[0.11, 0.05, 0.27], elbow=[0.9, -0.45, 0.05], fingers=[-0.5, 0.8, -0.3], palm=[0.7, 0.6, 0.4], hand="laid")
    away = []
    for close in (0, 1):
        pose = dict(lies, feel=dict(pin=1, firm=4, close=close))
        rows = [dict(beat=2, arm="L", pose="laid", how="hit", until=5)]
        m = dance(arms=rows, poses=dict(laid=pose), notes=notes, beats=6).planned().motion
        away.append(float(norm(m.point("Hand.L") - m.point("Thigh.L"))[at(3)]))
    assert away[1] < away[0] - 0.01


def test_a_wave_goes_through_all_joints_one_after_the_other():
    poses, rows = wave.rows(2.0, 5.0, "L", before=0.5, after=0.3)
    m = dance(arms=rows, poses=poses).planned().motion
    chain = [m.point(n) for n in ("Hand.L", "Forearm.L", "UpperArm.L", "UpperArm.R", "Forearm.R", "Hand.R")]
    span = slice(at(1.8), at(5.2))
    crests = []
    for k in (1, 4):  # both elbows, against the line between their neighbours
        above = chain[k][:, 2] - (chain[k - 1][:, 2] + chain[k + 1][:, 2]) / 2
        crests.append((above[span].argmax(), above[span].max()))
    assert crests[1][0] - crests[0][0] > at(0.8)
    assert min(c[1] for c in crests) > 0.03
    beats = [r["beat"] for r in rows if r["arm"] == "L"]
    assert beats == sorted(beats) and beats[0] == 1.5 and beats[-1] == 5.3
    for wrong in (dict(start=2, end=2.3), dict(start=2, end=5, step=0.01)):
        with pytest.raises(ValueError, match="half a beat"):
            wave.rows(**wrong)
