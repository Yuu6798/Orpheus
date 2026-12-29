"""Steps that show the feet: the feet have to do what the sheet says, and a body has to be able to stand on them."""

from fractions import Fraction

import numpy as np
import pytest

from terpsichore.choreo import balance, cast, footwork, rehearse, sample, steps
from terpsichore.choreo.character import neutral_bind
from terpsichore.motion import SIDES
from terpsichore.skeleton import Body

BPM, FPS = 120, 60
R, L = 0, 1


class Feet:
    """Both feet of a dance that is written with these steps only: a name, a beat, a foot and the options."""

    def __init__(self, *moves, beats=12.0, stops=()):
        w = sample.Writer(title="feet", bpm=BPM, beats=beats)
        w.sheet["stops"] = [list(s) for s in stops]
        for name, beat, foot, options in moves:
            w.step(name, beat, foot, **options)
        w.hips(0, 0)
        self.dance = rehearse(w.sheet, cast(Body(), neutral_bind(Body())), Fraction(FPS))
        self.f = self.dance.feet()
        ahead = [-m[:, :, 1] for m in self.f["foot"]]
        self.yaw = np.degrees(np.unwrap([np.arctan2(v[:, 0], -v[:, 1]) for v in ahead], axis=1)).T
        self.ankle = np.stack(self.f["ankle"], 1)
        self.down, self.roll = self.f["support"] > 0, self.f["roll"]

    def at(self, beat):
        return round(beat * 60 / BPM * FPS)

    def span(self, a, b):
        return slice(self.at(a), self.at(b) + 1)

    def way(self, a, b, i):
        """How far a foot has got from one beat to another (metres to the left, metres to the front)."""
        x, y = self.ankle[self.at(b), i, :2] - self.ankle[self.at(a), i, :2]
        return x, -y

    def turned(self, a, b, i):
        return self.yaw[self.at(b), i] - self.yaw[self.at(a), i]


def written(*moves):
    return steps.walk([dict(step=n, beat=b, foot=f, **o) for n, b, f, o in moves], 0.18, 4)


@pytest.mark.parametrize("by,face", [(180, 0), (-180, 0), (180, 340), (90, 180)])
def test_no_foot_spins_to_a_direction_that_is_written_one_turn_away(by, face):
    """After a whole turn the front is written 0 again, and the foot in the air must not turn back all the way."""
    floor = written(
        ("turn_step", 1, "L", dict(by=by)), ("turn_step", 2, "R", dict(by=by)),
        ("running_man", 4, "L", dict(count=2, face=face)), ("kick", 7, "L", dict(x=0.2, yaw=face)),
        ("tap", 9, "L", dict(x=0.2, yaw=face)), ("step", 10, "L", dict(x=0.2, yaw=face)),
    )  # fmt: skip
    at = dict(R=-4.0, L=4.0)
    for r in sorted([*floor.swings, *floor.slides], key=lambda r: r["start"]):
        assert abs(r["yaw"] - at[r["side"]]) <= 196, r["name"]
        at[r["side"]] = r["yaw"]
        if "pivot_yaw" in r:  # the foot on the floor has turned with the body
            at["L" if r["side"] == "R" else "R"] = r["pivot_yaw"]


def test_a_glide_keeps_both_feet_down_and_the_sliding_heel_too():
    """A turning step leaves the heel of the standing foot up. It has to come down before that foot slides."""
    m = Feet(
        ("turn_step", 2, "L", dict(by=-90)), ("glide", 5, "R", dict(count=4, forward=-0.40)),
        ("step", 13, "R", dict(out=0.2)), beats=16.0,
    )  # fmt: skip
    assert m.down[m.span(2.1, 11)].all()
    for k in range(4):
        slides, stands = (R, L) if k % 2 == 0 else (L, R)
        now = m.span(5 + k - 0.75, 5 + k - 0.18)
        assert abs(m.roll[now, slides]).max() < 2 and m.roll[now, stands].min() > 30, k
        far = 0.20 if k == 0 else 0.40
        # Backward for somebody who looks to their right is to the left of the floor.
        assert m.way(5 + k - 0.85, 5 + k - 0.1, slides)[0] == pytest.approx(far, abs=0.03), k
        assert (m.f["right"][m.at(5 + k - 0.4)] > 0.5) == (stands == R), k


def test_the_first_slide_of_a_glide_waits_for_the_weight_to_go():
    """A long slide would begin while its foot still carries half of the body. The later ones begin as written."""
    slip = dict(count=3, forward=-0.38, ready=-0.82, slip=(-0.92, -0.12))
    begins = [r["start"] for r in written(("glide", 5, "R", slip)).slides if " up " not in r["name"] and "ready" not in r["name"]]
    assert begins == [4.2, 5.08, 6.08]
    m = Feet(("glide", 5, "R", slip))
    assert m.f["right"][m.at(4.2)] < 0.13 and abs(m.way(4.0, 4.2, R)[1]) < 1e-4


def test_only_a_glide_holds_the_height_of_the_pelvis():
    glide = Feet(("glide", 5, "R", dict(count=3, forward=-0.38, ready=-0.9)), ("step", 10, "R", dict(x=0.0)))
    level = glide.f["level"]
    assert level[glide.span(4.2, 7.2)].min() > 0.99 and not level[: glide.at(4.0)].any() and not level[glide.at(7.4) :].any()
    n, accents = len(level), [1.0]
    plain = balance.smoothness(n, FPS, accents).toarray()
    assert np.array_equal(balance.smoothness(n, FPS, accents, 0 * level).toarray(), plain)
    ratio = balance.smoothness(n, FPS, accents, level).toarray()[plain != 0] / plain[plain != 0]
    number, frame = np.nonzero(plain)[1] % balance.WIDTH, np.nonzero(plain)[1] // balance.WIDTH
    inside = (frame > glide.at(4.2)) & (frame < glide.at(7.2))
    assert np.allclose(ratio[(number == 2) & inside], balance.LEVEL, atol=0.02)
    assert np.allclose(ratio[(number != 2) | (frame < glide.at(3.9))], 1)


def test_a_long_glide_does_not_throw_the_pelvis_up():
    """At the end of a long slide the leg is stretched: more height is asked of it only as far as it can follow."""
    w = sample.Writer(title="long", bpm=120, beats=9.0)
    w.step("glide", 2, "R", count=6, forward=-0.44)
    for beat in (0, 8.5):
        w.hips(beat, -0.7, pitch=3)
    w.chest(0)
    w.face(0)
    w.arm("RL", 0, "rest")
    m = rehearse(w.sheet, cast(Body(), neutral_bind(Body())), Fraction(30)).planned().motion
    assert np.ptp(m.points[m.data["level"] > 0, 0, 2]) < 0.02


@pytest.mark.parametrize("step", [("glide", 5, "R", dict(count=4, side=0.24)), ("heel_and_ball", 5, "R", dict(count=4))])
def test_a_stop_leaves_the_shares_of_the_next_step_alone(step):
    """Before and after a stop the weight is shared so that the body can hold still. A glide only works with its own."""
    moves = [("step", 2, "R", dict(out=0.2)), step]
    plain, stopped = Feet(*moves), Feet(*moves, stops=[(2.6, 3.4)])
    a, b = (4.05, 8.2) if step[0] == "glide" else (4.5, 7.4)
    assert np.array_equal(plain.f["right"][plain.span(a, b)], stopped.f["right"][plain.span(a, b)])
    assert not np.array_equal(plain.f["right"], stopped.f["right"])


def test_heel_and_ball_walk_to_the_side_on_the_floor():
    m = Feet(("heel_and_ball", 3, "R", dict(count=4, every=1.0, turn=(26, 20))))
    assert m.down.all()
    for k in range(4):
        angle = 26 + (4 if k == 0 else 20) * (-1 if k == 0 else 1) if k % 2 == 0 else -46
        for i, sign in ((R, -1), (L, 1)):
            assert m.turned(3 + k - 0.55, 3 + k, i) == pytest.approx(sign * angle, abs=0.5), (k, i)
        # One foot turns on its heel with the toes up, the other one on its ball with the heel up. Then they change.
        toes_up, heel_up = (R, L) if k % 2 == 0 else (L, R)
        middle = m.at(3 + k - 0.27)
        assert m.roll[middle, toes_up] < -7 and m.roll[middle, heel_up] > 7, k
        assert m.f["right"][middle] == pytest.approx(0.5, abs=0.03), k
    assert all(m.way(2.4, 6, i)[0] < -0.12 for i in (R, L))


def test_a_t_step_walks_on_one_foot():
    m = Feet(("t_step", 2, "L", dict(count=2)))
    assert m.down[:, R].all()
    turns = [m.turned(b - 0.58, b, R) for b in (2, 3, 4, 5)]
    assert min(np.abs(turns)) > 25 and turns[0] > 0 > turns[1] and turns[2] > 0 > turns[3]
    assert m.way(1.4, 5, R)[0] > 0.2
    assert m.ankle[m.at(2), L, 2] > 0.25 and m.ankle[m.at(4), L, 2] > 0.25  # the knee is up on the first beat
    for beat in (3.05, 5.05):
        assert m.down[m.at(beat), L] and m.ankle[m.at(beat), L, 0] - m.ankle[m.at(beat), R, 0] > 0.2
    assert m.f["right"][m.at(3.2)] == 1.0  # it only touches in between


@pytest.mark.parametrize("swing", [0.5, 0.64])  # straight and swung eighths
@pytest.mark.parametrize("stand", [False, True])
def test_a_charleston_steps_kicks_and_goes_back(stand, swing):
    m = Feet(("charleston", 2, "L", dict(count=1, kick=0.36, reach=0.6, stand=stand, swing=swing)))
    step, kick, back = (m.ankle[m.at(b)] for b in (2.1, 3, 4.1))
    assert step[L, 1] < step[R, 1] - 0.15  # the left foot is in front
    top = m.at(2.4) + int(np.argmax(m.ankle[m.span(2.4, 3.9), R, 2]))
    assert abs(top * BPM / 60 / FPS - 3) < 0.12 and kick[R, 2] > 0.33 and kick[R, 1] < kick[L, 1] - 0.45
    assert back[R, 1] > back[L, 1] + 0.3  # and now the right one is behind
    assert m.down[m.at(5.1), L] and (m.roll[m.at(5.1), L] > 20) != stand
    swings = m.yaw[m.span(2.2, 4.2), L]  # its heel goes out and in all the time
    assert np.ptp(swings) > 30 and (np.diff(np.sign(np.diff(swings))) != 0).sum() >= 2


def test_a_suzy_q_crosses_on_the_heel_and_goes_to_the_other_side():
    m = Feet(("suzy_q", 2, "R", dict(count=2, side=0.22)))
    for beat in (2, 4):
        now = m.at(beat + 0.05)
        assert m.ankle[now, R, 0] > m.ankle[now, L, 0] + 0.08 and m.ankle[now, R, 1] < m.ankle[now, L, 1] - 0.12
        assert m.roll[now, R] < -7 and m.f["heeled"][now, R] > 0.9
        assert m.turned(beat + 0.2, beat + 1.2, R) < -50  # the toes fan out over the heel
        assert m.way(beat + 0.3, beat + 1.1, L)[0] == pytest.approx(0.22, abs=0.01)


def test_feet_go_round_each_other_in_a_suzy_q():
    """Nothing in the engine keeps one shoe out of the other: the way of the foot has to."""
    m = Feet(("suzy_q", 2, "R", dict(count=2)))
    crossing = m.span(1.4, 2)
    beside = abs(m.ankle[crossing, R, 0] - m.ankle[crossing, L, 0]) < 0.05
    assert beside.any() and (m.ankle[crossing, L, 1] - m.ankle[crossing, R, 1])[beside].min() > 0.17


def test_a_touch_on_the_heel_and_when_it_comes_down():
    m = Feet(("tap", 2, "R", dict(out=0.3, y=-0.25, toes=25)), ("step", 4, "R", dict(out=0.2)))
    dig = m.at(2.2)
    assert m.down[dig, R] and m.roll[dig, R] == pytest.approx(-25, abs=0.5) and m.f["right"][dig] == 0.0
    # The edge of the heel stays where it is, on the floor.
    edge = m.ankle[:, R] + np.einsum("nij,j->ni", m.f["foot"][R], [0, footwork.HEEL_EDGE, -m.dance.body.ankle_height])
    still = edge[m.span(2.05, 3.2)]
    assert abs(still[:, 2]).max() < 1e-6 and np.ptp(still, axis=0).max() < 1e-6
    m = Feet(("tap", 2, "R", dict(out=0.3, ball=30, until=3.0)))
    assert m.roll[m.at(2.6), R] > 28 and m.roll[m.at(3.6), R] < 15


def test_a_foot_that_is_drawn_in_keeps_its_sole_down():
    m = Feet(("step", 2, "R", dict(out=0.45)), ("slide", 5, "L", dict(out=0.17, start=-2.0, end=0.0)))
    assert m.down[m.span(2.1, 12)].all() and abs(m.roll[m.span(3.1, 5), L]).max() < 1.0
    assert m.ankle[m.at(5.2), L, 0] - m.ankle[m.at(5.2), R, 0] == pytest.approx(0.17, abs=0.005)


def test_crossed_feet_unwind_on_the_floor():
    m = Feet(("step", 2, "R", dict(x=0.25, y=-0.28)), ("turn", 5, "R", dict(by=180, start=-2.0, end=0.0)))
    assert m.down[m.span(2.1, 12)].all()
    assert [round(m.turned(2.9, 5.1, i)) for i in (R, L)] == [180, 180]


@pytest.fixture(scope="module")
def solved():
    """A dig with the heel, a turn of the feet on heel and ball, and a slide, with a quiet body."""
    w = sample.Writer(title="solved", bpm=110, beats=8.0)
    w.step("tap", 1, "R", x=-0.32, y=-0.2, toes=20, strike=0.3)
    w.step("step", 2, "R", x=-0.18)
    w.step("heel_and_ball", 4, "R", count=2, every=1.0, turn=(20, 16))
    w.step("slide", 6.5, "L", out=0.17, start=-1.0, end=0.0)
    for beat, height in ((0, 0), (0.5, -4), (1.3, -4.5), (2.3, -5), (3.2, -4), (5, -4.5), (6.4, -2), (8, -1)):
        w.hips(beat, height, pitch=-0.5 * height)
    w.chest(0)
    w.face(0)
    w.arm("RL", 0, "rest")
    w.arm("RL", 1, "low_front", "soft")
    w.arm("RL", 6.5, "rest", "soft")
    who = cast(Body(), neutral_bind(Body()))
    return rehearse(w.sheet, who, Fraction(30)).solve()


def test_a_body_can_stand_on_its_heels(solved):
    motion, report = solved
    assert report["support"]["checked"] == motion.count and not report["support"]["failed_frames"]
    assert max(max(c["max_pad_drift_mm"], c["max_floor_mm"]) for c in report["contacts"]) < 1e-3
    low, high = report["vertical_force_body_weights"]
    assert 0.4 < low < 1 < high < 1.8


def test_the_toes_of_the_solved_dance_come_up(solved):
    motion, _ = solved
    i = SIDES.index("R")
    dig = round(1.3 * 60 / 110 * 30)
    assert motion.data["roll"][dig, i] < -18 and motion.support[dig, i] > 0
    assert motion.point("Toe.R")[dig, 2] > motion.point("Toe.R")[-1, 2] + 0.02
    # The foot has turned about the edge of its heel, and the ankle has come up with it.
    up, flat = np.radians(-motion.data["roll"][dig, i]), motion.point("Foot.R")[-1, 2]
    assert motion.point("Foot.R")[dig, 2] == pytest.approx(flat * np.cos(up) + footwork.HEEL_EDGE * np.sin(up), abs=5e-4)


@pytest.mark.parametrize("move", [("glide", 5, "L", dict(side=0.27)), ("heel_and_ball", 5, "R", {})])
def test_a_foot_that_goes_on_along_the_floor_has_come_down_before_it(move):
    """The same foot steps, both feet travel on the floor, and it steps again: the first landing is no mere touch."""
    m = Feet(("step", 2, "R", dict(x=-0.2)), move, ("step", 10, "R", dict(x=-0.2)))
    assert abs(m.roll[m.span(2.6, 3.6), R]).max() < 1
    if move[0] == "glide":  # and it slides on its whole sole later on
        assert abs(m.roll[m.span(5.2, 5.8), R]).max() < 1
