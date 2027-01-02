"""Rotations, curves, the clock, and the small search. Everything else stands on these."""

import numpy as np
import pytest

from athena.fit import _around, _descend
from athena.geometry import (
    X,
    Z,
    about,
    angle,
    arc,
    between,
    blend,
    blend_over,
    frame,
    matrix,
    mv,
    norm,
    quaternion,
    rotvec,
    segment_gap,
    turn,
    twist,
    two_link,
    unit,
)
from athena.skeleton import SIDES, SIGN, Rig
from athena.solve import loosen, swing_over, wrist_angles
from athena.timeline import Clock, Curve, Relay


def spins(count=200):
    """Rotation vectors all over the place, up to half a turn."""
    k = np.arange(count) + 0.5
    high = 1 - 2 * k / count
    around = np.pi * (1 + 5**0.5) * k
    flat = np.sqrt(1 - high**2)
    axis = np.column_stack([flat * np.cos(around), flat * np.sin(around), high])
    return axis * np.linspace(1e-9, np.pi - 1e-6, count)[:, None]


def test_rotations_come_back_as_they_went_in():
    v = spins()
    m = matrix(v)
    assert np.abs(np.swapaxes(m, -1, -2) @ m - np.eye(3)).max() < 1e-14
    assert np.abs(rotvec(m) - v).max() < 1e-7
    assert (quaternion(m)[:, 0] >= 0).all()


@pytest.mark.parametrize("axis, vector", [("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])])
def test_turns_about_an_axis_agree_with_rotation_vectors(axis, vector):
    for degrees in (-170.0, -30.0, 0.0, 45.0, 90.0, 179.0):
        assert np.abs(turn(axis, degrees) - about(np.array(vector, float), degrees)).max() < 1e-14
        assert twist(turn(axis, degrees), np.array(vector, float)) == pytest.approx(degrees, abs=1e-9)


def test_the_shortest_turn_takes_one_direction_to_the_other_even_if_it_is_opposite():
    a = unit(spins())
    for b in (np.roll(a, 7, axis=0), -a, a):
        m = arc(a, b)
        assert norm(mv(m, a) - b).max() < 1e-7
        assert np.abs(np.linalg.det(m) - 1).max() < 1e-12


def test_a_blend_goes_the_shorter_way_at_an_even_pace():
    a, b = turn("z", 170.0), turn("z", -170.0)
    for u in (0.0, 0.25, 0.5, 1.0):
        assert angle(a, blend(a, b, np.array(u))) == pytest.approx(20 * u, abs=1e-6)


def test_a_blend_of_moving_things_does_not_flip_when_the_longer_way_becomes_the_shorter():
    u = np.linspace(0, 1, 61)
    old, new = turn("z", np.zeros(61)), turn("z", 140 + 80 * u)  # from 140 to 220 degrees, past half a turn
    step = angle(blend_over(old, new, u)[:-1], blend_over(old, new, u)[1:])
    assert step.max() < 12
    assert angle(blend(old, new, u)[:-1], blend(old, new, u)[1:]).max() > 90  # what it is there for


def test_the_gap_between_segments():
    gap, s, t = segment_gap([0, 0, 0], [1, 0, 0], [0.5, 1, -1], [0.5, 1, 1])
    assert (gap, s, t) == pytest.approx((1.0, 0.5, 0.5))
    assert segment_gap([0, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0])[0] == pytest.approx(2.0)
    assert segment_gap([0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 2, 0])[0] == pytest.approx(2.0)  # parallel
    assert segment_gap([0, 0, 3], [0, 0, 3], [-1, 0, 0], [1, 0, 0])[0] == pytest.approx(3.0)  # a point


def test_a_limb_keeps_its_lengths_and_stops_where_it_is_straight():
    start, far = np.zeros((2, 3)), np.array([[0.3, 0.0, -0.4], [0.0, 0.0, -9.0]])
    middle, end = two_link(start, far, 0.4, 0.35, np.array([[0.0, -1.0, 0.0]] * 2))
    assert norm(middle - start) == pytest.approx([0.4, 0.4])
    assert norm(end - middle) == pytest.approx([0.35, 0.35])
    assert end[0] == pytest.approx(far[0])
    assert norm(end[1]) == pytest.approx(0.75)
    assert middle[0, 1] < 0  # bends towards the pole


def test_the_frame_of_a_weapon_looks_with_its_edge_where_it_is_told():
    m = frame(np.array([[1.0, 0.0, 1.0]]), -Z)[0]
    assert np.linalg.det(m) == pytest.approx(1.0)
    assert m[:, 2] == pytest.approx(unit(X + Z))
    assert -m[:, 1] @ -Z > 0.7


def test_a_curve_hits_its_keys_and_stays_smooth():
    c = Curve(0.0).to(0.0, 1.0).to(0.5, 3.0, 2.0).to(1.2, -1.0)
    assert c(np.array([-5.0, 0.0, 0.5, 1.2, 9.0])) == pytest.approx([1, 1, 3, -1, -1])
    assert c.slope(np.array([0.5]))[0] == pytest.approx(2.0)
    t, h = np.linspace(0, 1.2, 4001), 1.2 / 4000
    assert np.abs(np.diff(c(t)) / h).max() < 30  # no jump of the place
    assert np.abs(np.diff(c.slope(t))).max() < 0.2  # nor of the speed
    assert np.abs(np.diff(c.bend(t))).max() < 3.0  # nor of the acceleration
    with pytest.raises(ValueError, match="forward in time"):
        c.to(1.0, 0.0)


def test_cutting_a_curve_keeps_what_was_before_and_goes_on_without_a_jump():
    whole = Curve(np.zeros(2)).to(0.0, [0.0, 0.0]).to(1.0, [4.0, -2.0], [3.0, 0.0]).to(2.0, [0.0, 0.0])
    other = whole.copy().cut(0.7).to(1.1, [9.0, 9.0])
    early = np.linspace(-1, 0.7, 30)
    assert np.array_equal(whole(early)[:-1], other(early)[:-1])
    assert other(np.array([0.7 - 1e-7, 0.7 + 1e-7])) == pytest.approx(
        np.repeat(whole(np.array([0.7])), 2, axis=0), abs=1e-5
    )
    assert other.slope(np.array([0.7])) == pytest.approx(whole.slope(np.array([0.7])))
    assert other(np.array([1.1]))[0] == pytest.approx([9.0, 9.0])


def test_a_relay_hands_over_completely():
    def still(value):
        return lambda t: (np.full((len(t), 3), float(value)),)

    relay = Relay(still(0)).hand(1.0, 2.0, still(10))
    (place,) = relay(np.array([0.0, 1.0, 1.5, 2.0, 3.0]))
    assert place[:, 0] == pytest.approx([0, 0, 5, 10, 10])
    relay.hand(1.5, 1.6, still(3))  # something newer replaces what has not begun yet, and takes over what has
    assert relay(np.array([1.6]))[0][0, 0] == 3.0
    with pytest.raises(ValueError, match="cannot end before"):
        relay.hand(3.0, 2.9, still(1))


def test_the_clock_stands_still_and_catches_up():
    clock = Clock(60)
    assert clock.stop(0.5, 4, np.inf) == 30
    t = clock(90)
    assert np.array_equal(t[:30], np.arange(30) / 60)
    assert (t[30:35] == 0.5).all()
    assert (np.diff(t[34:]) > 0).all()
    assert t[60:] == pytest.approx(np.arange(60, 90) / 60)  # on time again
    with pytest.raises(ValueError, match="before the next action"):
        Clock(60).stop(0.5, 6, 0.62)


def test_the_longer_of_two_stops_in_one_frame_counts():
    clock = Clock(30)
    clock.stop(1.0, 2, np.inf)
    clock.stop(1.0, 5, np.inf)
    clock.stop(1.0, 3, np.inf)
    assert [s[:2] for s in clock.stops] == [(30, 5)]


def test_the_search_goes_downhill_and_gives_the_same_answer_every_time():
    def valley(z):
        return np.array([10 * (z[1] - z[0] ** 2), 1 - z[0]])

    place, left = _descend(valley, np.array([-1.2, 1.0]))
    assert left < 1e-3
    assert place == pytest.approx([1, 1], abs=0.05)
    assert np.array_equal(place, _descend(valley, np.array([-1.2, 1.0]))[0])
    starts = np.array(_around(6))
    assert starts.shape == (24, 6)
    assert (np.abs(starts) <= 1.5).all()
    assert np.abs(starts.mean(axis=0)).max() < 0.3  # all around, not in one corner
    assert np.array_equal(starts, np.array(_around(6)))


@pytest.mark.parametrize("side", SIDES)
def test_the_angles_of_a_wrist_are_those_of_a_turn_and_a_swing(side):
    rig, hand = Rig.default(), matrix(spins())
    fore = np.roll(hand, 37, axis=0)
    axis = rig.limbs[f"UpperArm.{side}"][2]
    roll, *bends = wrist_angles(rig, side, fore, hand).T
    between_them = np.swapaxes(fore, -1, -2) @ hand
    assert np.abs(roll + SIGN[side] * twist(between_them, axis)).max() < 1e-9
    swing = np.degrees(norm(rotvec(about(-axis, twist(between_them, axis)) @ between_them)))
    assert np.hypot(*bends) == pytest.approx(swing, rel=1e-3)  # nothing is lost and nothing is counted twice


def test_directions():
    assert between(X, Z) == pytest.approx(90)
    assert np.array_equal(unit(np.zeros(3)), Z)


def test_a_long_turn_goes_the_same_way_around_whoever_asks():
    """Two blades turn on while one takes over from the other: what is the shorter way changes in the middle of it."""

    def turning(start, speed):
        return lambda t: (np.array([turn("z", start + speed * x) for x in t]),)

    # 100 degrees apart at first, and 250 at the end.
    relay = Relay(turning(0.0, 0.0)).hand(1.0, 2.0, turning(-50.0, 150.0))
    t = np.linspace(1.0, 2.0, 401)
    dense = relay(t)[0]
    assert angle(dense[:-1], dense[1:]).max() < 3.0
    for some in (t[::80], t[::133], t[300:301], t[[10, 390]]):
        assert np.abs(relay(some)[0] - dense[np.searchsorted(t, some)]).max() < 1e-12


def test_a_blade_can_be_sent_around_the_longer_way():
    def still(degrees):
        return lambda t: (np.broadcast_to(turn("z", degrees), (len(t), 3, 3)).copy(),)

    half = np.array([0.5])
    near, far = (Relay(still(0.0)).hand(0.0, 1.0, still(150.0), far=far) for far in (False, True))
    assert twist(near(half)[0], Z)[0] == pytest.approx(75.0)
    assert twist(far(half)[0], Z)[0] == pytest.approx(-105.0)
    for relay in (near, far):
        assert np.abs(relay(np.array([1.0]))[0][0] - turn("z", 150.0)).max() < 1e-12


def test_an_elbow_goes_over_to_the_other_side_without_a_flip():
    """A direction that changes by 170 degrees from one frame to the next takes its time to turn, and the long way never."""
    t = np.arange(60) / 60
    along = np.broadcast_to(Z, (60, 3))
    side = np.where((t < 0.5)[:, None], X, mv(turn("z", 170.0), X))
    smooth = swing_over(side, along, t, 0.030)
    assert np.abs(norm(smooth) - 1).max() < 1e-12
    assert between(smooth[:-1], smooth[1:]).max() < 45
    assert between(smooth[0], side[0]) < 1e-6 and between(smooth[-1], side[-1]) < 1e-6
    around = np.unwrap(np.arctan2(smooth[:, 1], smooth[:, 0]))
    assert np.all(np.diff(around) > -1e-12)
    # A line that turns by itself takes the direction along.
    spin = np.array([turn("x", 300.0 * x) for x in t])
    turned = swing_over(mv(spin, side), mv(spin, along), t, 0.030)
    assert np.abs(turned - mv(spin, smooth)).max() < 1e-9


@pytest.mark.parametrize("s", SIDES)
def test_a_wrist_that_gets_loose_bends_less_in_every_direction(s):
    rig = Rig.default()
    firm = np.array([1.0, 0.8, 0.5, 0.2, 0.0])
    fore = np.broadcast_to(matrix(np.array([0.3, -0.9, 0.4])), (5, 3, 3))
    hand = fore @ np.broadcast_to(matrix(np.array([0.9, 1.3, -0.7])), (5, 3, 3))
    full = wrist_angles(rig, s, fore, hand)
    assert np.abs(full[0]).min() > 10
    left = loosen(rig, s, fore, hand, firm)
    assert np.abs(wrist_angles(rig, s, fore, left) - full * firm[:, None]).max() < 1e-9
    assert (left[0] == hand[0]).all()
    assert np.abs(left[-1] - fore[-1]).max() < 1e-15
