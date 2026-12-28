"""The opt-in Sway path retains the ordinary solver and scores only excursions."""

from types import SimpleNamespace

import numpy as np
import pytest

from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR, Sway, body_of
from daedalus.physics import lookahead as la
from daedalus.rig.skeleton import humanoid


def rig(**options):
    coords = Coords(0.005, 346)
    body = humanoid(coords, {})
    sway = Sway(Frame(coords), settle=0, rate=240, **options)
    sway.chain("lock", [[0, 30, 25], [0, 32, 60], [0, 36, 100]], "Head", LONG_HAIR)
    return sway, sway.grow(body)


def example(body, n=12):
    m = np.tile(np.eye(4), (n, len(body.names), 1, 1))
    m[:, :, 0, 3] = np.sin(np.arange(n)[:, None] * 0.6) * 0.03
    return m


def test_bounds_at_fractional_rates_and_earliest_plateau():
    cuts = list(la.chunks(3040, (30000, 1001), 3))
    assert cuts[100] == (2908, 2998, 3027)
    assert cuts[-1][-1] == 3040
    assert [i for _, a, b in cuts for i in range(a, b)] == list(range(3040))
    assert list(la.peaks([1, 0.5, 0.7, 0.9, 0.9, 0, 0.5, 2], 0.5)) == [0, 3, 7]


@pytest.mark.parametrize(
    "value", [True, [], {"x": 1}, {"limit_mm": -1}, {"lead_s": 0}, {"warmup_s": float("inf")}, {"warmup_s": False}]
)
def test_invalid_settings(value):
    with pytest.raises(ValueError, match="lookahead"):
        rig(lookahead=value)


def test_loops_must_not_be_silently_split():
    with pytest.raises(ValueError, match="laps"):
        rig(lookahead={}, laps=2)


def test_no_candidates_for_quiet_clip_and_exact_resume():
    original, body = rig()
    b = example(body)
    keep = b.copy()
    sway, _ = rig(lookahead={})
    fps = (30, 1)
    out, report = sway.run(body, b, fps)
    assert out.tobytes() == original.run(body, b, fps)[0].tobytes()
    assert not report["lookahead"]["events"] and not report["lookahead"]["accepted"]
    assert b.tobytes() == keep.tobytes()
    t, p = body_of(body, b)
    roll = la.Rollout(sway, body, fps, t, p, np.zeros((len(b), 2)), 240)
    fork = roll.prepare(0, 5, [])
    s = roll.solver
    for trial in [la.FIRST[3], la.FIRST[6]]:
        fork.restore(s)
        roll.step(5, 0, [la.Correction(4, 12, trial)])
        fork.restore(s)
        now = roll.step(5, 0, [])
        assert s.matrices(*now).tobytes() == out[5].tobytes()


def test_cosine_is_applied_on_each_tick_and_returns_to_the_previous_setting():
    c = la.Correction(10, 70, la.FIRST[-1])
    fps = (30, 1)
    assert c.weight(10, fps) == c.weight(70, fps) == 0
    assert c.weight(13, fps) == pytest.approx(0.5)
    assert c.weight(16, fps) == 1
    sway, body = rig(lookahead={})
    roll = la.Rollout(sway, body, fps, None, None, None, 240)
    drive = roll.drive(10, [c])
    assert drive is not None
    drive(1)
    first = roll.solver.stiff.copy()
    drive(2)
    assert np.all(roll.default[0] < first) and np.all(first < roll.solver.stiff)
    assert roll.drive(70, [c]) is None
    np.testing.assert_array_equal(roll.solver.stiff, roll.default[0])


def test_short_and_overlapping_pulses_have_no_kink_or_jump():
    fps = (30, 1)
    pulse = la.Correction(0, 6, la.FIRST[3])
    assert pulse.weight(3, fps) == pytest.approx(0.25)
    for point in [0, 3, 6]:
        for delta in [-1e-5, 1e-5]:
            assert abs(pulse.weight(point + delta, fps) - pulse.weight(point, fps)) < 1e-10
    sway, body = rig(lookahead={})
    roll = la.Rollout(sway, body, fps, None, None, None, 240)
    outer = la.Correction(0, 36, la.FIRST[-1])
    inner = la.Correction(9, 21, la.FIRST[3])
    roll.drive(8, [outer])(roll.solver.ticks)
    previous = roll.solver.stiff.copy()
    roll.drive(14, [outer, inner])(roll.solver.ticks)
    assert np.all(roll.solver.stiff < previous)
    roll.drive(20, [outer, inner])(roll.solver.ticks)
    np.testing.assert_array_equal(roll.solver.stiff, previous)


def test_nine_first_then_rank_all_at_half_rate_and_keep_only_fine_improvements():
    calls = []

    def model(hz):
        def score(p):
            calls.append((hz, p))
            if p[2] == 0.8:
                return 0.2 if hz == 120 else 0.4
            return 0.9

        return SimpleNamespace(trials=lambda *_: score)

    best, exact, short = la.choose(model(240), lambda: model(120), None, [], 0.5)
    assert best == short[0] and exact == 12 and len(short) == 3
    assert [i for i, _ in calls] == [240] * 9 + [120] * 27 + [240] * 3
    assert la.choose(model(240), lambda: pytest.fail("no escalation"), None, [], 0.9) == (la.REST, 9, [])


def test_unchanged_prefix_and_forgotten_tail_of_an_edit():
    sway, body = rig(lookahead=dict(warmup_s=0.5))
    fps = (12, 1)
    x = example(body, 39)
    y = x.copy()
    y[11, :, 0, 3] += 0.08
    a = sway.run(body, x, fps)[0]
    b = sway.run(body, y, fps)[0]
    assert a[:11].tobytes() == b[:11].tobytes()
    assert a[11:24].tobytes() != b[11:24].tobytes()
    assert a[24:].tobytes() == b[24:].tobytes()


@pytest.mark.parametrize("step,cleared", [(0.105, True), (0.13, False)])
def test_third_axis_improves_a_contact_and_reports_unresolved_peaks(step, cleared, monkeypatch):
    coords = Coords(0.005, 346)
    sway = Sway(Frame(coords), settle=0, lookahead=dict(lead_s=0.15))
    sway.bar("body", "Hips", (0, 0, 42), (0, 0, 106), 23)
    sway.chain("lock", [[0, 30, 25], [0, 32, 60], [0, 36, 100]], "Head", LONG_HAIR, avoid="body")
    body = sway.grow(humanoid(coords, {}))
    x = np.tile(np.eye(4), (20, len(body.names), 1, 1))
    x[10:, body.index("Head"), 1, 3] = -step
    saved = x.copy()
    matrices, report = sway.run(body, x, (60, 1))
    audit = report["lookahead"]
    (event,) = audit["events"]
    assert event["frame"] == 11 and event["coarse_candidates"] == 27
    assert len(event["shortlist"]) == 3 and event["hz_scale"] != 1
    assert event["after_mm"] < event["before_mm"]
    assert (audit["after_mm"] <= 0.5) == cleared
    assert bool(audit["remaining"]) != cleared
    assert not audit["accepted"] and x.tobytes() == saved.tobytes()

    # Complete every candidate at both rates, including ties and losing paths.
    full = la.Rollout.trials
    monkeypatch.setattr(la.Rollout, "trials", lambda self, w, p, k: full(self, w, p))
    reference, records = sway.run(body, saved, (60, 1))
    assert matrices.tobytes() == reference.tobytes()
    assert report == records


def test_improvement_of_the_peak_cannot_buy_a_new_problem_in_a_later_chunk():
    notes = [dict(inside_mm=x) for x in [0, 5, 1, 0]]
    candidate = {i: dict(inside_mm=x) for i, x in enumerate([0, 0.4, 0.3, 1])}
    assert not la._improves(notes, candidate, 1, 3, 0.5)
    candidate[3]["inside_mm"] = 0.5
    assert la._improves(notes, candidate, 1, 3, 0.5)
