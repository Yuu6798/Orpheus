"""Pruning must preserve the stable rank and every state used for playback."""

from types import SimpleNamespace

import numpy as np
import pytest

from daedalus.craft.sway import Solver
from daedalus.physics import lookahead as la
from daedalus.rig import quaternion as Q


def trials(values, keep=None):
    work = []
    targets = la.GRID[1 : len(values) + 1]

    class ScriptedSolver(Solver):
        def __init__(self):
            self.x, self.root, self.old = np.zeros(1), np.zeros(1), np.zeros(1)

        def look(self, turn, place):
            return {"inside_mm": turn}

    class ScriptedRollout(la.Rollout):
        def __init__(self):
            self.solver = ScriptedSolver()

        def prepare(self, warm, first, plan):
            return la.SwayState.capture(self.solver)

        def step(self, index, warm, plan):
            # A discarded path leaves all three arrays at an intermediate step.
            s = self.solver
            assert s.x is not None and s.old is not None and s.root is not None
            assert s.x[0] == s.old[0] == s.root[0] == index - warm
            s.x += 1
            s.root += 1
            s.old += 1
            choice = targets.index(plan[-1].target)
            work.append((choice, index))
            return values[choice][index], None

    score = ScriptedRollout().trials((0, 0, len(values[0])), [], keep)
    return [score(p) for p in targets], work


@pytest.mark.parametrize("keep", [1, 3])
def test_the_best_paths_are_identical_with_ties_and_late_peaks(keep):
    rows = [
        [2, 0, 1, 2],
        [4, 0, 0, 9],
        [0, 2, 1, 1],
        [2, 3, 0, 0],
        [0, 0, 0, 8],
        [8, 1, 3, 3],
        [0, 1, 0, 0],
        [2, 0, 0, 0],
        [0, 1, 0, 0],
    ]
    full, baseline = trials(rows)
    scores, visited = trials(rows, keep)
    assert full == [max(row) for row in rows]
    assert len(visited) < len(baseline)
    assert (5, 0) in visited and (5, 1) not in visited
    expected = sorted(range(len(rows)), key=full.__getitem__)[:keep]
    assert sorted(range(len(rows)), key=scores.__getitem__)[:keep] == expected
    assert all(scores[i] == full[i] for i in expected)
    assert expected == ([6] if keep == 1 else [6, 8, 0])


def test_sole_violation_is_at_the_last_frame_and_the_earlier_tie_wins():
    full, _ = trials([[0, 0, 5], [0, 0, 0], [0, 0, 0]])
    scores, visited = trials([[0, 0, 5], [0, 0, 0], [0, 0, 0]], 1)
    assert full == [5, 0, 0]
    assert min(range(len(scores)), key=scores.__getitem__) == 1
    assert (1, 2) in visited and (2, 1) not in visited


@pytest.mark.parametrize("keep", [False, True, -1, 0, 1.0])
def test_invalid_rank_limit_is_rejected_before_warming(keep):
    with pytest.raises(ValueError, match="positive integer"):
        # No solver or initial state is available before validation.
        la.Rollout.__new__(la.Rollout).trials((0, 0, 1), [], keep)


def test_no_limit_and_a_large_limit_finish_all_paths():
    rows = [[0, 0, 0], [1, 9, 1], [1, 3, 4]]
    full, visited = trials(rows)
    assert full == [0, 9, 4] and len(visited) == 9
    assert trials(rows, 3) == trials(rows, 6) == (full, visited)


def test_moving_bars_match_individual_rotations_in_original_order():
    rest = np.array([[0.25, 0.142, 1.8], [0.175, 0.0, -0.4]])
    place = rest + np.array([0.37, 0.25, 0.245])
    turn = np.array([Q.about([1, 0, 0], 71), Q.about(np.array([2, 3, -6]) / 7, -123)])
    bars = [
        dict(bone=b, a=np.array([i / 7, -0.41, 0.14]), d=np.array([0.36, -1.55, 0.234]))
        for i, b in enumerate([1, 0, 1])
    ]
    bars[-1]["out"] = np.eye(3)
    solver = Solver.__new__(Solver)
    solver.skeleton = SimpleNamespace(rest=rest)
    solver.bars = bars
    world = solver._world_bars(turn, place)
    for bar, (original, a, d, out) in zip(bars, world, strict=True):
        assert bar is original
        b = bar["bone"]
        assert a.tobytes() == (place[b] + Q.rotate(turn[b], bar["a"] - rest[b])).tobytes()
        assert d.tobytes() == Q.rotate(turn[b], bar["d"]).tobytes()
        if "out" in bar:
            assert out.tobytes() == Q.rotate(turn[b], bar["out"]).tobytes()
        else:
            assert out is None
    solver.bars = []
    assert not solver._world_bars(turn, place)
