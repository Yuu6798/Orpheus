"""An eye that was drawn open, closed. The lashes of these tests are drawn here, with all that can stand on them."""

import numpy as np
import pytest

from daedalus.craft.pieces import Piece
from daedalus.drawn import traced
from daedalus.drawn.blink import BAND, CREASE, FOLD, LOWER, Closing, Cut, Shut, split

AWAY = np.linspace(30, 96, 60)
U = (AWAY - 30) / 66
TOP = 262 - 21 * np.sin(np.pi * U) ** 0.7  # the inner corner lies as high as the outer one
LOW = 262 + 20 * np.sin(np.pi * U) ** 0.8
OPENING = np.vstack([np.column_stack([AWAY, TOP]), np.column_stack([AWAY, LOW])[-2:0:-1]])


def stroke(x, y, up, down):
    """A band around a line, as a closed outline."""
    return np.vstack([np.column_stack([x, y - up]), np.column_stack([x, y + down])[::-1]])


def lashes(linked):
    """The band on the edge of the eye with a wing, the line above it, and a stroke on the lower lid."""
    x = np.linspace(31, 106, 90)
    band = stroke(x, np.interp(x, AWAY, TOP), 1 + 4 * np.clip((x - 31) / 40, 0, 1), 0.4)
    x = np.linspace(38, 92, 60)
    fold = stroke(x, np.interp(x, AWAY, TOP) - 13, 0.6, 0.6)
    x = np.linspace(70, 90, 30)
    low = stroke(x, np.interp(x, AWAY, LOW) + 1.5, 0.7, 0.7)
    link = [np.array([(60, 226.0), (62, 226.0), (62, 242.0), (60, 242.0)])] if linked else []
    return [band, fold, low, *link]


def depth(across, row):
    """A round face."""
    across, row = np.broadcast_arrays(np.asarray(across, float), np.asarray(row, float))
    return -np.sqrt(np.maximum(150.0**2 - across**2 - 0.3 * (row - 280) ** 2, 1.0))


def closing(side=1, linked=False):
    loops = lashes(linked)
    open_ = traced.laid(loops, depth, side, lift=0.45, bulge=0.4, step=0.5)
    return Closing(depth, side, OPENING, open_, loops)


def test_the_lines_of_a_closed_eye():
    shut = Shut(OPENING)
    assert (shut.first, shut.last) == pytest.approx((30, 96), abs=0.5)
    middle = np.array([63.0])
    top, low, end = shut.at(middle, "top", "low", "end")
    assert top == pytest.approx(241, abs=1) and low == pytest.approx(282, abs=1)
    assert low - 0.5 < end < low + 3  # it closes on the lower lid
    corners = shut.at(np.array([33.0, 93.0]), "end")[0]
    assert (corners > 268).all() and (corners < end).all()  # and flatter than the open eye
    # Past the corners the lines go on without a jump
    out = shut.at(np.linspace(20, 110, 400), "base", "end")
    assert max(np.abs(np.diff(q)).max() for q in out) < 1.0
    inside = shut.covers(np.array([63.0, 63, 10]), np.array([262.0, 225, 262]), 2.0)
    assert inside.tolist() == [1, 0, 0]


@pytest.mark.parametrize("linked", [False, True])
def test_the_line_above_the_lashes_is_told_apart(linked):
    c = closing(linked=linked)
    away, row = c.lash.tags["away"], c.lash.tags["row"]
    top, low = c.shut.at(away, "base", "low")
    fold = (np.abs(row - top + 13) < 1.0) & (away > 40) & (away < 90) & (np.abs(away - 61) > 4)
    band = (row > top - 3) & (row < top + 0.4) & (away > 45) & (away < 92) & (np.abs(away - 61) > 4)
    under = (row > low + 0.8) & (away > 72) & (away < 88)
    for here, role in ((fold, CREASE), (band, BAND), (under, LOWER)):
        assert here.sum() > 20 and (c.role[here] == role).mean() > 0.95, role
    # The outlines say nothing about it: the same triangles, cut apart where the roles meet
    whole = traced.laid(lashes(linked), depth, 1, lift=0.45, bulge=0.4, step=0.5)
    assert len(c.lash.faces) == len(whole.faces) and len(c.lash.points) >= len(whole.points)


def test_lashes_without_a_line_above_them():
    loops = lashes(False)[:1]
    lo, hi = loops[0].min(0) - 1, loops[0].max(0) + 1
    inside = traced.cover(loops, (*lo, *hi), 0.5) >= 0.5
    x, y = (lo[i] + 0.5 * np.arange(inside.shape[1 - i]) for i in (0, 1))
    cut = Cut(inside, x, y, Shut(OPENING))
    assert cut.line is None and set(np.unique(cut.role)) == {0, BAND}
    assert cut.high[np.searchsorted(x, 85)] == pytest.approx(5, abs=1)


@pytest.mark.parametrize("side", [1, -1])
def test_everything_comes_down_in_front_of_the_eye(side):
    c = closing(side)
    piece, closed = c.lashes()
    away, row, end = piece.tags["away"], closed[:, 2], c.shut.at(piece.tags["away"], "end")[0]
    band = (c.role == BAND) & (away < 94)
    assert np.abs(row - end)[band].max() < 5  # the lashes lie on the line of the closed eye
    fold = c.role == CREASE
    down, (base, low) = row - piece.tags["row"], c.shut.at(away, "base", "low")
    assert np.allclose(down[fold], FOLD * (end - base)[fold])  # the line above them sinks a little
    under = c.role == LOWER
    assert np.allclose(down[under], (end - low)[under])  # and what hangs on the lower lid stays on it
    assert (closed[:, 0] * side > 0).all()

    lid, down = c.lid(lambda across, row: np.stack([across, row], -1))
    n = 72
    edge = down[-n:]  # its lower edge, from corner to corner
    x = np.abs(edge[:, 0])
    assert np.allclose(edge[:, 2], c.shut.at(x, "end")[0]) and x.min() < 30 and x.max() > 96
    top = c.shut.at(x, "top")[0]
    assert (down[:n, 2] < top - 4).all()  # and it reaches over the upper edge of the opening
    for t in np.linspace(0, 1, 9):
        for start, stop, least in ((piece.points, closed, 0.1), (lid.points, down, 0.1)):
            p = start + (stop - start) * t
            assert (depth(p[:, 0], p[:, 2]) - p[:, 1]).min() > least, t  # never into the skin on the way
    a, y = AWAY, LOW + 0.3  # an outline is never as smooth as the edge of the lid
    p = np.column_stack([side * a, depth(side * a, y) - 0.3, y])
    end = c.shut.at(a, "end")[0]
    assert np.allclose(c.lowered(p)[1:-1, 2], end[1:-1], atol=0.5)
    assert (c.lowered(p, behind=True)[:, 2] < end - 0.4).all()  # no white is left below the lid, nor in the corners


def test_both_eyes_close_alike():
    left, right = closing(1).lashes()[1], closing(-1).lashes()[1]
    order = [np.lexsort(np.round(np.column_stack([np.abs(p[:, 0]), p[:, 1:]]), 6).T) for p in (left, right)]
    assert np.allclose(np.abs(left[order[0]]), np.abs(right[order[1]]), atol=1e-4)


def test_a_piece_is_split_where_roles_meet():
    points = np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 1)], float)
    faces = np.array([(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)])
    piece = Piece(points, faces, points[:, [0, 2]][faces], 1.0, dict(x=points[:, 0]))
    out, role = split(piece, np.array([1, 2, 2, 1, 2, 2]))
    assert len(out.points) == 8 and sorted(role.tolist()) == [1] * 4 + [2] * 4
    f = out.faces[:, :3]
    assert (role[f] == role[f[:, :1]]).all() and (out.points[f] == points[faces]).all()
    assert (out.tags["x"] == out.points[:, 0]).all()
