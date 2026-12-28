"""Depth against triangles and projected coverage are separate observations."""

from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from daedalus.recast import samples
from daedalus.recast.samples import covered, inside_mm


def cube():
    v = np.asarray(list(product((0.0, 1.0), repeat=3)))
    tri = v[ConvexHull(v).simplices]
    a, b, c = tri.transpose(1, 0, 2)
    inward = ((a - 0.5) * np.cross(b - a, c - a)).sum(1) < 0
    tri[inward] = tri[inward, ::-1]
    return tri


def test_two_votes_and_true_euclidean_distance_on_oblique_faces():
    tri = cube()
    points = np.array(
        [[0.1, 0.2, 0.3], [0.5, 0.5, 0.5], [0.8, 0.23, 0.88], [1.01, 0.2, 0.3], [-0.8, -0.8, -0.8], [0.5, 0, 0.4]]
    )
    expected = [100.0, 500.0, 120.0, 0.0, 0.0, 0.0]
    np.testing.assert_allclose(inside_mm(points, tri), expected, atol=1e-9)
    q = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, -2.0], [-2.0, 2.0, -1.0]]) / 3
    np.testing.assert_allclose(inside_mm(points @ q, tri @ q), expected, atol=1e-8)
    assert not inside_mm(points, tri[:, ::-1]).any()
    # Open at one end. Two remaining axes can still bracket the point.
    p = points[:3]
    one_hole = tri[~(tri[:, :, 0] == 0).all(1)]
    np.testing.assert_allclose(inside_mm(p, one_hole), [200.0, 500.0, 120.0], atol=1e-9)
    assert not inside_mm(p, one_hole[~(one_hole[:, :, 1] == 1).all(1)]).any()


def test_concave_shell_checks_nearest_intersections_and_triangle_edges():
    # A cavity has inward-facing normals, not another solid in the middle.
    tri = cube()
    hollow = np.concatenate([tri, 0.25 + tri[:, ::-1] * 0.5])
    probes = [[0.5, 0.5, 0.5], [0.2, 0.5, 0.5], [0.2, 0.2, 0.6], [0.2, 0.2, 0.2]]
    expected = [0, 50, 50 * np.sqrt(2), 50 * np.sqrt(3)]
    np.testing.assert_allclose(inside_mm(probes, hollow), expected)
    np.testing.assert_allclose(inside_mm(probes, hollow[::-1]), expected)


def test_bounded_batches_and_degenerate_faces(monkeypatch):
    monkeypatch.setattr(samples, "BATCH", 11)
    tri = np.concatenate([cube(), np.zeros((4, 3, 3))])
    points = np.tile([[0.5, 0.5, 0.5], [0.3, 0.4, 0.5], [0, 0, 0], [1.1, 0.2, 0.3]], (280, 1))
    np.testing.assert_allclose(inside_mm(points, tri), np.tile([500.0, 300.0, 0.0, 0.0], 280))


def quad(x, z):
    p = np.array([[0, 0, z], [x, 0, z], [0, 2, z], [x, 2, z]], float)
    return p[[[0, 1, 2], [1, 3, 2]]]


def test_iris_is_sampled_only_where_visible_on_screen():
    target = quad(2, 4)
    face = quad(1, 3)
    assert covered(target, face, quad(1.5, 2), size=(2, 2), samples=8) == (128, 64)
    assert covered(target, face, quad(2, 4), size=(2, 2), samples=4) == (32, 0)
    assert covered(target, face, quad(2, 1), size=(1, 2)) == (0, 0)
    assert covered(target + np.array([2.0, 0, 0]), face, quad(2, 1), size=(2, 2)) == (0, 0)
    assert covered(target, face, quad(2, 1), size=(2, 2), origin=(0.1, 0.13), samples=4) == (32, 32)


def test_iris_uses_perspective_correct_depth_and_the_frontmost_occluder():
    # At x=.5 in [0,2], harmonic depth is 1.286, linear depth would be 3.
    covering = quad(2, 1)
    covering[covering[:, :, 0] == 2, 2] = 9
    assert covered(quad(2, 2), quad(2, 5), covering, size=(2, 2), samples=1) == (4, 2)
    both = np.concatenate([covering, quad(2, 1)])
    assert covered(quad(2, 2), quad(2, 5), both, size=(2, 2), samples=1) == (4, 4)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_data_or_unclipped_geometry_fail_closed(bad):
    with pytest.raises(ValueError):
        inside_mm([[bad, 1, 1]], cube())
    with pytest.raises(ValueError):
        inside_mm([[1.0, 1.0, 1.0]], np.zeros((0, 3, 3)))
    with pytest.raises(ValueError):
        covered(quad(2, 0), quad(1, 4), quad(1, 2), size=(3, 3))
    with pytest.raises(ValueError):
        covered(quad(2, 3), quad(1, 4), quad(1, bad), size=(3, 3))
