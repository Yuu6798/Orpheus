"""Contact near a pointed convex tip, independent of mesh labels or character assets."""

import numpy as np
import pytest

from daedalus.physics import contact_tips as tips
from daedalus.physics.body_distance import Grid
from daedalus.physics.contact import _distances, _Field, _push, _surface_push
from daedalus.recast.samples import _distance


def _pyramid(pitch=None):
    # A square pyramid only 0.125 mm wide half a millimetre below the tip.
    v = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0], [0, 0, 40]], float)
    faces = [[0, 2, 1], [2, 0, 3], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    grid = Grid.build(v[faces]) if pitch is None else Grid.build(v[faces], pitch)
    field = _Field(0, np.zeros(3), grid, None, np.eye(4)[None])
    spec = tips.parse([dict(center_mm=[0, 0, 38.5], radius_mm=1.5)])
    spheres = list(tips.placed(spec, np.zeros(3), np.eye(4)))
    return field, spheres, tips.guarded(_distances, spheres)


def test_guard_catches_a_point_inside_the_unsampled_apex():
    field, _, query = _pyramid()
    assert field.grid.pitch == 1.5
    probe = np.array([[0.0, 0.0, 0.0395], [0.004, 0.0, 0.01]])
    raw = _distances(probe, [field], 0, 0)
    assert raw[0][0] > 0
    d, n = query(probe, [field], 0, 0)
    assert d[0] == pytest.approx(-0.5)
    np.testing.assert_allclose(n[0], [0, 0, 1])
    assert d[1] == raw[0][1]
    np.testing.assert_array_equal(n[1], raw[1][1])
    offset, before, after = _push(probe[:1], [field], 0, 0, sample=query)
    assert before == pytest.approx(0.5) and after == pytest.approx(0)
    np.testing.assert_allclose(probe[0] + offset[0], [0, 0, 0.04])


@pytest.mark.parametrize("pitch", [1.5, 1.8])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 1, 0]])
def test_pierced_oblique_face_clears_both_the_tip_and_the_shaft(pitch, order):
    field, spheres, query = _pyramid(pitch)
    # The centre is 0.5/sqrt(2) mm above this face. Moving individual corners
    # first pushed the midpoint of edge 0-1 into the shaft by 0.55 mm.
    tri = np.array([[-2, -2, 36], [-2, 2, 36], [2, 0, 40]]) * 0.001
    world = np.vstack((tri, tri + [0.03, 0, 0]))
    faces = np.array([order, [3, 4, 5]])
    offset, before, after = _surface_push(world, [field], 1.5, 0, faces, False, None, spheres, query)
    assert before == pytest.approx(1.5 - 0.5 / np.sqrt(2))
    assert after == pytest.approx(0)
    np.testing.assert_array_equal(offset[3:], 0)
    corrected = world[:3] + offset[:3]
    np.testing.assert_allclose(np.diff(corrected, axis=0), np.diff(tri, axis=0), atol=1e-14)
    np.testing.assert_allclose(_distance(spheres[0].center[None], corrected[None]), 0.003)
    # z - x <= 40 mm everywhere in the pyramid. This bounds the entire face.
    assert (corrected[:, 2] - corrected[:, 0]).min() > 0.040


def test_shared_corners_are_not_pushed_twice_for_a_tip():
    field, spheres, query = _pyramid()
    world = np.array([[-5, -5, 39], [5, -5, 39], [5, 5, 39], [-5, 5, 39]]) * 0.001
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    offset, before, after = _surface_push(world, [field], 1.5, 0, faces, False, None, spheres, query)
    np.testing.assert_allclose(offset[:, 2], 0.0025)
    np.testing.assert_allclose(offset[:, :2], 0, atol=1e-14)
    assert before == pytest.approx(1.0)
    assert after == pytest.approx(0.0)


def test_tip_rotates_around_bone_and_has_finite_escape_at_its_centre():
    specs = tips.parse([dict(center_mm=[-5, 0, 0], radius_mm=1.25)])
    pose = np.eye(4)
    pose[:2, :2] = [[0, -1], [1, 0]]
    pose[:3, 3] = [0, 0.1, 0]
    (s,) = tips.placed(specs, np.array([0.02, 0, 0]), pose)
    np.testing.assert_allclose(s.center, [0, 0.115, 0])

    def empty(world, *_):
        return np.full(len(world), np.inf), np.zeros_like(world)

    query = tips.guarded(empty, [s])
    p = np.array([s.center, s.center + [0.001, 0, 0], s.center + [1, 0, 0]])
    d, n = query(p, [], 0, 0)
    np.testing.assert_allclose(d, [-1.25, -0.25, np.inf])
    np.testing.assert_allclose(n, [[0, -1, 0], [1, 0, 0], [0, 0, 0]])


def test_small_sphere_between_all_fixed_panel_taps():
    tri = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.020, 0]])
    faces = np.array([[0, 1, 2]])
    s = tips.Sphere(np.array([0.003, 0.004, -0.0005]), 1.0, np.array([0, 0, 1.0]))
    fixed = np.vstack([tri, tri.mean(0), 0.5 * (tri + np.roll(tri, 1, axis=0))])
    assert np.linalg.norm(fixed - s.center, axis=1).min() > 0.002
    assert tips.clear_panels(tri, faces, [s], 0.25) == 0
    np.testing.assert_allclose(tri[:, 2], 0.00075)
    np.testing.assert_allclose(_distance(s.center[None], tri[None]), 0.00125)


def test_face_edge_corner_and_degenerate_nearest_points():
    z = np.array([0.0, 0.0, 1.0])
    tri = np.array(
        [
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[0, 0, 0], [0, 1, 0], [1, 0, 0]],
            [[0, 0, 0], [0, 0, 0], [1, 0, 0]],
            [[1, 0, 0], [1, 0, 0], [1, 0, 0]],
        ],
        float,
    )
    for point in ([0.2, 0.2, 0], [0.2, 0.2, -0.3], [0.7, 0.7, 0], [2, -1, -0.3], [0, 0, 0]):
        s = tips.Sphere(np.asarray(point), 1, z)
        d, n = tips.closest(tri, s)
        expected = _distance(np.tile(point, (len(tri), 1)), tri)
        np.testing.assert_allclose((d + s.radius) * 0.001, expected, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
        if point[2] == 0 and point[0] + point[1] <= 1:
            np.testing.assert_allclose(n[:2], np.tile(z, (2, 1)))


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        [1],
        [{}],
        [dict(center_mm=[1, 2], radius_mm=1.0)],
        [dict(center_mm=[1, 2, True], radius_mm=1)],
        [dict(center_mm=[1, 2, float("nan")], radius_mm=1)],
        [dict(center_mm=[0, 0, 0], radius_mm=0)],
        [dict(center_mm=[0, 0, 0], radius_mm=float("inf"))],
    ],
)
def test_malformed_spheres(value):
    with pytest.raises(ValueError):
        tips.parse(value)
