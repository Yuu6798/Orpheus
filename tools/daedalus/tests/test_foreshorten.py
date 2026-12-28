import numpy as np
import pytest

from daedalus.coords import Coords
from daedalus.geometry.mesh import unit
from daedalus.rig import foreshorten, jacobian
from daedalus.rig.skeleton import frames, humanoid
from daedalus.rig.skinning import LEVELS


def test_bell_no_crossing_or_compounding():
    one = [dict(frame=15, foreshortening={"Foot.R": 2.9})]
    assert not foreshorten.envelope(one, 5, 25)
    assert foreshorten.envelope(one, 10, 25)["Foot.R"] == pytest.approx(1.95)
    two = one + [dict(frame=21, foreshortening={"Foot.R": 2.5})]
    assert foreshorten.envelope(two, 15, 25) == one[0]["foreshortening"]
    assert foreshorten.envelope(two, 18, 25)["Foot.R"] == pytest.approx(2.7)
    assert not foreshorten.envelope(two, 31, 25)
    with pytest.raises(ValueError):
        foreshorten.envelope(two[::-1], 20, 25)


def test_affine_is_render_only_and_normals_are_inverse_transpose():
    sk = humanoid(Coords(1.65 / 346, 346), {"helpers": False})
    before = frames(sk, np.array([sk.rest[0]]), {})[0]
    state = before.copy()
    idx = sk.index("Foot.R")
    pivot = sk.rest[idx]
    v = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0]]) * 0.03
    mesh = dict(
        vertices=pivot + v,
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        normals=np.tile(unit(np.array([-1.0, 0, 1])), (4, 1)),
        joints=np.full((4, 4), idx),
        weights=np.tile([LEVELS, 0, 0, 0], (4, 1)),
    )
    mesh.update(jacobian.bake(mesh))
    draw = foreshorten.apply(sk, before, {"Foot.R": 2.9}, np.eye(4))
    p, n = jacobian.deform(mesh, draw)
    assert np.allclose(p, pivot + v * [2.9, 2.9, 1])
    assert np.allclose(n, unit(np.array([-1 / 2.9, 0, 1])))
    assert np.isfinite(n).all() and np.allclose(np.linalg.norm(n, axis=1), 1)
    assert np.array_equal(draw[idx], draw[sk.index("Toe.R")])
    assert np.array_equal(draw[sk.index("Shin.R")], before[sk.index("Shin.R")])
    assert np.array_equal(state, before)
    assert np.array_equal(draw, foreshorten.apply(sk, before, {"Foot.R": 2.9}, np.eye(4)))
    with pytest.raises(ValueError):
        foreshorten.apply(sk, before, {"Hips": 2.9}, np.eye(4))
