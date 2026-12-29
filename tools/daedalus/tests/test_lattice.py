"""Raw posed contact checks, including interior witnesses and sparse offsets."""

import numpy as np
import pytest

from daedalus.recast.lattice import Lattice


def layered():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * 0.02 - 0.01
    box = np.vstack([np.column_stack((square, [z] * 4)) for z in [-0.01, 0.01]])
    shell = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i + 1) % 4
        shell.extend([[i, j, 4 + j], [i, 4 + j, 4 + i]])
    flap = np.array([[-0.006, -0.006, 0.02], [0.006, -0.006, 0.02], [0.0, 0.006, 0.02]])
    return dict(
        part_names=np.array(["wall", "fabric"]),
        part=np.repeat([0, 1], [8, 3]),
        vertices=np.vstack([box, flap]),
        faces=np.array([*shell, [8, 9, 10]]),
        joints=np.zeros((11, 1), int),
        weights=np.full((11, 1), 4095),
    )


def test_lattice_includes_face_interior_after_skinning():
    mesh = layered()
    pair = Lattice(mesh, ["fabric"], ["wall"])
    pose = np.eye(4)[None]
    outside = pair.sample(pose, spacing=0.004)
    assert outside.samples == 16 and outside.refined == 0 and outside.raw_mm == 0
    moved = np.tile([0.0, 0.0, -0.02], (3, 1))
    result = pair.sample(pose, offsets=([10, 8, 9], moved), spacing=0.004)
    assert result.samples == 16 and result.refined > 16 and result.refined_faces == 1
    assert result.raw_mm == pytest.approx(10.0) and result.longest_m <= 0.004
    # Moving the obstacle together with the fabric preserves the gap.
    clear = pair.sample(pose, offsets=(np.arange(11), np.tile(moved[0], (11, 1))))
    assert not clear.raw_mm
    assert pair.sample(pose, spacing=0.004) == outside
    np.testing.assert_array_equal(mesh["vertices"][8:, 2], np.full(3, 0.02))


def test_lattice_validates_resolution_and_binding():
    data = layered()
    pose = np.eye(4)[None]
    with pytest.raises(ValueError):
        Lattice(data, ["wall"], ["wall"])
    pair = Lattice(data, ["fabric"], ["wall"])
    for options in (
        dict(spacing=0.0008),
        dict(refine=0.0),
        dict(trigger_mm=np.nan),
        dict(spacing=1e-14, refine=1e-15),
        dict(offsets=([11], np.zeros((1, 3)))),
        dict(offsets=([9, 9], np.zeros((2, 3)))),
    ):
        with pytest.raises(ValueError):
            pair.sample(pose, **options)
