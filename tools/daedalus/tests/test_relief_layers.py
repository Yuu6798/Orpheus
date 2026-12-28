import numpy as np
import pytest

from daedalus.coords import Coords
from daedalus.render import closeup_layers, render


def test_separate_occluded_plates_and_metric_depth():
    coords = Coords(0.005, 40)
    vertices = coords.points([[-7, 1, 6], [9, 1, 8], [0, 1, 30], [-7, 4, 6], [9, 4, 8], [0, 4, 30]])
    mesh = dict(
        vertices=vertices,
        faces=np.arange(6).reshape(2, 3),
        uv=np.zeros((6, 2)),
        ao=np.ones(6),
        part=np.repeat([0, 1], 3),
        part_names=np.array(["hidden", "front"]),
    )
    paint = np.array([[[121, 40, 32, 255]]], np.uint8)
    ids = np.empty((40, 40), int)
    whole = render(mesh, paint, coords, "front", [40, 40], [20, 0], which=ids)
    assert ids[14, 21] == 1
    layers, z = closeup_layers(mesh, paint, coords, [40, 40], [20, 0], 1, [["hidden"], ["front"]])
    assert all(whole.tobytes() == plate.tobytes() for plate in layers)
    assert z.shape == (2, 40, 40) and np.allclose(z[0], 0.005) and np.allclose(z[1], 0.02)
    with pytest.raises(ValueError):
        closeup_layers(mesh, paint, coords, [40, 40], [20, 0], 1, [["absent"]])
