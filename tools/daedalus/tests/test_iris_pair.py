"""Frame-local occlusion can be measured separately for each visible iris."""

import numpy as np
import pytest

from daedalus.recast.probes import BoundPart, IrisPair
from daedalus.rig.skinning import LEVELS


def rig():
    names = ["a", "b", "skin", "lock", "trim"]

    def rectangle(x0, x1, z):
        return [[x0, 0, z], [x1, 0, z], [x0, 2, z], [x1, 2, z]]

    mesh = {
        "vertices": np.array(
            rectangle(0, 2, 4)
            + rectangle(2, 4, 4)
            + rectangle(0, 4, 6)
            + rectangle(0, 1.5, 2)
            + rectangle(0.5, 2.5, 3),
            float,
        ),
        "part_names": np.array(names),
        "part": np.repeat(np.arange(5), 4),
        "faces": np.vstack([np.array([[0, 1, 2], [1, 2, 3]]) + 4 * i for i in range(5)]),
        "joints": np.array([[0]] * 12 + [[1]] * 4 + [[2]] * 4),
        "weights": np.full((20, 1), LEVELS),
    }
    return [BoundPart(mesh, (name,)) for name in names]


def posed():
    tape = np.tile(np.eye(4), (3, 3, 1, 1))
    tape[1, 1:, 0, 3] = 2
    tape[2, 1:, 0, 3] = 5
    return tape


def projected(p):
    # Projection in this fixture is orthographic with positive camera depth.
    return p


def test_occluders_are_a_union_and_eyes_are_counted_individually():
    a, b, skin, lock, trim = rig()
    eyes = IrisPair(a, b, skin, {"hair": lock, "cloth": trim}, projected, size=(4, 2), samples=2)
    assert eyes.names == (
        "iris_left",
        "iris_left_hair",
        "iris_left_cloth",
        "iris_right",
        "iris_right_hair",
        "iris_right_cloth",
    )
    assert eyes.active.tolist() == [0, 1, 2]
    frames = posed()
    visible, covered = eyes.at(frames[0])
    assert visible == {"iris_left": 16, "iris_right": 16}
    assert covered == dict(
        iris_left=16, iris_left_hair=12, iris_left_cloth=12, iris_right=4, iris_right_hair=0, iris_right_cloth=4
    )
    results = eyes(frames)
    np.testing.assert_array_equal(results["iris_left"], [16, 0, 0])
    np.testing.assert_array_equal(results["iris_right"], [4, 16, 0])
    for key, series in eyes(frames[::-1]).items():
        np.testing.assert_array_equal(series, results[key][::-1])


def test_zero_samples_on_an_eye_must_not_be_reported_as_clear():
    a, b, skin, lock, _ = rig()
    eyes = IrisPair(a, b, skin, {"hair": lock}, projected, size=(4, 2), samples=2, follow=True)
    frames = posed()
    frames[1, 0, 0, 3] = -2
    visible, _ = eyes.at(frames[1])
    assert visible == {"iris_left": 0, "iris_right": 16}
    with pytest.raises(ValueError, match="unobservable"):
        eyes(frames)
    assert eyes(frames[[0, 2]])["iris_left"].tolist() == [12, 0]


def test_pair_does_not_count_the_far_eye_or_unclipped_triangles():
    a, b, skin, lock, _ = rig()
    b.vertices[:, 0] -= 1
    b.vertices[:, 2] += 1
    eyes = IrisPair(a, b, skin, {"hair": lock}, projected, size=(4, 2), samples=2)
    assert eyes.at(posed()[0])[0] == {"iris_left": 16, "iris_right": 8}
    frame = posed()[0]
    frame[1, 2, 3] = -3
    with pytest.raises(ValueError, match="clip"):
        eyes.at(frame)
    with pytest.raises(ValueError):
        IrisPair(a, b, skin, {}, projected, size=(4, 2))
    with pytest.raises(ValueError):
        IrisPair(a, b, skin, {"": lock}, projected, size=(4, 2))
    with pytest.raises(ValueError):
        IrisPair(a, b, skin, {"hair": lock}, lambda p: p[:, :2], size=(4, 2)).at(frame)
