"""A shoe that is thicker or thinner than the 0.112 m sole profile. Synthetic projections only."""

from fractions import Fraction

import numpy as np
import pytest

from terpsichore.armfit import solve_arms
from terpsichore.bodyfit import solve_body
from terpsichore.camera import Camera
from terpsichore.capture import capture, feet
from terpsichore.generation import generate
from terpsichore.jobs import Job, read
from terpsichore.motion import SIDES
from terpsichore.priors import prepare
from terpsichore.skeleton import Body


@pytest.mark.parametrize("height", [0.09, 0.14])
def test_solve_puts_the_specified_ankle_height_on_the_floor(height):
    body = Body(ankle_height=height)
    dancer = generate(body, Fraction(24), beats=2)
    camera = Camera(390.0, 0.85, 319.0, 179.5, 2.0, (360, 640))
    xy = camera.landmarks(dancer)
    n = dancer.count
    marks = dict(xy=xy, full=np.zeros((1, n, 133, 4)), quality=np.ones((n, 17)))

    def reconstruct(assumed):
        config = prepare(xy, assumed, camera, dancer.fps, {})
        fit, _ = solve_body(xy, assumed, camera, config)
        arms, _ = solve_arms(xy, fit, assumed, camera, config)
        return capture(fit, arms, marks, {}, assumed, dancer.fps, camera)

    right, wrong = reconstruct(body), reconstruct(Body())
    ankles = np.stack([right.point(f"Foot.{s}")[:, 2] for s in SIDES], axis=1)
    planted = right.support > 0
    assert planted.any()
    assert np.allclose(ankles[planted], height, atol=0.0006)
    assert np.allclose(right.data["height"], height, atol=1e-9)
    # The picture does not reveal the sole: the assumed height is taken as given.
    planted = wrong.support > 0
    ankles = np.stack([wrong.point(f"Foot.{s}")[:, 2] for s in SIDES], axis=1)
    assert np.allclose(ankles[planted], 0.112, atol=0.0006)


def test_the_sole_only_gets_thicker_and_old_values_are_untouched():
    markers = np.column_stack((np.zeros((9, 2)), np.linspace(0.1, 0.3, 9)))
    angles = np.column_stack((np.zeros(9), np.linspace(-0.4, 0.9, 9)))
    stamps = np.zeros(9, int)
    old = feet(angles, markers, stamps)
    assert all(np.array_equal(a, b) for a, b in zip(old, feet(angles, markers, stamps, Body().rise), strict=True))
    raised = feet(angles, markers + [0, 0, 0.02], stamps, 0.02)
    for a, b in zip(old[1:3], raised[1:3], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)
    flat = np.argmin(abs(angles[:, 1]))
    assert 0 < raised[3][flat] - old[3][flat] <= 0.0200001


@pytest.mark.parametrize(("height", "ok"), [(0.13, True), (0.06, False), (0.2, False)])
def test_range_is_checked_before_any_computation(fitted, height, ok):
    import json

    spec = read(fitted)
    spec["body"] = {"ankle_height": height}
    fitted.write_text(json.dumps(spec), encoding="utf8")
    if ok:
        assert Job(fitted).body.ankle_height == height
    else:
        with pytest.raises(ValueError, match="ankle_height of a fitted body"):
            Job(fitted)
