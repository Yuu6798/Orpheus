"""Closed seams, causal forces and the two calibrated 240 Hz profiles."""

import numpy as np
import pytest

from daedalus.physics import controlled as run
from daedalus.physics.avoidance import advance, minimum_action


def serial(drive, start, control, profile):
    """Independent recurrence, including the final step."""
    x, v = np.split(start.copy(), 2)
    if profile == "sway":
        w = 2 * np.pi * np.linspace(2.8, 1.15, 8)
        k, damping, back = w**2 * np.linspace(0.75, 0.14, 8), 0.44 * w, 0.35
    else:
        w = 2 * np.pi * np.linspace(3.4, 1.8, 8)
        k, damping, back = w**2, 0.36 * w, 0.2
    rows = [start]
    for root, acceleration in zip(drive, control, strict=True):
        a = (np.r_[root, x[:-1]] - x) * k - damping * v + acceleration
        a[:-1] += back * k[1:] * np.diff(x)
        if profile == "sway":
            v += (a - 1.8 * v * abs(v)) / 240
        else:
            v += a / 240
            v /= 1 + 0.6 * abs(v) / 240
        x += v / 240
        rows.append(np.r_[x, v])
    return np.array(rows)


@pytest.mark.parametrize("periodic", [False, True])
def test_sustained_pressure_on_a_moving_wall_does_not_exhaust_the_local_contacts(periodic):
    # With a dense cluster of peaks the second window used to leave over
    # 14 mm of penetration, and periodic stitching never converged.
    n = 14 * 240
    k = np.arange(n + 1)
    drive = 0.061 * (np.cos(k[:-1] * np.pi * 4 / n) + 0.35 * np.sin(1.2 + k[:-1] * np.pi * 6 / n))
    wall = -0.03 + 0.015 * np.sin(2 * np.pi * k / n)
    wall[-1] = wall[0]
    result = run.controlled(drive, lower=wall, margin=0.002, links=(4, 5, 6, 7), periodic=periodic)
    replay = serial(drive, result.state[0] if periodic else np.zeros(16), result.acceleration, "whip")
    assert result.penetration_mm <= 0.5
    assert (wall[:, None] - replay[:, 4:8]).max() <= 0.0005
    np.testing.assert_allclose(np.vstack([result.state, result.terminal]), replay, atol=1e-8, rtol=0)
    if periodic:
        np.testing.assert_allclose(replay[-1], replay[0], atol=1e-8, rtol=0)


@pytest.mark.parametrize("profile", ["whip", "sway"])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("n", [390, 961])
def test_nonlinear_seams_and_final_tick_match_forward_replay(profile, periodic, n):
    time = 2 * np.pi * np.arange(n) / n
    drive = 0.02 * np.sin(3 * time) + 0.014 * np.cos(time)
    result = run.controlled(drive, profile=profile, lower=np.zeros(n + 1), margin=0, links=(), periodic=periodic)
    start = result.state[0] if periodic else np.zeros(16)
    expected = serial(drive, start, np.zeros((n, 8)), profile)
    np.testing.assert_allclose(result.state, expected[:-1], atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.terminal, expected[-1], atol=1e-8, rtol=0)
    assert result.position_jump_mm < 1e-6 and result.velocity_jump_mm_s < 1e-6
    if periodic:
        np.testing.assert_allclose(result.terminal, result.state[0], atol=1e-10, rtol=0)


@pytest.mark.parametrize("profile", ["whip", "sway"])
def test_frozen_acceleration_tangents_for_short_and_full_segments(profile):
    start = np.linspace(-0.01, 0.015, 16)
    direction = np.cos(np.arange(16))
    paths, expected = [], []
    for n in (480, 37):
        drive = 0.012 * np.cos(np.arange(n) / 23)
        control = np.cos(np.arange(8 * n).reshape(-1, 8) / 37)

        def path(eps, u=drive, a=control):
            return advance(profile, u, start + eps * direction, a)

        paths.append(path(0))
        expected.append((path(1e-7)[-1] - path(-1e-7)[-1]) / 2e-7)
    np.testing.assert_allclose(run._jacobians(profile, paths) @ direction, expected, atol=3e-7)


def test_fixed_start_free_end_skip_both_exterior_derivatives(monkeypatch):
    original = run._jacobians
    lengths = []

    def watch(profile, paths):
        lengths.append(len(paths))
        return original(profile, paths)

    monkeypatch.setattr(run, "_jacobians", watch)
    run.controlled(np.full(961, 0.015), links=(), lower=np.zeros(962), margin=0)
    assert lengths[0] == 1 and max(lengths) == 1


@pytest.mark.parametrize("profile", ["whip", "sway"])
def test_moving_wall_forces_only_distal_links_and_checks_last_knot(profile):
    n = 1003
    k = np.arange(n + 1)
    lower = -0.012 + 0.022 * np.exp(-(((k - 480) / 90) ** 2)) + 0.019 * np.exp(-(((k - n) / 35) ** 2))
    drive = np.zeros(n)
    result = run.controlled(drive, profile=profile, links=(5, 7), lower=lower, margin=0.002)
    actual = serial(drive, np.zeros(16), result.acceleration, profile)
    np.testing.assert_allclose(np.vstack([result.state, result.terminal]), actual, atol=1e-8, rtol=0)
    assert np.any(result.acceleration[:480, 7] != 0)
    assert not result.acceleration[:, [0, 1, 2, 3, 4, 6]].any()
    assert result.penetration_mm == pytest.approx(
        max(0, float((lower[:, None] - actual[:, [5, 7]]).max()) * 1000), abs=1e-6
    )
    assert result.penetration_mm <= 0.5


def test_dual_multiplier_is_nonnegative_but_action_can_have_both_signs():
    g = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 1.0, 0.0]])
    force = minimum_action(g, np.array([1.0, 2.0, -4.0]))
    np.testing.assert_allclose(force, [1, -2, 0], atol=1e-6)


@pytest.mark.parametrize(
    "changes",
    [
        dict(links=(0, 0)),
        dict(links=(-1,)),
        dict(links=(8,)),
        dict(margin=-1.0),
        dict(margin=float("nan")),
        dict(links=(False,)),
        dict(lower=[-1.0, -1.0]),
        dict(lower=[-1.0, 0.0, float("inf")]),
        dict(profile="arbitrary"),
        dict(lower=[-1.0, 0.0, 1.0], periodic=True),
    ],
)
def test_reject_ambiguous_or_invalid_contact_settings(changes):
    params = dict(links=(7,), margin=0.002, lower=np.zeros(3))
    with pytest.raises(ValueError):
        run.controlled(np.zeros(2), **(params | changes))
