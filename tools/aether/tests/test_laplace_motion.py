"""Adversarial inputs for opt-in motion, shadow checks and transport. All coordinates are synthetic."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")
from aether.laplace import figure, light, place, sweep, transport


def test_motion_options_default_off_and_reject_invalid_settings():
    defaults = place.settled(place.PREDICT, {}, "predict")
    assert defaults["transport"] == defaults["capsules"] == []
    assert place.settled(place.FILM, {}, "film")["joint_pivots"] is False
    with pytest.raises(ValueError):
        place.settled(place.FILM, dict(joint_pivots=1), "film")
    for bad in [dict(sweep_step=v) for v in (0, 5, True, 1.5)] + [dict(capsules=None), dict(transport={})]:
        with pytest.raises(ValueError):
            place.settled(place.PREDICT, bad, "predict")
    f = SimpleNamespace(bone_names=("hand", "elbow", "elbow"))
    for end, radius in (("unknown", 0.1), ("elbow", 0.1), ("hand", -0.1), ("hand", float("nan"))):
        with pytest.raises(ValueError):
            sweep.Sweeps(f, [dict(start="hand", end=end, radius_m=radius)], 4)


def test_a_half_turn_keeps_the_joint_and_length_even_at_a_cut():
    p = np.array([[2.0, 1.0, 0.0]])
    track = np.tile(np.eye(3, 4), (3, 1, 1, 1))
    track[1, 0, :, :3] = np.diag([-1.0, -1.0, 1.0])
    track[1, 0, :, 3] = [6, 2, 0]
    track[2, 0, :, 3] = 200
    for t in (-0.75, 0.0, 0.5, 1.0, 1.5, 2.0):
        m = figure.joint_pose(track, p, t, (0, 1))[0]
        r = m[:, :3]
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)
        np.testing.assert_allclose(r @ p[0] + m[:, 3], [2 + 2 * np.clip(t, -0.5, 1.5), 1, 0], atol=1e-12)
        if t == 0.5:
            assert abs(r[1, 0]) == pytest.approx(1.0)
    np.testing.assert_array_equal(figure.joint_pose(track, p, 1.5, (1, 1)), track[1])
    np.testing.assert_array_equal(figure.joint_pose(track, p, 1), track[1])


@pytest.mark.parametrize("sx", [-1, 0.5, 1.2])
def test_affine_pose_cannot_silently_lose_its_scale_or_reflection(sx):
    poses = np.eye(4)[None, None]
    poses[0, 0, 0, 0] = sx
    with pytest.raises(ValueError, match="rigid"):
        figure._joints(dict(rest=[[0, 0, 0]]), poses, True)
    with pytest.raises(ValueError, match="skeleton.rest"):
        figure._joints({}, poses, False)


def test_capsules_pass_over_receivers_only_in_the_middle():
    # One thin caster sweeps right, the other left below it. Keep their boxes separate.
    p = np.array([[0, 1, 2], [0, -1, 2], [0, 0, 2], [0, 1, -2], [0, 1, 2]], float)
    ends = np.zeros((9, 2, 2, 3))
    ends[:, 0, :, 0] = np.linspace(-2, 2, 9)[:, None]
    ends[:, 1, :, 0] = -ends[:, 0, :, 0]
    ends[:, 0, :, 1], ends[:, 1, :, 1] = [1, 1.1], [-1, -1.1]
    groups = np.array([1, 1, 1, 1, 0])
    radii = np.array([0.02, 0.03])

    def active(section, frame):
        mask = np.zeros(len(p), np.uint8)
        sweep.mark(
            p, groups, 1, np.eye(3), *sweep.bounds(ends[section], radii), ends[frame], radii, 0.01, 0.01, mask
        )
        return mask.tolist()

    assert not any(active([0], 0) + active([8], 8) + active(slice(0, 5), 2))
    assert active(slice(0, 5), 4) == active(slice(4, 9), 4) == [1, 1, 0, 0, 0]


def test_no_capsule_sample_is_culled_with_moving_light_and_receiver():
    rng = np.random.default_rng(31)
    ends = rng.normal(size=(5, 3, 2, 3))
    radii = np.array([0.02, 0.07, 0.12])
    ways = rng.normal(size=(5, 3))
    axes = np.array([light.axes_of(w / np.linalg.norm(w)) for w in ways])
    boxes = sweep.bounds(np.einsum("tij,tcqj->tcqi", axes, ends), radii)
    for i, m in enumerate(axes):
        u = rng.uniform(0, 1, (32, 3, 1))
        line = (1 - u) * ends[i, :, 0] + u * ends[i, :, 1]
        line += (radii + 0.0039)[:, None] * m[0] + 3 * m[2]
        points = line.reshape(-1, 3)
        mask = np.zeros(len(points), np.uint8)
        sweep.mark(points, np.zeros(len(points)), light.GROUPS, m, *boxes, ends[i] @ m.T, radii, 0.004, 0.004, mask)
        assert mask.all()


def test_transport_preserves_mass_endpoints_flat_light_and_empty_layers():
    a = np.array([1.0, 0, 0, 0, 0])
    b = np.array([0.0, 0, 0, 0, 0.5])
    for t in np.linspace(0, 1, 13):
        moved = transport.transport(a, b, t)
        assert moved.min() >= 0
        assert moved.sum() == pytest.approx(1 - t / 2)
        np.testing.assert_array_equal(transport.transport(a, a, t), a)
        np.testing.assert_allclose(transport.transport(a * 0, b, t), t * b)
        flat = np.full(256, 150.0)
        np.testing.assert_array_equal(transport.transport(flat, flat, t), flat)
    np.testing.assert_array_equal(transport.transport(a, b, 0), a)
    np.testing.assert_array_equal(transport.transport(a, b, 1), b)
    with pytest.raises(ValueError):
        transport.transport(a, -b, 0.5)


def test_transport_moves_light_over_stripes_without_moving_the_pigment():
    x = np.linspace(0, 1, 256)
    pigment = 0.35 + 0.55 * (0.5 + 0.5 * np.tanh(16 * np.sin(38 * x)))
    times = np.linspace(0.0, 1.0, 9)
    irradiance = np.array(
        [
            0.55
            + 0.55 * np.exp(-(((x - (0.28 + 0.26 * t)) / 0.035) ** 2))
            - 0.32 * (0.5 + 0.5 * np.tanh((x - (0.60 + 0.18 * t)) / 0.015))
            for t in times
        ]
    )
    start, end = irradiance[[0, -1]]
    moved = np.array([transport.separated(start, end, t, 0.55) for t in times])
    linear = np.array([(1 - t) * start + t * end for t in times])

    def error(signal):
        return np.abs((signal - irradiance)[1:-1] * pigment * 255).mean()

    assert error(moved) < 0.05
    assert error(linear) > 10


def test_transport_uses_only_unbroken_strips_with_common_measurements():
    v = np.arange(7)
    where = np.full((5, len(v)), -1)
    where[0], where[4] = v, v + len(v)
    known = np.zeros((2 * len(v), light.ROUND))
    known[[1, 12], light.DARK] = 1
    known[[1, 12], light.FADE] = 0.4
    known[[1, 12], light.REAR] = 0.8
    out = np.full((len(v), light.WIDTH), 0.25)
    rows = [("shadow", v, 0), ("rim", v, 0)]
    assert transport.apply(rows, where, known, 2, out) == 2
    assert out[3, light.DARK] > 0.99 and out[3, light.REAR] > 0.79
    assert np.all(out[:, light.FADE] <= out[:, light.DARK])
    assert (out[:, light.ROUND :] == 0.25).all()
    for time in (1, 2, 3):
        mixed = where.copy()
        mixed[time, 0] = 0
        saved = out.copy()
        assert transport.apply(rows, mixed, known, 2, out) == 0
        np.testing.assert_array_equal(out, saved)


def test_strips_cannot_jump_between_materials_or_over_missing_edges():
    f = SimpleNamespace(
        rest=np.zeros((6, 3)),
        faces=[[0, 1, 2], [1, 2, 3], [3, 4, 5]],
        part=np.array([0, 0, 0, 0, 1, 1]),
        group=np.array([1, 1, 1, 1, -1, -1]),
    )
    valid = dict(layer="shadow", vertices=[0, 1, 3])
    assert len(transport.strips(f, [valid])) == 1
    for row in ([0, 1, 1], [0, 3], [3, 4], [4, 5], [True, 2], [0, 6], [0]):
        with pytest.raises(ValueError):
            transport.strips(f, [dict(valid, vertices=row)])
    with pytest.raises(ValueError):
        transport.strips(f, [valid, valid])
    with pytest.raises(ValueError):
        transport.strips(f, [dict(valid, layer="rgb")])


@pytest.mark.parametrize("step", [1, 2, 4])
def test_matching_dark_ends_do_not_leave_a_shadow_in_a_sunny_interval(step):
    # A single tracked sphere goes out of view and returns. The two lit samples
    # just inside the interval must anchor the light between them.
    bones = np.tile(np.eye(3, 4), (9, 1, 1, 1))
    bones[1:-1, 0, 0, 3] = 4
    f = SimpleNamespace(
        bone_names=("caster",),
        pivots=np.array([[0.0, 0.0, 1.0]]),
        bones=bones,
        rest=np.zeros((1, 3)),
        group=np.array([0]),
        body=1.0,
    )
    lamps = SimpleNamespace(
        used=[True] * 5,
        sides=[1024] * 5,
        lights=np.zeros((5, 14)),
        rear=0.01,
    )
    lamps.lights[:, 9] = 1.0
    sitter = SimpleNamespace(f=f, fine=lamps, middle=f.rest)
    ways = np.tile([0.0, 0.0, 1.0], (5, 1))
    motion = sweep.Sweeps(f, [dict(start="caster", end="caster", radius_m=0.05)], step)
    guards = motion.guards(sitter, lambda k: None, lambda k: SimpleNamespace(ways=ways), 0, 8)
    assert guards.ravel().tolist() == [1, 1, 0, 0, 0, 0, 0, 1, 1]


def test_a_transported_highlight_does_not_split_into_two():
    x = np.linspace(0.0, 1.0, 256)
    t = np.linspace(0.0, 1.0, 9)[:, None]
    highlight = 155.0 / 255.0 * np.exp(-(((x - (0.32 + 0.24 * t)) / 0.028) ** 2))
    start, end = highlight[[0, -1]]
    moved = np.array([transport.transport(start, end, u) for u in t.ravel()])
    assert 255 * np.abs(moved - highlight)[1:-1].mean() < 0.04
    assert moved[4].max() > 0.98 * highlight[4].max()
    assert ((start + end) / 2).max() < 0.51 * highlight[4].max()
