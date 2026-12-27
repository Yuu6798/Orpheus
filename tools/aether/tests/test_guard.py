"""Local control of foreground bokeh in the unified scene."""

from dataclasses import replace

import numpy as np
import pytest

from aether import cli, contract
from aether.bake import sample
from aether.deform import deform, illuminate, motion
from aether.fields import field
from aether.raster import Gaussians, MoteGuard, cameras, rasterize


def _layer(z, rgb, opacity=1, guard=None):
    return Gaussians(
        np.array([[0, 0, -z]]),
        np.eye(3)[None] * 0.16,
        np.array([rgb], float),
        np.array([opacity], float),
        (guard,) if guard else (),
    )


def _camera(character):
    shot = cameras(character.parent / "cameras.json")[0]
    return replace(shot, size=(25, 17), position=np.zeros(3), principal=np.array([12.5, 8.5]), focal=50)


def test_mask_has_a_soft_edge_and_does_not_dim_background_or_other_fields(character):
    c = _camera(character)
    guard = MoteGuard(0, 1, c.principal, 2, 3, 4, 0.2, 1)
    rear = _layer(4, [0, 0, 4], 0.25, guard)
    mist = _layer(0.8, [0, 1, 0], 0.25)
    mote = _layer(1, [2, 0, 0], 0.4, guard)
    # The range must travel with the source samples through both joins and depth sorting.
    scene = Gaussians.join(rear, Gaussians.join(mote, mist))
    assert [(g.start, g.stop) for g in scene.guards] == [(0, 1), (1, 2)]
    protected, depth = rasterize(scene, c, depth_range_m=(0, 5))
    plain, original_depth = rasterize(replace(scene, guards=()), c, depth_range_m=(0, 5))
    no_mote, no_depth = rasterize(Gaussians.join(mist, replace(rear, guards=())), c, depth_range_m=(0, 5))
    y, x = np.indices(depth.shape)
    distance = np.hypot(x - 12, y - 8)
    np.testing.assert_array_equal(protected[distance <= 3], no_mote[distance <= 3])
    np.testing.assert_array_equal(depth[distance <= 3], no_depth[distance <= 3])
    np.testing.assert_array_equal(protected[distance >= 7], plain[distance >= 7])
    np.testing.assert_array_equal(depth[distance >= 7], original_depth[distance >= 7])
    assert depth[8, 12] == 0 and original_depth[8, 12] > 0
    assert protected[8, 17, 0] == pytest.approx(plain[8, 17, 0] / 2, abs=1)
    assert protected[8, 12].tolist() == [0, 64, 191]


def test_mask_tracks_deformed_part_without_feather_bias_and_scales_with_resolution(character):
    design = contract.Design.load(character, "render")
    s = sample(design)
    shot = cameras(character.parent / "cameras.json")[0]
    config = dict(
        kind="bokeh_motes", count=5, face_guard=dict(part="strand", radius_m=0.01, offset_m=[0, 0.001, 0])
    )
    pos = s["mu"].copy()
    pos[s["feather"] > 0] += 20
    original = field(config, shot, [shot], static=s, positions=pos)
    moved = field(config, shot, [shot], static=s, positions=pos + [0.005, 0, 0])
    np.testing.assert_allclose(original.guards[0].center, [12, 11.4])
    np.testing.assert_allclose(moved.guards[0].center, [15, 11.4])
    assert original.guards[0].radius_px == pytest.approx(6)
    wide = replace(shot, size=(48, 48), focal=shot.focal * 2, principal=shot.principal * 2)
    scaled = field(config, wide, [wide], static=s, positions=pos)
    np.testing.assert_allclose(scaled.guards[0].center, 2 * original.guards[0].center)
    assert scaled.guards[0].radius_px == pytest.approx(12)
    behind = field(config, shot, [shot], static=s, positions=pos + [0, 0, 1])
    assert not behind.guards
    for key in ("mu", "cov", "rgb", "opacity"):
        np.testing.assert_array_equal(getattr(original, key), getattr(moved, key))


def test_depth_falloff_strength_and_off_axis_wings(character):
    c = _camera(character)
    g = MoteGuard(0, 1, c.principal, 2, 2, 1, 0.5, 0.6)
    for z, gain in ((1.5, 0.4), (1.75, 0.7), (2, 1), (2.25, 1)):
        mote = _layer(z, [1, 0, 0], guard=g)
        # The projected centre is beyond the image. Protect the pixel covered by the wing.
        mote.mu[0, 0] = 0.3 * z
        plain, _ = rasterize(replace(mote, guards=()), c)
        pic, _ = rasterize(mote, c)
        assert plain[8, 12, 0] > 0
        assert pic[8, 12, 0] == pytest.approx(plain[8, 12, 0] * gain, abs=1)
        np.testing.assert_array_equal(pic[8, 24], plain[8, 24])


@pytest.mark.parametrize(
    "patch",
    [
        {"part": "typo"},
        {"part": None},
        {"radius_m": 0},
        {"fade_m": -1},
        {"strength": True},
        {"strength": 1.01},
        {"offset_m": [1, 2]},
        {"other": 0},
    ],
)
def test_invalid_face_guards_fail_before_publish(character, tmp_path, patch):
    spec = contract.read(character)
    guard = dict(part="strand", radius_m=0.01) | patch
    contract.write(character, dict(spec, fields=[dict(kind="bokeh_motes", face_guard=guard)]))
    assert cli.main(["render", str(character), str(tmp_path / "bad")]) == 2
    assert not (tmp_path / "bad").exists()


def test_face_guard_belongs_to_motes_and_replays_with_lens(character, tmp_path):
    guard = dict(part="strand", radius_m=0.01, fade_m=0.004)
    shots = cameras(character.parent / "cameras.json")
    with pytest.raises(ValueError, match="only valid"):
        field(dict(kind="mist_volume", face_guard=guard), shots[0], shots)
    spec = contract.read(character)
    spec["lens"] = dict(aperture_f=2, near_clip_m=0.01, near_fade_m=0.01)
    spec["character_light"] = dict(rim_gain=0.9, forward_gain=0.6, highlight_knee=0.8)
    spec["fields"] = [dict(kind="bokeh_motes", color=[7, 4, 1], radius_m=0.02, height_m=0.03, face_guard=guard)]
    contract.write(character, spec)
    ref = tmp_path / "take-one"
    assert cli.main(["render", str(character), str(ref)]) == 0
    assert cli.main(["replay", str(character), str(ref), str(tmp_path / "again")]) == 0
    assert contract.read(ref / "render.json")["accepted"] is False


def test_character_shoulder_keeps_hue_and_never_changes_opacity_or_the_bake(character):
    design = contract.Design.load(character, "render")
    data = sample(design)
    data["rgb"][0] = 0
    saved = data["rgb"].copy()
    surface = deform(data, *motion(design, data).at(1))
    shot = cameras(character.parent / "cameras.json")[0]
    light = dict(
        light_tint=dict(light=[1, 1, 1], shadow=[1, 1, 1]),
        backlight_direction=[0, 0, -1],
        backlight_rgb=[4, 2, 1],
    )
    original = illuminate(data, surface, shot, light)
    explicit = illuminate(data, surface, shot, light, dict(rim_gain=1, forward_gain=1))
    np.testing.assert_array_equal(original.rgb, explicit.rgb)
    unlit = illuminate(data, surface, shot, light, dict(rim_gain=0, forward_gain=0))
    np.testing.assert_array_equal(unlit.rgb, saved)
    rolled = illuminate(data, surface, shot, light, dict(highlight_knee=0.8))
    peak = original.rgb.max(axis=1)
    assert peak.max() > 1 and peak.min() < 0.8 and rolled.rgb.max() < 1
    np.testing.assert_array_equal(original.rgb[peak <= 0.8], rolled.rgb[peak <= 0.8])
    high = peak > 0.8
    expected = 0.8 + 0.2 * (peak[high] - 0.8) / (peak[high] - 0.6)
    np.testing.assert_allclose(rolled.rgb[high], original.rgb[high] * (expected / peak[high])[:, None])
    np.testing.assert_array_equal(original.opacity, rolled.opacity)
    np.testing.assert_array_equal(data["rgb"], saved)


@pytest.mark.parametrize(
    "settings",
    [
        {"rim_gain": -1},
        {"forward_gain": False},
        {"forward_gain": float("inf")},
        {"highlight_knee": -0.5},
        {"highlight_knee": 1},
        {"wrong": 1},
    ],
)
def test_invalid_character_lighting(settings):
    with pytest.raises(ValueError, match="character_light"):
        contract.validate(dict(schema_version=contract.SPEC, character_light=settings))
