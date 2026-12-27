"""Artist controls, shutter sampling and near-plane accounting."""

from dataclasses import replace

import numpy as np
import pytest

from aether import contract, raster
from aether.bake import sample
from aether.deform import apply_motion_blur, deform, illuminate, motion, positions_only
from aether.fields import field, halton
from aether.raster import Camera, Gaussians, cameras, project_with_stats, rasterize
from aether.shutter import exposure, stage_cloud
from aether.stage_io import StageSource


def _cam(size=(64, 48)):
    return Camera(
        1,
        size,
        30.0,
        np.zeros(3),
        np.diag([1.0, -1.0, -1.0]),
        80.0,
        np.array(size) * 0.5,
        3.0,
        np.array([0.0, 0.0, -3.0]),
        45.0,
    )


def test_indoor_near_plane_side_splats_do_not_blackout_screen():
    """Indoor 3DGS wall/floor splats crossing z=0 outside FOV must be culled, not explode across the frame."""
    c = _cam()
    # One bright target at center (z=3m), plus 4 huge-risk splats right next to camera plane (z=0.0001..0.05m, |x|=2.5m)
    mu = np.array(
        [
            [0.0, 0.0, -3.0],
            [-2.4, 1.4, -0.0001],
            [2.8, -1.2, -0.001],
            [-3.0, 0.0, -0.04],
            [0.0, 0.0, -0.005],  # Inside physical lens near clip (< 0.02m)
        ]
    )
    cov = np.repeat((np.eye(3) * 0.004)[None], len(mu), axis=0)
    rgb = np.array(
        [[0.2, 0.8, 0.9], [0.05, 0.04, 0.03], [0.05, 0.04, 0.03], [0.05, 0.04, 0.03], [0.05, 0.04, 0.03]]
    )
    alpha = np.array([0.99, 0.96, 0.96, 0.96, 0.96])
    g = Gaussians(mu, cov, rgb, alpha)

    lens = {"aperture_f": 2.0, "near_clip_m": 0.02}
    uv, z, _, _, _, stats = project_with_stats(g, c, lens)
    assert len(z) == 1
    assert stats["near_clipped"] == 3
    assert stats["frustum_culled"] == 1
    img, dep = rasterize(g, c, depth_range_m=(0.3, 25.0), lens=lens)
    assert img[24, 32, 2] > 150
    assert dep[24, 32] < 65000
    assert dep[0, 0] == 0


def test_shutter_cannot_bring_back_an_offscreen_splat_crossing_the_eye():
    # A wall near the eye may have a huge projected speed while remaining outside the frustum.
    camera = _cam()
    wall = np.array([[2.0, 1.0, -0.01]])
    cloud = Gaussians(wall, np.eye(3)[None] * 0.0025, np.zeros((1, 3)), np.ones(1))
    lens = {"aperture_f": 2}
    moving = apply_motion_blur(cloud, wall, wall + [0, 0, 0.009], camera, camera, camera, 180, 1, lens=lens)
    for scene in (cloud, moving):
        *_, stats = project_with_stats(scene, camera, lens)
        assert stats["frustum_culled"] == 1
        rgb, depth = rasterize(scene, camera, lens=lens, background_rgb=(1, 1, 1))
        assert np.all(rgb == 255)
        assert not depth.any()


def test_tiling_subdivision_is_bit_identical(monkeypatch):
    c = _cam((40, 32))
    n = 150
    mu = np.column_stack([1.6 * halton(n, 2) - 0.8, 1.2 * halton(n, 3) - 0.6, 3 * halton(n, 5) - 4.5])
    cov = np.repeat((np.eye(3) * 0.003)[None], n, axis=0)
    rgb = 0.1 + 1.4 * halton(n * 3, 7).reshape(n, 3)
    alpha = 0.2 + 0.75 * halton(n, 11)
    g = Gaussians(mu, cov, rgb, alpha)

    full_rgb, full_dep = rasterize(g, c, lens={"aperture_f": 2.0})
    monkeypatch.setattr(raster, "MAX_PAIRS", 16)
    sub_rgb, sub_dep = rasterize(g, c, lens={"aperture_f": 2.0})

    np.testing.assert_array_equal(sub_rgb, full_rgb)
    np.testing.assert_array_equal(sub_dep, full_dep)


def test_analytic_motion_blur_stretches_covariance_along_velocity():
    c0 = _cam()
    c1 = _cam()
    mu0 = np.array([[0.0, 0.0, -3.0], [0.0, 0.0, -3.0]])
    mu1 = np.array([[0.3, 0.0, -3.0], [0.0, 0.0, -3.0]])
    base_cov = np.repeat((np.eye(3) * 0.001)[None], 2, axis=0)
    cloud = Gaussians(mu0, base_cov, np.ones((2, 3)), np.array([0.9, 0.9]))

    blurred = apply_motion_blur(cloud, mu0, mu1, c0, c0, c1, 180.0, 1)
    # 180 deg shutter = 0.5 frame -> d = [0.15, 0, 0] -> var_x += 0.15^2 / 12
    np.testing.assert_allclose(blurred.cov[0, 0, 0], 0.001 + (0.15**2) / 12.0)
    np.testing.assert_allclose(blurred.cov[0, 1, 1], 0.001)
    np.testing.assert_allclose(blurred.cov[1], base_cov[1])

    same = apply_motion_blur(cloud, mu0, mu1, c0, c0, c1, 0.0, 1)
    np.testing.assert_array_equal(same.cov, cloud.cov)


@pytest.mark.parametrize(
    "lens", [{}, {"aperture_f": 1.4}, {"aperture_f": 4.0, "near_clip_m": 0.25, "near_fade_m": 3.0}]
)
def test_shutter_preserves_projected_mass_with_and_without_lens_filter(lens):
    cam = _cam()
    # An off-axis anisotropic splat exercises the cross term in the projected area.
    mu = np.array([[0.3, -0.1, -2.0], [0.0, 0.0, -3.0]])
    cov = np.array([[[0.003, 0.001, 0], [0.001, 0.002, 0], [0, 0, 0.0004]], np.eye(3) * 0.001])
    cloud = Gaussians(mu, cov, np.full((2, 3), 4.0), np.array([0.17, 0.5]))
    end = mu + [[0.25, 0.15, 0.6], [0, 0, 0]]
    moving = apply_motion_blur(cloud, mu, end, cam, cam, cam, 270, 1, lens=lens)
    _, _, before, colors, peaks = raster.project(cloud, cam, lens)
    _, _, after, blurred_colors, blurred_peaks = raster.project(moving, cam, lens)

    def mass(shapes, opacity):
        return opacity * np.sqrt(np.linalg.det(shapes))

    assert blurred_peaks[0] < peaks[0]
    np.testing.assert_allclose(mass(after, blurred_peaks), mass(before, peaks), rtol=1e-12)
    np.testing.assert_array_equal(after[1], before[1])
    np.testing.assert_array_equal(colors, blurred_colors)
    np.testing.assert_array_equal(cloud.opacity, [0.17, 0.5])


@pytest.mark.parametrize("focal,shift", [(140, [0, 0]), (80, [2, -6]), (140, [2, -6])])
def test_shutter_follows_zoom_and_principal_point(focal, shift):
    cam = _cam()
    end = replace(cam, T=2, focal=focal, principal=cam.principal + shift)
    p = np.array([[0.3, 0.15, -3.0]])
    cloud = Gaussians(p, np.eye(3)[None] * 0.001, np.ones((1, 3)), np.array([0.6]))
    moving = apply_motion_blur(cloud, p, p, cam, cam, end, 180, 1)
    uv, _, base, _, _ = raster.project(cloud, cam, {})
    next_uv = raster.project(cloud, end, {})[0]
    center, _, shape, _, _ = raster.project(moving, cam, {})
    delta = (next_uv[0] - uv[0]) * 0.5
    np.testing.assert_array_equal(center, uv)
    np.testing.assert_allclose(shape[0], base[0] + np.outer(delta, delta) / 12, atol=1e-12)


def test_shutter_leaves_compensated_dolly_zoom_stationary_and_avoids_eye_crossing():
    cam = _cam()
    # Double both object distance and focal length; neither projected coordinate moves.
    end = replace(cam, T=2, focal=cam.focal * 2, position=np.array([0.0, 0.0, 3.0]))
    p = np.array([[0.3, 0.1, -3.0], [0.2, 0.0, -2.0], [0.0, 0.0, -1.0]])
    last = p.copy()
    last[1:, 2] = [3, 5]
    cloud = Gaussians(p, np.tile(np.eye(3) * 0.001, (3, 1, 1)), np.ones((3, 3)), np.ones(3))
    with np.errstate(all="raise"):
        moving = apply_motion_blur(cloud, p, last, cam, cam, end, 360, 1)
    np.testing.assert_array_equal(moving.cov, cloud.cov)
    np.testing.assert_array_equal(moving.opacity, cloud.opacity)


def test_ink_lines_and_highlight_rolloff(character, tmp_path):
    table = contract.read(tmp_path / "take/materials.json")
    table["paint"]["ink"] = "#102030"
    contract.write(tmp_path / "take/materials.json", table)
    design = contract.Design.load(character, "render")
    data = sample(design)
    assert "part_ink" in data
    np.testing.assert_allclose(data["part_ink"][0], [16 / 255, 32 / 255, 48 / 255])

    surface = deform(data, *motion(design, data).at(1))
    # Tilt normals to grazing angle so silhouette ink activates on non-feather splats.
    grazing = replace(surface, normal=np.tile([0.995, 0.0, 0.1], (len(surface.mu), 1)))
    grazing = replace(grazing, normal=grazing.normal / np.linalg.norm(grazing.normal, axis=1, keepdims=True))
    cam = cameras(design.files["cameras.json"])[0]
    bright_light = dict(
        light_tint=dict(light=[1.2, 1.2, 1.2], shadow=[1.0, 1.0, 1.0]),
        backlight_direction=[0, 0, -1],
        backlight_rgb=[1.5, 1.5, 1.5],
    )
    plain = illuminate(data, grazing, cam, bright_light)
    inked = illuminate(data, grazing, cam, bright_light, look={"ink_strength": 0.8, "ink_threshold": 0.4})
    non_feather = data["feather"] == 0
    # Grazing non-feather splats darken toward ink colour; feathers remain untouched by ink.
    assert inked.rgb[non_feather].mean() < plain.rgb[non_feather].mean() * 0.7
    np.testing.assert_allclose(inked.rgb[~non_feather], plain.rgb[~non_feather])

    rolled = illuminate(data, grazing, cam, bright_light, look={"highlight_rolloff": 0.8})
    assert rolled.rgb.max() < 1.0 and plain.rgb.max() > 1.0


def test_field_keepout_pushes_particles_outside_safety_sphere(character):
    shots = cameras(character.parent / "cameras.json")
    cfg = dict(
        kind="bokeh_motes",
        count=64,
        radius_m=0.5,
        height_m=0.5,
        keepout_radius_m=0.35,
        keepout_offset_m=[0.0, 0.0, 0.05],
    )
    g = field(cfg, shots[0], shots)
    center = shots[0].dancer + np.array([0.0, 0.0, 0.05])
    dists = np.linalg.norm(g.mu - center, axis=1)
    assert np.all(dists >= 0.35 - 1e-12)


def test_positions_only_include_morph_and_all_skinning_influences(character):
    design = contract.Design.load(character, "render")
    static = sample(design)
    track = motion(design, static)
    weights = np.array([0.24, 0.12])
    for transforms in track.poses:
        actual = positions_only(static, transforms, weights)
        np.testing.assert_array_equal(actual, deform(static, transforms, weights).mu)


def test_translation_with_camera_and_shutter_endpoints(character):
    before, after = cameras(character.parent / "cameras.json")
    shift = np.array([0.05, 0, 0])
    after = replace(after, position=before.position + shift)
    cfg = dict(lens=dict(shutter_angle_deg=180))
    source = StageSource(contract.Design.load(character, "stage"))
    for index, camera in enumerate((before, after)):
        stage = source.at(camera.T)
        shutter = exposure(cfg, [before, after], index, source, stage)
        original = stage.cloud(camera)
        blurred = stage_cloud(stage, camera, shutter)
        np.testing.assert_allclose(blurred.cov - original.cov, (np.outer(shift, shift) / 48)[None])
        together = shutter.blur(original, stage.mu, stage.mu + shift)
        np.testing.assert_array_equal(together.cov, original.cov)
    assert exposure(cfg, [before], 0, source, stage) is None


def test_blur_uses_T_and_handles_dynamic_background_with_changing_counts(character, tmp_path):
    a, b = cameras(character.parent / "cameras.json")
    b = replace(b, T=3)
    position = np.array([[0.0, 0.0, -0.1]])
    source = StageSource(contract.Design.load(character, "stage"))

    def stage(points):
        return replace(source.at(1), mu=points)

    class Moving:
        def at(self, t):
            return stage(position + [0.1 * (t - 1), 0, 0])

    cfg = dict(lens=dict(shutter_angle_deg=360))
    shutter = exposure(cfg, [a, b], 0, Moving(), stage(position))
    blurred = stage_cloud(stage(position), a, shutter)
    np.testing.assert_allclose(blurred.cov[0, 0, 0], stage(position).cov[0, 0, 0] + 0.1**2 / 12)
    more = replace(stage(position), mu=np.repeat(position, 2, axis=0))
    changed = exposure(cfg, [a, b], 0, Moving(), more)
    assert changed.previous_stage is changed.next_stage is more.mu


def test_material_ink_fallback_and_legacy_bake(character, tmp_path):
    table = contract.read(tmp_path / "take/materials.json")
    table["paint"]["ink"] = "#39C"
    contract.write(tmp_path / "take/materials.json", table)
    design = contract.Design.load(character, "render")
    data = sample(design)
    np.testing.assert_allclose(data["part_ink"], [[0.2, 0.6, 0.8]])
    track = motion(design, data)
    cam = cameras(design.files["cameras.json"])[0]
    surface = deform(data, *track.at(1))
    view = cam.position - surface.mu
    normal = np.cross(view, [1, 0, 0])
    surface = replace(surface, normal=normal / np.linalg.norm(normal, axis=1)[:, None])
    light = dict(
        light_tint=dict(light=[1] * 3, shadow=[1] * 3), backlight_direction=[0, 0, -1], backlight_rgb=[0] * 3
    )
    output = illuminate(data, surface, cam, light, look=dict(ink_strength=1))
    mask = data["feather"] == 0
    np.testing.assert_allclose(output.rgb[mask], np.broadcast_to(data["part_ink"], output.rgb[mask].shape))
    del data["part_ink"]
    motion(design, data)
    plain = illuminate(data, surface, cam, light)
    fallback = illuminate(data, surface, cam, light, look=dict(ink_strength=1))
    np.testing.assert_allclose(fallback.rgb[mask], plain.rgb[mask] * 0.32)
    np.testing.assert_array_equal(fallback.rgb[~mask], plain.rgb[~mask])
    data["part_ink"] = np.array([[-1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="part_ink"):
        motion(design, data)


def test_keepout_handles_center_and_the_projected_sightline(character):
    cam = replace(_cam(), dancer=np.array([0.0, 0.0, -2.0]))
    config = dict(kind="bokeh_motes", count=1, radius_m=0.12, height_m=0.16, speed=0)
    center = field(config, cam, [cam]).mu[0]
    radius = 0.18
    guarded = field(
        dict(config, keepout_radius_m=radius, keepout_offset_m=(center - cam.dancer).tolist()), cam, [cam]
    )
    assert np.linalg.norm(guarded.mu[0] - center) == pytest.approx(radius)
    assert guarded.opacity[0] == 0
    # A particle far outside the 3D sphere can still cover the face in the image.
    offset = np.array([0.0, 0.0, -1.0]) - center
    mote = field(dict(config, keepout_radius_m=radius, offset_m=offset.tolist(), sigma_m=0.06), cam, [cam])
    assert len(mote.guards) == 1
    sharp = apply_motion_blur(mote, mote.mu, mote.mu + [0.01, 0, 0], cam, cam, cam, 180, 1)
    assert sharp.guards is mote.guards
    guarded_image, _ = rasterize(sharp, cam)
    original, _ = rasterize(replace(sharp, guards=()), cam)
    assert original[24, 32].max() > 0 and not guarded_image[24, 32].any()
    with pytest.raises(ValueError, match="requires"):
        field(dict(config, keepout_offset_m=[0.0, 0.0, 0.0]), cam, [cam])


@pytest.mark.parametrize(
    "patch",
    [
        {"lens": {"shutter_angle_deg": -1}},
        {"lens": {"shutter_angle_deg": 361}},
        {"lens": {"shutter_angle_deg": False}},
        {"look": {"ink_strength": 1.2}},
        {"look": {"highlight_rolloff": -0.1}},
        {"look": {"ink_threshold": 0}},
        {"look": {"ink_threshold": True}},
        {"look": {"unknown": 1}},
        {"look": []},
    ],
)
def test_invalid_look_or_shutter(patch):
    with pytest.raises(ValueError):
        contract.validate({"schema_version": contract.SPEC, **patch})
