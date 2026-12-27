"""Analytic camera, projected covariance and front-to-back visibility checks."""

from dataclasses import replace

import numpy as np
import pytest

from aether import raster
from aether.raster import BATCH, Camera, Gaussians, coc, project, rasterize


def camera(size=(9, 7)):
    return Camera(
        1,
        size,
        30,
        np.zeros(3),
        np.diag([1.0, -1, -1]),
        50.0,
        np.array(size) * 0.5,
        4.0,
        np.array([0, 0, -4.0]),
        50.0,
    )


def cloud(z, opacities, rgb=None):
    n = len(z)
    return Gaussians(
        np.column_stack((np.zeros((n, 2)), -np.asarray(z))),
        np.repeat((np.eye(3) * 0.01)[None], n, axis=0),
        np.ones((n, 3)) if rgb is None else np.array(rgb, float),
        np.array(opacities, float),
    )


def test_hdr_energy_survives_coc_and_transmittance_until_rgb8_conversion():
    c = replace(camera(), lens_mm=100.0)
    lens = {"aperture_f": 1.0}
    # Through a translucent black foreground, an over-white emitter should still add light.
    g = cloud([1, 2], [0.4, 0.3], [[0, 0, 0], [12, 3, 1]])
    uv, _, _, rgb, alpha = project(g, c, lens)
    np.testing.assert_array_equal(rgb, g.rgb)
    np.testing.assert_array_equal(uv[1], [4.5, 3.5])
    assert 0 < alpha[1] < 0.3
    expected = (1 - alpha[0]) * alpha[1] * rgb[1]
    assert expected[0] > 1 > expected[1] > expected[2] > 0
    image, depth = rasterize(g, c, lens=lens)
    np.testing.assert_array_equal(image[3, 4], np.rint(255 * np.clip(expected, 0, 1)))
    sdr, other_depth = rasterize(replace(g, rgb=np.minimum(g.rgb, 1)), c, lens=lens)
    assert image[3, 5, 0] > sdr[3, 5, 0]
    np.testing.assert_array_equal(depth, other_depth)


def test_projection_and_optics():
    c = camera()
    g = cloud([2, 4, 8], [0.8] * 3)
    g.mu[0, :2] = [0.2, 0.3]
    lens = {"aperture_f": 2}
    sigma = coc(c, np.array([2, 4, 8]), lens)
    np.testing.assert_allclose(sigma, [0.15625, 0, 0.078125])
    uv, depth, cov, _, alpha = project(g, c, lens)
    np.testing.assert_allclose(uv[0], c.principal + [5, -7.5])
    np.testing.assert_array_equal(depth, [2, 4, 8])
    jac = np.array([[25, 0, 2.5], [0, -25, -3.75]])
    base = jac @ g.cov[0] @ jac.T
    np.testing.assert_allclose(cov[0], base + (sigma[0] ** 2 + 0.3) * np.eye(2))
    assert alpha[0] == pytest.approx(0.8 * np.sqrt(np.linalg.det(base) / np.linalg.det(cov[0])))
    # In the absence of lens_mm derive the physical aperture from sensor width.
    assert coc(replace(c, lens_mm=None), np.array([2]), dict(lens, sensor_width_mm=9))[0] == pytest.approx(sigma[0])


def test_depth_order_and_effective_occlusion():
    g = cloud([8, 2, 4, -1], [1, 0.3, 0.4, 1], [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    color, z = rasterize(g, camera(), depth_range_m=(2, 10))
    # 30% red, 0.7 * 40% green, remaining 42% blue. The second layer passes 50%.
    np.testing.assert_array_equal(color[3, 4], np.rint(np.array([0.3, 0.28, 0.42]) * 255))
    assert z[3, 4] == round(65535 * 0.75)
    assert z.dtype == np.uint16 and color.dtype == np.uint8
    assert rasterize(g, camera(), depth_range_m=(2, 10), tau_occ=0.9)[1][3, 4] == round(65535 / 4)
    assert rasterize(g, camera(), depth_range_m=(2, 10), tau_occ=0.25)[1][3, 4] == 65535


def test_equal_depth_stability_clamping_and_empty_pixels():
    red, blue = [1, 0, 0], [0, 0, 1]
    g = cloud([1, 1], [1, 1], [red, blue])
    col, dep = rasterize(g, camera(), depth_range_m=(2, 4))
    assert col[3, 4].tolist() == [255, 0, 0] and dep[3, 4] == 65535
    for z, alpha in [(-1, 1), (10, 1), (2, 0.49), (2, 0)]:
        col, dep = rasterize(cloud([z], [alpha]), camera(), depth_range_m=(2, 4))
        assert not dep.any()
    c = camera((19, 17))
    blank, depth = rasterize(cloud([-2], [1]), c, background_rgb=[0, 0, 1])
    assert not depth.any() and np.all(blank == [0, 0, 255])


def test_batch_boundary():
    g = cloud([1] * BATCH + [3], [0.001] * BATCH + [0.9])
    _, dep = rasterize(g, camera((1, 1)), depth_range_m=[0, 5])
    assert dep[0, 0] == round(65535 * 0.4)


def test_clip_before_projection_is_per_camera_and_independent_of_depth_encoding():
    c = camera()
    # A dark, off-axis sample in the lens plane would overflow the perspective Jacobian.
    g = cloud([1e-200, 0.4, 3], [1, 1, 1], np.eye(3))
    g.mu[0, 0] = 1.5
    lens = {"near_clip_m": 0.3, "aperture_f": 2.0}
    with np.errstate(all="raise"):
        col, z = rasterize(g, c, lens=lens, depth_range_m=(1, 5))
    assert col[3, 4, 1] > 240 and z[3, 4] == 65535
    # The same sample at 40 cm is now clipped, while the rear surface retains its original Z16.
    col, z = rasterize(g, c, lens={"near_clip_m": 0.55}, depth_range_m=(1, 5))
    assert col[3, 4].tolist() == [0, 0, 255] and z[3, 4] == 32768
    other = replace(c, position=np.array([0, 0, 1.0]))
    np.testing.assert_allclose(project(g, other, lens)[1], [1.4, 4.0])


def test_near_fade_is_smooth_and_does_not_modify_the_source():
    g = cloud([1.0], [1.0])
    lens = {"near_clip_m": 1.0, "near_fade_m": 0.5}
    values = []
    for offset in [-0.125, 0, 0.125, 0.25, 0.375, 0.5, 0.625]:
        c = replace(camera(), position=np.array([0, 0, offset]))
        rgba, _ = rasterize(g, c, lens=lens, transparent=True)
        values.append(int(rgba[3, 4, 3]))
    assert values == [0, 0, 40, 128, 215, 255, 255]
    assert g.opacity[0] == 1


@pytest.mark.parametrize("point", [(1, 0), (0, -0.08), (-1, 0), (0, 0.08)])
def test_floor_and_walls_at_the_eye_do_not_cover_the_camera(point):
    c = replace(camera((192, 108)), focal=162.0)
    g = cloud([0.0001, 0.06], [1.0, 1.0], np.eye(3)[:2])
    g.mu[0, :2] = point
    g.cov[:] = np.eye(3) * 0.01**2
    *_, order = project(g, c, {}, return_order=True)
    np.testing.assert_array_equal(order, [1])  # the real near object still contributes
    rgb, depth = rasterize(g, c)
    assert not rgb[..., 0].any() and rgb[54, 96, 1] > 0
    assert depth[54, 96] == 65535
    # Use this view's basis. The same wall can be in view after a camera move.
    moved = replace(c, position=np.array([*point, 0.3]))
    assert 0 in project(g, moved, {}, return_order=True)[-1]


def test_eye_guard_uses_the_final_covariance_focus_and_principal_point():
    c = replace(camera((192, 108)), focal=162.0, principal=np.array([12.0, 20.0]))
    g = cloud([0.0001, 0.0001, 0.0001], [1, 1, 1])
    g.cov[:] = np.eye(3) * 0.01**2
    g.mu[:, 0] = [-0.08, 0.05, 1.0]
    # The right plane is more oblique. The third sample is far outside.
    np.testing.assert_array_equal(project(g, c, {}, return_order=True)[-1], [1])
    np.testing.assert_array_equal(project(g, c, {"aperture_f": 1}, return_order=True)[-1], [0, 1])
    g.cov[0, 0, 0] = 0.03**2
    np.testing.assert_array_equal(project(g, c, {}, return_order=True)[-1], [0, 1])


def test_eye_guard_rejects_extreme_depth_before_the_jacobian():
    g = cloud([1e-200], [1])
    g.mu[0, 0] = 1.5
    with np.errstate(all="raise"):
        assert not len(project(g, camera(), {})[0])


def test_finite_off_axis_ewa_is_not_replaced_by_the_unprojected_sphere():
    c = replace(camera((192, 108)), focal=162.0)
    g = cloud([1.0], [1])
    g.mu[0, 0] = 96 / 162 + 0.76
    g.cov[:] = np.eye(3) * 0.16**2
    color, _ = rasterize(g, c, transparent=True)
    assert color[:, -1, 3].any()


def test_culling_keeps_offscreen_ellipses_including_defocus():
    c = replace(camera((16, 16)), lens_mm=200)
    g = cloud([1, 1, 1], [1, 1, 1], np.eye(3))
    # Centres at x=-5, x=20, x=208. Blue misses the image even with the aperture wide open.
    g.mu[:, 0] = [-0.26, 0.24, 4]
    g.cov[1:] *= 0.001
    assert len(project(g, c, {})[0]) == 1
    lens = {"aperture_f": 1.0}
    np.testing.assert_array_equal(project(g, c, lens)[3], np.eye(3)[:2])
    g.rgb[1, 1] = 1000
    rgb, _ = rasterize(g, c, lens=lens)
    assert rgb[8, 0, 0] > 0 and rgb[8, -1, 1] > 0 and not rgb[:, :, 2].any()


def test_tiles_agree_with_scalar_reference():
    c = camera((21, 13))
    g = cloud([3.2, 2.5, 4, 3.2], [0.7, 0.9, 0.8, 0.5], np.eye(4, 3))
    g.mu[:, :2] = [[0.1, 0.1], [-0.1, -0.2], [0.5, 0], [-0.4, 0.1]]
    g.cov[0, 0, 1] = g.cov[0, 1, 0] = 0.008
    rgb, depth = rasterize(g, c, depth_range_m=(1, 5))
    uv, z, cov, colors, opacities = project(g, c, {})
    for y, x in np.ndindex(depth.shape):
        t, hit = 1.0, 0.0
        color = np.zeros(3)
        for i in range(len(z)):
            d = [x + 0.5, y + 0.5] - uv[i]
            q = d @ np.linalg.inv(cov[i]) @ d
            if q > 16:
                continue
            a = np.exp(-q / 2) * opacities[i]
            color += t * a * colors[i]
            t *= 1 - a
            if not hit and t <= 0.5:
                hit = z[i]
        assert np.array_equal(rgb[y, x], np.rint(color * 255))
        assert depth[y, x] == (round((5 - hit) / 4 * 65535) if hit else 0)


def test_subdivided_tile_bins_keep_the_same_order(monkeypatch):
    c = camera((27, 19))
    g = cloud([3, 2, 2, 4], [0.4, 0.3, 0.9, 0.1], np.eye(4, 3))
    g.cov[0] *= 1000
    g.cov[1] *= 10
    g.mu[-1, 0] = 12
    expected = rasterize(g, c)
    monkeypatch.setattr(raster, "MAX_PAIRS", 1)
    actual = rasterize(g, c)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(x, y)


def test_batches_with_behind_and_offscreen_centres_keep_depth_ties(monkeypatch):
    g = cloud([-2, 0.1, 2, 4, 3, 2, 2], [1] * 7, np.arange(21).reshape(-1, 3))
    g.mu[4, 0] = -20
    lens = {"near_clip_m": 0.2, "near_fade_m": 3}
    expected = project(g, camera(), lens)
    np.testing.assert_array_equal(expected[3], g.rgb[[2, 5, 6, 3]])
    monkeypatch.setattr(raster, "PROJECT_BATCH", 2)
    for a, b in zip(expected, project(g, camera(), lens), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(g.opacity, np.ones(7))


@pytest.mark.parametrize("limit", [1, 11, 500])
def test_every_tile_receives_each_overlapping_sample_once_in_input_order(monkeypatch, limit):
    monkeypatch.setattr(raster, "MAX_PAIRS", limit)
    size = (43, 29)
    i = np.arange(100)
    uv = np.column_stack([(i * 17 % 71) - 10, (i * 23 % 51) - 15])
    radii = np.column_stack([1 + i % 7, 1 + i % 5]).astype(float)
    radii[::13] = 1000
    cov = np.eye(2) * radii[:, :, None] ** 2
    seen = {}
    for x, y, ids in raster._tiles(uv, cov, size):
        assert (x, y) not in seen
        seen[x, y] = ids
    for y in range(0, size[1], raster.TILE):
        for x in range(0, size[0], raster.TILE):
            extent = radii * raster.SUPPORT
            overlap = (uv + extent > [x, y]) & (uv - extent < np.array([x, y]) + raster.TILE)
            np.testing.assert_array_equal(seen[x, y], np.flatnonzero(overlap.all(axis=1)))


def test_emitter_and_late_depth_crossing_behind_nearly_opaque_foreground():
    g = cloud([1] * BATCH + [3], [0.04] * BATCH + [1], [[0, 0, 0]] * BATCH + [[30000, 0, 0]])
    c = camera((1, 1))
    for tau in (0.5, 1.0):
        col, z = rasterize(g, c, tau_occ=tau, depth_range_m=(0, 5))
        assert col[0, 0, 0] == round(min(1, 0.96**BATCH * 30000) * 255)
        assert z[0, 0] == round((0.8 if tau == 0.5 else 0.4) * 65535)
    g.rgb[-1] = 0
    _, z = rasterize(g, c, tau_occ=1, depth_range_m=(0, 5))
    assert z[0, 0] == round(0.4 * 65535)


@pytest.mark.parametrize("transparent", [False, True])
def test_dense_pixel_pruning_matches_full_batches_with_partial_tiles(monkeypatch, transparent):
    n = BATCH * 4 + 7
    i = np.arange(n)
    g = cloud(1 + i / n, np.full(n, 0.4), np.column_stack([i % 17, i % 19, i % 29]) / 23)
    g.mu[:, 0] = (i % 9 - 4) * 0.004
    g.cov[:] *= 0.06
    sizes = []
    original = raster._alpha

    def counted(pixels, *args):
        sizes.append(len(pixels))
        return original(pixels, *args)

    monkeypatch.setattr(raster, "_alpha", counted)
    opts = dict(background_rgb=[0.7, 0.5, 0.4], transparent=transparent)
    actual = rasterize(g, camera((13, 9)), **opts)
    pruned = sum(sizes)
    sizes.clear()
    monkeypatch.setattr(raster, "_unresolved", lambda color, *_: np.arange(len(color)))
    expected = rasterize(g, camera((13, 9)), **opts)
    assert (pruned == sum(sizes)) if transparent else (pruned < sum(sizes))
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
