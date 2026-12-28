"""Independent ray and frame checks. No external plates or motion files."""

import numpy as np
import pytest

from aether.raster import TILE, Camera, Gaussians, rasterize
from aether.recast import Iris, backdrop, film_options, rim, validate


def shot():
    return Camera(
        1,
        (23, 19),
        24,
        np.zeros(3),
        np.diag([1.0, -1.0, -1.0]),
        35.0,
        np.array([11.5, 9.5]),
        2.0,
        np.array([0, 0, -2]),
        48.0,
    )


def example(face=-2.4):
    # The iris is deliberately not the first sample or a 32nd sample.
    static = dict(part_names=np.array(["face", "eye", "fringe"]), part=np.arange(3))
    cfg = dict(
        face="face",
        irises=["eye"],
        occluders=["fringe"],
        stage_recipe=dict(kind="graphic_split", palette_hex=["#103060", "#eeddaa"], angle_deg=28),
    )
    cloud = Gaussians(
        np.array([[0.0, 0.0, face], [0, 0, -2.0], [0.08, 0.01, -1.3], [-0.09, 0.05, -1.5]]),
        np.asarray([np.eye(3) * k for k in (0.24, 0.0015, 0.006, 0.01)]),
        np.array([[0.7, 0.5, 0.3], [0.15, 0.33, 1.0], [1.0, 0.4, 0.06], [0.15, 0.99, 0.22]]),
        np.array([0.97, 0.97, 0.9, 0.92]),
    )
    return static, cfg, cloud


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_all_projected_iris_pixels_match_clean_reference_including_focus_wings(backend):
    if backend == "numba":
        pytest.importorskip("numba")
    static, cfg, cloud = example()
    validate(cfg)
    eye = Iris(cfg, static)
    cam = shot()
    opts = dict(background_rgb=backdrop(cfg["stage_recipe"], cam.size), lens=dict(aperture_f=1.2))
    clean = Gaussians(cloud.mu, cloud.cov, cloud.rgb, np.array([0.97, 0.97, 0.0, 0.0]))
    before, z0 = rasterize(cloud, cam, **opts)
    expected, z1 = rasterize(clean, cam, **opts)
    view, z = rasterize(cloud, cam, iris=eye, backend=backend, **opts)
    ids = np.zeros_like(z, bool)
    for (x, y), row in eye.tiles.items():
        region = ids[y : y + TILE, x : x + TILE]
        region[:] = row.reshape(region.shape) > 0
    assert eye.report()["iris_pixels"] == ids.sum() > 0
    assert eye.report()["suppressed_samples"] > 0 and eye.report()["remaining_samples"] == 0
    assert np.any(before[ids] != expected[ids]) and np.any(z0[ids] != z1[ids])
    assert np.array_equal(view[ids], expected[ids]) and np.array_equal(z[ids], z1[ids])
    assert np.array_equal(view[~ids], before[~ids]) and np.array_equal(z[~ids], z0[~ids])


def test_face_hides_iris_when_actor_turns_away_and_no_hole_in_hair():
    static, cfg, cloud = example(-1.8)
    cam = shot()
    iris = Iris(cfg, static)
    image, depth = rasterize(cloud, cam, iris=iris)
    base, z = rasterize(cloud, cam)
    assert iris.report()["hidden_by_face_pixels"] > 0 and iris.report()["iris_pixels"] == 0
    assert np.array_equal(base, image) and np.array_equal(z, depth)


def test_independent_audit_detects_failure_and_offscreen_is_unmeasured(monkeypatch):
    static, cfg, cloud = example()
    iris = Iris(cfg, static)
    monkeypatch.setattr(iris, "protect", lambda *args: None)
    rasterize(cloud, shot(), iris=iris)
    assert iris.report()["remaining_samples"] > 0
    cloud.mu[1, 0] = 5
    rasterize(cloud, shot(), iris=iris)
    assert iris.report()["iris_pixels"] == 0
    assert iris.report()["remaining_samples"] == 0


def test_rim_and_blink_do_not_force_a_glowing_closed_eye():
    static, cfg, cloud = example()
    cloud = Gaussians(cloud.mu[:3], cloud.cov[:3], cloud.rgb[:3], cloud.opacity[:3])
    cfg["stage_recipe"].update(
        kind="chiaroscuro_rim", shadow_fill_threshold=0.6, rim_intensity=2.0, iris_emission_gain=3.0
    )
    static.update(move_names=np.array(["blink"]), relief_axes=True)
    opts = film_options({"recast": cfg}, static, shot())
    assert opts["background_rgb"].shape == (19, 23, 3)
    awake = rim(cfg, static, cloud, np.zeros_like(cloud.mu), shot(), [0.0])
    asleep = rim(cfg, static, cloud, np.zeros_like(cloud.mu), shot(), [1.0])
    assert awake.rgb[1].max() > 1 and asleep.rgb[1].max() < 0.1
    with pytest.raises(ValueError, match="disjoint"):
        validate(dict(cfg, occluders=["eye"]))
    with pytest.raises(ValueError, match="face surface"):
        validate(dict(cfg, face="fringe"))
