"""Quadratic exposure, flux, and the exact dependencies of a frame."""

from dataclasses import replace

import numpy as np
import pytest

from aether import cli, contract, deform, raster, shutter
from aether.bake import sample
from aether.exposure import QuadraticExposure, moments


@pytest.mark.parametrize("fraction", [0.0, 0.2, 0.5, 1.0])
def test_moments_agree_with_dense_exposure(fraction):
    p = np.array([[1.0, 0.2, -0.5], [0, 0, 0]])
    cov = np.tile(np.diag([0.05, 0.1, 0.4]), (2, 1, 1))
    v = np.array([[1.3, -4, 0.5], [0.8, 2, -0.5]])
    a = np.array([[0, 0, 0], [2.1, -4.2, 0.7]])
    mean, expanded = moments(p, cov, p - v + a / 2, p + v + a / 2, fraction)
    # Simpson weights over the shutter interval, including its endpoints.
    n = 4096
    t = np.linspace(-0.5, 0.5, n + 1)[:, None, None] * fraction
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4, 2
    w /= 3 * n
    trajectory = p + v * t + 0.5 * a * t**2
    expected = np.einsum("i,ijk->jk", w, trajectory)
    residual = trajectory - expected
    spread = np.einsum("i,ijk,ijl->jkl", w, residual, residual)
    np.testing.assert_allclose(mean, expected, rtol=0, atol=2e-13)
    np.testing.assert_allclose(expanded, cov + spread, rtol=0, atol=2e-13)


def camera():
    return raster.Camera(
        2, (16, 16), 30, np.zeros(3), np.diag([1.0, -1, -1]), 32, np.array([8.0, 8.0]), 1.5, np.zeros(3), 55.0
    )


def group(mu):
    n = len(mu)
    return raster.Gaussians(
        np.array(mu, float), np.tile(np.diag([0.0016, 0.0007, 0.001]), (n, 1, 1)), np.ones((n, 3)), np.ones(n)
    )


@pytest.mark.parametrize("lens", [{}, {"aperture_f": 1.2}])
def test_project_uses_expanded_extent_and_conserves_flux_across_groups_and_batches(lens, monkeypatch):
    monkeypatch.setattr(raster, "PROJECT_BATCH", 2)
    c = camera()
    static = group([[0.1, 0, -2]])
    g = group([[0, 0, -2], [0, 0, 2], [-0.1, 0, -2], [0.0, 0.1, -2]])
    v = np.array([[0.5, 0.2, 0], [0, 0, 0], [0.1, 0, 0], [0, 0, 0]])
    motion = replace(g, exposures=(QuadraticExposure(g.mu - v, g.mu + v, 1.0),))
    base = raster.Gaussians.join(static, g, static)
    moving = raster.Gaussians.join(static, motion, static)
    ref = raster.project(base, c, lens, return_order=True)
    now = raster.project(moving, c, lens, return_order=True)
    np.testing.assert_array_equal(now[5], [0, 1, 3, 4, 5])
    np.testing.assert_allclose(now[0], ref[0], atol=1e-14)
    assert now[2][1, 0, 0] > ref[2][1, 0, 0] and now[4][1] < ref[4][1]
    for i in [0, 3, 4]:
        assert now[2][i].tobytes() == ref[2][i].tobytes() and now[4][i] == ref[4][i]

    def flux(row):
        return np.sqrt(np.linalg.det(row[2])) * row[4]

    np.testing.assert_allclose(flux(now), flux(ref), rtol=1e-13)

    # Off-screen centre with a visible tail. Test before the final tile bounds.
    edge = group([[1, 0, -2]])
    assert not len(raster.project(edge, c, lens)[0])
    dx = np.array([1, 0, 0])
    swept = replace(edge, exposures=(QuadraticExposure(edge.mu - dx, edge.mu + dx, 1.0),))
    assert raster.rasterize(swept, c, lens=lens)[0][:, -1].max() > 0


@pytest.mark.parametrize(
    "option",
    [
        False,
        None,
        120,
        {},
        {"shutter_angle_deg": True},
        {"shutter_angle_deg": -1},
        {"shutter_angle_deg": 361},
        {"shutter_angle_deg": 90, "samples": 2},
    ],
)
def test_reject_invalid_motion_blur(option):
    with pytest.raises(ValueError, match="motion_blur"):
        contract.validate(dict(schema_version=contract.SPEC, motion_blur=option))


def clip(spec, angle=180):
    folder = spec.parent
    data = contract.read(spec)
    if angle is not None:
        data["motion_blur"] = dict(shutter_angle_deg=angle)
    else:
        data.pop("motion_blur", None)
    contract.write(spec, data)
    path = folder / "cameras.json"
    cameras = contract.read(path)
    base = cameras["frames"][0]
    cameras["frames"] = [dict(base, T=i + 1, shot_id=s) for i, s in enumerate("aaaaabbb")]
    contract.write(path, cameras)
    np.savez(folder / "take/poses.npz", matrices=np.tile(np.eye(4), (8, 3, 1, 1)), fps=[24, 1])
    np.savez(folder / "take/acting.npz", morph_track=np.zeros((8, 2)))


def build(spec, name, old=None):
    target = spec.parent / name
    meta = cli.dispatch("render", spec=spec, target=target, reuse=old)
    return target, meta.get("reused")


def test_cannot_apply_both_shutters_but_zero_does_not_conflict():
    data = dict(schema_version=contract.SPEC, lens=dict(shutter_angle_deg=180))
    contract.validate(dict(data, motion_blur=dict(shutter_angle_deg=0)))
    data["motion_blur"] = dict(shutter_angle_deg=90)
    with pytest.raises(ValueError, match="lens.shutter_angle_deg"):
        contract.validate(data)
    data["lens"] = dict(shutter_angle_deg=0)
    contract.validate(data)


def test_preview_samples_full_track_and_handles_gaps(character, tmp_path):
    clip(character, 270)
    path = tmp_path / "take/poses.npz"
    poses = contract.load_npz(path)
    poses["matrices"][2, :, 0, 3] += 0.014
    np.savez(path, **poses)
    cfg = contract.read(character)
    cfg.update(lens=dict(shutter_angle_deg=0, aperture_f=1.4), look=dict(ink_strength=0.5))
    contract.write(character, cfg)
    full, _ = build(character, "full")
    preview = tmp_path / "preview"
    cli.dispatch("preview", spec=character, target=preview, select_t=[2, 4, 6], layers=["film"])
    for i in (2, 4, 6):
        for a, b in (("film", "frames_beauty"), ("film_depth", "frames_depth")):
            name = f"{i:04d}.png"
            assert contract.digest(preview / a / name) == contract.digest(full / b / name)

    # Dropping the third camera row must close the shutter on both sides.
    path = tmp_path / "cameras.json"
    doc = contract.read(path)
    del doc["frames"][2]
    contract.write(path, doc)
    gap, off = tmp_path / "gap", tmp_path / "off"
    cli.dispatch("preview", spec=character, target=gap, select_t=[2, 4], layers=["film"])
    del cfg["motion_blur"]
    contract.write(character, cfg)
    cli.dispatch("preview", spec=character, target=off, select_t=[2, 4], layers=["film"])
    for layer in ("film", "film_depth"):
        assert contract.hashes(gap / layer) == contract.hashes(off / layer)
    assert contract.digest(gap / "film/0002.png") != contract.digest(preview / "film/0002.png")


def test_stationary_and_zero_preserve_images_and_shot_edges_do_no_extra_work(character, monkeypatch):
    calls = []
    centers = shutter.positions_only

    def trace(*args):
        calls.append(True)
        return centers(*args)

    monkeypatch.setattr(shutter, "positions_only", trace)
    clip(character, None)
    original, _ = build(character, "off")
    clip(character, 0)
    zero, _ = build(character, "zero")
    assert not calls
    clip(character, 360)
    still, _ = build(character, "still")
    assert len(calls) == 7  # (1,3), (2,4), (3,5), (6,8) with a hit on frame 3
    for layer in ("frames_beauty", "frames_depth"):
        assert contract.hashes(original / layer) == contract.hashes(zero / layer) == contract.hashes(still / layer)
    calls.clear()
    copied, hits = build(character, "copied", still)
    assert hits == 8 and not calls and contract.hashes(still) == contract.hashes(copied)


@pytest.mark.parametrize(
    "change,dirty", [("pose", [2, 3, 4]), ("morph", [2, 3, 4]), ("last", [4, 5]), ("cut", [4, 5, 6])]
)
def test_reuse_follows_pose_morph_and_shutter_state(character, tmp_path, change, dirty):
    clip(character, 360)
    old, _ = build(character, "old")
    if change == "morph":
        weights = np.zeros((8, 2))
        weights[2] = [0.5, 0.25]
        np.savez(tmp_path / "take/acting.npz", morph_track=weights)
    elif change == "cut":
        path = tmp_path / "cameras.json"
        cameras = contract.read(path)
        cameras["frames"][4]["shot_id"] = "b"
        contract.write(path, cameras)
    else:
        path = tmp_path / "take/poses.npz"
        data = contract.load_npz(path)
        data["matrices"][4 if change == "last" else 2, :, 0, 3] += 0.014
        np.savez(path, **data)
    reused, hits = build(character, "reused", old)
    fresh, _ = build(character, "fresh")
    assert hits == 8 - len(dirty) and contract.hashes(reused) == contract.hashes(fresh)

    def keys(path):
        return [row["input_sha256"] for row in contract.read(path / "render.json")["samples"]]

    assert [i for i, (a, b) in enumerate(zip(keys(old), keys(fresh), strict=True), 1) if a != b] == dirty
    if change in ("pose", "morph"):
        assert contract.digest(old / "frames_beauty/0002.png") != contract.digest(reused / "frames_beauty/0002.png")
    if change == "last":
        assert contract.digest(old / "frames_beauty/0006.png") == contract.digest(reused / "frames_beauty/0006.png")


def test_centers_match_deformed_samples_after_morph_and_joint_weighting(character):
    design = contract.Design.load(character, "render")
    static = sample(design)
    track = deform.motion(design, static)
    m, _ = track.at(2)
    w = np.array([0.8, 0.2])
    assert deform.positions_only(static, m, w).tobytes() == deform.deform(static, m, w).mu.tobytes()
