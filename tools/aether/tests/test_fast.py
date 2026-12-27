"""The accelerated path must preserve bent surfaces, depth ties, guards, HDR and sealed replay."""

from dataclasses import replace

import numpy as np
import pytest

from aether import cli, contract, deform, raster
from aether.bake import sample
from aether.exposure import QuadraticExposure
from aether.fields import field

numba = pytest.importorskip("numba")
fast = pytest.importorskip("aether.fast")


def shot(size=(19, 17)):
    return raster.Camera(
        1,
        size,
        30,
        np.zeros(3),
        np.diag([1.0, -1, -1]),
        52.0,
        np.asarray(size) * 0.5,
        2.0,
        np.array([0, 0, -2.0]),
        48.0,
    )


def scene(n):
    i = np.arange(n)
    xyz = np.column_stack([np.sin(i * 0.7) * 0.21, np.cos(i * 0.43) * 0.15, -0.8 - (i % 8) * 0.26])
    cov = np.tile(np.diag([0.0012, 0.0027, 0.0009]), (n, 1, 1))
    cov[:, 0, 1] = cov[:, 1, 0] = 0.0002 * np.sin(i)
    rgb = np.column_stack([1.5 + np.cos(i * 0.3), (1 + np.sin(i)) / 6, (i % 5) * 0.03])
    return raster.Gaussians(
        xyz,
        cov,
        rgb,
        (i % 29 + 1) / 350,
        (raster.MoteGuard(0, 300, np.array([8.0, 9.0]), 1.4, 2.4, 6.0, 0.5, 0.64),),
    )


def parity(g, c, **opts):
    ref = raster.rasterize(g, c, **opts)
    result = raster.rasterize(g, c, **opts, backend="numba")
    for exact, candidate in zip(ref, result, strict=True):
        assert exact.dtype == candidate.dtype
        assert exact.tobytes() == candidate.tobytes()


@pytest.mark.parametrize("transparent", [True, False])
@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 1351])
def test_tied_depth_focus_partial_tiles_and_late_batches(n, transparent):
    parity(
        scene(n),
        shot(),
        transparent=transparent,
        background_rgb=(0.06, 0.14, 0.12),
        lens=dict(aperture_f=1.4, near_clip_m=0.78, near_fade_m=0.26),
    )


def test_bounded_groups_have_exact_tile_membership_and_stable_order(monkeypatch):
    c = shot((71, 41))
    uv, _, cov, _, _ = raster.project(scene(386), c, {})
    expected = {(x, y): ids.tolist() for x, y, ids in raster._tiles(uv, cov, c.size)}
    for cap in (1, 457, fast.MAX_LINKS):
        monkeypatch.setattr(fast, "MAX_LINKS", cap)
        actual = {}
        for nx, first, offsets, ids in fast.groups(uv, cov, c.size):
            for j in range(len(offsets) - 1):
                y, x = divmod(first + j, nx)
                if offsets[j] != offsets[j + 1]:
                    pos = x * raster.TILE, y * raster.TILE
                    assert pos not in actual
                    actual[pos] = ids[offsets[j] : offsets[j + 1]].tolist()
        assert expected == actual


def test_retry_at_depth_and_round_to_even_boundaries(monkeypatch):
    c = shot((1, 1))
    one = raster.Gaussians(
        np.array([[0.0, 0.0, -2.0]]), np.eye(3)[None] * 0.01, np.array([[1.0, 0.0, 0.0]]), np.array([0.5])
    )
    calls = []
    composite = raster._composite

    def count(*args):
        calls.append(1)
        return composite(*args)

    monkeypatch.setattr(raster, "_composite", count)
    parity(one, c, tau_occ=0.5)
    parity(one, c, tau_occ=0.6)
    assert len(calls) == 4
    parity(replace(one, opacity=np.array([0.72])), c, tau_occ=0.6)
    assert len(calls) == 5


def test_opaque_tail_cannot_erase_late_hdr_or_depth():
    n = raster.BATCH + 1
    c = shot((1, 1))
    g = raster.Gaussians(
        np.array([[0.0, 0.0, -1.0]] * (n - 1) + [[0.0, 0.0, -3.0]]),
        np.tile(np.eye(3) * 0.01, (n, 1, 1)),
        np.array([[0.0, 0.0, 0.0]] * (n - 1) + [[30000.0, 0.0, 0.0]]),
        np.array([0.04] * (n - 1) + [1.0]),
    )
    for tau in [0.5, 0.999999, 1.0]:
        parity(g, c, tau_occ=tau, depth_range_m=(0, 5))


def test_morph_gradients_including_omitted_influences_and_fallback(character, monkeypatch):
    design = contract.Design.load(character, "render")
    static = sample(design)
    track = deform.motion(design, static)
    m, _ = track.at(2)
    m = m.copy()
    m[1, :3, :3] = np.array([[0.6, 0.2, 0.77], [0.1, 0.7, -0.6], [0.8, 0.4, 0.2]])
    weights = np.array([0.36, 0.21])
    assert len(static["gradient_extra"])
    for fallback in (False, True):
        if fallback:
            monkeypatch.setattr(fast, "_xyz_reduction", lambda: False)
        ref = deform.deform(static, m, weights)
        out = deform.deform(static, m, weights, backend="numba")
        assert out.collapsed == ref.collapsed
        for key in ("mu", "d_u", "d_v", "normal", "cov"):
            assert getattr(ref, key).tobytes() == getattr(out, key).tobytes()


def test_fast_film_matches_preview_with_ink_shutter_and_guard(character, tmp_path):
    cfg = contract.read(character)
    cfg.update(
        lens=dict(shutter_angle_deg=210, aperture_f=1.4),
        look=dict(ink_strength=0.6, highlight_rolloff=0.8),
        fields=[
            dict(
                kind="bokeh_motes",
                count=33,
                radius_m=0.015,
                height_m=0.01,
                sigma_m=0.002,
                keepout_radius_m=0.004,
                face_guard=dict(part="strand", radius_m=0.008),
            )
        ],
    )
    contract.write(character, cfg)
    preview, film = tmp_path / "preview", tmp_path / "film"
    assert cli.main(["preview", str(character), str(preview), "--layers", "film"]) == 0
    assert cli.main(["render", str(character), str(film), "--backend", "numba"]) == 0
    for label, path in (("film", "frames_beauty"), ("film_depth", "frames_depth")):
        assert contract.hashes(preview / label) == contract.hashes(film / path)
    assert contract.verify(preview, character)["operation"] == "preview"
    assert contract.verify(film, character)["backend"] == "numba"


def test_curved_blur_reaching_the_view_and_extended_face_guard():
    i = np.arange(531)
    g = scene(len(i))
    velocity = np.column_stack([np.sin(i) * 0.14, np.cos(i) * 0.09, i * 0.0002])
    a = np.column_stack([np.sin(i) * 0.7, np.zeros(len(i)), 0.05 * np.cos(i)])
    moving = replace(g, exposures=(QuadraticExposure(g.mu - velocity + a / 2, g.mu + velocity + a / 2, 0.85),))
    for transparent in (False, True):
        parity(moving, shot(), lens=dict(aperture_f=2.0), transparent=transparent)


def test_petals_at_different_tilts_and_depths():
    cfg = dict(
        kind="falling_petals",
        count=125,
        radius_m=0.35,
        height_m=1.35,
        offset_m=[0, 0, -2.8],
        color=[1.3, 0.65, 0.4],
        sigma_m=0.035,
        targets=[dict(T=7, position_m=[0, 0, -1.5])],
    )
    cam = replace(shot(), T=7)
    g = field(cfg, cam, [cam])
    for transparent in (False, True):
        parity(g, cam, lens=dict(aperture_f=1.6), transparent=transparent)


def test_cli_records_backend_replays_and_separates_reuse(character, tmp_path):
    base, accelerated, replayed, copied = [tmp_path / p for p in ("base", "fast", "replay", "copy")]
    assert cli.main(["render", str(character), str(base)]) == 0
    result = cli.dispatch("render", spec=character, target=accelerated, backend="numba", reuse=base)
    assert result["backend"] == "numba" and result["reused"] == 0
    assert contract.read(accelerated / "render.json")["backend"] == "numba"
    assert contract.read(accelerated / "manifest.json")["backend"]["numba"] == numba.__version__
    for layer in ("frames_beauty", "frames_depth"):
        assert contract.hashes(base / layer) == contract.hashes(accelerated / layer)
    assert cli.main(["replay", str(character), str(accelerated), str(replayed)]) == 0
    assert cli.main(["render", str(character), str(copied), "--reuse", str(accelerated), "--backend", "numba"]) == 0
    assert contract.hashes(accelerated) == contract.hashes(replayed) == contract.hashes(copied)
    manifest = contract.read(accelerated / "manifest.json")
    manifest["backend"]["numba"] = "other"
    contract.write(accelerated / "manifest.json", manifest)
    with pytest.raises(ValueError, match="manifest mismatch"):
        contract.verify(accelerated)
