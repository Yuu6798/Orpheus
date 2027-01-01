"""Tests for unified Laplace v1.1 improvements in Aether (M1 zero-pin spring & M2 motion-gated tiles)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract, keypasses
from aether.keyflow.followers import (
    ZeroPinIntervalSpring,
    estimate_key_pchip_velocities,
    estimate_rig_velocities,
    response,
)
from aether.keyflow.tiles import (
    INSPECTION_SCHEMA,
    TILE,
    build_inspection_record,
    evaluate_tile_coverage,
    select_tiles_v2,
    tile_scores_v2,
)


def _reference_damp_multiple16(rgb: np.ndarray) -> np.ndarray:
    """Independent reference implementation of 10_独立検算 D_amp on multiples of 16."""
    h, w = rgb.shape[:2]
    assert h % 16 == 0 and w % 16 == 0

    def window3(op):
        v = rgb.copy()
        op(v[1:], rgb[:-1], out=v[1:])
        op(v[:-1], rgb[1:], out=v[:-1])
        u = v.copy()
        op(u[:, 1:], v[:, :-1], out=u[:, 1:])
        op(u[:, :-1], v[:, 1:], out=u[:, :-1])
        return u

    amp = window3(np.maximum) - window3(np.minimum)
    m = np.maximum(np.maximum(amp[:, :, 0], amp[:, :, 1]), amp[:, :, 2])
    return m.reshape(h // 16, 16, w // 16, 16).sum(axis=(1, 3), dtype=np.int64).ravel()


def test_zero_pin_spring_isolates_key_additions_and_single_frame_edits():
    n = 60
    t = np.arange(n, dtype=np.float64)
    pos = (18.0 * np.sin(2.0 * np.pi * t / 15.0) + 0.4 * t) + 1j * (12.0 * np.cos(2.0 * np.pi * t / 11.0))

    keys_c = [0, 6, 12, 20, 28, 36, 44, 52, 59]
    # Add extra keys only in [12, 28]; all intervals outside [12, 28] are unchanged.
    keys_d = [0, 6, 12, 16, 20, 24, 28, 36, 44, 52, 59]

    zp = ZeroPinIntervalSpring(omega=10.5, zeta=0.58, fps=30.0, substeps=10)
    lag_c, err_c, _ = zp.follow_zero_pin(keys_c, pos, velocity_mode="rig_full")
    lag_d, err_d, _ = zp.follow_zero_pin(keys_d, pos, velocity_mode="rig_full")

    assert err_c < 1e-4 and err_d < 1e-4
    assert not lag_c[keys_c].any()
    assert not lag_d[keys_d].any()
    assert np.max(np.abs(lag_d)) > 0.5

    # Unchanged intervals [0..12] and [28..59] must be 100% 1-bit identical.
    unchanged = list(range(0, 13)) + list(range(28, n))
    np.testing.assert_array_equal(lag_c[unchanged], lag_d[unchanged])

    # Deterministic across repeated calls.
    lag_d_again, _, _ = zp.follow_zero_pin(keys_d, pos, velocity_mode="rig_full")
    assert hashlib.sha256(lag_d.tobytes()).hexdigest() == hashlib.sha256(lag_d_again.tobytes()).hexdigest()

    # Single interior frame edit at key frame 36 only affects adjacent inbetweens (29..35, 37..43).
    # Note: 3-point central difference at k=36 depends on p[35], p[37], while p[36] affects
    # velocities at 35 and 37 (neither of which is a key when spacing >= 2).
    pos_edit = pos.copy()
    pos_edit[36] += 10.0 + 5.0j
    lag_edit, err_edit, _ = zp.follow_zero_pin(keys_d, pos_edit, velocity_mode="rig_full")
    assert err_edit < 1e-4
    changed = set(np.flatnonzero(lag_d != lag_edit).tolist())
    assert changed <= (set(range(29, 44)) - {36})
    assert changed  # edit must actually affect the adjacent intervals


def test_response_supports_both_velocity_modes_and_validates_inputs():
    n = 25
    t = np.arange(n, dtype=np.float64)
    projected = np.zeros((n, 3, 2), dtype=np.float64)
    projected[:, 0, 0] = 12.0 * np.sin(t * 0.4)
    projected[:, 0, 1] = 8.0 * np.cos(t * 0.3)
    keys = [0, 6, 12, 18, 24]
    control = np.arange(3)[:, None]
    weight = np.ones_like(control)

    lags_rig, mix = response(
        projected, keys, 30.0, [0], [(0, [1, 2])], control, weight, 1, velocity_mode="rig_full"
    )
    lags_pchip, _ = response(
        projected, keys, 30.0, [0], [(0, [1, 2])], control, weight, 1, velocity_mode="pchip_keys"
    )

    assert lags_rig.dtype == np.float32 and mix.dtype == np.float32
    assert not lags_rig[keys].any() and np.any(lags_rig)
    assert not lags_pchip[keys].any() and np.any(lags_pchip)
    assert estimate_rig_velocities(np.array([1.0 + 2.0j])).tolist() == [0j]
    assert len(estimate_key_pchip_velocities(keys, projected[:, 0, 0] + 1j * projected[:, 0, 1])) == n

    with pytest.raises(ValueError, match="velocity_mode"):
        response(projected, keys, 30.0, [0], [(0, [1, 2])], control, weight, 1, velocity_mode="unknown")
    with pytest.raises(ValueError, match="spring parameters"):
        ZeroPinIntervalSpring(omega=0.0)


def test_tiles_v2_matches_reference_on_multiple_of_16():
    yy, xx = np.ogrid[:160, :128]
    rgb = np.stack(
        [
            ((xx * 7 + yy * 3) % 251).astype(np.uint8),
            ((xx * 11 + yy * 5) % 241).astype(np.uint8),
            ((xx * 13 + yy * 17) % 239).astype(np.uint8),
        ],
        axis=2,
    )
    ref_scores = _reference_damp_multiple16(rgb)
    v2_scores = tile_scores_v2(rgb)
    np.testing.assert_array_equal(v2_scores.ravel(), ref_scores)

    k = 12
    cols = rgb.shape[1] // TILE
    ref_idx = np.argsort(-ref_scores, kind="stable")[:k]
    ref_tiles = [(int(i % cols) * TILE, int(i // cols) * TILE, int(ref_scores[i])) for i in ref_idx]
    v2_tiles = [(x, y, s) for (x, y, _tw, _th, s) in select_tiles_v2(rgb, k)]
    assert v2_tiles == ref_tiles


def test_tiles_v2_1080p_padding_clipping_and_motion_gate():
    h, w = 1080, 1920
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    # Static high-contrast checkered lace pattern
    yg, xg = np.ogrid[:460, :920]
    checker = (((xg // 2) + (yg // 2)) % 2).astype(np.uint8) * 220
    img[520:980, 500:1420, :] = 20 + checker[:, :, None]
    # Moving hair contour: 8x12 = 96 tiles
    yh, xh = np.ogrid[:128, :192]
    stripe = (((xh // 3) + (yh // 5)) % 2).astype(np.uint8) * 150
    img[160:288, 768:960, 0] = 40 + stripe
    img[160:288, 768:960, 2] = 70 + stripe

    flow = np.zeros((h, w, 2), dtype=np.float32)
    flow[160:288, 768:960, 0] = 3.5
    flow[520:980, 500:1420, 0] = 0.02

    rec_ungated = build_inspection_record(0, img, area_fraction=0.05)
    rec_gated = build_inspection_record(0, img, area_fraction=0.05, flow_px=flow, min_disp_px=0.25)

    assert rec_ungated["tile_grid"] == [120, 68]
    assert rec_ungated["selected_count"] == 408
    assert rec_ungated["accepted"] is False
    assert rec_gated["motion_gated"] is True
    assert rec_gated["accepted"] is False

    def hits_in(tiles, x_min, x_max, y_min, y_max):
        return sum(
            1
            for x0, y0, tw, th, sc in tiles
            if sc > 0 and (x0 + tw > x_min) and (x0 < x_max) and (y0 + th > y_min) and (y0 < y_max)
        )

    assert hits_in(rec_ungated["tiles_xywh_score"], 768, 960, 160, 288) == 0
    assert hits_in(rec_ungated["tiles_xywh_score"], 500, 1420, 520, 980) == 408
    assert hits_in(rec_gated["tiles_xywh_score"], 768, 960, 160, 288) == 96
    assert hits_in(rec_gated["tiles_xywh_score"], 500, 1420, 520, 980) == 0

    # Check bottom-edge clipping on 1080p (1080 % 16 == 8) and portrait 1080x1920.
    all_tiles = select_tiles_v2(img, 120 * 68)
    bottom_heights = {th for (_x0, y0, _tw, th, _sc) in all_tiles if y0 == 67 * TILE}
    assert bottom_heights == {8}

    portrait = np.transpose(img, (1, 0, 2))
    rec_portrait = build_inspection_record(1, portrait, area_fraction=0.05)
    assert rec_portrait["resolution"] == [1080, 1920]
    assert rec_portrait["tile_grid"] == [68, 120]
    assert rec_portrait["accepted"] is False
    assert all(x0 + tw <= 1080 and y0 + th <= 1920 for x0, y0, tw, th, _ in rec_portrait["tiles_xywh_score"])


def test_tiles_v2_coverage_tracks_over8_and_over24_and_rejects_bad_inputs():
    h, w = 64, 64
    ref = np.full((h, w, 3), 100, dtype=np.uint8)
    cand = ref.copy()
    # High contrast moving region with >24 error inside tile (0, 0)
    cand[0:16, 0:16:2, :] = 160
    cand[0:16, 1:16:2, :] = 40
    # Moderate >8 error in tile (1, 0)
    cand[0:16, 16:32, :] = 112
    fg = np.zeros((h, w), dtype=bool)
    fg[:32, :32] = True

    cov = evaluate_tile_coverage(cand, ref, area_fraction=1 / 16, foreground_mask=fg)
    assert cov["accepted"] is False
    assert cov["selected_tiles"] == 1
    assert set(cov["thresholds"]) == {"over_8", "over_24"}
    assert cov["thresholds"]["over_24"]["selected_recall_pct"] == 100.0
    assert cov["thresholds"]["over_8"]["selected_recall_pct"] == 50.0
    assert cov["thresholds"]["over_8"]["foreground_random_baseline_pct"] == 25.0

    with pytest.raises(ValueError, match="uint8"):
        tile_scores_v2(np.zeros((16, 16, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="at most one"):
        tile_scores_v2(ref, flow_px=np.zeros((h, w, 2)), flow_mag_px=np.zeros((h, w)))
    with pytest.raises(ValueError, match="non-negative integer"):
        select_tiles_v2(ref, -1)
    with pytest.raises(ValueError, match="non-negative integer"):
        select_tiles_v2(ref, True)  # type: ignore[arg-type]


def test_surface_preview_key_addition_reuses_unchanged_intervals_and_inspects_tiles(character, tmp_path):
    pytest.importorskip("numba")
    root = character.parent
    n = 9
    cameras = contract.read(root / "cameras.json")
    cameras["frames"] = [dict(cameras["frames"][0], T=i + 1, focal_px=60 + i) for i in range(n)]
    contract.write(root / "cameras.json", cameras)
    names = ["Hips", "Head", "Tip"]
    skeleton = dict(names=names, rest=[[0, 0, 0], [0.01, 0.02, 0], [0.02, 0.02, 0]], sway={"hair": ["Tip"]})
    contract.write(root / "take/skeleton.json", skeleton)
    matrices = np.tile(np.eye(4), (n, 3, 1, 1))
    matrices[:, 0, 0, 3] = np.sin(np.arange(n) * 0.5) * 0.002
    matrices[:, 1, 1, 3] = np.cos(np.arange(n) * 0.4) * 0.003
    np.savez(root / "pose.npz", matrices=matrices, names=names, fps=[24, 1])
    np.savez(root / "cloth.npz", ids=[0], offsets=np.zeros((n, 1, 3)))
    np.savez(root / "anchors.npz", anchors=np.ones((n, 3, 3)), bones=np.arange(3))

    def write_plan(keys):
        source = dict(
            camera="cameras.json",
            poses="pose.npz",
            anchors="anchors.npz",
            model="take/model.npz",
            skeleton="take/skeleton.json",
        )
        plan = dict(
            schema_version=keypasses.SCHEMA,
            accepted=False,
            images_opened=0,
            fps=24,
            resolution=[24, 24],
            keys=keys,
            anchors="anchors.npz",
            sha256={k: contract.digest(root / v) for k, v in source.items()},
        )
        contract.write(root / "keys.json", plan)

    spec = contract.read(character)
    spec["bake"]["feather_steps"] = 0
    spec.update(poses="pose.npz", cloth="cloth.npz", background_rgb=[0.2, 0.7, 0.9], key_plan="keys.json")
    contract.write(character, spec)

    # First run with keys [1, 4, 9] (2 intervals: [1,4], [4,9])
    write_plan([1, 4, 9])
    plain = tmp_path / "plain"
    inspected = tmp_path / "inspected"
    res_plain = cli.dispatch("keyflow", spec=character, target=plain)
    res_insp = cli.dispatch("keyflow", spec=character, target=inspected, inspect_tiles=True)
    assert "tiles_inspected" not in res_plain
    assert not (plain / "tiles.json").exists()
    assert (inspected / "tiles.json").is_file()
    assert res_insp["tiles_inspected"] == 6  # frames 2,3,5,6,7,8
    # Read-only tile inspection must not alter any rendered PNG frame.
    for t in range(1, n + 1):
        name = f"frames_beauty/{t:04d}.png"
        assert contract.digest(plain / name) == contract.digest(inspected / name)

    tiles_doc = contract.read(inspected / "tiles.json")
    assert tiles_doc["schema_version"] == INSPECTION_SCHEMA
    assert tiles_doc["accepted"] is False
    assert [row["T"] for row in tiles_doc["frames"]] == [2, 3, 5, 6, 7, 8]
    assert all(row["motion_gated"] is True and row["accepted"] is False for row in tiles_doc["frames"])

    # Add a key inside the second interval: [1, 4, 9] -> [1, 4, 6, 9].
    # With zero-pin rig_full isolation, interval [1, 4] must be 100% reused!
    write_plan([1, 4, 6, 9])
    added = tmp_path / "added"
    cold = tmp_path / "cold"
    res_added = cli.dispatch("keyflow", spec=character, target=added, reuse=inspected, inspect_tiles=True)
    cli.dispatch("keyflow", spec=character, target=cold, inspect_tiles=True)
    assert res_added["reused_intervals"] == 1
    assert res_added["computed_intervals"] == 2
    assert res_added["tiles_inspected"] == 5  # frames 2,3,5,7,8
    assert contract.hashes(added) == contract.hashes(cold)
    # Also verify CLI flag works cleanly.
    cli_out = tmp_path / "cli_out"
    assert cli.main(["keyflow", str(character), str(cli_out), "--inspect-tiles"]) == 0
    assert contract.hashes(cli_out) == contract.hashes(cold)
    with Image.open(cli_out / "frames_beauty/0002.png") as im:
        assert im.size == (24, 24)
