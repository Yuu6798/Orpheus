"""Arbitrary-resolution (1080p-safe), motion-gated 16x16 inspection tile selector (v2).

Upgrades the D_amp 3x3 max-min RGB contrast tile selector with:
  1. Edge-replicated padding when H or W is not a multiple of 16 (e.g. 1920x1080, 1080x1920),
     preserving 1-bit identical scores and tile order on multiples of 16 (e.g. 640x816).
  2. Optional warp-displacement motion gate (flow_px or flow_mag_px, min_disp_px) suppressing
     false positives on stationary high-contrast textures.
  3. Read-only inspection manifest and over-8 / over-24 reference coverage helpers with fixed
     "accepted": False contract.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TILE = 16
INSPECTION_SCHEMA = "aether-tile-inspection/0.1"


def _window3(op: Any, a: np.ndarray) -> np.ndarray:
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    v = op(op(p[:-2], p[1:-1]), p[2:])
    return op(op(v[:, :-2], v[:, 1:-1]), v[:, 2:])


def _validate_rgb(rgb: np.ndarray, name: str = "rgb") -> tuple[int, int]:
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8 array of shape (H, W, 3)")
    h, w, _ = rgb.shape
    if h <= 0 or w <= 0:
        raise ValueError(f"{name} height and width must be positive")
    return h, w


def _displacement_magnitude(
    h: int,
    w: int,
    flow_px: np.ndarray | None,
    flow_mag_px: np.ndarray | None,
) -> np.ndarray | None:
    if flow_px is not None and flow_mag_px is not None:
        raise ValueError("pass at most one of flow_px and flow_mag_px")
    if flow_px is not None:
        flow = np.asarray(flow_px, dtype=np.float64)
        if flow.shape != (h, w, 2) or not np.isfinite(flow).all():
            raise ValueError(f"flow_px must be finite with shape ({h}, {w}, 2)")
        return np.hypot(flow[:, :, 0], flow[:, :, 1])
    if flow_mag_px is not None:
        mag = np.asarray(flow_mag_px, dtype=np.float64)
        if mag.shape != (h, w) or not np.isfinite(mag).all() or float(mag.min()) < 0.0:
            raise ValueError(f"flow_mag_px must be finite non-negative with shape ({h}, {w})")
        return mag
    return None


def tile_scores_v2(
    rgb: np.ndarray,
    flow_px: np.ndarray | None = None,
    min_disp_px: float = 0.25,
    *,
    flow_mag_px: np.ndarray | None = None,
) -> np.ndarray:
    """Return 2D int64 tile score grid of shape (ceil(H/16), ceil(W/16))."""
    h, w = _validate_rgb(rgb)
    if isinstance(min_disp_px, bool) or not isinstance(min_disp_px, (int, float)):
        raise ValueError("min_disp_px must be a finite non-negative number")
    threshold = float(min_disp_px)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("min_disp_px must be a finite non-negative number")

    pad_h = (-h) % TILE
    pad_w = (-w) % TILE
    rgb_pad = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else rgb

    amp = (_window3(np.maximum, rgb_pad) - _window3(np.minimum, rgb_pad)).max(axis=2).astype(np.int64)
    ny, nx = rgb_pad.shape[0] // TILE, rgb_pad.shape[1] // TILE
    scores = amp.reshape(ny, TILE, nx, TILE).sum(axis=(1, 3))

    mag = _displacement_magnitude(h, w, flow_px, flow_mag_px)
    if mag is not None:
        mag_pad = np.pad(mag, ((0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else mag
        tile_max_disp = mag_pad.reshape(ny, TILE, nx, TILE).max(axis=(1, 3))
        scores = np.where(tile_max_disp >= threshold, scores, 0)

    return scores


def select_tiles_v2(
    rgb: np.ndarray,
    k: int,
    flow_px: np.ndarray | None = None,
    min_disp_px: float = 0.25,
    *,
    flow_mag_px: np.ndarray | None = None,
) -> list[tuple[int, int, int, int, int]]:
    """Select top-k 16x16 tiles as (x0, y0, tw, th, score), clipped cleanly to (W, H)."""
    if type(k) is not int or k < 0:
        raise ValueError("k must be a non-negative integer")
    h, w = _validate_rgb(rgb)
    scores = tile_scores_v2(rgb, flow_px=flow_px, min_disp_px=min_disp_px, flow_mag_px=flow_mag_px)
    ny, nx = scores.shape
    n_total = ny * nx
    k_clamped = min(k, n_total)
    order = np.lexsort((np.arange(n_total), -scores.ravel()))[:k_clamped]
    out: list[tuple[int, int, int, int, int]] = []
    for idx in order:
        ty, tx = divmod(int(idx), nx)
        x0 = tx * TILE
        y0 = ty * TILE
        tw = min(TILE, w - x0)
        th = min(TILE, h - y0)
        out.append((x0, y0, tw, th, int(scores[ty, tx])))
    return out


def build_inspection_record(
    frame_index: int,
    rgb: np.ndarray,
    area_fraction: float = 0.05,
    flow_px: np.ndarray | None = None,
    min_disp_px: float = 0.25,
    *,
    flow_mag_px: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build deterministic read-only inspection sidecar entry ('accepted': False fixed)."""
    if type(frame_index) is not int or frame_index < 0:
        raise ValueError("frame_index must be a non-negative integer")
    if isinstance(area_fraction, bool) or not isinstance(area_fraction, (int, float)):
        raise ValueError("area_fraction must be between 0 and 1")
    frac = float(area_fraction)
    if not math.isfinite(frac) or not 0.0 <= frac <= 1.0:
        raise ValueError("area_fraction must be between 0 and 1")
    h, w = _validate_rgb(rgb)
    ny = (h + TILE - 1) // TILE
    nx = (w + TILE - 1) // TILE
    k = 0 if frac == 0.0 else max(1, int(round(frac * ny * nx)))
    gated = flow_px is not None or flow_mag_px is not None
    selected = select_tiles_v2(rgb, k=k, flow_px=flow_px, min_disp_px=min_disp_px, flow_mag_px=flow_mag_px)
    return {
        "frame": frame_index,
        "resolution": [int(w), int(h)],
        "tile_grid": [int(nx), int(ny)],
        "selected_count": len(selected),
        "nonzero_count": sum(1 for item in selected if item[4] > 0),
        "motion_gated": gated,
        "min_disp_px": float(min_disp_px) if gated else 0.0,
        "tiles_xywh_score": [list(item) for item in selected],
        "accepted": False,
    }


def evaluate_tile_coverage(
    rgb: np.ndarray,
    reference_rgb: np.ndarray,
    *,
    area_fraction: float = 0.05,
    foreground_mask: np.ndarray | None = None,
    flow_px: np.ndarray | None = None,
    flow_mag_px: np.ndarray | None = None,
    min_disp_px: float = 0.25,
    thresholds: tuple[int, ...] = (8, 24),
) -> dict[str, Any]:
    """Compare selected tiles against reference RGB for both >8 and >24 error thresholds."""
    h, w = _validate_rgb(rgb, "rgb")
    rh, rw = _validate_rgb(reference_rgb, "reference_rgb")
    if (h, w) != (rh, rw):
        raise ValueError("rgb and reference_rgb must have identical resolution")
    if foreground_mask is not None:
        mask = np.asarray(foreground_mask, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError(f"foreground_mask must have shape ({h}, {w})")
    else:
        mask = np.ones((h, w), dtype=bool)

    record = build_inspection_record(
        0,
        rgb,
        area_fraction=area_fraction,
        flow_px=flow_px,
        flow_mag_px=flow_mag_px,
        min_disp_px=min_disp_px,
    )
    k = int(record["selected_count"])
    selected_mask = np.zeros((h, w), dtype=bool)
    for x0, y0, tw, th, _ in record["tiles_xywh_score"]:
        selected_mask[y0 : y0 + th, x0 : x0 + tw] = True

    diff = np.abs(rgb.astype(np.int16) - reference_rgb.astype(np.int16)).max(axis=2)
    pad_h, pad_w = (-h) % TILE, (-w) % TILE
    ny, nx = (h + pad_h) // TILE, (w + pad_w) // TILE
    fg_pixels = int(mask.sum())
    selected_area = int(selected_mask.sum())

    metrics: dict[str, dict[str, Any]] = {}
    for thr in thresholds:
        if type(thr) is not int or thr < 0:
            raise ValueError("thresholds must be non-negative integers")
        bad = (diff > thr) & mask
        bad_total = int(bad.sum())
        hit_selected = int((bad & selected_mask).sum())
        bad_pad = np.pad(bad.astype(np.int64), ((0, pad_h), (0, pad_w)), mode="constant")
        tile_bad = bad_pad.reshape(ny, TILE, nx, TILE).sum(axis=(1, 3)).ravel()
        oracle_hit = int(np.sort(tile_bad)[::-1][:k].sum()) if k else 0

        sel_pct = (100.0 * hit_selected / bad_total) if bad_total else 0.0
        ora_pct = (100.0 * oracle_hit / bad_total) if bad_total else 0.0
        fg_rand_pct = min(100.0, 100.0 * selected_area / fg_pixels) if fg_pixels else 0.0
        headroom = ora_pct - fg_rand_pct
        headroom_share = (100.0 * (sel_pct - fg_rand_pct) / headroom) if headroom > 1e-12 else 0.0

        metrics[f"over_{thr}"] = {
            "bad_pixels": bad_total,
            "selected_hit_pixels": hit_selected,
            "oracle_hit_pixels": oracle_hit,
            "selected_recall_pct": round(sel_pct, 2),
            "oracle_recall_pct": round(ora_pct, 2),
            "foreground_random_baseline_pct": round(fg_rand_pct, 2),
            "headroom_share_pct": round(headroom_share, 1),
        }

    return {
        "resolution": [int(w), int(h)],
        "tile_grid": [int(nx), int(ny)],
        "selected_tiles": k,
        "foreground_pixels": fg_pixels,
        "motion_gated": record["motion_gated"],
        "thresholds": metrics,
        "accepted": False,
    }
