"""`mv handoff unpack` の depth: 色や濃淡で返った深度の絵を、16 bit のグレースケール PNG（手前 = 白）へ復号する。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..depth_colormaps import COLORMAPS, decode, residuals
from ..io import PipelineError
from . import job as handoff_job

MISFIT_RGB = 24.0           # 曲線からの色の距離の平均がこれを超えたら、別のカラーマップを疑う


def _fit_warnings(colormap: str, fits: dict[str, float]) -> list[str]:
    best = min(fits, key=lambda name: fits[name])
    if best != colormap and fits[best] * 2 < fits[colormap]:
        return [f"色が {colormap} の曲線と合いません（色の距離の平均 {fits[colormap]:g}）。{best} の方が近い（{fits[best]:g}）ので、"
                f"--depth-colormap {best} で展開し直して比べてください"]
    if fits[colormap] > MISFIT_RGB:
        return [f"色がどのカラーマップの曲線とも合いません（{colormap} で色の距離の平均 {fits[colormap]:g}）。復号した深度は当てになりません"]
    return []


def unpack_depth(
    packet_dir: Path,
    request: dict,
    request_sha: str,
    result: dict,
    base_path: Path,
    out_dir: Path,
    colormap: str | None = None,
    near: str = "high",
) -> dict:
    colormap = colormap or (request.get("settings") or {}).get("depth_colormap") or "turbo"
    if colormap not in COLORMAPS:
        raise PipelineError(f"深度のカラーマップは {' / '.join(COLORMAPS)} から選んでください: {colormap}")
    fits: dict[str, float] = {}
    warnings: list[str] = []
    with Image.open(base_path) as bimg:
        bw, bh = bimg.size

    src_item = result["outputs"][0]
    src_path = handoff_job._safe_packet_file(packet_dir, src_item["file"])
    with Image.open(src_path) as source:
        raw = ImageOps.exif_transpose(source)
        orig_mode = raw.mode
        ow, oh = raw.size
        if orig_mode.startswith("I"):
            arr16 = np.asarray(raw, dtype=np.float32)
            depth_native = np.clip(arr16 / 65535.0, 0.0, 1.0)
            resid_native = np.zeros_like(depth_native)
            encoding = "grayscale"
            raw_rgb_for_preview = np.repeat(np.clip(depth_native * 255.0, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        elif orig_mode == "L":
            arr8 = np.asarray(raw, dtype=np.float32)
            depth_native = np.clip(arr8 / 255.0, 0.0, 1.0).astype(np.float32)
            resid_native = np.zeros_like(depth_native)
            encoding = "grayscale"
            raw_rgb_for_preview = np.repeat(arr8.astype(np.uint8)[..., None], 3, axis=2)
        else:
            rgb_u8 = np.asarray(raw.convert("RGB"), dtype=np.uint8)
            raw_rgb_for_preview = rgb_u8
            rg = np.abs(rgb_u8[..., 0].astype(np.int16) - rgb_u8[..., 1].astype(np.int16))
            gb = np.abs(rgb_u8[..., 1].astype(np.int16) - rgb_u8[..., 2].astype(np.int16))
            is_gray = float((np.maximum(rg, gb) <= 2).mean()) > 0.98
            if is_gray:
                depth_native = rgb_u8.mean(axis=2).astype(np.float32) / 255.0
                resid_native = np.zeros_like(depth_native)
                encoding = "grayscale"
            else:
                depth_native, resid_native = decode(rgb_u8, colormap)
                encoding = f"{colormap.replace('-', '_')}_rgb"
                fits = residuals(rgb_u8)
                warnings = _fit_warnings(colormap, fits)
    if near == "low":
        depth_native = 1 - depth_native

    # base 寸法へ合わせて 16 bit グレースケール PNG（手前 = 白 = 65535）を書き出す
    if (ow, oh) != (bw, bh):
        resample = Image.Resampling.BOX if (ow > bw or oh > bh) else Image.Resampling.BILINEAR
        depth_base = np.asarray(Image.fromarray(depth_native, mode="F").resize((bw, bh), resample), dtype=np.float32)
        depth_base = np.clip(depth_base, 0.0, 1.0)
    else:
        depth_base = depth_native

    depth_u16 = np.clip(np.round(depth_base * 65535.0), 0, 65535).astype(np.uint16)
    depth_path = out_dir / "depth_16bit.png"
    depth_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(depth_u16).save(depth_path, format="PNG")

    # 比較プレビュー（左: 元の色/入力深度、右: 復号した 8bit グレースケール）
    tw = min(bw, 560)
    th = max(64, int(round(bh * (tw / bw))))
    left_im = Image.fromarray(raw_rgb_for_preview, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
    right_u8 = np.clip(np.round(depth_base * 255.0), 0, 255).astype(np.uint8)
    right_im = Image.fromarray(right_u8, mode="L").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
    pad, header_h = 12, 26
    prev = Image.new("RGB", (tw * 2 + pad * 3, th + header_h + pad * 2), (24, 25, 30))
    prev.paste(left_im, (pad, pad + header_h))
    prev.paste(right_im, (pad * 2 + tw, pad + header_h))
    draw = ImageDraw.Draw(prev)
    draw.text((pad, pad + 5), f"raw depth ({encoding}, {ow}x{oh})", fill=(235, 220, 175))
    draw.text((pad * 2 + tw, pad + 5), f"decoded 16-bit ({bw}x{bh}, near=white)", fill=(165, 240, 190))
    preview_path = out_dir / "depth_preview.png"
    handoff_job._save_clean_png(prev, preview_path)

    p02, p50, p98 = np.percentile(depth_base, [2, 50, 98])
    undecodable = float((resid_native > 64.0).mean())
    lut_residual = {
        "mean": round(float(resid_native.mean()), 4),
        "median": round(float(np.median(resid_native)), 4),
        "p95": round(float(np.percentile(resid_native, 95)), 4),
        "p99": round(float(np.percentile(resid_native, 99)), 4),
        "undecodable_fraction": round(undecodable, 6),
    }
    depth_range = {
        "min": round(float(depth_base.min()), 6),
        "p02": round(float(p02), 6),
        "p50": round(float(p50), 6),
        "p98": round(float(p98), 6),
        "max": round(float(depth_base.max()), 6),
        "span_p02_p98": round(float(p98 - p02), 6),
    }
    exported = [
        handoff_job.record_exported(out_dir, depth_path, "depth_16bit"),
        handoff_job.record_exported(out_dir, preview_path, "depth_preview"),
    ]
    return {
        "schema_version": handoff_job.UNPACK_REPORT_SCHEMA,
        "kind": "depth",
        "note": handoff_job.UNPACK_NOTE,
        "request_sha256": request_sha,
        "result_tool": result["tool"],
        "base_size": [bw, bh],
        "output_size": [ow, oh],
        "source_file": src_item["file"],
        "source_mode": orig_mode,
        "encoding_detected": encoding,
        "near": near,
        "colormap_fit_rgb": fits,
        "warnings": warnings,
        "lut_residual_rgb": lut_residual,
        "depth_range": depth_range,
        "depth_16bit": "depth_16bit.png",
        "preview": "depth_preview.png",
        "outputs": exported,
    }
