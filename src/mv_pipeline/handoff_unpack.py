"""`mv handoff unpack`: `layers` / `cutout` / `upscale` / `depth` / `normal` の結果を下流（`fx`・`mv fx masks`・`mv fx quick`）で使える形へ展開し、機械的な数値と確認画像を出す。

- 合否や絵の良し悪しは判定しない（数値と確認用の絵だけを記録する）。
- ネットワーク通信は行わない。`cv2` は使わず Pillow + NumPy だけで動く。
- `layers`:
  - `layer_00` が不透明な背景のときは、前景マスク和集合の穴（`hole_margin_px` で膨張）だけ `layer_00` を入れ、
    穴の外は元の `base` の画素をビット単位で残した `background_plate.png` を書く。
  - 各前景層のアルファマスク（`mask_layer_NN.png`・`mask_foreground_union.png`）と、層ごとの色分け＋一覧の
    確認画像（`layers_preview.png`）を書く。
  - 層ごとの面積・半透明割合・bbox・層同士の重なり、順/逆順での再合成差、背景の穴外ドリフトを数える。
- `cutout`:
  - 低アルファごみ（`alpha < alpha_threshold`、既定 16）を 0 に切った透過 PNG（`cutout_clean.png`）と、
    `base` 寸法の 8bit アルファマスク（`mask_cutout.png`）、市松背景の確認画像（`cutout_preview.png`）を書く。
  - 面積・半透明割合・除去画素数・不透明領域での元絵との色差・位置ずれを数える。
- `upscale`:
  - 64px 刻みの丸め等で元絵から縦横比がずれた超解像出力を元絵の縦横比（偶数寸法）へ戻した `upscaled_aligned.png` と、
    中央部 1:1 拡大比較の確認画像（`upscale_preview.png`）を書く。
  - 倍率・縦横比誤差・`fx` 1% 互換判定・元解像度への面積平均（`BOX`）縮小戻し差（`mae`/`median`/`p95`/`p99`/`max`）と位置ずれを数える。
- `depth`:
  - 色符号化（Turbo / レインボー RGB）またはグレースケールの深度画像を `base` 寸法の 16 bit グレースケール PNG
    （`depth_16bit.png`、手前 = 白 = 65535、`fx` の `assets.depth` 向け）へ復号し、比較画像（`depth_preview.png`）を書く。
  - 推定符号化種別・Turbo 曲線からの残差（復号困難画素割合）・深度値域を数える。
- `normal`:
  - カメラ空間法線マップ（`[-1,1] → [0,255]`）の単位ベクトル長・`z > 0` 割合を計測し、
    正規化した `base` 寸法の `normal_unit.png` と簡易陰影の確認画像（`normal_preview.png`）を書く。
"""
from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from . import handoff_job
from .io import PipelineError, atomic_json, sha256

UNPACK_REPORT_SCHEMA = "image-job-unpack/0.1"
UNPACK_REPORT_NAME = "unpack_report.json"
DEFAULT_ALPHA_THRESHOLD = 16
DEFAULT_HOLE_MARGIN_PX = 12
DEFAULT_SHIFT_RADIUS = 3
OPAQUE_BG_RATIO = 0.98
NOTE = "数値は機械計測の記録だけで、絵の良し悪しや合否は判定しません。"

_LAYER_PALETTE = (
    (255, 92, 92),
    (80, 210, 120),
    (90, 165, 255),
    (255, 200, 70),
    (210, 110, 255),
    (75, 225, 220),
    (255, 140, 70),
    (185, 235, 90),
)


def _resize_to(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    if image.size == target_size:
        return image
    tw, th = target_size
    shrinking = image.width > tw or image.height > th
    resample = Image.Resampling.BOX if shrinking else Image.Resampling.BICUBIC
    return image.resize((tw, th), resample)


def _dilate_binary(mask_u8: np.ndarray, radius: int) -> np.ndarray:
    """0/255 の 2 値マスクを最大値フィルタで radius 画素ほど膨らませる（Pillow のみ）。"""
    if radius <= 0:
        return mask_u8
    img = Image.fromarray(mask_u8, mode="L")
    remaining = int(radius)
    while remaining > 0:
        step = min(remaining, 6)
        img = img.filter(ImageFilter.MaxFilter(2 * step + 1))
        remaining -= step
    return np.asarray(img, dtype=np.uint8)


class _Difference(TypedDict):
    mae: float
    median: float
    p95: float
    max: float


class _Recomposition(_Difference):
    order: list[int]
    space: str


def _diff_stats(diff_values: np.ndarray) -> _Difference:
    if diff_values.size == 0:
        return {"mae": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mae": round(float(diff_values.mean()), 4),
        "median": round(float(np.median(diff_values)), 4),
        "p95": round(float(np.percentile(diff_values, 95)), 4),
        "max": round(float(diff_values.max()), 4),
    }


def _best_shift(a_rgb: np.ndarray, b_rgb: np.ndarray, mask: np.ndarray, radius: int) -> dict:
    """mask 上で |a_rgb - b_rgb| の平均が最小になる平行移動 (dx, dy) を [-radius, +radius]^2 で探す。"""
    if not mask.any():
        return {"dx": 0, "dy": 0, "mae": 0.0}
    h, w = mask.shape
    # 大きい画像でも軽快に動くよう、最大辺 > 960 は 2 画素間引きで粗探索してから近傍だけ精査する
    stride = 2 if max(h, w) > 960 else 1
    sa = a_rgb[::stride, ::stride]
    sb = b_rgb[::stride, ::stride]
    sm = mask[::stride, ::stride]
    sh, sw = sm.shape
    sr = radius // stride

    best_err = float(np.abs(sa[sm] - sb[sm]).mean()) if sm.any() else float("inf")
    best_dx, best_dy = 0, 0
    for dy in range(-min(sr, sh - 1), min(sr, sh - 1) + 1):
        for dx in range(-min(sr, sw - 1), min(sr, sw - 1) + 1):
            if dx == dy == 0:
                continue
            ys = slice(max(0, dy), sh + min(0, dy))
            xs = slice(max(0, dx), sw + min(0, dx))
            oys = slice(max(0, -dy), sh + min(0, -dy))
            oxs = slice(max(0, -dx), sw + min(0, -dx))
            m = sm[ys, xs]
            if not m.any():
                continue
            err = float(np.abs(sa[ys, xs][m] - sb[oys, oxs][m]).mean())
            if err < best_err:
                best_err, best_dx, best_dy = err, dx * stride, dy * stride

    if stride > 1:
        # 粗探索で見つけた位置の周囲 [-1, +1] を原寸で精査
        cx, cy = best_dx, best_dy
        best_dx, best_dy = 0, 0
        best_err = float(np.abs(a_rgb[mask] - b_rgb[mask]).mean())
        for dy in range(max(-radius, cy - 1, 1 - h), min(radius, cy + 1, h - 1) + 1):
            for dx in range(max(-radius, cx - 1, 1 - w), min(radius, cx + 1, w - 1) + 1):
                if dx == dy == 0:
                    continue
                ys = slice(max(0, dy), h + min(0, dy))
                xs = slice(max(0, dx), w + min(0, dx))
                oys = slice(max(0, -dy), h + min(0, -dy))
                oxs = slice(max(0, -dx), w + min(0, -dx))
                m = mask[ys, xs]
                if not m.any():
                    continue
                err = float(np.abs(a_rgb[ys, xs][m] - b_rgb[oys, oxs][m]).mean())
                if err < best_err:
                    best_err, best_dx, best_dy = err, dx, dy

    return {"dx": int(best_dx), "dy": int(best_dy), "mae": round(float(best_err), 4)}


def _alpha_metrics(alpha: np.ndarray, alpha_threshold: int) -> dict:
    h, w = alpha.shape
    active = alpha >= max(1, alpha_threshold)
    ys, xs = np.nonzero(active)
    if xs.size > 0:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bbox_px = [x0, y0, x1, y1]
        bbox_norm = [round(x0 / w, 6), round(y0 / h, 6), round(x1 / w, 6), round(y1 / h, 6)]
    else:
        bbox_px = None
        bbox_norm = None
    return {
        "area_fraction": round(float(active.mean()), 6),
        "opaque_fraction": round(float((alpha >= 240).mean()), 6),
        "semi_fraction": round(float(((alpha > 0) & (alpha < 255)).mean()), 6),
        "low_alpha_noise_fraction": round(float(((alpha > 0) & (alpha < alpha_threshold)).mean()), 6),
        "bbox_px": bbox_px,
        "bbox_norm": bbox_norm,
    }


def _checkerboard(size: tuple[int, int], tile: int = 16) -> Image.Image:
    w, h = size
    yy, xx = np.indices((h, w))
    chk = ((xx // tile) + (yy // tile)) % 2
    cb = np.empty((h, w, 3), dtype=np.uint8)
    cb[chk == 0] = (54, 56, 64)
    cb[chk == 1] = (76, 78, 88)
    return Image.fromarray(cb, mode="RGB").convert("RGBA")


def _record_exported(out_dir: Path, path: Path, role: str) -> dict:
    with Image.open(path) as img:
        w, h = img.size
        mode = img.mode
        if mode.startswith("I"):
            import hashlib
            raw_bytes = np.asarray(img, dtype=np.uint16).tobytes()
            pix_sha = hashlib.sha256(f"I;16:{w}x{h}:".encode("ascii") + raw_bytes).hexdigest()
        else:
            pix_sha = handoff_job.pixel_sha256(path)
    return {
        "file": path.resolve().relative_to(out_dir.resolve()).as_posix(),
        "role": role,
        "size": [int(w), int(h)],
        "mode": mode,
        "sha256": sha256(path),
        "pixel_sha256": pix_sha,
    }


def _save_layers_preview(
    out_path: Path,
    base_rgb: np.ndarray,
    layer_images: list[Image.Image],
    layer_modes: list[str],
    layer_stats: list[dict],
    fg_indices: list[int],
    alpha_threshold: int,
) -> None:
    """色分けした前景層の重なり図（上段）＋全層の市松サムネイル一覧（下段）を 1 枚の PNG に書く。"""
    bh, bw = base_rgb.shape[:2]
    # 上段: 元絵を暗めにして各前景層を別色で薄く載せる
    overlay = base_rgb.astype(np.float32) * 0.45
    for k, idx in enumerate(fg_indices):
        color = np.array(_LAYER_PALETTE[k % len(_LAYER_PALETTE)], dtype=np.float32)
        im_base = _resize_to(layer_images[idx], (bw, bh))
        a = np.asarray(im_base.getchannel("A"), dtype=np.float32) / 255.0
        a = np.where(a >= (alpha_threshold / 255.0), a, 0.0)
        w = (a * 0.55)[..., None]
        overlay = overlay * (1.0 - w) + color * w
    top_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")

    # プレビュー全体幅は最大 1200 px に収める
    max_w = 1200
    top_w = min(bw, max_w)
    top_h = max(64, int(round(bh * (top_w / bw))))
    top_img = top_img.resize((top_w, top_h), Image.Resampling.LANCZOS)

    n = len(layer_images)
    cols = min(max(1, n), 3)
    rows = (n + cols - 1) // cols
    pad = 10
    tw = max(120, (top_w - pad * (cols + 1)) // cols)
    th = max(68, int(round(bh * (tw / bw))))
    header_h = 26
    canvas_w = max(top_w + pad * 2, cols * tw + pad * (cols + 1))
    canvas_h = pad + header_h + top_h + pad + rows * (th + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 25, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, pad + 4), f"layers overview ({n} layers; colored foreground silhouettes)", fill=(235, 238, 245))
    canvas.paste(top_img, (pad, pad + header_h))

    # 凡例（前景層のみ）
    lx = pad + 8
    ly = pad + header_h + 8
    for k, idx in enumerate(fg_indices):
        col = _LAYER_PALETTE[k % len(_LAYER_PALETTE)]
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=col)
        label = f"layer_{idx:02d} ({layer_stats[idx]['area_fraction'] * 100:.1f}%)"
        draw.rectangle([lx + 18, ly - 1, lx + 145, ly + 15], fill=(15, 16, 20))
        draw.text((lx + 22, ly + 1), label, fill=(240, 240, 245))
        ly += 20

    cb = _checkerboard((tw, th), tile=12)
    grid_y0 = pad + header_h + top_h + pad
    for idx, lim in enumerate(layer_images):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = grid_y0 + r * (th + pad)
        thumb = lim.resize((tw, th), Image.Resampling.LANCZOS)
        tile_rgb = Image.alpha_composite(cb, thumb).convert("RGB")
        canvas.paste(tile_rgb, (x0, y0))
        tag = f"layer_{idx:02d} {layer_modes[idx]} {layer_stats[idx]['area_fraction'] * 100:.1f}%"
        draw.rectangle([x0 + 4, y0 + 4, min(x0 + tw - 4, x0 + 190), y0 + 22], fill=(15, 16, 20))
        draw.text((x0 + 8, y0 + 7), tag, fill=(240, 240, 245))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _unpack_layers(
    packet_dir: Path,
    request: dict,
    request_sha: str,
    result: dict,
    base_path: Path,
    out_dir: Path,
    alpha_threshold: int,
    hole_margin_px: int,
    shift_radius: int,
) -> dict:
    with Image.open(base_path) as bimg:
        base_rgba_img = bimg.convert("RGBA")
        base_has_alpha = bool((np.asarray(base_rgba_img.getchannel("A")) < 255).any())
        base_rgb = np.asarray(base_rgba_img.convert("RGB"), dtype=np.uint8)
        base_rgba = np.asarray(base_rgba_img, dtype=np.float32)
        bw, bh = base_rgba_img.size

    layer_images: list[Image.Image] = []
    layer_modes: list[str] = []
    layer_stats: list[dict] = []
    for idx, item in enumerate(result["outputs"]):
        lpath = handoff_job._safe_packet_file(packet_dir, item["file"])
        with Image.open(lpath) as raw:
            orig_mode = raw.mode
            rgba = ImageOps.exif_transpose(raw).convert("RGBA")
        alpha_native = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        metrics = _alpha_metrics(alpha_native, alpha_threshold)
        layer_images.append(rgba)
        layer_modes.append(orig_mode)
        layer_stats.append({
            "index": idx,
            "file": item["file"],
            "size": [rgba.width, rgba.height],
            "mode": orig_mode,
            **metrics,
        })

    l0_opaque_ratio = float((np.asarray(layer_images[0].getchannel("A")) >= 240).mean())
    layer_00_is_background = l0_opaque_ratio > OPAQUE_BG_RATIO and len(layer_images) >= 2
    fg_indices = list(range(1, len(layer_images))) if layer_00_is_background else list(range(len(layer_images)))

    exported: list[dict] = []
    fg_masks_base: dict[int, np.ndarray] = {}
    fg_union = np.zeros((bh, bw), dtype=np.uint8)

    for idx in fg_indices:
        resized = _resize_to(layer_images[idx], (bw, bh))
        alpha_u8 = np.asarray(resized.getchannel("A"), dtype=np.uint8).copy()
        alpha_u8[alpha_u8 < alpha_threshold] = 0
        fg_masks_base[idx] = alpha_u8
        fg_union = np.maximum(fg_union, alpha_u8)
        mpath = out_dir / f"mask_layer_{idx:02d}.png"
        handoff_job._save_clean_png(Image.fromarray(alpha_u8, mode="L"), mpath)
        exported.append(_record_exported(out_dir, mpath, f"mask_layer_{idx:02d}"))

    union_path = out_dir / "mask_foreground_union.png"
    handoff_job._save_clean_png(Image.fromarray(fg_union, mode="L"), union_path)
    exported.append(_record_exported(out_dir, union_path, "mask_foreground_union"))

    # 前景層同士の重なり（base 寸法）
    overlaps = []
    for i_pos, i_idx in enumerate(fg_indices):
        mi = fg_masks_base[i_idx] > 0
        for j_idx in fg_indices[i_pos + 1:]:
            mj = fg_masks_base[j_idx] > 0
            ov = float((mi & mj).mean())
            if ov > 0.0:
                overlaps.append({"layers": [i_idx, j_idx], "overlap_fraction": round(ov, 6)})

    # 背景の板（layer_00 が不透明背景のときだけ、穴の領域に layer_00・穴の外は元の base をビット単位で残す）
    background_plate_info = None
    background_drift = None
    if layer_00_is_background:
        l0_base_rgb = np.asarray(_resize_to(layer_images[0].convert("RGB"), (bw, bh)), dtype=np.uint8)
        hole_bin = (fg_union > 0).astype(np.uint8) * 255
        if hole_bin.any():
            dilated = _dilate_binary(hole_bin, hole_margin_px)
            if hole_margin_px > 0:
                weight_img = Image.fromarray(dilated, mode="L").filter(ImageFilter.GaussianBlur(radius=2.0))
                weight = np.asarray(weight_img, dtype=np.float32) / 255.0
            else:
                weight = (dilated > 0).astype(np.float32)
            blended = base_rgb.astype(np.float32) * (1.0 - weight[..., None]) + l0_base_rgb.astype(np.float32) * weight[..., None]
            plate_u8 = np.clip(np.round(blended), 0, 255).astype(np.uint8)
            # weight == 0 の画素は元の base_rgb をビット単位でそのまま写す
            zero = weight == 0.0
            plate_u8[zero] = base_rgb[zero]
        else:
            plate_u8 = base_rgb.copy()

        bg_path = out_dir / "background_plate.png"
        handoff_job._save_clean_png(Image.fromarray(plate_u8, mode="RGB"), bg_path)
        background_plate_info = _record_exported(out_dir, bg_path, "background_plate")
        exported.append(background_plate_info)

        outside_mask = fg_union == 0
        bg_diff = np.abs(l0_base_rgb.astype(np.float32) - base_rgb.astype(np.float32))[outside_mask]
        background_drift = {
            "outside_fraction": round(float(outside_mask.mean()), 6),
            **_diff_stats(bg_diff),
            "best_shift_px": _best_shift(l0_base_rgb.astype(np.float32), base_rgb.astype(np.float32), outside_mask, shift_radius),
        }

    # 再合成の差（順方向・逆方向の両方を計測）
    native_size = layer_images[0].size
    aligned_native = [im if im.size == native_size else _resize_to(im, native_size) for im in layer_images]
    if layer_00_is_background:
        orders = {
            "forward": list(range(len(aligned_native))),
            "reverse": [0] + list(range(len(aligned_native) - 1, 0, -1)),
        }
    else:
        orders = {
            "forward": list(range(len(aligned_native))),
            "reverse": list(range(len(aligned_native) - 1, -1, -1)),
        }

    recomp_metrics: dict[str, _Recomposition] = {}
    for name, order in orders.items():
        canvas = Image.new("RGBA", native_size, (0, 0, 0, 0))
        for idx in order:
            canvas = Image.alpha_composite(canvas, aligned_native[idx])
        down = _resize_to(canvas, (bw, bh))
        if base_has_alpha and not layer_00_is_background:
            down_rgba = np.asarray(down, dtype=np.float32)
            active = np.maximum(base_rgba[..., 3], down_rgba[..., 3]) >= max(1, alpha_threshold)
            diff_vals = np.abs(down_rgba - base_rgba)[active]
            recomp_metrics[name] = {"order": order, "space": "RGBA", **_diff_stats(diff_vals)}
        else:
            down_rgb = np.asarray(down.convert("RGB"), dtype=np.float32)
            diff_vals = np.abs(down_rgb - base_rgb.astype(np.float32))
            recomp_metrics[name] = {"order": order, "space": "RGB", **_diff_stats(diff_vals)}

    lower_diff_order = "forward" if recomp_metrics["forward"]["mae"] <= recomp_metrics["reverse"]["mae"] else "reverse"

    preview_path = out_dir / "layers_preview.png"
    _save_layers_preview(preview_path, base_rgb, layer_images, layer_modes, layer_stats, fg_indices, alpha_threshold)
    exported.append(_record_exported(out_dir, preview_path, "layers_preview"))

    return {
        "schema_version": UNPACK_REPORT_SCHEMA,
        "kind": "layers",
        "note": NOTE,
        "request_sha256": request_sha,
        "result_tool": result["tool"],
        "base_size": [bw, bh],
        "alpha_threshold": alpha_threshold,
        "hole_margin_px": hole_margin_px,
        "layer_count": len(layer_images),
        "layer_00_is_background": layer_00_is_background,
        "foreground_indices": fg_indices,
        "layers": layer_stats,
        "overlaps": overlaps,
        "recomposition": {
            **recomp_metrics,
            "lower_diff_order": lower_diff_order,
        },
        "background_drift_outside_foreground": background_drift,
        "background_plate": background_plate_info["file"] if background_plate_info else None,
        "preview": "layers_preview.png",
        "outputs": exported,
    }


def _unpack_cutout(
    packet_dir: Path,
    request: dict,
    request_sha: str,
    result: dict,
    base_path: Path,
    out_dir: Path,
    alpha_threshold: int,
    shift_radius: int,
) -> dict:
    with Image.open(base_path) as bimg:
        base_rgb = np.asarray(bimg.convert("RGB"), dtype=np.uint8)
        bw, bh = bimg.size

    src_item = result["outputs"][0]
    src_path = handoff_job._safe_packet_file(packet_dir, src_item["file"])
    with Image.open(src_path) as raw:
        orig_mode = raw.mode
        rgba_img = ImageOps.exif_transpose(raw).convert("RGBA")

    rgba = np.asarray(rgba_img, dtype=np.uint8).copy()
    raw_alpha = rgba[..., 3]
    raw_metrics = _alpha_metrics(raw_alpha, alpha_threshold)
    low_noise_mask = (raw_alpha > 0) & (raw_alpha < alpha_threshold)
    cleaned_pixels = int(low_noise_mask.sum())

    # alpha < alpha_threshold を 0 に切り、完全透明画素の RGB も 0 にして縮小時の色滲みを防ぐ
    rgba[..., 3][raw_alpha < alpha_threshold] = 0
    rgba[rgba[..., 3] == 0, :3] = 0

    clean_img = Image.fromarray(rgba, mode="RGBA")
    clean_path = out_dir / "cutout_clean.png"
    handoff_job._save_clean_png(clean_img, clean_path)

    # base 寸法の 8bit L マスク（mv fx masks / fx-shot/0.4 向け）
    down_clean = _resize_to(clean_img, (bw, bh))
    down_rgba = np.asarray(down_clean, dtype=np.uint8)
    mask_u8 = down_rgba[..., 3].copy()
    mask_u8[mask_u8 < alpha_threshold] = 0
    mask_path = out_dir / "mask_cutout.png"
    handoff_job._save_clean_png(Image.fromarray(mask_u8, mode="L"), mask_path)

    # 市松背景の確認画像
    max_w = 1200
    pw = min(clean_img.width, max_w)
    ph = max(64, int(round(clean_img.height * (pw / clean_img.width))))
    preview_img = Image.alpha_composite(_checkerboard((pw, ph), tile=16), clean_img.resize((pw, ph), Image.Resampling.LANCZOS)).convert("RGB")
    preview_path = out_dir / "cutout_preview.png"
    handoff_job._save_clean_png(preview_img, preview_path)

    # 不透明領域（alpha >= 240）の元絵との色差・位置ずれ
    opaque = down_rgba[..., 3] >= 240
    down_rgb_f = down_rgba[..., :3].astype(np.float32)
    base_rgb_f = base_rgb.astype(np.float32)
    color_diff = np.abs(down_rgb_f - base_rgb_f)[opaque]
    opaque_color = {
        "opaque_base_fraction": round(float(opaque.mean()), 6),
        **_diff_stats(color_diff),
        "best_shift_px": _best_shift(down_rgb_f, base_rgb_f, opaque, shift_radius),
    }

    exported = [
        _record_exported(out_dir, clean_path, "cutout_clean"),
        _record_exported(out_dir, mask_path, "mask_cutout"),
        _record_exported(out_dir, preview_path, "cutout_preview"),
    ]

    return {
        "schema_version": UNPACK_REPORT_SCHEMA,
        "kind": "cutout",
        "note": NOTE,
        "request_sha256": request_sha,
        "result_tool": result["tool"],
        "base_size": [bw, bh],
        "output_size": [clean_img.width, clean_img.height],
        "source_file": src_item["file"],
        "source_mode": orig_mode,
        "alpha_threshold": alpha_threshold,
        "cleaned_pixels": cleaned_pixels,
        **raw_metrics,
        "opaque_color_vs_base": opaque_color,
        "cutout_clean": "cutout_clean.png",
        "mask": "mask_cutout.png",
        "preview": "cutout_preview.png",
        "outputs": exported,
    }


def _unpack_upscale(
    packet_dir: Path,
    request_sha: str,
    result: dict,
    base_path: Path,
    out_dir: Path,
    shift_radius: int,
) -> dict:
    with Image.open(base_path) as bimg:
        base_rgb_img = bimg.convert("RGB")
        base_rgb = np.asarray(base_rgb_img, dtype=np.float32)
        bw, bh = base_rgb_img.size

    src_item = result["outputs"][0]
    src_path = handoff_job._safe_packet_file(packet_dir, src_item["file"])
    with Image.open(src_path) as raw:
        orig_mode = raw.mode
        up_img = ImageOps.exif_transpose(raw)
        if up_img.has_transparency_data and up_img.mode not in ("RGBA", "LA"):
            up_img = up_img.convert("RGBA")
        elif up_img.mode not in ("L", "LA", "RGB", "RGBA", "I;16"):
            up_img = up_img.convert("RGB")
    uw, uh = up_img.size

    base_aspect = bw / max(1, bh)
    out_aspect = uw / max(1, uh)
    aspect_err = abs(out_aspect - base_aspect) / base_aspect
    fx_aspect_ok = abs(uw * bh - bw * uh) <= 0.01 * bw * uh

    # 64px 丸め等で縦横比がずれている場合は、短倍率基準で元絵と同じ縦横比の偶数寸法へ補正した板も書き出す
    min_scale = min(uw / bw, uh / bh)
    aligned_w = max(2, 2 * int(round((bw * min_scale) / 2.0)))
    aligned_h = max(2, 2 * int(round((bh * min_scale) / 2.0)))
    aspect_corrected = aspect_err > 1e-4 and (aligned_w, aligned_h) != (uw, uh)
    aligned_img = up_img.resize((aligned_w, aligned_h), Image.Resampling.LANCZOS) if aspect_corrected else up_img
    aligned_path = out_dir / "upscaled_aligned.png"
    handoff_job._save_clean_png(aligned_img, aligned_path, mode=aligned_img.mode)

    # 元解像度へ面積平均 (BOX) で縮小戻しした差を計測
    down_raw = np.asarray(up_img.convert("RGB").resize((bw, bh), Image.Resampling.BOX), dtype=np.float32)
    diff_raw = np.abs(down_raw - base_rgb)
    full_mask = np.ones((bh, bw), dtype=bool)
    raw_stats = {
        **_diff_stats(diff_raw),
        "p99": round(float(np.percentile(diff_raw, 99)), 4),
        "best_shift_px": _best_shift(down_raw, base_rgb, full_mask, shift_radius),
    }

    if aspect_corrected:
        down_aligned = np.asarray(aligned_img.convert("RGB").resize((bw, bh), Image.Resampling.BOX), dtype=np.float32)
        diff_aligned = np.abs(down_aligned - base_rgb)
        aligned_stats = {
            **_diff_stats(diff_aligned),
            "p99": round(float(np.percentile(diff_aligned, 99)), 4),
            "best_shift_px": _best_shift(down_aligned, base_rgb, full_mask, shift_radius),
        }
    else:
        aligned_stats = dict(raw_stats)

    # 中央部の 1:1 拡大比較プレビュー（左: 元絵 bicubic / 右: upscaled_aligned.png）
    aw, ah = aligned_img.size
    tw = min(aw, 560, max(16, round(aw * 0.30)))
    th = min(ah, 560, max(16, round(ah * 0.30)))
    x0, y0 = (aw - tw) // 2, (ah - th) // 2
    crop_up = aligned_img.crop((x0, y0, x0 + tw, y0 + th)).convert("RGB")
    base_box = (x0 * bw / aw, y0 * bh / ah, (x0 + tw) * bw / aw, (y0 + th) * bh / ah)
    crop_base = base_rgb_img.resize((tw, th), Image.Resampling.BICUBIC, box=base_box)

    pad = 12
    header_h = 28
    prev = Image.new("RGB", (tw * 2 + pad * 3, th + header_h + pad * 2), (24, 25, 30))
    prev.paste(crop_base, (pad, pad + header_h))
    prev.paste(crop_up, (pad * 2 + tw, pad + header_h))
    draw = ImageDraw.Draw(prev)
    draw.text((pad, pad + 6), f"base bicubic ({bw}x{bh})", fill=(235, 220, 175))
    draw.text((pad * 2 + tw, pad + 6), f"upscaled_aligned ({aw}x{ah})", fill=(165, 240, 190))
    preview_path = out_dir / "upscale_preview.png"
    handoff_job._save_clean_png(prev, preview_path)

    exported = [
        _record_exported(out_dir, aligned_path, "upscaled_aligned"),
        _record_exported(out_dir, preview_path, "upscale_preview"),
    ]

    return {
        "schema_version": UNPACK_REPORT_SCHEMA,
        "kind": "upscale",
        "note": NOTE,
        "request_sha256": request_sha,
        "result_tool": result["tool"],
        "base_size": [bw, bh],
        "output_size": [uw, uh],
        "aligned_size": [aw, ah],
        "source_file": src_item["file"],
        "source_mode": orig_mode,
        "scale_x": round(uw / bw, 4),
        "scale_y": round(uh / bh, 4),
        "base_aspect": round(base_aspect, 6),
        "output_aspect": round(out_aspect, 6),
        "aspect_error_fraction": round(aspect_err, 6),
        "fx_aspect_compatible_raw": fx_aspect_ok,
        "aspect_corrected": aspect_corrected,
        "downscale_vs_base_raw": raw_stats,
        "downscale_vs_base_aligned": aligned_stats,
        "upscaled_aligned": "upscaled_aligned.png",
        "preview": "upscale_preview.png",
        "outputs": exported,
    }


def _turbo_lut(samples: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Google Turbo カラーマップ（0=遠景の藍〜1=手前の赤）の多項式近似 LUT を返す。"""
    t = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    v4 = np.stack([np.ones_like(t), t, t ** 2, t ** 3], axis=1)
    v2 = np.stack([t ** 4, t ** 5], axis=1)
    r = v4 @ np.array([0.13572138, 4.61539260, -42.66032258, 132.13108234], dtype=np.float32) + v2 @ np.array([-152.94239396, 59.28637943], dtype=np.float32)
    g = v4 @ np.array([0.09140261, 2.19418839, 4.84296658, -14.18503333], dtype=np.float32) + v2 @ np.array([4.27729857, 2.82956604], dtype=np.float32)
    b = v4 @ np.array([0.10667330, 12.64194608, -60.58204836, 110.36276771], dtype=np.float32) + v2 @ np.array([-89.90310912, 27.34824973], dtype=np.float32)
    lut = np.clip(np.stack([r, g, b], axis=1), 0.0, 1.0)
    return t, lut


def _decode_turbo_rgb(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RGB (H, W, 3) uint8 を Turbo 曲線へ最近傍射影し、(depth_01 float32 (H,W), residual_rgb float32 (H,W)) を返す。"""
    h, w, _ = rgb_u8.shape
    t_vals, lut = _turbo_lut(256)
    lut255 = lut * np.float32(255.0)
    flat = rgb_u8.reshape(-1, 3).astype(np.float32)
    # 量子化キャッシュ: 同じ RGB 8bit 組は多いが、チャンク行列積 ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c が高速
    c_sq = (lut255 * lut255).sum(axis=1)[None, :]
    n = flat.shape[0]
    depth = np.empty(n, dtype=np.float32)
    resid = np.empty(n, dtype=np.float32)
    chunk = 65536
    for s in range(0, n, chunk):
        x = flat[s:s + chunk]
        d2 = np.maximum(0.0, (x * x).sum(axis=1, keepdims=True) + c_sq - 2.0 * (x @ lut255.T))
        idx = d2.argmin(axis=1)
        depth[s:s + chunk] = t_vals[idx]
        resid[s:s + chunk] = np.sqrt(d2[np.arange(x.shape[0]), idx])
    return depth.reshape(h, w), resid.reshape(h, w)


def _unpack_depth(
    packet_dir: Path,
    request: dict,
    request_sha: str,
    result: dict,
    base_path: Path,
    out_dir: Path,
) -> dict:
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
                depth_native, resid_native = _decode_turbo_rgb(rgb_u8)
                encoding = "turbo_rgb"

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
        _record_exported(out_dir, depth_path, "depth_16bit"),
        _record_exported(out_dir, preview_path, "depth_preview"),
    ]
    return {
        "schema_version": UNPACK_REPORT_SCHEMA,
        "kind": "depth",
        "note": NOTE,
        "request_sha256": request_sha,
        "result_tool": result["tool"],
        "base_size": [bw, bh],
        "output_size": [ow, oh],
        "source_file": src_item["file"],
        "source_mode": orig_mode,
        "encoding_detected": encoding,
        "lut_residual_rgb": lut_residual,
        "depth_range": depth_range,
        "depth_16bit": "depth_16bit.png",
        "preview": "depth_preview.png",
        "outputs": exported,
    }


def _unpack_normal(
    packet_dir: Path,
    request: dict,
    request_sha: str,
    result: dict,
    base_path: Path,
    out_dir: Path,
) -> dict:
    with Image.open(base_path) as bimg:
        bw, bh = bimg.size

    src_item = result["outputs"][0]
    src_path = handoff_job._safe_packet_file(packet_dir, src_item["file"])
    with Image.open(src_path) as raw:
        orig_mode = raw.mode
        rgb_img = ImageOps.exif_transpose(raw).convert("RGB")
    ow, oh = rgb_img.size
    arr = np.asarray(rgb_img, dtype=np.float32)
    vec = (arr / np.float32(127.5)) - np.float32(1.0)
    norm = np.linalg.norm(vec, axis=2)
    unit_norm_stats = {
        "mean": round(float(norm.mean()), 4),
        "p05": round(float(np.percentile(norm, 5)), 4),
        "p50": round(float(np.median(norm)), 4),
        "p95": round(float(np.percentile(norm, 95)), 4),
        "within_015_fraction": round(float((np.abs(norm - 1.0) < 0.15).mean()), 6),
        "z_positive_fraction": round(float((vec[..., 2] > 0.0).mean()), 6),
    }

    # base 寸法へリサイズしてから単位ベクトルへ再正規化したカメラ空間法線 PNG を書き出す
    if (ow, oh) != (bw, bh):
        vec_b = np.stack([np.asarray(_resize_to(Image.fromarray(vec[..., i]), (bw, bh)))
                          for i in range(3)], axis=2)
    else:
        vec_b = vec
    n_b = np.linalg.norm(vec_b, axis=2, keepdims=True)
    # 各成分の 8bit 量子化誤差 (1/255) 内の方向は不定。前向きの単位法線にする。
    valid_direction = n_b > np.sqrt(3.0) / 255.0 + 1e-6
    safe_n = np.where(valid_direction, n_b, 1.0)
    unit_v = np.where(valid_direction, vec_b / safe_n, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    unit_u8 = np.clip(np.round((unit_v + 1.0) * 127.5), 0, 255).astype(np.uint8)
    unit_path = out_dir / "normal_unit.png"
    handoff_job._save_clean_png(Image.fromarray(unit_u8, mode="RGB"), unit_path)

    # 簡易 Lambertian 陰影プレビュー（左上からの仮想平行光）
    light_dir = np.array([-0.40, 0.50, 0.768], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    lambert = np.clip((unit_v * light_dir[None, None, :]).sum(axis=2), 0.0, 1.0)
    shade_u8 = np.clip(np.round((0.15 + 0.85 * lambert) * 255.0), 0, 255).astype(np.uint8)
    tw = min(bw, 560)
    th = max(64, int(round(bh * (tw / bw))))
    left_im = Image.fromarray(unit_u8, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
    right_im = Image.fromarray(shade_u8, mode="L").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
    pad, header_h = 12, 26
    prev = Image.new("RGB", (tw * 2 + pad * 3, th + header_h + pad * 2), (24, 25, 30))
    prev.paste(left_im, (pad, pad + header_h))
    prev.paste(right_im, (pad * 2 + tw, pad + header_h))
    draw = ImageDraw.Draw(prev)
    draw.text((pad, pad + 5), f"normal_unit ({bw}x{bh})", fill=(235, 220, 175))
    draw.text((pad * 2 + tw, pad + 5), "Lambertian shading check", fill=(165, 240, 190))
    preview_path = out_dir / "normal_preview.png"
    handoff_job._save_clean_png(prev, preview_path)

    exported = [
        _record_exported(out_dir, unit_path, "normal_unit"),
        _record_exported(out_dir, preview_path, "normal_preview"),
    ]
    return {
        "schema_version": UNPACK_REPORT_SCHEMA,
        "kind": "normal",
        "note": NOTE,
        "request_sha256": request_sha,
        "result_tool": result["tool"],
        "base_size": [bw, bh],
        "output_size": [ow, oh],
        "source_file": src_item["file"],
        "source_mode": orig_mode,
        "unit_norm": unit_norm_stats,
        "normal_unit": "normal_unit.png",
        "preview": "normal_preview.png",
        "outputs": exported,
    }


def unpack_packet(
    packet_or_job,
    *,
    out=None,
    result_path=None,
    alpha_threshold: int = DEFAULT_ALPHA_THRESHOLD,
    hole_margin_px: int = DEFAULT_HOLE_MARGIN_PX,
    shift_radius: int = DEFAULT_SHIFT_RADIUS,
):
    """完了済みの layers / cutout / upscale / depth / normal パケットを展開し、下流素材・確認画像・数値記録を書き出す。

    → (report_dict, out_dir)
    """
    if not (0 <= int(alpha_threshold) <= 255):
        raise PipelineError(f"--alpha-threshold は 0〜255 の整数にしてください: {alpha_threshold}")
    if int(hole_margin_px) < 0:
        raise PipelineError(f"--hole-margin は 0 以上の整数にしてください: {hole_margin_px}")
    if not (0 <= int(shift_radius) <= 8):
        raise PipelineError(f"--shift-radius は 0〜8 の整数にしてください: {shift_radius}")

    packet_dir, request, request_sha = handoff_job._load_packet_from_target(packet_or_job)
    kind = request.get("kind")
    if kind not in ("layers", "cutout", "upscale", "depth", "normal"):
        hint = "（edit の検査と復元には mv handoff check --job を使ってください）" if kind == "edit" else ""
        raise PipelineError(f"mv handoff unpack は kind='layers' / 'cutout' / 'upscale' / 'depth' / 'normal' に対応しています（現在: {kind!r}）{hint}")

    res_file = Path(result_path).resolve() if result_path else (packet_dir / handoff_job.RESULT_NAME)
    result = handoff_job.read_result(res_file, request_sha, packet_dir=packet_dir)
    if result["status"] != "ok" or not result["outputs"]:
        raise PipelineError(
            f"結果が ok ではないため展開できません（status={result['status']}, reason={result.get('reason')}）"
        )

    inputs = request.get("inputs") or []
    bases = [item for item in inputs if item.get("role") == "base"]
    if kind == "upscale" and len(inputs) == 1:
        bases = inputs
    if kind == "upscale" and (len(bases) != 1 or len(result["outputs"]) != 1):
        raise PipelineError("upscale の展開には比較対象を一意に決められる元絵 1 枚と出力 1 枚が必要です")
    base_item = next(iter(bases), None)
    if base_item is None:
        raise PipelineError("依頼の束に role='base' の入力がありません")
    base_path = handoff_job._safe_packet_file(packet_dir, base_item["file"])
    if not base_path.is_file():
        raise PipelineError(f"基準画像が見つかりません: {base_path}")

    out_dir = Path(out).resolve() if out else (packet_dir / "unpacked")
    out_dir.mkdir(parents=True, exist_ok=True)

    if kind == "layers":
        report = _unpack_layers(
            packet_dir, request, request_sha, result, base_path, out_dir,
            int(alpha_threshold), int(hole_margin_px), int(shift_radius),
        )
    elif kind == "cutout":
        report = _unpack_cutout(
            packet_dir, request, request_sha, result, base_path, out_dir,
            int(alpha_threshold), int(shift_radius),
        )
    elif kind == "upscale":
        report = _unpack_upscale(
            packet_dir, request_sha, result, base_path, out_dir,
            int(shift_radius),
        )
    elif kind == "depth":
        report = _unpack_depth(
            packet_dir, request, request_sha, result, base_path, out_dir,
        )
    else:
        report = _unpack_normal(
            packet_dir, request, request_sha, result, base_path, out_dir,
        )

    atomic_json(out_dir / UNPACK_REPORT_NAME, report)
    return report, out_dir


def unpack_summary(report: dict, out_dir: Path) -> dict:
    summary = {
        "schema_version": report["schema_version"],
        "kind": report["kind"],
        "note": report["note"],
        "request_sha256": report["request_sha256"],
        "out": str(out_dir),
        "report": str(out_dir / UNPACK_REPORT_NAME),
        "preview": str(out_dir / report["preview"]),
        "outputs": [item["file"] for item in report["outputs"]],
    }
    if report["kind"] == "layers":
        summary["layer_count"] = report["layer_count"]
        summary["layer_00_is_background"] = report["layer_00_is_background"]
        summary["background_plate"] = str(out_dir / report["background_plate"]) if report["background_plate"] else None
        summary["recomposition"] = report["recomposition"]
        summary["background_drift_outside_foreground"] = report["background_drift_outside_foreground"]
    elif report["kind"] == "cutout":
        summary["cutout_clean"] = str(out_dir / report["cutout_clean"])
        summary["mask"] = str(out_dir / report["mask"])
        summary["cleaned_pixels"] = report["cleaned_pixels"]
        summary["area_fraction"] = report["area_fraction"]
        summary["semi_fraction"] = report["semi_fraction"]
        summary["opaque_color_vs_base"] = report["opaque_color_vs_base"]
    elif report["kind"] == "upscale":
        summary["upscaled_aligned"] = str(out_dir / report["upscaled_aligned"])
        summary["output_size"] = report["output_size"]
        summary["aligned_size"] = report["aligned_size"]
        summary["aspect_error_fraction"] = report["aspect_error_fraction"]
        summary["aspect_corrected"] = report["aspect_corrected"]
        summary["downscale_vs_base_raw"] = report["downscale_vs_base_raw"]
    elif report["kind"] == "depth":
        summary["depth_16bit"] = str(out_dir / report["depth_16bit"])
        summary["encoding_detected"] = report["encoding_detected"]
        summary["lut_residual_rgb"] = report["lut_residual_rgb"]
        summary["depth_range"] = report["depth_range"]
    else:
        summary["normal_unit"] = str(out_dir / report["normal_unit"])
        summary["unit_norm"] = report["unit_norm"]
    return summary
