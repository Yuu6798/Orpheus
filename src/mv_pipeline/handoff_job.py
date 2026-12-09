"""画像生成・編集の外部アダプタとの受け渡し（`mv handoff request / run / take`）。

Orpheus 本体はネットワークを呼ばない。依頼の束（request.json と入力 PNG）を書き、
ユーザーが CLI で明示したアダプタ設定（`--adapter`）の argv だけを実行する。
設定は `docs/adapters.md` と `mv inspect --vlm` と同じ形（tool・version・argv・sends_data・timeout_s）で、
`sends_data: true` の設定は `--allow-send` が無いと動かさない（AGENTS.md「依頼のない送信をしない」）。

- 束だけ書く（`mv handoff request`）→ 送る絵と回数・切り出し範囲を事前に確認できる。
- アダプタで送る（`mv handoff run`）→ 同じ依頼の有効な結果があれば黙って送り直さない（`--force` のみ再実行）。
- よそで作った結果を取り込む（`mv handoff take`）→ アプリや別担当が作った絵も、同じ結果形式にして検査へ渡せる。
- 範囲の描き直し（`edit`）で元絵が 2K（2048 px）を超えるときは、範囲のまわりを 1024² または 2048² に切り出して送り、
  受け取った絵を拡縮なしで元絵へ貼り戻す。透過のある元絵は決まった背景色の上に置いて不透明で送り、戻すときに元のアルファを付け直す。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import jsonschema
import numpy as np
from PIL import Image

from . import handoff
from .io import PipelineError, atomic_json, read_json, schema_lines, sha256

JOB_SCHEMA = "image-job/0.1"
REQUEST_SCHEMA = "image-job-request/0.1"
RESULT_SCHEMA = "image-job-result/0.1"

REQUEST_NAME = "request.json"
RESULT_NAME = "result.json"
LOG_NAME = "adapter.log"

KINDS = ("edit", "layers", "cutout", "depth", "normal", "upscale", "generate")
INPUT_ROLES = ("base", "mask", "reference")
IMAGE_SIZES = ("1K", "2K", "4K", "8K")
BACKGROUNDS = ("auto", "opaque", "transparent")
ASPECT_RATIOS = (
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
)
MASK_EDIT_MAX_SIDE = 2048
MASK_EDIT_MIN_SIDE = 512
DEFAULT_CROP_MARGIN = 128
DEFAULT_ALPHA_FILL = (128, 128, 128)
RESULT_STATUSES = ("ok", "blocked", "failed")
TAKE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

JOB_JSON_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "kind"],
    "properties": {
        "schema_version": {"const": JOB_SCHEMA},
        "kind": {"enum": list(KINDS)},
        "prompt": {"type": "string"},
        "inputs": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["role", "path"],
                "properties": {
                    "role": {"enum": list(INPUT_ROLES)},
                    "path": {"type": "string", "minLength": 1},
                    "sha256": {"type": "string", "minLength": 1},
                    "label": {"type": "string"},
                },
                "patternProperties": {"^x_": {}},
                "additionalProperties": False,
            },
        },
        "regions": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
            },
        },
        "regions_width": {"type": ["number", "null"], "exclusiveMinimum": 0},
        "settings": {
            "type": "object",
            "properties": {
                "image_size": {"enum": list(IMAGE_SIZES)},
                "aspect_ratio": {"enum": list(ASPECT_RATIOS)},
                "background": {"enum": list(BACKGROUNDS)},
                "thinking_level": {"enum": ["minimal", "low", "medium", "high"]},
                "layer_names": {"type": "array", "items": {"type": "string", "minLength": 1}},
                "crop_margin": {"type": "integer", "minimum": 0},
                "crop_max_side": {"type": "integer", "minimum": MASK_EDIT_MIN_SIDE, "maximum": MASK_EDIT_MAX_SIDE},
                "alpha_fill": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0, "maximum": 255},
                    "minItems": 3,
                    "maxItems": 3,
                },
            },
            "patternProperties": {"^x_": {}},
            "additionalProperties": False,
        },
        "expected": {
            "type": "object",
            "properties": {
                "count": {"type": "integer", "minimum": 1},
                "min_count": {"type": "integer", "minimum": 1},
                "max_count": {"type": "integer", "minimum": 1},
                "format": {"enum": ["PNG"]},
                "size": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "minItems": 2,
                    "maxItems": 2,
                },
            },
            "patternProperties": {"^x_": {}},
            "additionalProperties": False,
        },
    },
    "patternProperties": {"^x_": {}},
    "additionalProperties": False,
}

RESULT_JSON_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "request_sha256", "status", "tool", "outputs"],
    "properties": {
        "schema_version": {"const": RESULT_SCHEMA},
        "request_sha256": {"type": "string", "minLength": 1},
        "status": {"enum": list(RESULT_STATUSES)},
        "reason": {"type": ["string", "null"]},
        "tool": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "version": {"type": ["string", "null"]},
                "model": {"type": ["string", "null"]},
            },
            "patternProperties": {"^x_": {}},
            "additionalProperties": False,
        },
        "outputs": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["file", "sha256", "size", "format"],
                "properties": {
                    "file": {"type": "string", "minLength": 1},
                    "role": {"type": "string"},
                    "sha256": {"type": "string", "minLength": 1},
                    "pixel_sha256": {"type": ["string", "null"]},
                    "size": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "format": {"type": "string", "minLength": 1},
                    "mode": {"type": ["string", "null"]},
                },
                "patternProperties": {"^x_": {}},
                "additionalProperties": False,
            },
        },
        "usage": {"type": ["object", "null"]},
        "elapsed_s": {"type": ["number", "null"], "minimum": 0},
        "interaction_id": {"type": ["string", "null"]},
        "text": {"type": ["string", "null"]},
    },
    "patternProperties": {"^x_": {}},
    "additionalProperties": False,
}


def pixel_sha256(path):
    """画像の生の画素列（mode・幅・高さ・バイト列）の sha256。C2PA 等のチャンク差と独立に画素の一致を照合できる。"""
    try:
        with Image.open(path) as image:
            raw = image.convert("RGBA") if "A" in image.getbands() else image.convert("RGB")
            header = f"{raw.mode}:{raw.width}x{raw.height}:".encode("ascii")
            return hashlib.sha256(header + raw.tobytes()).hexdigest()
    except OSError as error:
        raise PipelineError(f"画像を読めません: {path}（{error}）") from error


def _inspect_image(path):
    """画像の (width, height, format, mode, has_transparency) を返す。"""
    try:
        with Image.open(path) as image:
            fmt = (image.format or Path(path).suffix.lstrip(".").upper() or "UNKNOWN").upper()
            has_alpha = False
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
                has_alpha = bool((alpha < 255).any())
            return image.width, image.height, fmt, image.mode, has_alpha
    except OSError as error:
        raise PipelineError(f"画像を読めません: {path}（{error}）") from error


def _resolve_input(job_dir, raw_path):
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (job_dir / candidate).resolve()


def load_job(path):
    """image-job/0.1 の JSON を読んで検証する。→ (job, job_path.resolve())。"""
    job_path = Path(path).resolve()
    if not job_path.is_file():
        raise PipelineError(f"依頼のファイルが見つかりません: {job_path}")
    job = read_json(job_path)
    errors = sorted(
        jsonschema.Draft202012Validator(JOB_JSON_SCHEMA).iter_errors(job),
        key=lambda e: [str(p) for p in e.absolute_path],
    )
    if errors:
        raise PipelineError("依頼（image-job/0.1）の形が違います:\n" + "\n".join(schema_lines(errors)))
    for region in job.get("regions") or []:
        if region[2] <= region[0] or region[3] <= region[1]:
            raise PipelineError(f"regions の箱が不正です（x1 > x0, y1 > y0 にしてください）: {region}")
    return job, job_path


def _default_packet_dir(job_path):
    return job_path.with_name(job_path.stem + "_packet")


def plan_edit_crop(width, height, regions, scale=1.0, margin=DEFAULT_CROP_MARGIN, max_side=MASK_EDIT_MAX_SIDE):
    """大きい絵（幅か高さが max_side を超える）のマスク編集用に、範囲を囲む 1024² または 2048² の切り出し箱を決める。

    - 元絵が max_side 以下なら None（切り出し不要）。
    - 切り出し枠の辺の長さは 1024 か max_side（既定 2048）から、範囲+余白が収まる最小の正方形を選ぶ（元絵がそれより狭い軸は元絵に合わせる）。
    - 切り出し箱 [x0, y0, x1, y1] は整数座標で元絵の内側にクランプするため、拡縮なしでそのまま貼り戻せる。
    """
    if max(width, height) <= max_side:
        return None
    if not regions:
        raise PipelineError(f"元絵が {max_side} px を超える（{width}×{height}）ため、切り出しに regions が必要です")
    xs0 = [int(round(r[0] * scale)) for r in regions]
    ys0 = [int(round(r[1] * scale)) for r in regions]
    xs1 = [int(round(r[2] * scale)) for r in regions]
    ys1 = [int(round(r[3] * scale)) for r in regions]
    rx0, ry0, rx1, ry1 = max(0, min(xs0)), max(0, min(ys0)), min(width, max(xs1)), min(height, max(ys1))
    need_w = (rx1 - rx0) + margin * 2
    need_h = (ry1 - ry0) + margin * 2
    need = max(need_w, need_h)
    if need > max_side:
        raise PipelineError(
            f"変更範囲と余白（{need_w}×{need_h}）がマスク編集の上限 {max_side}×{max_side} を超えます。"
            "範囲を分割するか crop_margin を小さくしてください"
        )
    side = 1024 if need <= 1024 and max_side >= 1024 else max_side
    crop_w = min(width, side)
    crop_h = min(height, side)
    cx = (rx0 + rx1) / 2.0
    cy = (ry0 + ry1) / 2.0
    x0 = int(round(cx - crop_w / 2.0))
    y0 = int(round(cy - crop_h / 2.0))
    x0 = max(0, min(x0, width - crop_w))
    y0 = max(0, min(y0, height - crop_h))
    return [x0, y0, x0 + crop_w, y0 + crop_h]


def flatten_alpha(image, fill=DEFAULT_ALPHA_FILL):
    """RGBA 画像を指定の背景色の上に合成して不透明 RGB にする。"""
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (*tuple(int(c) for c in fill), 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def paste_back(base_path, delivered_path, crop_box, out_path, allow_resize=False, restore_alpha=False):
    """切り出して送った結果画像（delivered_path）を元絵（base_path）の crop_box 位置へ貼り戻して PNG 保存する。

    → {"size": [W, H], "crop_box": [...], "delivered_size": [dw, dh], "resized": bool, "alpha_restored": bool}
    """
    x0, y0, x1, y1 = [int(v) for v in crop_box]
    crop_w, crop_h = x1 - x0, y1 - y0
    with Image.open(base_path) as base_img:
        has_alpha = "A" in base_img.getbands()
        base_alpha = base_img.convert("RGBA").getchannel("A") if (restore_alpha and has_alpha) else None
        canvas = base_img.convert("RGB").copy()
        base_w, base_h = canvas.size
    with Image.open(delivered_path) as deliv_img:
        patch = deliv_img.convert("RGB")
        deliv_w, deliv_h = patch.size
    resized = False
    if (deliv_w, deliv_h) != (crop_w, crop_h):
        if not allow_resize:
            raise PipelineError(
                f"切り出し結果の大きさが合いません（切り出し {crop_w}×{crop_h}、届いた絵 {deliv_w}×{deliv_h}）。"
                "--allow-resize を付けると面積の平均で戻して貼り戻せます"
            )
        patch = patch.resize((crop_w, crop_h), Image.BOX)
        resized = True
    canvas.paste(patch, (x0, y0))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if base_alpha is not None:
        out_img = canvas.convert("RGBA")
        out_img.putalpha(base_alpha)
        out_img.save(out_path, format="PNG")
    else:
        canvas.save(out_path, format="PNG")
    return {
        "size": [base_w, base_h],
        "crop_box": [x0, y0, x1, y1],
        "delivered_size": [deliv_w, deliv_h],
        "resized": resized,
        "alpha_restored": base_alpha is not None,
    }


def _write_mask_png(path, width, height, regions, scale=1.0, offset=(0, 0)):
    """regions を白（255）、範囲外を黒（0）にした 8bit グレースケール PNG を書く。"""
    ox, oy = offset
    mask = np.zeros((height, width), dtype=np.uint8)
    for region in regions:
        rx0 = max(0, min(width, int(round(region[0] * scale)) - ox))
        ry0 = max(0, min(height, int(round(region[1] * scale)) - oy))
        rx1 = max(0, min(width, int(round(region[2] * scale)) - ox))
        ry1 = max(0, min(height, int(round(region[3] * scale)) - oy))
        if rx1 > rx0 and ry1 > ry0:
            mask[ry0:ry1, rx0:rx1] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path, format="PNG")
    return int((mask > 0).sum())


def write_packet(job_path, out=None):
    """依頼の束（<out>/request.json と <out>/inputs/）を書く。ネットワークは呼ばない。

    → (request_path, request_dict, request_sha256)
    """
    job, resolved_job_path = load_job(job_path)
    job_dir = resolved_job_path.parent
    packet_dir = Path(out).resolve() if out else _default_packet_dir(resolved_job_path)
    inputs_dir = packet_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    kind = job["kind"]
    settings = dict(job.get("settings") or {})
    raw_inputs = list(job.get("inputs") or [])
    regions = [list(r) for r in (job.get("regions") or [])]
    regions_width = job.get("regions_width")

    if kind == "edit":
        bases = [item for item in raw_inputs if item["role"] == "base"]
        if len(bases) != 1:
            raise PipelineError(f"edit の依頼には role='base' の入力がちょうど 1 つ必要です（現在 {len(bases)} 個）")
        has_mask_input = any(item["role"] == "mask" for item in raw_inputs)
        if not has_mask_input and not regions:
            raise PipelineError("edit の依頼には regions または role='mask' の入力が必要です")
    elif kind in ("layers", "cutout", "depth", "normal", "upscale"):
        bases = [item for item in raw_inputs if item["role"] == "base"]
        if len(bases) != 1:
            raise PipelineError(f"{kind} の依頼には role='base' の入力がちょうど 1 つ必要です（現在 {len(bases)} 個）")

    # 入力の実在確認・sha256 照合
    resolved_entries = []
    for index, entry in enumerate(raw_inputs):
        src = _resolve_input(job_dir, entry["path"])
        if not src.is_file():
            raise PipelineError(f"入力画像が見つかりません: {src}")
        actual_sha = sha256(src)
        expected_sha = entry.get("sha256")
        if expected_sha and actual_sha != expected_sha:
            raise PipelineError(f"入力画像の sha256 が依頼と一致しません: {src.name}（期待 {expected_sha[:12]}、実際 {actual_sha[:12]}）")
        w, h, fmt, mode, has_alpha = _inspect_image(src)
        resolved_entries.append({
            "index": index, "role": entry["role"], "source_path": src, "source_name": src.name,
            "source_sha256": actual_sha, "size": [w, h], "format": fmt, "mode": mode,
            "has_alpha": has_alpha, "label": entry.get("label"),
        })

    prepared_inputs = []
    edit_meta = None
    base_entry = next((e for e in resolved_entries if e["role"] == "base"), None)

    if kind == "edit" and base_entry is not None:
        bw, bh = base_entry["size"]
        scale = (bw / regions_width) if regions_width else 1.0
        margin = int(settings.get("crop_margin", DEFAULT_CROP_MARGIN))
        max_side = int(settings.get("crop_max_side", MASK_EDIT_MAX_SIDE))
        alpha_fill = tuple(settings.get("alpha_fill", DEFAULT_ALPHA_FILL))

        explicit_mask = next((e for e in resolved_entries if e["role"] == "mask"), None)
        crop_box = None
        if regions and max(bw, bh) > max_side:
            if explicit_mask is not None:
                raise PipelineError("2048 px を超える元絵で自動切り出しを使うときは、mask 入力ではなく regions を指定してください")
            crop_box = plan_edit_crop(bw, bh, regions, scale=scale, margin=margin, max_side=max_side)
        elif max(bw, bh) > max_side:
            raise PipelineError(f"マスク編集の元絵は 1 辺 {max_side} px までです（{bw}×{bh}）。regions を指定して切り出してください")

        # base 画像を束へ書き出し（切り出し + 不透明化）
        with Image.open(base_entry["source_path"]) as img:
            work = img.crop(tuple(crop_box)) if crop_box else img.copy()
            had_alpha = base_entry["has_alpha"]
            if had_alpha:
                work = flatten_alpha(work, fill=alpha_fill)
            else:
                work = work.convert("RGB")
            base_out = inputs_dir / "base.png"
            work.save(base_out, format="PNG")
            sent_w, sent_h = work.size

        prepared_inputs.append({
            "role": "base",
            "file": "inputs/base.png",
            "source_name": base_entry["source_name"],
            "source_path": str(base_entry["source_path"]),
            "source_sha256": base_entry["source_sha256"],
            "sha256": sha256(base_out),
            "pixel_sha256": pixel_sha256(base_out),
            "size": [sent_w, sent_h],
            "original_size": [bw, bh],
            "format": "PNG",
            "flattened_alpha": had_alpha,
        })

        # マスク PNG の書き出し（regions から生成、または明示 mask を PNG 化）
        mask_out = inputs_dir / "mask.png"
        if explicit_mask is not None:
            mw, mh = explicit_mask["size"]
            if (mw, mh) != (sent_w, sent_h):
                raise PipelineError(f"マスク画像の大きさ（{mw}×{mh}）が元絵（{sent_w}×{sent_h}）と一致しません")
            with Image.open(explicit_mask["source_path"]) as mimg:
                mimg.convert("L").save(mask_out, format="PNG")
            mask_pixels = int((np.asarray(Image.open(mask_out), dtype=np.uint8) > 127).sum())
            mask_src_name = explicit_mask["source_name"]
            mask_src_sha = explicit_mask["source_sha256"]
        else:
            offset = (crop_box[0], crop_box[1]) if crop_box else (0, 0)
            mask_pixels = _write_mask_png(mask_out, sent_w, sent_h, regions, scale=scale, offset=offset)
            mask_src_name = None
            mask_src_sha = None

        prepared_inputs.append({
            "role": "mask",
            "file": "inputs/mask.png",
            "source_name": mask_src_name,
            "source_sha256": mask_src_sha,
            "sha256": sha256(mask_out),
            "pixel_sha256": pixel_sha256(mask_out),
            "size": [sent_w, sent_h],
            "format": "PNG",
            "editable_pixels": mask_pixels,
        })

        # 参照画像があればそのまま PNG で同梱
        ref_idx = 0
        for entry in resolved_entries:
            if entry["role"] != "reference":
                continue
            ref_name = f"inputs/ref_{ref_idx:02d}.png"
            ref_path = packet_dir / ref_name
            with Image.open(entry["source_path"]) as rimg:
                rimg.save(ref_path, format="PNG")
            rw, rh = entry["size"]
            prepared_inputs.append({
                "role": "reference",
                "file": ref_name,
                "label": entry.get("label"),
                "source_name": entry["source_name"],
                "source_sha256": entry["source_sha256"],
                "sha256": sha256(ref_path),
                "pixel_sha256": pixel_sha256(ref_path),
                "size": [rw, rh],
                "format": "PNG",
            })
            ref_idx += 1

        edit_meta = {
            "base_path": str(base_entry["source_path"]),
            "base_name": base_entry["source_name"],
            "base_sha256": base_entry["source_sha256"],
            "base_size": [bw, bh],
            "sent_size": [sent_w, sent_h],
            "crop_box": crop_box,
            "had_alpha": had_alpha,
            "alpha_fill": list(alpha_fill) if had_alpha else None,
            "regions": regions,
            "regions_width": regions_width,
            "scale": scale,
        }
    else:
        # edit 以外（layers, cutout, depth, normal, upscale, generate）
        ref_idx = 0
        for entry in resolved_entries:
            if entry["role"] == "base":
                rel = "inputs/base.png"
            elif entry["role"] == "mask":
                rel = "inputs/mask.png"
            else:
                rel = f"inputs/ref_{ref_idx:02d}.png"
                ref_idx += 1
            dest = packet_dir / rel
            if entry["format"] == "PNG":
                shutil.copy2(entry["source_path"], dest)
            else:
                with Image.open(entry["source_path"]) as img:
                    img.save(dest, format="PNG")
            prepared_inputs.append({
                "role": entry["role"],
                "file": rel,
                "label": entry.get("label"),
                "source_name": entry["source_name"],
                "source_path": str(entry["source_path"]),
                "source_sha256": entry["source_sha256"],
                "sha256": sha256(dest),
                "pixel_sha256": pixel_sha256(dest),
                "size": entry["size"],
                "format": "PNG",
            })

    request = {
        "schema_version": REQUEST_SCHEMA,
        "kind": kind,
        "job_name": resolved_job_path.name,
        "prompt": job.get("prompt") or "",
        "inputs": prepared_inputs,
        "settings": settings,
        "expected": job.get("expected") or {},
        "edit": edit_meta,
        "output_format": "PNG",
    }
    request_path = packet_dir / REQUEST_NAME
    atomic_json(request_path, request)
    req_sha = sha256(request_path)
    return request_path, request, req_sha


def load_adapter(path):
    """--adapter の設定。{"tool", "version", "argv", "sends_data"} は必須。argv[0] は存在する絶対パス（シェル不使用）。"""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"アダプタの設定が見つかりません: {path}")
    config = read_json(path)
    if not isinstance(config, dict):
        raise PipelineError("アダプタの設定は JSON のオブジェクトにしてください")
    for key in ("tool", "version"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise PipelineError(f"アダプタの設定に {key} がありません（docs/handoff.md）")
    argv = config.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) for part in argv):
        raise PipelineError("アダプタの設定の argv は文字列の配列にしてください")
    executable = Path(argv[0])
    if not executable.is_absolute() or not executable.is_file():
        raise PipelineError(f"アダプタの設定の argv[0] は存在する実行ファイルの絶対パスにしてください: {argv[0]}")
    if not isinstance(config.get("sends_data"), bool):
        raise PipelineError("アダプタの設定に sends_data（素材を外部へ送るなら true、手元で動くなら false）を書いてください")
    timeout = config.get("timeout_s", 600)
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not timeout > 0:
        raise PipelineError(f"アダプタの設定の timeout_s は正の秒にしてください: {timeout!r}")
    return {**config, "path": str(path.resolve()), "sha256": sha256(path), "timeout_s": float(timeout)}


def _safe_packet_file(packet_dir, rel):
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise PipelineError(f"結果のファイルパスが束の外を指しています: {rel!r}")
    full = (packet_dir / rel_path).resolve()
    root = packet_dir.resolve()
    if not full.is_relative_to(root):
        raise PipelineError(f"結果のファイルパスが束の外を指しています: {rel!r}")
    return full


def read_result(result_path, expected_request_sha, packet_dir=None):
    """image-job-result/0.1 を読んで厳格に検証する。request_sha256 が一致しなければ停止。"""
    result_path = Path(result_path)
    if not result_path.is_file():
        raise PipelineError(f"結果ファイルが見つかりません: {result_path}")
    result = read_json(result_path)
    errors = sorted(
        jsonschema.Draft202012Validator(RESULT_JSON_SCHEMA).iter_errors(result),
        key=lambda e: [str(p) for p in e.absolute_path],
    )
    if errors:
        raise PipelineError("結果（image-job-result/0.1）の形が違います:\n" + "\n".join(schema_lines(errors)))
    if result["request_sha256"] != expected_request_sha:
        raise PipelineError(
            "結果の request_sha256 が今回の依頼（request.json）と一致しません。"
            "古い依頼の結果を取り込もうとしている可能性があります"
        )
    base_dir = Path(packet_dir).resolve() if packet_dir else result_path.parent.resolve()
    for item in result["outputs"]:
        full = _safe_packet_file(base_dir, item["file"])
        if not full.is_file():
            raise PipelineError(f"結果に書かれた出力画像が見つかりません: {item['file']}")
        actual_sha = sha256(full)
        if actual_sha != item["sha256"]:
            raise PipelineError(f"出力画像の sha256 が結果の記録と一致しません: {item['file']}")
    return result


def _cached_result(packet_dir, request_sha):
    result_path = packet_dir / RESULT_NAME
    if not result_path.is_file():
        return None
    try:
        result = read_result(result_path, request_sha, packet_dir=packet_dir)
    except PipelineError:
        return None
    if result["status"] != "ok" or not result["outputs"]:
        return None
    return result


def run_job(job_path, adapter_path, out=None, allow_send=False, force=False):
    """依頼の束を書き、既存キャッシュが無ければアダプタを実行して結果を検証する。

    → (result_dict, packet_dir, cached_bool)
    """
    request_path, request, request_sha = write_packet(job_path, out=out)
    packet_dir = request_path.parent
    adapter = load_adapter(adapter_path)

    if not force:
        cached = _cached_result(packet_dir, request_sha)
        if cached is not None:
            return cached, packet_dir, True

    if adapter["sends_data"] and not allow_send:
        raise PipelineError(
            f"アダプタ {Path(adapter['path']).name} は素材を外部へ送ります（sends_data: true）。"
            "送ってよいときだけ --allow-send を付けてください。送らずに確認するなら `mv handoff request` で束だけ書けます"
        )

    outputs_dir = packet_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    result_path = packet_dir / RESULT_NAME
    log_path = packet_dir / LOG_NAME

    values = {
        "{request}": str(request_path),
        "{output}": str(result_path),
        "{packet}": str(packet_dir),
        "{outputs_dir}": str(outputs_dir),
    }
    args = []
    for part in adapter["argv"]:
        for key, value in values.items():
            part = part.replace(key, value)
        args.append(part)

    result_path.unlink(missing_ok=True)
    env = {**os.environ}
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        completed = subprocess.run(
            args, capture_output=True, env=env, text=True, encoding="utf-8", errors="replace",
            timeout=adapter["timeout_s"], shell=False,
        )
    except subprocess.TimeoutExpired as error:
        def _txt(val):
            return val.decode("utf-8", "replace") if isinstance(val, bytes) else (val or "")
        log_path.write_text(f"timeout after {adapter['timeout_s']} s\n{_txt(error.stdout)}{_txt(error.stderr)}", encoding="utf-8")
        raise PipelineError(f"アダプタが {adapter['timeout_s']:g} 秒で終わりませんでした（ログ: {log_path}）") from error

    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if not result_path.is_file():
        if completed.returncode:
            raise PipelineError(f"アダプタが終了コード {completed.returncode} で失敗しました（ログ: {log_path}）: {completed.stderr[-600:]}")
        raise PipelineError(f"アダプタが結果 {result_path} を書きませんでした（ログ: {log_path}）")

    result = read_result(result_path, request_sha, packet_dir=packet_dir)
    # pixel_sha256 が未記入の出力があれば Orpheus 側で補完して保存
    changed = False
    for item in result["outputs"]:
        if not item.get("pixel_sha256"):
            full = _safe_packet_file(packet_dir, item["file"])
            item["pixel_sha256"] = pixel_sha256(full)
            changed = True
    if changed:
        atomic_json(result_path, result)
    return result, packet_dir, False


def take_result(job_path, from_path, out=None, tool_name="manual", model=None):
    """Gemini アプリ・Flow・別の担当が作った画像を取り込み、image-job-result/0.1 に整える（無送信）。

    → (result_dict, packet_dir)
    """
    request_path, request, request_sha = write_packet(job_path, out=out)
    packet_dir = request_path.parent
    src = Path(from_path).resolve()
    if src.is_file():
        if src.suffix.lower() not in TAKE_EXTENSIONS:
            raise PipelineError(f"取り込める画像形式ではありません: {src.name}")
        sources = [src]
    elif src.is_dir():
        sources = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in TAKE_EXTENSIONS)
        if not sources:
            raise PipelineError(f"取り込む画像が見つかりません: {src}")
    else:
        raise PipelineError(f"--from のファイルまたはフォルダが見つかりません: {src}")

    outputs_dir = packet_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, file_path in enumerate(sources):
        ext = file_path.suffix.lower()
        dest_rel = f"outputs/out_{index:02d}{ext}"
        dest = packet_dir / dest_rel
        # 元ファイルのメタデータ（C2PA / SynthID を含む）を壊さずそのままコピーする
        shutil.copy2(file_path, dest)
        w, h, fmt, mode, _ = _inspect_image(dest)
        outputs.append({
            "file": dest_rel,
            "role": "layer" if request["kind"] == "layers" else "output",
            "sha256": sha256(dest),
            "pixel_sha256": pixel_sha256(dest),
            "size": [w, h],
            "format": fmt,
            "mode": mode,
        })

    result = {
        "schema_version": RESULT_SCHEMA,
        "request_sha256": request_sha,
        "status": "ok",
        "reason": None,
        "tool": {"name": tool_name, "version": None, "model": model},
        "outputs": outputs,
        "usage": None,
        "elapsed_s": None,
        "interaction_id": None,
        "text": None,
    }
    result_path = packet_dir / RESULT_NAME
    atomic_json(result_path, result)
    verified = read_result(result_path, request_sha, packet_dir=packet_dir)
    return verified, packet_dir


def _load_packet_from_target(target):
    """target（packet フォルダ、request.json、または job.json）から (packet_dir, request_dict, request_sha) を返す。"""
    p = Path(target).resolve()
    if p.is_dir():
        req_path = p / REQUEST_NAME
        if not req_path.is_file():
            raise PipelineError(f"束のフォルダに {REQUEST_NAME} が見つかりません: {p}")
        return p, read_json(req_path), sha256(req_path)
    if not p.is_file():
        raise PipelineError(f"--job の対象が見つかりません: {p}")
    data = read_json(p)
    schema = data.get("schema_version") if isinstance(data, dict) else None
    if schema == REQUEST_SCHEMA:
        return p.parent, data, sha256(p)
    if schema == JOB_SCHEMA:
        packet_dir = _default_packet_dir(p)
        req_path = packet_dir / REQUEST_NAME
        if req_path.is_file():
            return packet_dir, read_json(req_path), sha256(req_path)
        req_path, req, req_sha = write_packet(p)
        return req_path.parent, req, req_sha
    raise PipelineError(f"--job は {REQUEST_SCHEMA}、{JOB_SCHEMA}、または束のフォルダにしてください: {p}")


def check_from_job(
    job_or_packet,
    delivered=None,
    result_path=None,
    regions=None,
    regions_width=None,
    tolerance=8.0,
    max_changed=0,
    allow_resize=False,
    restore=None,
    feather=12.0,
    out=None,
):
    """依頼の束（--job）から元の絵・範囲・切り出し情報を読み、必要なら貼り戻してから `mv handoff check` を実行する。"""
    packet_dir, request, request_sha = _load_packet_from_target(job_or_packet)
    edit = request.get("edit")
    if not edit:
        raise PipelineError("この依頼には edit 情報（元絵と範囲）がありません。範囲の描き直し（kind: edit）の束を渡してください")

    base_path = Path(edit["base_path"])
    if not base_path.is_file():
        raise PipelineError(f"元の絵が見つかりません: {base_path}")

    result_meta = None
    if delivered is not None:
        delivered_path = Path(delivered).resolve()
    else:
        res_file = Path(result_path).resolve() if result_path else (packet_dir / RESULT_NAME)
        result_meta = read_result(res_file, request_sha, packet_dir=packet_dir)
        if result_meta["status"] != "ok" or not result_meta["outputs"]:
            raise PipelineError(f"結果が ok ではないため検査できません（status={result_meta['status']}, reason={result_meta.get('reason')}）")
        delivered_path = _safe_packet_file(packet_dir, result_meta["outputs"][0]["file"])

    use_regions = list(regions) if regions else [",".join(str(v) for v in r) for r in (edit.get("regions") or [])]
    use_regions_width = regions_width if regions_width is not None else edit.get("regions_width")
    out_dir = Path(out).resolve() if out else (packet_dir / "handoff_report")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 元絵に透過がある場合は、送信時と同じ背景色（alpha_fill）で不透明化した元絵を比較の基準にする
    # （透過画素の隠れた RGB と不透明化後の背景色の差を、範囲外の改変として誤検出しないため）
    check_base = base_path
    if edit.get("had_alpha"):
        alpha_fill = tuple(edit.get("alpha_fill") or DEFAULT_ALPHA_FILL)
        flat_base_path = out_dir / "flattened_base.png"
        with Image.open(base_path) as bimg:
            flatten_alpha(bimg, fill=alpha_fill).save(flat_base_path, format="PNG")
        check_base = flat_base_path

    check_target = delivered_path
    paste_info = None
    crop_box = edit.get("crop_box")
    if crop_box is not None:
        crop_w, crop_h = int(crop_box[2]) - int(crop_box[0]), int(crop_box[3]) - int(crop_box[1])
        dw, dh, _, _, _ = _inspect_image(delivered_path)
        if (dw, dh) != (crop_w, crop_h) and not allow_resize:
            if restore is not None:
                raise PipelineError(
                    f"切り出し結果の大きさが違うため復元画を書けません（切り出し {crop_w}×{crop_h}、届いた絵 {dw}×{dh}。"
                    "--allow-resize で縮めて比べると書けます）"
                )
            bw, bh = edit["base_size"]
            report = {
                "schema_version": handoff.SCHEMA,
                "status": "fail",
                "reasons": [f"切り出し結果の大きさが違います（切り出し {crop_w}×{crop_h}、届いた絵 {dw}×{dh}）"],
                "note": handoff.NOTE,
                "size": {"base": [bw, bh], "delivered": [dw, dh], "crop": [crop_w, crop_h], "same": False, "resized": False},
                "base": {"name": base_path.name, "sha256": sha256(base_path)},
                "delivered": {"name": delivered_path.name, "sha256": sha256(delivered_path)},
                "job": {
                    "request_sha256": request_sha,
                    "kind": request["kind"],
                    "crop_box": crop_box,
                    "paste": None,
                    "had_alpha": bool(edit.get("had_alpha")),
                    "alpha_restored": False,
                    "result_tool": result_meta["tool"] if result_meta else None,
                    "delivered_source": delivered_path.name,
                },
            }
            atomic_json(out_dir / handoff.REPORT_NAME, report)
            return report, out_dir
        pasted_path = out_dir / "pasted_delivered.png"
        paste_info = paste_back(
            check_base, delivered_path, crop_box, pasted_path,
            allow_resize=allow_resize, restore_alpha=False,
        )
        check_target = pasted_path

    report, report_dir = handoff.run(
        check_base, check_target, use_regions,
        regions_width=use_regions_width,
        tolerance=tolerance,
        max_changed=max_changed,
        allow_resize=allow_resize,
        restore=restore,
        feather=feather,
        out=out_dir,
    )
    if edit.get("had_alpha"):
        report["base"] = {"name": base_path.name, "sha256": sha256(base_path)}

    # 切り出し貼り戻し時にリサイズを挟んだ場合は warn 扱い（位置合わせ前提）を明示する
    if paste_info and paste_info["resized"]:
        report["size"]["resized"] = True
        report["size"]["same"] = False
        if report["status"] == "pass":
            report["status"] = "warn"
        msg = "切り出し結果の大きさが違ったため、切り出し枠へ面積の平均で合わせてから貼り戻しました（位置が合っている前提）"
        if msg not in report["reasons"]:
            report["reasons"].append(msg)

    # 元絵に透過があり、--restore が書かれた場合は元のアルファチャンネルを復元して保存し直す
    alpha_restored = False
    if restore is not None and edit.get("had_alpha"):
        with Image.open(base_path) as bimg:
            orig_alpha = bimg.convert("RGBA").getchannel("A")
        with Image.open(restore) as rimg:
            rgba = rimg.convert("RGBA")
            rgba.putalpha(orig_alpha)
            rgba.save(restore, format="PNG")
        report["restored"]["sha256"] = sha256(restore)
        report["restored"]["alpha_restored"] = True
        alpha_restored = True

    report["job"] = {
        "request_sha256": request_sha,
        "kind": request["kind"],
        "crop_box": crop_box,
        "paste": paste_info,
        "had_alpha": bool(edit.get("had_alpha")),
        "alpha_restored": alpha_restored,
        "result_tool": result_meta["tool"] if result_meta else None,
        "delivered_source": delivered_path.name,
    }
    atomic_json(report_dir / handoff.REPORT_NAME, report)
    return report, report_dir


def request_summary(request_path, request, request_sha):
    return {
        "schema_version": request["schema_version"],
        "kind": request["kind"],
        "request": str(request_path),
        "packet": str(Path(request_path).parent),
        "request_sha256": request_sha,
        "inputs": [
            {
                "role": item["role"],
                "file": item["file"],
                "size": item["size"],
                "sha256": item["sha256"],
                **({"flattened_alpha": item["flattened_alpha"]} if "flattened_alpha" in item else {}),
            }
            for item in request["inputs"]
        ],
        "crop_box": (request.get("edit") or {}).get("crop_box"),
        "sends_count": 1,
    }


def result_summary(result, packet_dir, cached=False):
    return {
        "schema_version": result["schema_version"],
        "status": result["status"],
        "reason": result.get("reason"),
        "cached": cached,
        "request_sha256": result["request_sha256"],
        "tool": result["tool"],
        "outputs": [
            {"file": item["file"], "size": item["size"], "format": item["format"],
             "sha256": item["sha256"], "pixel_sha256": item.get("pixel_sha256")}
            for item in result["outputs"]
        ],
        "usage": result.get("usage"),
        "elapsed_s": result.get("elapsed_s"),
        "result": str(Path(packet_dir) / RESULT_NAME),
    }
