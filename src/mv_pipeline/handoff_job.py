"""画像生成・編集の外部アダプタとの受け渡し（`mv handoff request / run / take`）。

Orpheus 本体はネットワークを呼ばない。依頼の束（request.json と入力 PNG）を書き、
ユーザーが CLI で明示したアダプタ設定（`--adapter`）の argv だけを実行する。
設定は `docs/adapters.md` と `mv inspect --vlm` と同じ形（tool・version・argv・sends_data・timeout_s）で、
`sends_data: true` の設定は `--allow-send` が無いと動かさない（AGENTS.md「依頼のない送信をしない」）。

- 束だけ書く（`mv handoff request`）→ 送る絵と回数・切り出し範囲を事前に確認できる。
  `request.json` には手元の絶対パスを入れず（ローカル参照は `packet_local.json` に分離）、入力 PNG は画素だけ書き直して
  メタデータ（tEXt 等）を外へ出さない。
- アダプタで送る（`mv handoff run`）→ 同じ依頼・同じアダプタの有効な控え（`ok` / `blocked`）があれば黙って送り直さない。
  `--force` や別アダプタで実行するときは、前の結果と画像を `history/run_NNN/` へ退避してから実行する（seed が無いため消さない）。
- よそで作った結果を取り込む（`mv handoff take`）→ アプリや別担当が作った絵も、同じ結果形式にして検査へ渡せる（既存結果は退避）。
- 範囲の描き直し（`edit`）で元絵が 2K（2048 px）を超えるときは、範囲のまわりを公式縦横比に合う枠（1024²・2048² 等）に切り出して送り、
  受け取った絵を拡縮なしで元絵へ貼り戻す。透過のある元絵は背景色に合成した不透明 PNG を送り、`--restore` 時は範囲外の RGBA を元絵から
  1 ビットも変えずそのまま写す。
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from contextlib import ExitStack, contextmanager, suppress
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import jsonschema
import numpy as np
from PIL import Image, ImageOps

from . import handoff
from .io import PipelineError, atomic_json, read_json, schema_lines, sha256

JOB_SCHEMA = "image-job/0.1"
REQUEST_SCHEMA = "image-job-request/0.1"
RESULT_SCHEMA = "image-job-result/0.1"
LOCAL_META_SCHEMA = "image-job-local/0.1"

REQUEST_NAME = "request.json"
LOCAL_META_NAME = "packet_local.json"
RESULT_NAME = "result.json"
LOG_NAME = "adapter.log"
RAW_RESPONSE_NAME = "response_raw.json"
HISTORY_DIR = "history"

KINDS = ("edit", "layers", "cutout", "depth", "normal", "upscale", "generate")
INPUT_ROLES = ("base", "mask", "reference")
IMAGE_SIZES = ("1K", "2K", "4K", "8K")
BACKGROUNDS = ("auto", "opaque", "transparent")
ASPECT_RATIOS = (
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
)
_ASPECT_PAIRS = tuple(tuple(int(x) for x in r.split(":")) for r in ASPECT_RATIOS)

MASK_EDIT_MIN_SIDE = 512
MASK_EDIT_MAX_SIDE = 2048
MASK_EDIT_MAX_ASPECT = 8.0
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
            raw = image.convert("RGBA" if image.has_transparency_data else "RGB")
            header = f"{raw.mode}:{raw.width}x{raw.height}:".encode("ascii")
            return hashlib.sha256(header + raw.tobytes()).hexdigest()
    except OSError as error:
        raise PipelineError(f"画像を読めません: {path}（{error}）") from error


def _inspect_image(path):
    """画像の (width, height, format, mode, has_transparency) を返す（EXIF 回転適用後の寸法）。"""
    try:
        with Image.open(path) as raw:
            fmt = (raw.format or Path(path).suffix.lstrip(".").upper() or "UNKNOWN").upper()
            image = ImageOps.exif_transpose(raw)
            has_alpha = False
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
                has_alpha = bool((alpha < 255).any())
            return image.width, image.height, fmt, image.mode, has_alpha
    except OSError as error:
        raise PipelineError(f"画像を読めません: {path}（{error}）") from error


def _save_clean_png(image: Image.Image, path: Path, *, mode: str | None = None) -> None:
    """tEXt / iTXt / zTXt / eXIf 等のメタデータを落として画素データだけの PNG を書く。"""
    if mode is None:
        mode = "L" if image.mode == "L" else "RGB"
        if image.has_transparency_data:
            mode = "RGBA"
    converted = image if image.mode == mode else image.convert(mode)
    clean = Image.frombytes(converted.mode, converted.size, converted.tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.save(path, format="PNG")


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


def _validate_edit_dimensions(width: int, height: int) -> None:
    """公式マスク編集の寸法条件（512×512 以上、2048×2048 以下、縦横比 8:1 以下）を検証する。"""
    if width < MASK_EDIT_MIN_SIDE or height < MASK_EDIT_MIN_SIDE:
        raise PipelineError(
            f"マスク編集の元絵は幅・高さとも {MASK_EDIT_MIN_SIDE} px 以上必要です（現在 {width}×{height}）"
        )
    if width > MASK_EDIT_MAX_SIDE or height > MASK_EDIT_MAX_SIDE:
        raise PipelineError(
            f"マスク編集の元絵は 1 辺 {MASK_EDIT_MAX_SIDE} px までです（現在 {width}×{height}）"
        )
    aspect = max(width / height, height / width)
    if aspect > MASK_EDIT_MAX_ASPECT:
        raise PipelineError(
            f"マスク編集の元絵の縦横比は {MASK_EDIT_MAX_ASPECT:g}:1 以下にしてください（現在 {width}×{height}）"
        )


def _choose_crop_size(width: int, height: int, need_w: int, need_h: int, max_side: int) -> tuple[int, int]:
    """切り出し枠 (crop_w, crop_h) を決める。

    1. 1024² または max_side² の正方形が元絵に収まり need_w/need_h を包含できればそれを採用（1:1）。
    2. 細長い元絵（例: 4096×1024）で正方形を取れない場合は、API の 14 種縦横比（ASPECT_RATIOS）に合う
       切り出しサイズから need_w/need_h を包含し元絵と 512..max_side に収まる最小面積のものを選ぶ。
    """
    if width < MASK_EDIT_MIN_SIDE or height < MASK_EDIT_MIN_SIDE:
        raise PipelineError(
            f"元絵の短辺がマスク編集の最小サイズ {MASK_EDIT_MIN_SIDE} px 未満です（{width}×{height}）"
        )
    # まず 1:1 の 1024² / max_side² を優先
    for side in (1024, max_side):
        if side <= max_side and side <= width and side <= height and need_w <= side and need_h <= side:
            return side, side

    # 細長い元絵: 短辺（または 1024 / max_side）を基準に 14 種の公式縦横比の候補を探索
    candidates = []
    anchors_h = sorted({h for h in (height, min(height, 1024), min(height, max_side)) if MASK_EDIT_MIN_SIDE <= h <= max_side})
    anchors_w = sorted({w for w in (width, min(width, 1024), min(width, max_side)) if MASK_EDIT_MIN_SIDE <= w <= max_side})
    for rw, rh in _ASPECT_PAIRS:
        for ch in anchors_h:
            cw = int(round(ch * rw / rh))
            if MASK_EDIT_MIN_SIDE <= cw <= min(width, max_side) and cw >= need_w and ch >= need_h:
                candidates.append((cw * ch, cw, ch))
        for cw in anchors_w:
            ch = int(round(cw * rh / rw))
            if MASK_EDIT_MIN_SIDE <= ch <= min(height, max_side) and cw >= need_w and ch >= need_h:
                candidates.append((cw * ch, cw, ch))
    if candidates:
        candidates.sort()
        _, cw, ch = candidates[0]
        return cw, ch

    raise PipelineError(
        f"変更範囲と余白（{need_w}×{need_h}）を、元絵（{width}×{height}）の内側で "
        f"512〜{max_side} px・公式縦横比の切り出し枠に収められません。範囲を分割するか crop_margin を小さくしてください"
    )


def plan_edit_crop(width, height, regions, scale=1.0, margin=DEFAULT_CROP_MARGIN, max_side=MASK_EDIT_MAX_SIDE):
    """大きい絵（幅か高さが max_side を超える）のマスク編集用に、範囲を囲む切り出し箱 [x0, y0, x1, y1] を決める。

    - 元絵が max_side 以下なら None（切り出し不要）。
    - 切り出し箱は整数座標で元絵の内側にクランプするため、拡縮なしでそのまま貼り戻せる。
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
    # 端の近くでは画像の外へはみ出す余白を切り詰めて必要幅・高さを求める
    eff_x0, eff_x1 = max(0, rx0 - margin), min(width, rx1 + margin)
    eff_y0, eff_y1 = max(0, ry0 - margin), min(height, ry1 + margin)
    need_w = eff_x1 - eff_x0
    need_h = eff_y1 - eff_y0
    crop_w, crop_h = _choose_crop_size(width, height, need_w, need_h, max_side)
    cx = (eff_x0 + eff_x1) / 2.0
    cy = (eff_y0 + eff_y1) / 2.0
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
    """切り出して送った結果画像（delivered_path）を元絵（base_path）の crop_box 位置へ貼り戻して PNG 保存する。"""
    x0, y0, x1, y1 = [int(v) for v in crop_box]
    crop_w, crop_h = x1 - x0, y1 - y0
    with Image.open(base_path) as raw_base:
        base_img = ImageOps.exif_transpose(raw_base)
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
        patch = patch.resize((crop_w, crop_h), Image.Resampling.BOX)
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
    _save_clean_png(Image.fromarray(mask, mode="L"), path)
    return int((mask > 127).sum())


def write_packet(job_path, out=None):
    """依頼の束（<out>/request.json と <out>/inputs/）を書く。ネットワークは呼ばない。

    - `request.json` には手元の絶対パスを入れない（ローカルパスは `packet_local.json` へ分離）。
    - 入力 PNG はすべてメタデータ（tEXt 等）を落として画素だけ書き直す。
    → (request_path, request_dict, request_sha256)
    """
    with _prepared_packet(job_path, out) as packet:
        return packet


class _Input(TypedDict):
    index: int
    role: str
    source_path: Path
    source_name: str
    source_sha256: str
    size: list[int]
    format: str
    mode: str
    has_alpha: bool
    label: str | None


@contextmanager
def _prepared_packet(job_path, out):
    """Keep request, run and take from replacing one another's inputs during use."""
    from .runner import project_lock

    job, path = load_job(job_path)
    packet_dir = Path(out).resolve() if out else _default_packet_dir(path).resolve()
    protected = [path, *(_resolve_input(path.parent, item["path"]).resolve() for item in job.get("inputs", []))]
    for source in protected:
        if source in (packet_dir / REQUEST_NAME, packet_dir / LOCAL_META_NAME) or source.is_relative_to(packet_dir / "inputs"):
            raise PipelineError(f"依頼や元絵と出力が重なります。別の --out を指定してください: {source.name}")
    if (packet_dir / ".lock").is_symlink():
        raise PipelineError("束の .lock がリンクです。別の --out を指定してください")
    with project_lock(packet_dir):
        with TemporaryDirectory(prefix=".request-", dir=packet_dir) as temp:
            staging = Path(temp)
            _, request, digest = _build_packet(job, path, staging)
            _publish_packet(staging, packet_dir, request, digest)
        yield packet_dir / REQUEST_NAME, request, digest


def _current_request_matches(packet_dir: Path, staging: Path, request, digest: str) -> bool:
    if sha256(packet_dir / REQUEST_NAME) != digest:
        return False
    local = packet_dir / LOCAL_META_NAME
    if not local.is_file() or sha256(local) != sha256(staging / LOCAL_META_NAME):
        return False
    inputs = packet_dir / "inputs"
    if not inputs.is_dir() or len(list(inputs.iterdir())) != len(request["inputs"]):
        return False
    for item in request["inputs"]:
        path = packet_dir / item["file"]
        if path.is_symlink() or not path.is_file() or sha256(path) != item["sha256"]:
            return False
    return True


def _remove_empty(directory: Path) -> None:
    # Only called on rollback. A failed restoration must leave its archive intact.
    with suppress(OSError):
        directory.rmdir()


def _publish_packet(staging: Path, packet_dir: Path, request, digest: str) -> None:
    """Install request.json last. Keep the old inputs and restore them on replacement errors."""
    names = (REQUEST_NAME, LOCAL_META_NAME, "inputs")
    active = packet_dir / REQUEST_NAME
    inputs = packet_dir / "inputs"
    for name in (*names, HISTORY_DIR):
        target = packet_dir / name
        if target.is_symlink() or target.resolve() != target:
            raise PipelineError(f"束の {name} がリンクです。別の --out を指定してください")
    previous = [packet_dir / name for name in names if (packet_dir / name).exists()]
    if active.is_file():
        old = read_json(active)
        if not isinstance(old, dict) or old.get("schema_version") != REQUEST_SCHEMA:
            raise PipelineError(f"{REQUEST_NAME} が別のファイルです。別の --out を指定してください")
        if _current_request_matches(packet_dir, staging, request, digest):
            return
    elif any(item != inputs or not inputs.is_dir() or any(inputs.iterdir()) for item in previous):
        raise PipelineError(f"{REQUEST_NAME} のない束に既存ファイルがあります。別の --out を指定してください")

    with ExitStack() as rollback:
        if previous:
            history = packet_dir / HISTORY_DIR
            if not history.exists():
                history.mkdir()
                rollback.callback(_remove_empty, history)
            last = max((int(m[1]) for item in history.iterdir() if (m := re.fullmatch(r"request_(\d+)", item.name))), default=0)
            archive = history / f"request_{last + 1:03d}"
            archive.mkdir()
            rollback.callback(_remove_empty, archive)
            for source in previous:
                saved = archive / source.name
                source.replace(saved)
                rollback.callback(saved.replace, source)
        for name in reversed(names):
            target = packet_dir / name
            (staging / name).replace(target)
            rollback.callback(target.replace, staging / name)
        rollback.pop_all()


def _open_input(entry: _Input):
    """Convert the same bytes whose digest will be attached to the request."""
    raw = entry["source_path"].read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["source_sha256"]:
        raise PipelineError(f"準備中に入力画像が変わりました。保存が終わってからやり直してください: {entry['source_name']}")
    return Image.open(BytesIO(raw))


def _build_packet(job, resolved_job_path: Path, packet_dir: Path):
    job_dir = resolved_job_path.parent
    inputs_dir = packet_dir / "inputs"
    inputs_dir.mkdir()

    kind = job["kind"]
    prompt = (job.get("prompt") or "").strip()
    settings = dict(job.get("settings") or {})
    raw_inputs = list(job.get("inputs") or [])
    regions = [list(r) for r in (job.get("regions") or [])]
    regions_width = job.get("regions_width")

    if kind == "edit":
        if not prompt:
            raise PipelineError("edit の依頼には空でない prompt が必要です")
        bases = [item for item in raw_inputs if item["role"] == "base"]
        if len(bases) != 1:
            raise PipelineError(f"edit の依頼には role='base' の入力がちょうど 1 つ必要です（現在 {len(bases)} 個）")
        mask_count = sum(item["role"] == "mask" for item in raw_inputs)
        if mask_count > 1:
            raise PipelineError("edit の依頼に指定できる role='mask' の入力は 1 つまでです")
        if not mask_count and not regions:
            raise PipelineError("edit の依頼には regions または role='mask' の入力が必要です")
    elif kind == "upscale":
        if prompt:
            raise PipelineError("upscale の依頼には prompt を付けられません（公式仕様で 400 エラーになります）")
        if settings.get("aspect_ratio"):
            raise PipelineError("upscale の依頼には aspect_ratio を指定できません（公式仕様で 400 エラーになります）")
        if not (1 <= len(raw_inputs) <= 14):
            raise PipelineError(f"upscale の入力画像は 1〜14 枚にしてください（現在 {len(raw_inputs)} 枚）")
    elif kind in ("layers", "cutout", "depth", "normal"):
        bases = [item for item in raw_inputs if item["role"] == "base"]
        if len(bases) != 1:
            raise PipelineError(f"{kind} の依頼には role='base' の入力がちょうど 1 つ必要です（現在 {len(bases)} 個）")

    # 入力の実在確認・sha256 照合
    resolved_entries: list[_Input] = []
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
    local_meta = {
        "schema_version": LOCAL_META_SCHEMA,
        "job_path": str(resolved_job_path),
        "base_path": None,
    }
    base_entry = next((e for e in resolved_entries if e["role"] == "base"), None)
    if base_entry is not None:
        local_meta["base_path"] = str(base_entry["source_path"])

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
        else:
            _validate_edit_dimensions(bw, bh)

        # base 画像を束へ書き出し（EXIF 回転適用 + 切り出し + 不透明化 + メタ除去）
        with _open_input(base_entry) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            work = img.crop(tuple(crop_box)) if crop_box else img.copy()
            had_alpha = base_entry["has_alpha"]
            if had_alpha:
                work = flatten_alpha(work, fill=alpha_fill)
            else:
                work = work.convert("RGB")
            sent_w, sent_h = work.size
            _validate_edit_dimensions(sent_w, sent_h)
            base_out = inputs_dir / "base.png"
            _save_clean_png(work, base_out, mode="RGB")

        prepared_inputs.append({
            "role": "base",
            "file": "inputs/base.png",
            "source_name": base_entry["source_name"],
            "source_sha256": base_entry["source_sha256"],
            "sha256": sha256(base_out),
            "pixel_sha256": pixel_sha256(base_out),
            "size": [sent_w, sent_h],
            "original_size": [bw, bh],
            "format": "PNG",
            "flattened_alpha": had_alpha,
        })

        # マスク PNG の書き出し（regions から生成、または明示 mask を PNG 化。白画素 > 127 が 1 つ以上必須）
        mask_out = inputs_dir / "mask.png"
        if explicit_mask is not None:
            if explicit_mask["format"] != "PNG":
                raise PipelineError(f"マスク画像は PNG にしてください: {explicit_mask['source_name']}（{explicit_mask['format']}）")
            mw, mh = explicit_mask["size"]
            if (mw, mh) != (sent_w, sent_h):
                raise PipelineError(f"マスク画像の大きさ（{mw}×{mh}）が元絵（{sent_w}×{sent_h}）と一致しません")
            with _open_input(explicit_mask) as mraw:
                mimg = ImageOps.exif_transpose(mraw).convert("L")
                _save_clean_png(mimg, mask_out, mode="L")
                mask_pixels = int((np.asarray(mimg, dtype=np.uint8) > 127).sum())
            mask_src_name = explicit_mask["source_name"]
            mask_src_sha = explicit_mask["source_sha256"]
        else:
            offset = (crop_box[0], crop_box[1]) if crop_box else (0, 0)
            mask_pixels = _write_mask_png(mask_out, sent_w, sent_h, regions, scale=scale, offset=offset)
            mask_src_name = None
            mask_src_sha = None

        if mask_pixels < 1:
            raise PipelineError("マスクに白い画素（127 より上）が 1 つもありません。元絵の範囲内に入る regions または白画素のある mask を指定してください")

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

        # 参照画像もメタデータを落として PNG で同梱
        ref_idx = 0
        for entry in resolved_entries:
            if entry["role"] != "reference":
                continue
            ref_name = f"inputs/ref_{ref_idx:02d}.png"
            ref_path = packet_dir / ref_name
            with _open_input(entry) as rraw:
                _save_clean_png(ImageOps.exif_transpose(rraw), ref_path)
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
        # edit 以外（layers, cutout, depth, normal, upscale, generate）も必ず画素だけ書き直してメタデータ（tEXt 等）を落とす
        role_counts = dict.fromkeys(INPUT_ROLES, 0)
        for entry in resolved_entries:
            role = entry["role"]
            index = role_counts[role]
            role_counts[role] += 1
            if role == "reference":
                rel = f"inputs/ref_{index:02d}.png"
            elif index == 0:
                rel = f"inputs/{role}.png"
            else:
                rel = f"inputs/{role}_{index:02d}.png"
            dest = packet_dir / rel
            with _open_input(entry) as raw_img:
                _save_clean_png(ImageOps.exif_transpose(raw_img), dest)
            prepared_inputs.append({
                "role": entry["role"],
                "file": rel,
                "label": entry.get("label"),
                "source_name": entry["source_name"],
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
        "prompt": prompt,
        "inputs": prepared_inputs,
        "settings": settings,
        "expected": job.get("expected") or {},
        "edit": edit_meta,
        "output_format": "PNG",
    }
    request_path = packet_dir / REQUEST_NAME
    atomic_json(request_path, request)
    atomic_json(packet_dir / LOCAL_META_NAME, local_meta)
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
    timeout = config.get("timeout_s", 660)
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


def _archive_existing_result(packet_dir: Path) -> Path | None:
    """既存の result.json・outputs/・adapter.log・response_raw.json を history/run_NNN/ へ退避する（seed 非対応のため消さない）。"""
    result_path = packet_dir / RESULT_NAME
    outputs_dir = packet_dir / "outputs"
    log_path = packet_dir / LOG_NAME
    raw_resp_path = packet_dir / RAW_RESPONSE_NAME
    has_outputs = outputs_dir.is_dir() and any(outputs_dir.iterdir())
    if not result_path.exists() and not has_outputs and not log_path.exists() and not raw_resp_path.exists():
        return None
    hist_root = packet_dir / HISTORY_DIR
    hist_root.mkdir(parents=True, exist_ok=True)
    existing_nums = []
    for entry in hist_root.iterdir():
        m = re.fullmatch(r"run_(\d+)", entry.name)
        if m:
            existing_nums.append(int(m.group(1)))
    next_num = (max(existing_nums) + 1) if existing_nums else 1
    dest = hist_root / f"run_{next_num:03d}"
    dest.mkdir(parents=True, exist_ok=False)
    if result_path.exists():
        shutil.move(str(result_path), str(dest / RESULT_NAME))
    if has_outputs:
        shutil.move(str(outputs_dir), str(dest / "outputs"))
    if log_path.exists():
        shutil.move(str(log_path), str(dest / LOG_NAME))
    if raw_resp_path.exists():
        shutil.move(str(raw_resp_path), str(dest / RAW_RESPONSE_NAME))
    return dest


def _cached_result(packet_dir: Path, request_sha: str, adapter_tool: str):
    """同じ request_sha256 かつ同じアダプタ設定（x_adapter_tool、無ければ tool.name）の控えがあれば返す（ok / blocked とも再利用）。"""
    result_path = packet_dir / RESULT_NAME
    if not result_path.is_file():
        return None
    try:
        result = read_result(result_path, request_sha, packet_dir=packet_dir)
    except PipelineError:
        return None
    recorded_tool = result.get("x_adapter_tool") or (result.get("tool") or {}).get("name")
    if recorded_tool != adapter_tool:
        return None
    if result["status"] == "ok" and result["outputs"]:
        return result
    if result["status"] == "blocked":
        return result
    return None


def run_job(job_path, adapter_path, out=None, allow_send=False, force=False):
    """依頼の束を書き、既存キャッシュが無ければアダプタを実行して結果を検証する。

    → (result_dict, packet_dir, cached_bool)
    """
    with _prepared_packet(job_path, out) as packet:
        return _run_prepared(packet, adapter_path, allow_send, force)


def _run_prepared(packet, adapter_path, allow_send, force):
    request_path, request, request_sha = packet
    packet_dir = request_path.parent
    adapter = load_adapter(adapter_path)

    if not force:
        cached = _cached_result(packet_dir, request_sha, adapter["tool"])
        if cached is not None:
            return cached, packet_dir, True

    if adapter["sends_data"] and not allow_send:
        raise PipelineError(
            f"アダプタ {Path(adapter['path']).name} は素材を外部へ送ります（sends_data: true）。"
            "送ってよいときだけ --allow-send を付けてください。送らずに確認するなら `mv handoff request` で束だけ書けます"
        )

    # 前の結果・画像は消さずに history/run_NNN/ へ退避してから実行する
    _archive_existing_result(packet_dir)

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
    # 起動したアダプタ設定の tool 名を Orpheus 側で結果へ記録する（アダプタ自身の tool.name と食い違っても控えが効くようにする）
    changed = result.get("x_adapter_tool") != adapter["tool"]
    result["x_adapter_tool"] = adapter["tool"]
    # pixel_sha256 が未記入の出力があれば Orpheus 側で補完して保存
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

    既存の結果がある場合は history/run_NNN/ へ退避してから取り込む。
    → (result_dict, packet_dir)
    """
    with _prepared_packet(job_path, out) as packet:
        return _take_prepared(packet, from_path, tool_name, model)


def _take_prepared(packet, from_path, tool_name, model):
    request_path, request, request_sha = packet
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

    outputs = []
    # --from が現在の outputs/ 自体でも、検査が終わるまで取り込み元と前回の結果を保つ。
    with TemporaryDirectory(dir=packet_dir) as tmp:
        staged = Path(tmp)
        for index, file_path in enumerate(sources):
            name = f"out_{index:02d}{file_path.suffix.lower()}"
            dest = staged / name
            shutil.copy2(file_path, dest)
            w, h, fmt, mode, _ = _inspect_image(dest)
            outputs.append({
                "file": f"outputs/{name}",
                "role": "layer" if request["kind"] == "layers" else "output",
                "sha256": sha256(dest),
                "pixel_sha256": pixel_sha256(dest),
                "size": [w, h],
                "format": fmt,
                "mode": mode,
            })

        _archive_existing_result(packet_dir)
        outputs_dir = packet_dir / "outputs"
        outputs_dir.mkdir(exist_ok=True)
        for image in staged.iterdir():
            image.replace(outputs_dir / image.name)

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


def _resolve_base_path(packet_dir: Path, edit: dict) -> Path:
    local_path = packet_dir / LOCAL_META_NAME
    if local_path.is_file():
        local_meta = read_json(local_path)
        raw = local_meta.get("base_path") if isinstance(local_meta, dict) else None
        if raw:
            return Path(raw)
    if edit.get("base_path"):
        return Path(edit["base_path"])
    raise PipelineError(
        f"元絵のローカルパスが {LOCAL_META_NAME} に見つかりません（別の場所へ移した束は、元の job.json から `mv handoff request` で束を書き直してください）"
    )


def _restore_rgba_preserving_outside(base_path: Path, compared_rgb: np.ndarray, inside: np.ndarray, feather_px: float, out_path: Path) -> None:
    """透過のある元絵に対して、範囲の外の RGBA 4 チャンネルを 1 ビットも変えず元絵のまま保持して復元画を書き出す。"""
    with Image.open(base_path) as raw:
        orig_rgba = np.asarray(ImageOps.exif_transpose(raw).convert("RGBA"), dtype=np.uint8)
    size = int(round(feather_px)) * 2 + 1
    soft = handoff.gaussian_blur(handoff.erode(inside, size), feather_px / 2) if feather_px > 0 else inside
    soft = np.minimum(soft, inside)
    out = orig_rgba.copy()
    active = soft > 0.0
    if active.any():
        w = soft[active, None]
        blended = orig_rgba[active, :3].astype(np.float32) * (1.0 - w) + compared_rgb[active] * w
        out[active, :3] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGBA").save(out_path, format="PNG")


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

    base_path = _resolve_base_path(packet_dir, edit)
    if not base_path.is_file():
        raise PipelineError(f"元の絵が見つかりません: {base_path}")
    # 依頼作成後に元絵が書き換わっていないか sha256 で照合する
    actual_base_sha = sha256(base_path)
    if edit.get("base_sha256") and actual_base_sha != edit["base_sha256"]:
        raise PipelineError(
            f"元の絵 {base_path.name} の sha256 が依頼の記録と一致しません"
            f"（依頼時 {edit['base_sha256'][:12]}、現在 {actual_base_sha[:12]}）。元絵が書き換わっています"
        )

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
    if not use_regions:
        raise PipelineError("この依頼には regions が書かれていません（マスク画像のみの依頼を検査するときは --region X0,Y0,X1,Y1 を指定してください）")
    use_regions_width = regions_width if regions_width is not None else edit.get("regions_width")

    if restore is not None and Path(restore).suffix.lower() != ".png":
        raise PipelineError(f"--restore は PNG（.png）にしてください: {Path(restore).name}")
    if feather < 0:
        raise PipelineError("--feather は 0 以上にしてください")

    out_dir = Path(out).resolve() if out else (packet_dir / "handoff_report")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 元絵に透過または EXIF 向き（Orientation）がある場合は、送信時と同じ正立・不透明化済みの写しを比較の基準にする
    check_base = base_path
    had_alpha = bool(edit.get("had_alpha"))
    with Image.open(base_path) as raw_bimg:
        exif_orient = raw_bimg.getexif().get(274, 1)  # EXIF Orientation tag (1 = normal)
        needs_orient = exif_orient not in (None, 1)
        if had_alpha:
            alpha_fill = tuple(edit.get("alpha_fill") or DEFAULT_ALPHA_FILL)
            flat_base_path = out_dir / "flattened_base.png"
            flatten_alpha(ImageOps.exif_transpose(raw_bimg), fill=alpha_fill).save(flat_base_path, format="PNG")
            check_base = flat_base_path
        elif needs_orient:
            oriented_base_path = out_dir / "oriented_base.png"
            ImageOps.exif_transpose(raw_bimg).convert("RGB").save(oriented_base_path, format="PNG")
            check_base = oriented_base_path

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
                "base": {"name": base_path.name, "sha256": actual_base_sha},
                "delivered": {"name": delivered_path.name, "sha256": sha256(delivered_path)},
                "job": {
                    "request_sha256": request_sha,
                    "kind": request["kind"],
                    "crop_box": crop_box,
                    "paste": None,
                    "had_alpha": had_alpha,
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

    # 透過元絵の --restore は範囲外の RGBA を 1 ビットも変えず元絵から直接写すため、handoff.run の RGB 復元を迂回して専用合成する
    alpha_restored = False
    if had_alpha and restore is not None:
        parsed = [handoff.parse_region(r) for r in use_regions]
        report, _, compared, inside, scale = handoff.check(
            check_base, check_target, parsed, use_regions_width, tolerance, max_changed, allow_resize,
        )
        if compared is None:
            raise PipelineError("大きさが違うので、範囲の外を戻した絵を書けません（--allow-resize で縮めて比べると書けます）")
        _restore_rgba_preserving_outside(base_path, compared, inside, feather * scale, Path(restore))
        report["restored"] = {
            "name": Path(restore).name,
            "sha256": sha256(restore),
            "feather": feather,
            "alpha_restored": True,
        }
        report_dir = out_dir
        alpha_restored = True
    else:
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

    if had_alpha or check_base != base_path:
        report["base"] = {"name": base_path.name, "sha256": actual_base_sha}

    if paste_info and paste_info["resized"]:
        report["size"]["resized"] = True
        report["size"]["same"] = False
        if report["status"] == "pass":
            report["status"] = "warn"
        msg = "切り出し結果の大きさが違ったため、切り出し枠へ面積の平均で合わせてから貼り戻しました（位置が合っている前提）"
        if msg not in report["reasons"]:
            report["reasons"].append(msg)

    report["job"] = {
        "request_sha256": request_sha,
        "kind": request["kind"],
        "crop_box": crop_box,
        "paste": paste_info,
        "had_alpha": had_alpha,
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
