r"""`mv handoff run` から呼ぶ Gemini Nano Banana 3 のアダプタ（**画像を Google の Gemini API へ送る**）。

標準ライブラリだけで動く（追加の依存は要らない）。
依頼の束（request.json と入力 PNG）を読み、Interactions API（v1beta）へ送り、
返ってきた PNG 画像を保存して image-job-result/0.1 の JSON を書く。

- **送信する**: アダプタ設定（--adapter の JSON）には必ず `"sends_data": true` を書く。
  Orpheus は `--allow-send` が無いと、このプログラムを呼ばない。
- **鍵と接続先の制限**: 環境変数 `GEMINI_API_KEY` からだけ読む。鍵を付ける通信先は
  `https://generativelanguage.googleapis.com` のみに限定し、`@` / `\` を含む URL や 3xx の転送は拒否する。
  応答の `uri` がそれ以外のホストを指す場合は通信せず失敗として記録する。
- **生返答の保全**: HTTP 200 の返答は解析前に `<packet>/response_raw.json` へ保存する。
  正常終了（`ok`）時は巨大な base64 本体だけを伏せた構造控えに置き換え、異常時（想定外スキーマ・別ホスト `uri` 等）は
  手がかりと画像を失わないよう生の返答をそのまま残す。
- **形式は必ず PNG**: `response_format.mime_type` に `"image/png"` を指定する（省略すると JPEG になる）。
- **既定で Google 側に会話を残さない**: `store: false` を既定にする（`--store` で変更可）。
- **seed は付けない**: Nano Banana 3 は seed を受け付けない（付けると 400）。
- **マスク編集（`edit`）**: 元絵に `reference_type: "base_image"`、マスクに `reference_type: "mask"` の
  `annotations` を付け、`image_size` を切り出し/元絵サイズ（1K / 2K）に合わせて指定する。
- **超解像（`upscale`）**: 公式仕様どおりテキスト・`aspect_ratio` は送らず、画像のみ＋`task: "upscale"` で送る（既定 2K）。
- **分解・切り抜き・深度・法線**: `aspect_ratio` 未指定時は入力比に最も近い公式 14 種から自動設定し、
  `image_size` 未指定時は `"2K"`、`thinking_level` は既定 `"high"`（`cutout` 除く）。
- **blocked と failed の区別**: HTTP 4xx/5xx は常に `failed` とする。`blocked` は API が内容拒否を明示したときのみ。
- **料金は書かない**: トークン数（`usage`）と経過秒数（`elapsed_s`）だけを記録する。

    python scripts/image_gemini.py --request REQ --output OUT --outputs-dir DIR
                                   [--model gemini-nano-banana-3] [--timeout 600] [--store] [--dry-run]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

API_HOST = "generativelanguage.googleapis.com"
API_BASE = f"https://{API_HOST}/v1beta"
API_REVISION = "2026-05-20"
DEFAULT_MODEL = "gemini-nano-banana-3"
DEFAULT_TIMEOUT_S = 600.0
POLL_INTERVAL_S = 5.0
RESULT_SCHEMA = "image-job-result/0.1"
RAW_RESPONSE_NAME = "response_raw.json"
PENDING_STATUSES = frozenset({"in_progress", "queued", "running", "pending", "processing"})
BLOCKED_STATUSES = frozenset({"blocked", "refused", "safety", "content_filter"})
HIGH_THINKING_KINDS = frozenset({"layers", "depth", "normal"})
AUTO_RATIO_2K_KINDS = frozenset({"layers", "cutout", "depth", "normal"})

ASPECT_RATIOS = (
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
)
_ASPECT_VALUES = tuple((label, int(label.split(":")[0]) / int(label.split(":")[1])) for label in ASPECT_RATIOS)

MASK_EDIT_MIN_SIDE = 512
MASK_EDIT_MAX_SIDE = 2048
MASK_EDIT_MAX_ASPECT = 8.0

MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
EXT_BY_MIME = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

DEFAULT_PROMPTS = {
    "layers": (
        "Decompose this image into separate full-canvas registered PNG layers. "
        "Layer 0 must be the clean inpainted background with foreground elements removed. "
        "Subsequent layers must be individual foreground elements on transparent backgrounds aligned to the original canvas."
    ),
    "cutout": (
        "Isolate the main subject from this image on a clean transparent background (RGBA PNG). "
        "Preserve fine edges, hair, and details without altering colors or proportions of the subject."
    ),
    "depth": (
        "Estimate a pixel-aligned monocular metric depth map of this image and output it as a lossless rainbow color-coded RGB PNG."
    ),
    "normal": (
        "Estimate a pixel-aligned camera-space 3D surface normal map of this image and output it as a lossless RGB PNG "
        "mapping surface normal XYZ components from [-1, 1] to [0, 255]."
    ),
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """3xx 転送を一切追わない（他ホストへ x-goog-api-key が持ち出されるのを防ぐ）。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def is_allowed_api_url(url: str) -> bool:
    """鍵付き通信を許可する URL か（https://generativelanguage.googleapis.com のみ。@ や \\ を含む URL は拒否）。"""
    if not isinstance(url, str) or "@" in url or "\\" in url:
        return False
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if (parsed.hostname or "").lower() != API_HOST:
        return False
    if parsed.port not in (None, 443):
        return False
    return True


def closest_aspect_ratio(width: int, height: int) -> str:
    """入力の縦横比に最も近い公式 14 種の縦横比文字列を返す。"""
    ratio = width / max(1, height)
    return min(_ASPECT_VALUES, key=lambda pair: abs(pair[1] - ratio))[0]


def _png_size(raw: bytes) -> tuple[int, int] | None:
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        return int(w), int(h)
    return None


def _jpeg_size(raw: bytes) -> tuple[int, int] | None:
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        return None
    pos = 2
    while pos + 4 < len(raw):
        if raw[pos] != 0xFF:
            break
        while pos < len(raw) and raw[pos] == 0xFF:
            pos += 1
        if pos >= len(raw):
            break
        marker = raw[pos]
        pos += 1
        if marker in (0xD8, 0xD9):
            continue
        if pos + 2 > len(raw):
            break
        seg_len = struct.unpack(">H", raw[pos:pos + 2])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3) and pos + 7 <= len(raw):
            h, w = struct.unpack(">HH", raw[pos + 3:pos + 7])
            return int(w), int(h)
        pos += seg_len
    return None


def _png_has_white_pixel(raw: bytes) -> bool:
    """PNG マスクに 127 より大きい画素が 1 つ以上含まれるかを標準ライブラリだけで確かめる。"""
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        chunk = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _c, _f, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or interlace != 0:
        return True
    bpp_map = {0: 1, 2: 3, 4: 2, 6: 4}
    bpp = bpp_map.get(color_type)
    if bpp is None:
        return True
    data = zlib.decompress(bytes(idat))
    stride = width * bpp
    prev = bytearray(stride)
    src = 0
    for _ in range(height):
        ftype = data[src]
        src += 1
        row = bytearray(data[src:src + stride])
        src += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                p = left + up - ul
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else ul)
                row[i] = (row[i] + pred) & 0xFF
        for x in range(0, stride, bpp):
            if row[x] > 127:
                return True
        prev = row
    return False


def image_dimensions(raw: bytes, fallback: list[int] | None = None) -> list[int]:
    size = _png_size(raw) or _jpeg_size(raw)
    if size is not None:
        return [size[0], size[1]]
    if fallback and len(fallback) == 2:
        return [int(fallback[0]), int(fallback[1])]
    return [1, 1]


def sanitize_secret(text: str, api_key: str) -> str:
    if api_key and api_key in text:
        return text.replace(api_key, "***")
    return text


def _default_edit_image_size(width: int, height: int) -> str:
    return "1K" if max(width, height) <= 1024 else "2K"


def redact_base64_in_obj(obj):
    """再帰的に辞書内の巨大な base64 data / 思考 signature 文字列をプレースホルダへ置き換えた写しを返す。"""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "data" and isinstance(v, str) and len(v) > 64:
                out[k] = f"<base64 {len(v)} chars>"
            elif k == "signature" and isinstance(v, str) and len(v) > 64:
                out[k] = f"<signature {len(v)} chars>"
            else:
                out[k] = redact_base64_in_obj(v)
        return out
    if isinstance(obj, list):
        return [redact_base64_in_obj(x) for x in obj]
    return obj


def build_payload(request: dict, packet_dir: Path, model: str, store: bool = False) -> tuple[dict, list[dict]]:
    """image-job-request/0.1 から Interactions API (v1beta) のリクエスト JSON を組み立てる。"""
    kind = request["kind"]
    settings = dict(request.get("settings") or {})
    inputs_spec = list(request.get("inputs") or [])
    raw_prompt = (request.get("prompt") or "").strip()

    if kind == "upscale":
        if raw_prompt:
            raise ValueError("kind=upscale ではテキスト指示文（prompt）を付けられません（API が 400 で拒否します）")
        if settings.get("aspect_ratio"):
            raise ValueError("kind=upscale では aspect_ratio を指定できません（API が 400 で拒否します）")
        if not (1 <= len(inputs_spec) <= 14):
            raise ValueError(f"kind=upscale の入力画像は 1〜14 枚にしてください（現在 {len(inputs_spec)} 枚）")

    role_order = {"base": 0, "mask": 1, "reference": 2}
    ordered = sorted(enumerate(inputs_spec), key=lambda pair: (role_order.get(pair[1]["role"], 9), pair[0]))

    parts = []
    input_summary = []
    base_size: list[int] | None = None
    mask_size: list[int] | None = None
    mask_raw: bytes | None = None

    for _, item in ordered:
        img_path = (packet_dir / item["file"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"入力画像が見つかりません: {img_path}")
        raw_bytes = img_path.read_bytes()
        mime = MIME_BY_EXT.get(img_path.suffix.lower(), "image/png")
        dims = image_dimensions(raw_bytes, fallback=item.get("size"))
        b64 = base64.standard_b64encode(raw_bytes).decode("ascii")
        block: dict = {"type": "image", "mime_type": mime, "data": b64}

        if item["role"] == "base":
            base_size = dims
        if kind == "edit":
            if item["role"] == "base":
                block["annotations"] = [{"type": "image_metadata", "reference_type": "base_image"}]
            elif item["role"] == "mask":
                if mime != "image/png" or _png_size(raw_bytes) is None:
                    raise ValueError("マスク編集のマスク画像は PNG にしてください")
                block["annotations"] = [{"type": "image_metadata", "reference_type": "mask"}]
                mask_size = dims
                mask_raw = raw_bytes

        parts.append(block)
        input_summary.append({
            "role": item["role"],
            "file": item["file"],
            "mime_type": mime,
            "bytes": len(raw_bytes),
            "size": dims,
        })

    if kind == "edit":
        if not raw_prompt:
            raise ValueError("kind=edit の依頼には空でない prompt が必要です")
        if base_size is None or mask_size is None or mask_raw is None:
            raise ValueError("kind=edit の依頼には base 画像と mask 画像の両方が必要です")
        bw, bh = base_size
        if bw < MASK_EDIT_MIN_SIDE or bh < MASK_EDIT_MIN_SIDE or bw > MASK_EDIT_MAX_SIDE or bh > MASK_EDIT_MAX_SIDE:
            raise ValueError(
                f"マスク編集の元絵は {MASK_EDIT_MIN_SIDE}×{MASK_EDIT_MIN_SIDE} 以上・"
                f"{MASK_EDIT_MAX_SIDE}×{MASK_EDIT_MAX_SIDE} 以下にしてください（現在 {bw}×{bh}）"
            )
        aspect = max(bw / bh, bh / bw)
        if aspect > MASK_EDIT_MAX_ASPECT:
            raise ValueError(f"マスク編集の元絵の縦横比は {MASK_EDIT_MAX_ASPECT:g}:1 以下にしてください（現在 {bw}×{bh}）")
        if mask_size != base_size:
            raise ValueError(f"マスクの大きさ（{mask_size[0]}×{mask_size[1]}）が元絵（{bw}×{bh}）と一致しません")
        if not _png_has_white_pixel(mask_raw):
            raise ValueError("マスク編集のマスクに白い画素（>127）が 1 つもありません")

    if kind != "upscale":
        prompt = raw_prompt
        if not prompt:
            prompt = DEFAULT_PROMPTS.get(kind, "")
            if kind == "layers" and settings.get("layer_names"):
                names = ", ".join(settings["layer_names"])
                prompt = f"{prompt} Requested layers: {names}."
        if not prompt:
            raise ValueError(f"kind={kind} の依頼に prompt がありません")
        parts.append({"type": "text", "text": prompt})

    response_format: dict = {
        "type": "image",
        "mime_type": "image/png",
    }
    if settings.get("image_size"):
        response_format["image_size"] = str(settings["image_size"]).upper()
    elif kind == "edit" and base_size is not None:
        response_format["image_size"] = _default_edit_image_size(base_size[0], base_size[1])
    elif kind == "upscale" or kind in AUTO_RATIO_2K_KINDS:
        response_format["image_size"] = "2K"

    if kind != "upscale":
        if settings.get("aspect_ratio"):
            response_format["aspect_ratio"] = settings["aspect_ratio"]
        elif kind in AUTO_RATIO_2K_KINDS and base_size is not None:
            response_format["aspect_ratio"] = closest_aspect_ratio(base_size[0], base_size[1])

    if kind == "cutout":
        response_format["background"] = "transparent"
    elif kind not in ("layers", "upscale") and settings.get("background"):
        response_format["background"] = settings["background"]

    payload: dict = {
        "model": model,
        "store": bool(store),
        "input": parts,
        "response_format": response_format,
    }

    gen_cfg: dict = {}
    thinking_level = settings.get("thinking_level")
    if not thinking_level and kind in HIGH_THINKING_KINDS:
        thinking_level = "high"
    if thinking_level:
        gen_cfg["thinking_level"] = thinking_level
    if kind == "upscale":
        gen_cfg["image_config"] = {"task": "upscale"}
    if gen_cfg:
        payload["generation_config"] = gen_cfg

    return payload, input_summary


def redacted_payload(payload: dict) -> dict:
    """--dry-run 表示用: base64 画像データ本体を文字数だけに置き換えた写しを返す。"""
    return redact_base64_in_obj(payload)


def _default_open(req: urllib.request.Request, timeout: float):
    opener = urllib.request.build_opener(_NoRedirectHandler())
    return opener.open(req, timeout=timeout)


def _http_json(method: str, url: str, api_key: str, payload: dict | None, timeout_s: float, opener=None) -> tuple[int, bytes]:
    if not is_allowed_api_url(url):
        raise ValueError(f"許可されていない通信先のため鍵付きリクエストを中止しました: {url}")
    headers = {
        "x-goog-api-key": api_key,
        "Api-Revision": API_REVISION,
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    open_fn = opener or _default_open
    try:
        with open_fn(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            if 300 <= status < 400:
                raise ValueError(f"リダイレクト応答（HTTP {status}）は追いません")
            return status, resp.read()
    except urllib.error.HTTPError as err:
        code = int(err.code)
        if 300 <= code < 400:
            raise ValueError(f"リダイレクト応答（HTTP {code}）は追いません") from err
        return code, err.read()


def extract_model_images(interaction: dict) -> tuple[list[dict], list[str]]:
    """Interactions API レスポンスから最終出力の画像ブロックとテキストを抽出する（thought の途中画像は除外）。"""
    images = []
    texts = []
    steps = interaction.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            for block in step.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "image" and (block.get("data") or block.get("uri")):
                    images.append(block)
                elif block.get("type") == "text" and block.get("text"):
                    texts.append(str(block["text"]))
        return images, texts

    for block in interaction.get("outputs") or []:
        if not isinstance(block, dict) or block.get("type") == "thought":
            continue
        if block.get("type") == "image" and (block.get("data") or block.get("uri")):
            images.append(block)
        elif block.get("type") == "text" and block.get("text"):
            texts.append(str(block["text"]))
    return images, texts


def _extract_usage(interaction: dict) -> dict | None:
    usage = interaction.get("usage")
    if not isinstance(usage, dict):
        return None
    cleaned = {}
    for key, value in usage.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            cleaned[key] = value
    return cleaned or None


def _api_error_message(status: int, body: bytes, api_key: str) -> str:
    raw_text = body.decode("utf-8", errors="replace")[:1500]
    try:
        parsed = json.loads(raw_text)
        msg = (parsed.get("error") or {}).get("message") or raw_text
    except ValueError:
        msg = raw_text
    return sanitize_secret(f"HTTP {status}: {msg}", api_key)


def _is_content_refusal_response(inter: dict) -> bool:
    """HTTP 200 の応答で、API が安全性・コンテンツ拒否を理由に止めたと明示しているか判定する。"""
    status = str(inter.get("status") or "").lower()
    if status in BLOCKED_STATUSES:
        return True
    err = inter.get("error")
    if isinstance(err, dict):
        code = str(err.get("code") or err.get("reason") or "").lower()
        msg = str(err.get("message") or "").lower()
        if any(tok in code for tok in ("safety", "refus", "content_filter", "prohibited")):
            return True
        if any(tok in msg for tok in ("safety filter", "content policy", "prohibited content")):
            return True
    return False


def _save_raw_response(packet_dir: Path, body: bytes, api_key: str) -> Path:
    raw_path = packet_dir / RAW_RESPONSE_NAME
    text = sanitize_secret(body.decode("utf-8", errors="replace"), api_key)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(text, encoding="utf-8")
    return raw_path


def _save_redacted_response(packet_dir: Path, inter: dict, api_key: str) -> None:
    raw_path = packet_dir / RAW_RESPONSE_NAME
    redacted = redact_base64_in_obj(inter)
    text = sanitize_secret(json.dumps(redacted, ensure_ascii=False, indent=2) + "\n", api_key)
    raw_path.write_text(text, encoding="utf-8")


def _write_result(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_request(
    request: dict,
    req_sha: str,
    packet_dir: Path,
    out_dir: Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    store: bool = False,
    opener=None,
    sleep_fn=time.sleep,
) -> tuple[dict, int]:
    """Interactions API を呼び出し、結果を保存して (result_dict, exit_code) を返す。"""
    started = time.monotonic()
    payload, _ = build_payload(request, packet_dir, model=model, store=store)
    kind = request["kind"]
    tool = {"name": "gemini-nano-banana-3", "version": "0.1", "model": model}

    def _finish(status: str, reason: str | None = None, outputs: list[dict] | None = None,
                usage: dict | None = None, interaction_id: str | None = None, text: str | None = None,
                served_model: str | None = None, raw_saved: bool = False) -> tuple[dict, int]:
        if served_model:
            tool["model"] = served_model
        result = {
            "schema_version": RESULT_SCHEMA,
            "request_sha256": req_sha,
            "status": status,
            "reason": sanitize_secret(reason, api_key) if reason else None,
            "tool": tool,
            "outputs": outputs or [],
            "usage": usage,
            "elapsed_s": round(time.monotonic() - started, 4),
            "interaction_id": interaction_id,
            "text": text,
        }
        if raw_saved:
            result["x_raw_response"] = RAW_RESPONSE_NAME
        return result, (0 if status == "ok" else 1)

    try:
        http_status, body = _http_json("POST", f"{API_BASE}/interactions", api_key, payload, timeout_s, opener=opener)
    except Exception as error:
        return _finish("failed", reason=f"通信エラー: {error}")

    # HTTP 4xx / 5xx は文面によらず failed（権限・メソッドブロック等を blocked と誤認して控えに残さない）
    if http_status != 200:
        err_msg = _api_error_message(http_status, body, api_key)
        return _finish("failed", reason=err_msg)

    # HTTP 200 の返答は解析前に生のまま保存する（想定外スキーマでも手がかりと画像を失わない）
    _save_raw_response(packet_dir, body, api_key)

    try:
        inter = json.loads(body.decode("utf-8"))
    except ValueError as error:
        return _finish("failed", reason=f"返答の JSON を読めません（生返答は {RAW_RESPONSE_NAME} に保存済み）: {error}", raw_saved=True)

    inter_id = inter.get("id")
    while inter.get("status") in PENDING_STATUSES and inter_id:
        remaining = timeout_s - (time.monotonic() - started)
        if remaining <= 0:
            return _finish("failed", reason=f"タイムアウト（{timeout_s:g} 秒）", usage=_extract_usage(inter), interaction_id=inter_id, raw_saved=True)
        sleep_fn(min(POLL_INTERVAL_S, max(0.1, remaining)))
        poll_url = f"{API_BASE}/interactions/{urllib.parse.quote(str(inter_id), safe='')}"
        try:
            p_status, p_body = _http_json("GET", poll_url, api_key, None, max(10.0, remaining), opener=opener)
        except Exception as error:
            return _finish("failed", reason=f"ポーリング通信エラー: {error}", usage=_extract_usage(inter), interaction_id=inter_id, raw_saved=True)
        if p_status != 200:
            return _finish("failed", reason=_api_error_message(p_status, p_body, api_key), usage=_extract_usage(inter), interaction_id=inter_id, raw_saved=True)
        _save_raw_response(packet_dir, p_body, api_key)
        try:
            inter = json.loads(p_body.decode("utf-8"))
        except ValueError as error:
            return _finish("failed", reason=f"ポーリング返答の JSON を読めません: {error}", interaction_id=inter_id, raw_saved=True)

    inter_status = str(inter.get("status") or "").lower()
    usage = _extract_usage(inter)
    served_model = inter.get("model") or model
    if inter_status and inter_status != "completed":
        err_detail = inter.get("error") or inter_status
        reason = f"status={inter_status}: {json.dumps(err_detail, ensure_ascii=False)[:600]}"
        status = "blocked" if _is_content_refusal_response(inter) else "failed"
        return _finish(status, reason=reason, usage=usage, interaction_id=inter_id, served_model=served_model, raw_saved=True)

    images, texts = extract_model_images(inter)
    joined_text = "\n".join(texts).strip() or None
    if not images:
        reason = f"出力画像がありません（生返答は {RAW_RESPONSE_NAME} に保存済み。text={joined_text[:300] if joined_text else 'なし'}）"
        status = "blocked" if _is_content_refusal_response(inter) else "failed"
        return _finish(status, reason=reason, usage=usage, interaction_id=inter_id, text=joined_text, served_model=served_model, raw_saved=True)

    selected = images if kind == "layers" else [images[-1]]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_outputs = []
    for idx, block in enumerate(selected):
        mime = str(block.get("mime_type") or "image/png").lower()
        ext = EXT_BY_MIME.get(mime, ".png")
        if block.get("data"):
            img_bytes = base64.standard_b64decode(block["data"])
        else:
            uri = str(block["uri"])
            if not is_allowed_api_url(uri):
                return _finish(
                    "failed",
                    reason=f"許可されていないホストの画像 uri は取得しません（{urllib.parse.urlparse(uri).hostname or uri}。生返答は {RAW_RESPONSE_NAME} に保存済み）",
                    usage=usage, interaction_id=inter_id, served_model=served_model, raw_saved=True,
                )
            try:
                u_status, img_bytes = _http_json("GET", uri, api_key, None, timeout_s, opener=opener)
            except Exception as error:
                return _finish("failed", reason=f"出力画像の取得に失敗しました: {error}", usage=usage, interaction_id=inter_id, served_model=served_model, raw_saved=True)
            if u_status != 200:
                return _finish("failed", reason=_api_error_message(u_status, img_bytes, api_key), usage=usage, interaction_id=inter_id, served_model=served_model, raw_saved=True)

        fname = f"layer_{idx:02d}{ext}" if kind == "layers" else f"out_{idx:02d}{ext}"
        dest = out_dir / fname
        dest.write_bytes(img_bytes)
        rel = dest.resolve().relative_to(packet_dir.resolve()).as_posix()
        role = ("background" if idx == 0 else "layer") if kind == "layers" else kind
        saved_outputs.append({
            "file": rel,
            "role": role,
            "sha256": hashlib.sha256(img_bytes).hexdigest(),
            "pixel_sha256": None,
            "size": image_dimensions(img_bytes),
            "format": ext.lstrip(".").upper(),
            "mode": None,
        })

    # 正常完了時は base64 本体を除いた構造控えに差し替える
    _save_redacted_response(packet_dir, inter, api_key)
    return _finish("ok", outputs=saved_outputs, usage=usage, interaction_id=inter_id, text=joined_text, served_model=served_model, raw_saved=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--outputs-dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP timeout in seconds (default: 600)")
    parser.add_argument("--store", action="store_true", help="allow Google server-side conversation storage (default: store=false)")
    parser.add_argument("--dry-run", action="store_true", help="do not send; print request summary and redacted payload JSON")
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        parser.error("--timeout は正の秒にしてください")

    raw = args.request.read_bytes()
    req_sha = hashlib.sha256(raw).hexdigest()
    request = json.loads(raw.decode("utf-8"))
    packet_dir = args.request.parent.resolve()
    out_dir = (args.outputs_dir or (packet_dir / "outputs")).resolve()

    payload, input_summary = build_payload(request, packet_dir, model=args.model, store=args.store)
    if args.dry_run:
        preview = {
            "dry_run": True,
            "endpoint": f"{API_BASE}/interactions",
            "model": args.model,
            "kind": request["kind"],
            "request_sha256": req_sha,
            "inputs": input_summary,
            "input_count": len(input_summary),
            "payload": redacted_payload(payload),
        }
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return 0

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("環境変数 GEMINI_API_KEY が設定されていません（鍵は環境変数からのみ読み込みます）", file=sys.stderr)
        return 2

    result, exit_code = run_request(
        request, req_sha, packet_dir, out_dir, api_key,
        model=args.model, timeout_s=args.timeout, store=args.store,
    )
    _write_result(args.output, result)
    if exit_code != 0:
        print(f"[image_gemini] {result['status']}: {result.get('reason')}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
