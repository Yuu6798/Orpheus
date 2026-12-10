r"""複数の `mv handoff request` パケットを Gemini Batch API（`generateContent` batch）へまとめて送り、
結果を各パケットの `image-job-result/0.1`（`result.json` と `outputs/`）へ回収するアダプタ（**画像を Google の Gemini API へ送る**）。

標準ライブラリだけで動く（追加の依存は要らない）。
公式 Batch API は `generateContent` エンドポイント（`v1beta/models/{model}:batchGenerateContent`）で動作する。

- **明示送信ゲート**: `submit` / `cancel` は `--allow-send` が無ければ送信せずに終了コード 2 で止まる（`--dry-run` は送信しない）。
- **鍵と接続先の制限**: 環境変数 `GEMINI_API_KEY` からだけ読む。鍵を付ける通信先は
  `https://generativelanguage.googleapis.com` のみに限定し（File API 再開可能アップロードの `x-goog-upload-url` を含む）、
  `@` / `\` を含む URL や 3xx の転送は拒否する。
- **インライン / ファイル自動切替**: `--mode auto`（既定）はリクエスト合計が 18 MiB 以下なら inline、
  超過時は JSONL を File API（resumable upload）経由で送る。
- **キャッシュと退避**: `submit` は同じ `request_sha256` の有効な `ok` / `blocked` 結果が既にあるパケットをスキップする（`--force` で再送可）。
  `collect` で既存結果を上書きする前は `<packet>/history/run_NNN/` へ退避し、seed 無しで作った画像を失わないようにする。
- **生返答の保全と伏せ字**: 各パケットの応答は解析前に `<packet>/response_raw.json` へ保存し、
  正常完了（`ok`）時は巨大な base64 本体・思考 signature を伏せた構造控えに置き換える。
- **Interactions API 専用機能との違い**:
  - `kind: "upscale"`（`image_config.task = "upscale"`）は Interactions API 専用のため本スクリプトでは拒否する（`scripts/image_gemini.py` を使用）。
  - `kind: "edit"` のハードマスク `annotations` も Interactions API 専用。本スクリプトで `edit` を送る場合は元絵・マスク・プロンプトを
    `generateContent` のマルチモーダル入力として送り、回収後に必ず `mv handoff check --job --restore` で範囲外を復元して検査する。
- **料金は書かない**: トークン数（`usage`）と経過秒数（`elapsed_s`）だけを記録する。

    python scripts/image_gemini_batch.py submit --state batch_state.json --packet PKT1 --packet PKT2 --dry-run
    python scripts/image_gemini_batch.py submit --state batch_state.json --packet PKT1 --packet PKT2 --allow-send
    python scripts/image_gemini_batch.py status --state batch_state.json
    python scripts/image_gemini_batch.py collect --state batch_state.json
    python scripts/image_gemini_batch.py cancel --state batch_state.json --allow-send
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_HOST = "generativelanguage.googleapis.com"
API_BASE = f"https://{API_HOST}/v1beta"
UPLOAD_BASE = f"https://{API_HOST}/upload/v1beta"
DOWNLOAD_BASE = f"https://{API_HOST}/download/v1beta"

DEFAULT_MODEL = "gemini-3-pro-image-preview"
DEFAULT_TIMEOUT_S = 180.0
INLINE_MAX_BYTES = 18 * 1024 * 1024

STATE_SCHEMA = "image-batch-state/0.1"
RESULT_SCHEMA = "image-job-result/0.1"
REQUEST_NAME = "request.json"
RESULT_NAME = "result.json"
RAW_RESPONSE_NAME = "response_raw.json"
LOG_NAME = "adapter.log"
HISTORY_DIR = "history"
ADAPTER_TOOL_NAME = "gemini-batch"

TERMINAL_STATES = frozenset({
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
})
REFUSAL_REASONS = frozenset({
    "SAFETY",
    "PROHIBITED_CONTENT",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "BLOCKLIST",
    "RECITATION",
    "IMAGE_RECITATION",
    "SPII",
})
AUTO_RATIO_2K_KINDS = frozenset({"layers", "cutout", "depth", "normal"})

ASPECT_RATIOS = (
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
)
_ASPECT_VALUES = tuple((label, int(label.split(":")[0]) / int(label.split(":")[1])) for label in ASPECT_RATIOS)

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

_RESOURCE_RE = re.compile(r"^(batches|files)/[A-Za-z0-9_.-]+$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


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


def validate_resource_name(name: str, expected_prefix: str) -> str:
    """Google API リソース名（batches/... または files/...）を検証する。"""
    if not isinstance(name, str) or not name.startswith(f"{expected_prefix}/") or not _RESOURCE_RE.match(name) or ".." in name:
        raise ValueError(f"不正なリソース名です（{expected_prefix}/... の形式が必要）: {name!r}")
    return name


def validate_model_name(model: str) -> str:
    cleaned = model.removeprefix("models/") if isinstance(model, str) else ""
    if not cleaned or not _MODEL_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"不正なモデル名です: {model!r}")
    return cleaned


def closest_aspect_ratio(width: int, height: int) -> str:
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


def _webp_size(raw: bytes) -> tuple[int, int] | None:
    if raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return None
    chunk = raw[12:16]
    if chunk == b"VP8X" and len(raw) >= 30:
        return 1 + int.from_bytes(raw[24:27], "little"), 1 + int.from_bytes(raw[27:30], "little")
    if chunk == b"VP8L" and len(raw) >= 25 and raw[20] == 0x2f:
        packed = int.from_bytes(raw[21:25], "little")
        return 1 + (packed & 0x3fff), 1 + ((packed >> 14) & 0x3fff)
    if chunk == b"VP8 " and len(raw) >= 30 and raw[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack_from("<HH", raw, 26)
        return width & 0x3fff, height & 0x3fff
    return None


def image_dimensions(raw: bytes, fallback: list[int] | None = None) -> list[int]:
    size = _png_size(raw) or _jpeg_size(raw) or _webp_size(raw)
    if size is not None:
        return [size[0], size[1]]
    if fallback and len(fallback) == 2:
        return [int(fallback[0]), int(fallback[1])]
    return [1, 1]


def sanitize_secret(text: str, api_key: str) -> str:
    if api_key and api_key in text:
        return text.replace(api_key, "***")
    return text


def redact_large_fields(obj):
    """再帰的に辞書内の巨大な base64 data / 思考 signature 文字列をプレースホルダへ置き換えた写しを返す。"""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "data" and isinstance(v, str) and len(v) > 64:
                out[k] = f"<base64 {len(v)} chars>"
            elif k in ("signature", "thoughtSignature", "thought_signature") and isinstance(v, str) and len(v) > 64:
                out[k] = f"<signature {len(v)} chars>"
            else:
                out[k] = redact_large_fields(v)
        return out
    if isinstance(obj, list):
        return [redact_large_fields(x) for x in obj]
    return obj


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_open(req: urllib.request.Request, timeout: float):
    opener = urllib.request.build_opener(_NoRedirectHandler())
    return opener.open(req, timeout=timeout)


def _http_request(
    method: str,
    url: str,
    api_key: str,
    body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    opener=None,
    include_key: bool = True,
) -> tuple[int, dict[str, str], bytes]:
    if not is_allowed_api_url(url):
        raise ValueError(f"許可されていない通信先のためリクエストを中止しました: {url}")
    headers = dict(extra_headers or {})
    if include_key:
        headers["x-goog-api-key"] = api_key
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    open_fn = opener or _default_open
    try:
        with open_fn(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            if 300 <= status < 400:
                raise ValueError(f"リダイレクト応答（HTTP {status}）は追いません")
            raw_headers = getattr(resp, "headers", None) or {}
            norm_headers = {str(k).lower(): str(v) for k, v in dict(raw_headers).items()}
            return status, norm_headers, resp.read()
    except urllib.error.HTTPError as err:
        code = int(err.code)
        if 300 <= code < 400:
            raise ValueError(f"リダイレクト応答（HTTP {code}）は追いません") from err
        raw_headers = getattr(err, "headers", None) or {}
        norm_headers = {str(k).lower(): str(v) for k, v in dict(raw_headers).items()}
        return code, norm_headers, err.read()


def _api_error_message(status: int, body: bytes, api_key: str) -> str:
    raw_text = sanitize_secret(body.decode("utf-8", errors="replace"), api_key)[:1500]
    try:
        parsed = json.loads(raw_text)
        msg = (parsed.get("error") or {}).get("message") or raw_text
    except ValueError:
        msg = raw_text
    return sanitize_secret(f"HTTP {status}: {msg}", api_key)


def _resolve_packet_dir(raw_path: Path) -> tuple[Path, Path]:
    resolved = raw_path.resolve()
    if resolved.is_file() and resolved.name == REQUEST_NAME:
        return resolved.parent, resolved
    req_path = resolved / REQUEST_NAME
    if not req_path.is_file():
        raise FileNotFoundError(f"{REQUEST_NAME} が見つかりません: {req_path}")
    return resolved, req_path


def _packet_file(packet_dir: Path, name: str) -> Path:
    rel = Path(name)
    full = (packet_dir / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not full.is_relative_to(packet_dir.resolve()):
        raise ValueError("ファイルがパケットの外を指しています")
    return full


def _verified_result(packet_dir: Path, req_sha: str) -> dict | None:
    result_path = packet_dir / RESULT_NAME
    if not result_path.is_file():
        return None
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != RESULT_SCHEMA or data.get("request_sha256") != req_sha:
            return None
        if data.get("status") not in {"ok", "blocked", "failed"} or not isinstance(data.get("tool"), dict):
            return None
        outputs = data["outputs"]
        if not isinstance(outputs, list) or (data.get("status") == "ok" and not outputs):
            return None
        for output in outputs:
            path = _packet_file(packet_dir, output["file"])
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != output["sha256"]:
                    return None
        return data
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _archive_existing_packet_outputs(packet_dir: Path) -> str | None:
    """既存の result.json / outputs/ / adapter.log / response_raw.json を history/run_NNN/ へ退避する。"""
    targets = [
        packet_dir / RESULT_NAME,
        packet_dir / "outputs",
        packet_dir / LOG_NAME,
        packet_dir / RAW_RESPONSE_NAME,
    ]
    existing = [p for p in targets if p.exists()]
    if not existing:
        return None
    hist_root = packet_dir / HISTORY_DIR
    hist_root.mkdir(parents=True, exist_ok=True)
    idx = 1
    while (hist_root / f"run_{idx:03d}").exists():
        idx += 1
    run_dir = hist_root / f"run_{idx:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        for item in existing:
            item.replace(run_dir / item.name)
    except OSError:
        for moved in run_dir.iterdir():
            moved.replace(packet_dir / moved.name)
        run_dir.rmdir()
        raise
    return run_dir.relative_to(packet_dir).as_posix()


def build_generate_content_request(request: dict, packet_dir: Path) -> tuple[dict, list[dict]]:
    """image-job-request/0.1 から generateContent Batch API 用の GenerateContentRequest を組み立てる。"""
    if request.get("schema_version") != "image-job-request/0.1":
        raise ValueError("mv handoff request で作った image-job-request/0.1 のパケットを指定してください")
    kind = request["kind"]
    if kind == "upscale":
        raise ValueError(
            "このバッチアダプタは kind=upscale に対応していません。"
            "scripts/image_gemini.py を使用してください"
        )
    if kind not in {"generate", "edit", "layers", "cutout", "depth", "normal"}:
        raise ValueError(f"未対応の依頼種別です: {kind}")

    settings = dict(request.get("settings") or {})
    inputs_spec = list(request.get("inputs") or [])
    raw_prompt = (request.get("prompt") or "").strip()

    role_order = {"base": 0, "mask": 1, "reference": 2}
    roles = [item["role"] for item in inputs_spec]
    if any(role not in role_order for role in roles):
        raise ValueError("依頼に不明な入力画像の role があります")
    if kind == "edit" and (roles.count("base") != 1 or roles.count("mask") != 1):
        raise ValueError("マスク編集には base と mask の入力画像が 1 枚ずつ必要です")
    if kind in AUTO_RATIO_2K_KINDS and roles.count("base") != 1:
        raise ValueError(f"{kind} の依頼には base の入力画像が 1 枚必要です")
    ordered = sorted(enumerate(inputs_spec), key=lambda pair: (role_order.get(pair[1]["role"], 9), pair[0]))

    parts: list[dict] = []
    input_summary: list[dict] = []
    base_size: list[int] | None = None

    for _, item in ordered:
        img_path = _packet_file(packet_dir, item["file"])
        if not img_path.is_file():
            raise FileNotFoundError(f"入力画像が見つかりません: {img_path}")
        raw_bytes = img_path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != item.get("sha256"):
            raise ValueError(f"依頼と入力画像の sha256 が一致しません: {item['file']}")
        mime = MIME_BY_EXT.get(img_path.suffix.lower(), "image/png")
        dims = image_dimensions(raw_bytes, fallback=item.get("size"))
        b64 = base64.standard_b64encode(raw_bytes).decode("ascii")
        if item["role"] == "base":
            base_size = dims
        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        input_summary.append({
            "role": item["role"],
            "file": item["file"],
            "mime_type": mime,
            "bytes": len(raw_bytes),
            "size": dims,
        })

    prompt = raw_prompt
    if not prompt:
        prompt = DEFAULT_PROMPTS.get(kind, "")
        if kind == "layers" and settings.get("layer_names"):
            names = ", ".join(settings["layer_names"])
            prompt = f"{prompt} Requested layers: {names}."
    if not prompt:
        raise ValueError(f"kind={kind} の依頼に prompt がありません")

    if kind == "edit":
        prompt = (
            f"{prompt}\n"
            "(Edit only the white region indicated in the accompanying binary mask image; "
            "keep all black regions strictly unchanged.)"
        )
    parts.append({"text": prompt})

    image_config: dict = {}
    if settings.get("aspect_ratio"):
        image_config["aspectRatio"] = settings["aspect_ratio"]
    elif kind in AUTO_RATIO_2K_KINDS and base_size is not None:
        image_config["aspectRatio"] = closest_aspect_ratio(base_size[0], base_size[1])

    if settings.get("image_size"):
        image_config["imageSize"] = str(settings["image_size"]).upper()
    elif kind == "edit" and base_size is not None:
        image_config["imageSize"] = "1K" if max(base_size) <= 1024 else "2K"
    elif kind in AUTO_RATIO_2K_KINDS:
        image_config["imageSize"] = "2K"

    if kind == "cutout":
        image_config["background"] = "TRANSPARENT"
    elif kind != "layers" and settings.get("background"):
        image_config["background"] = settings["background"].upper()

    gen_cfg: dict = {"responseFormat": {"text": {}, "image": {"mimeType": "IMAGE_PNG", "delivery": "INLINE"}}}
    if image_config:
        gen_cfg["imageConfig"] = image_config
    thinking = settings.get("thinking_level")
    if thinking is None and kind in {"layers", "depth", "normal"}:
        thinking = "high"
    if thinking:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking.upper()}

    gc_request = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    return gc_request, input_summary


def build_batch_entries(
    packet_paths: list[Path],
    force: bool = False,
) -> tuple[list[dict], list[dict]]:
    """複数パケットを検証して (送信用 entries, スキップ済みリスト) を返す。"""
    entries: list[dict] = []
    skipped: list[dict] = []
    seen_dirs: set[Path] = set()
    idx = 0

    for raw_path in packet_paths:
        packet_dir, req_path = _resolve_packet_dir(raw_path)
        if packet_dir in seen_dirs:
            raise ValueError(f"同じパケットが重複指定されています: {packet_dir}")
        seen_dirs.add(packet_dir)

        raw = req_path.read_bytes()
        req_sha = hashlib.sha256(raw).hexdigest()
        request = json.loads(raw.decode("utf-8"))

        cached = _verified_result(packet_dir, req_sha) if not force else None
        if cached and cached.get("status") in ("ok", "blocked"):
            skipped.append({
                "packet_dir": str(packet_dir),
                "request_sha256": req_sha,
                "kind": request.get("kind"),
                "reason": "cached",
            })
            continue

        gc_req, input_summary = build_generate_content_request(request, packet_dir)
        key = f"item_{idx:03d}"
        idx += 1
        entries.append({
            "key": key,
            "packet_dir": str(packet_dir),
            "request_sha256": req_sha,
            "kind": request["kind"],
            "inputs": input_summary,
            "gc_request": gc_req,
        })
    return entries, skipped


def build_inline_batch_payload(entries: list[dict], display_name: str) -> dict:
    return {
        "batch": {
            "display_name": display_name,
            "input_config": {
                "requests": {
                    "requests": [
                        {
                            "request": entry["gc_request"],
                            "metadata": {"key": entry["key"]},
                        }
                        for entry in entries
                    ]
                }
            },
        }
    }


def build_jsonl_bytes(entries: list[dict]) -> bytes:
    lines = [
        json.dumps({"key": entry["key"], "request": entry["gc_request"]}, ensure_ascii=False)
        for entry in entries
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _extract_batch_state(status_obj: dict) -> str:
    if status_obj.get("done") and status_obj.get("error"):
        code = (status_obj["error"] or {}).get("code")
        return "JOB_STATE_CANCELLED" if code == 1 else "JOB_STATE_FAILED"
    meta = status_obj.get("metadata")
    if isinstance(meta, dict) and meta.get("state"):
        return str(meta["state"]).replace("BATCH_STATE_", "JOB_STATE_", 1)
    if status_obj.get("state"):
        return str(status_obj["state"]).replace("BATCH_STATE_", "JOB_STATE_", 1)
    if status_obj.get("done") is True:
        if status_obj.get("error"):
            return "JOB_STATE_FAILED"
        return "JOB_STATE_SUCCEEDED"
    return "JOB_STATE_PENDING"


def _upload_jsonl_file(
    jsonl_bytes: bytes,
    display_name: str,
    api_key: str,
    timeout_s: float,
    opener=None,
) -> str:
    """File API の resumable upload で JSONL を上げ、file_name（files/...）を返す。"""
    start_url = f"{UPLOAD_BASE}/files"
    meta_body = json.dumps({"file": {"display_name": display_name}}).encode("utf-8")
    status, headers, resp_body = _http_request(
        "POST",
        start_url,
        api_key,
        body=meta_body,
        extra_headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(jsonl_bytes)),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        timeout_s=timeout_s,
        opener=opener,
    )
    if status != 200:
        raise RuntimeError(f"File API upload start failed: {_api_error_message(status, resp_body, api_key)}")

    upload_url = headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("File API upload start 応答に x-goog-upload-url ヘッダーがありません")
    if not is_allowed_api_url(upload_url):
        raise ValueError("許可されていないアップロード先 URL のため中止しました")

    u_status, _, u_body = _http_request(
        "POST",
        upload_url,
        api_key,
        body=jsonl_bytes,
        extra_headers={
            "Content-Length": str(len(jsonl_bytes)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        timeout_s=timeout_s,
        opener=opener,
        include_key=False,
    )
    if u_status != 200:
        raise RuntimeError(f"File API upload finalize failed: {_api_error_message(u_status, u_body, api_key)}")

    parsed = json.loads(u_body.decode("utf-8"))
    file_obj = parsed.get("file") if isinstance(parsed.get("file"), dict) else parsed
    file_name = file_obj.get("name")
    return validate_resource_name(str(file_name or ""), "files")


def _write_state(path: Path, state: dict) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _result_digest(packet_dir: Path) -> str | None:
    result_file = packet_dir / RESULT_NAME
    return hashlib.sha256(result_file.read_bytes()).hexdigest() if result_file.is_file() else None


def submit_batch(
    packet_paths: list[Path],
    state_path: Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    display_name: str | None = None,
    mode: str = "auto",
    force: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    opener=None,
) -> tuple[dict, int]:
    """複数パケットを Batch API へ投入し、state JSON を書いて (summary, exit_code) を返す。"""
    clean_model = validate_model_name(model)
    entries, skipped = build_batch_entries(packet_paths, force=force)
    if not entries:
        summary = {
            "submitted": False,
            "reason": "送信対象の未完了パケットがありません（すべてキャッシュ済み）",
            "skipped_count": len(skipped),
            "skipped": skipped,
        }
        return summary, 0

    disp = display_name or f"orpheus-batch-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    inline_payload = build_inline_batch_payload(entries, disp)
    inline_bytes = json.dumps(inline_payload, ensure_ascii=False).encode("utf-8")

    chosen_mode = mode
    if chosen_mode == "auto":
        chosen_mode = "inline" if len(inline_bytes) <= INLINE_MAX_BYTES else "file"

    if chosen_mode not in {"file", "inline"}:
        raise ValueError(f"不明な mode です: {mode}")
    state_doc = {
        "schema_version": STATE_SCHEMA,
        "model": clean_model,
        "display_name": disp,
        "mode": chosen_mode,
        "submitted_at": _utc_now(),
        "state": "SUBMITTING",
        "items": [
            {
                "key": e["key"], "packet_dir": e["packet_dir"], "request_sha256": e["request_sha256"],
                "kind": e["kind"], "previous_result_sha256": _result_digest(Path(e["packet_dir"])),
            }
            for e in entries
        ],
        "skipped": skipped,
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with state_path.open("x", encoding="utf-8") as stream:
            json.dump(state_doc, stream, ensure_ascii=False, indent=2)
    except FileExistsError as error:
        raise ValueError(f"状態ファイルは既に使われています: {state_path}") from error

    input_file_name: str | None = None
    if chosen_mode == "inline":
        req_bytes = inline_bytes
    else:
        try:
            jsonl_bytes = build_jsonl_bytes(entries)
            input_file_name = _upload_jsonl_file(jsonl_bytes, disp, api_key, timeout_s=timeout_s, opener=opener)
        except Exception:
            state_path.unlink()
            raise
        file_payload = {
            "batch": {
                "display_name": disp,
                "input_config": {"file_name": input_file_name},
            }
        }
        req_bytes = json.dumps(file_payload, ensure_ascii=False).encode("utf-8")

    endpoint = f"{API_BASE}/models/{clean_model}:batchGenerateContent"
    status, _, body = _http_request(
        "POST",
        endpoint,
        api_key,
        body=req_bytes,
        extra_headers={"Content-Type": "application/json"},
        timeout_s=timeout_s,
        opener=opener,
    )
    if status != 200:
        if 400 <= status < 500:
            state_path.unlink()
        raise RuntimeError(f"Batch 作成失敗: {_api_error_message(status, body, api_key)}")

    created = json.loads(body.decode("utf-8"))
    batch_name = validate_resource_name(str(created.get("name") or ""), "batches")
    state_str = _extract_batch_state(created)

    state_doc.update({
        "batch_name": batch_name,
        "input_file_name": input_file_name,
        "state": state_str,
    })
    _write_state(state_path, state_doc)
    return {
        "submitted": True,
        "batch_name": batch_name,
        "model": clean_model,
        "mode": chosen_mode,
        "state": state_str,
        "item_count": len(entries),
        "skipped_count": len(skipped),
        "state_file": str(state_path),
    }, 0


def _load_state(state_path: Path) -> dict:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not state.get("batch_name"):
        raise ValueError(f"Batch ID は未確定です。送信記録の display_name で Google 側の受付状況を確認してください: {state_path}")
    return state


def _fetch_batch_status(batch_name: str, api_key: str, timeout_s: float, opener=None) -> dict:
    clean_name = validate_resource_name(batch_name, "batches")
    url = f"{API_BASE}/{clean_name}"
    status, _, body = _http_request("GET", url, api_key, timeout_s=timeout_s, opener=opener)
    if status != 200:
        raise RuntimeError(f"Batch 状態取得失敗: {_api_error_message(status, body, api_key)}")
    return json.loads(body.decode("utf-8"))


def check_status(state_path: Path, api_key: str, timeout_s: float = DEFAULT_TIMEOUT_S, opener=None) -> tuple[dict, int]:
    state_doc = _load_state(state_path)
    raw_status = _fetch_batch_status(state_doc["batch_name"], api_key, timeout_s=timeout_s, opener=opener)
    state_str = _extract_batch_state(raw_status)
    state_doc["state"] = state_str
    state_doc["last_checked_at"] = _utc_now()
    _write_state(state_path, state_doc)

    resp_obj = raw_status.get("response") or raw_status.get("dest") or {}
    return {
        "batch_name": state_doc["batch_name"],
        "state": state_str,
        "done": bool(raw_status.get("done", state_str in TERMINAL_STATES)),
        "item_count": len(state_doc.get("items") or []),
        "responses_file": resp_obj.get("responsesFile") or resp_obj.get("fileName"),
        "has_inlined_responses": bool(resp_obj.get("inlinedResponses")),
    }, 0


def _extract_gc_images_and_text(gc_resp: dict) -> tuple[list[dict], list[str], bool]:
    """GenerateContentResponse から (非 thought 画像一覧, テキスト一覧, コンテンツ拒否か) を抽出する。"""
    images: list[dict] = []
    texts: list[str] = []
    refused = False

    pf = gc_resp.get("promptFeedback") or gc_resp.get("prompt_feedback") or {}
    if isinstance(pf, dict) and str(pf.get("blockReason") or pf.get("block_reason") or "").upper() in REFUSAL_REASONS | {"OTHER"}:
        refused = True

    candidates = gc_resp.get("candidates") or []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        finish = str(cand.get("finishReason") or cand.get("finish_reason") or "").upper()
        if finish in REFUSAL_REASONS:
            refused = True
        content = cand.get("content") or {}
        for part in content.get("parts") or []:
            if not isinstance(part, dict) or part.get("thought") is True:
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                images.append({
                    "mime_type": inline.get("mimeType") or inline.get("mime_type") or "image/png",
                    "data": inline["data"],
                })
            elif part.get("text"):
                texts.append(str(part["text"]))
    return images, texts, refused


def _extract_gc_usage(gc_resp: dict) -> dict | None:
    usage = gc_resp.get("usageMetadata") or gc_resp.get("usage_metadata")
    if not isinstance(usage, dict):
        return None
    cleaned = {}
    for k, v in usage.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            cleaned[k] = v
    for canonical, rest, sdk in (
        ("total_input_tokens", "promptTokenCount", "prompt_token_count"),
        ("total_output_tokens", "candidatesTokenCount", "candidates_token_count"),
        ("total_thought_tokens", "thoughtsTokenCount", "thoughts_token_count"),
        ("total_tokens", "totalTokenCount", "total_token_count"),
    ):
        if rest in cleaned:
            cleaned[canonical] = cleaned[rest]
        elif sdk in cleaned:
            cleaned[canonical] = cleaned[sdk]
    return cleaned or None


def _extract_inlined_response_list(status_obj: dict) -> list[dict] | None:
    resp_obj = status_obj.get("response") or status_obj.get("dest")
    if not isinstance(resp_obj, dict):
        return None
    inlined = resp_obj.get("inlinedResponses")
    if isinstance(inlined, list):
        return inlined
    if isinstance(inlined, dict) and isinstance(inlined.get("inlinedResponses"), list):
        return inlined["inlinedResponses"]
    return None


def _stage_packet_result(
    item: dict,
    response_entry: dict | None,
    batch_name: str,
    model: str,
    api_key: str,
    elapsed_s: float,
    packet_dir: Path,
) -> dict:
    """1 パケット分の Batch 応答を作業ディレクトリに復号する。"""
    kind = item["kind"]
    req_sha = item["request_sha256"]

    raw_path = packet_dir / RAW_RESPONSE_NAME
    if response_entry is not None:
        raw_text = sanitize_secret(json.dumps(response_entry, ensure_ascii=False, indent=2) + "\n", api_key)
        raw_path.write_text(raw_text, encoding="utf-8")

    tool = {"name": ADAPTER_TOOL_NAME, "version": "0.1", "model": model}

    def _finish(
        status: str,
        reason: str | None = None,
        outputs: list[dict] | None = None,
        usage: dict | None = None,
        text: str | None = None,
    ) -> dict:
        result = {
            "schema_version": RESULT_SCHEMA,
            "request_sha256": req_sha,
            "status": status,
            "reason": sanitize_secret(reason, api_key) if reason else None,
            "tool": tool,
            "outputs": outputs or [],
            "usage": usage,
            "elapsed_s": round(elapsed_s, 4),
            "interaction_id": batch_name,
            "text": sanitize_secret(text, api_key) if text else None,
            "x_adapter_tool": ADAPTER_TOOL_NAME,
            "x_batch_name": batch_name,
            "x_batch_key": item["key"],
            "x_raw_response": RAW_RESPONSE_NAME if response_entry is not None else None,
        }
        (packet_dir / RESULT_NAME).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return result

    if response_entry is None:
        return _finish("failed", reason=f"Batch 応答にキー {item['key']} の結果が含まれていません")

    if response_entry.get("error"):
        err_msg = sanitize_secret(json.dumps(response_entry["error"], ensure_ascii=False), api_key)[:800]
        return _finish("failed", reason=f"Batch 項目エラー: {err_msg}")

    gc_resp = response_entry.get("response")
    if not isinstance(gc_resp, dict):
        return _finish("failed", reason=f"想定外の Batch 項目形式です（生返答は {RAW_RESPONSE_NAME} に保存済み）")

    usage = _extract_gc_usage(gc_resp)
    images, texts, refused = _extract_gc_images_and_text(gc_resp)
    joined_text = sanitize_secret("\n".join(texts), api_key).strip() or None

    if not images:
        status = "blocked" if refused else "failed"
        reason = f"出力画像がありません（生返答は {RAW_RESPONSE_NAME} に保存済み。text={joined_text[:300] if joined_text else 'なし'}）"
        return _finish(status, reason=reason, usage=usage, text=joined_text)

    selected = images if kind == "layers" else [images[-1]]
    out_dir = packet_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_outputs: list[dict] = []
    for idx, block in enumerate(selected):
        mime = str(block.get("mime_type") or "image/png").lower()
        try:
            img_bytes = base64.b64decode(block["data"], validate=True)
            read_size = {"image/png": _png_size, "image/jpeg": _jpeg_size, "image/webp": _webp_size}.get(mime)
            size = read_size(img_bytes) if read_size else None
            if not size or min(size) <= 0:
                raise ValueError("unrecognized image header")
        except (ValueError, TypeError):
            shutil.rmtree(out_dir)
            return _finish("failed", reason="画像データを復号できません", usage=usage, text=joined_text)
        ext = EXT_BY_MIME[mime]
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
            "size": list(size),
            "format": ext.lstrip(".").upper(),
            "mode": None,
        })

    # 正常完了時は base64 本体・巨大な思考 signature を除いた構造控えに差し替える
    redacted = redact_large_fields(response_entry)
    raw_path.write_text(
        sanitize_secret(json.dumps(redacted, ensure_ascii=False, indent=2) + "\n", api_key),
        encoding="utf-8",
    )
    return _finish("ok", outputs=saved_outputs, usage=usage, text=joined_text)


def _write_packet_result(item, entry, batch_name, model, api_key, elapsed):
    packet_dir = Path(item["packet_dir"])
    # 同時に回収するプロセスが互いの退避先・結果を入れ替えないようにする。
    # ファイルを残し、プロセス終了時にも解放される OS のロックを使う。
    with (packet_dir / ".batch-collect.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"別のプロセスがこのパケットを回収しています: {packet_dir}") from error
        return _install_packet_result(packet_dir, item, entry, batch_name, model, api_key, elapsed)


def _install_packet_result(packet_dir, item, entry, batch_name, model, api_key, elapsed):
    current_req = hashlib.sha256((packet_dir / REQUEST_NAME).read_bytes()).hexdigest()
    if current_req != item["request_sha256"]:
        raise ValueError(f"送信後に依頼が変更されています: {packet_dir}")
    existing = _verified_result(packet_dir, current_req)
    if existing and existing.get("x_batch_name") == batch_name and existing.get("x_batch_key") == item["key"]:
        return existing
    # 途中まで回収済みの結果が破損していた場合は、同じバッチの結果で修復できる。
    current_digest = _result_digest(packet_dir)
    if "previous_result_sha256" in item and current_digest != item["previous_result_sha256"]:
        current = json.loads((packet_dir / RESULT_NAME).read_text(encoding="utf-8")) if current_digest else {}
        if current.get("x_batch_name") != batch_name or current.get("x_batch_key") != item["key"]:
            raise ValueError(f"送信後に別の結果が登録されています: {packet_dir}")
    with tempfile.TemporaryDirectory(dir=packet_dir) as dirname:
        stage = Path(dirname)
        result = _stage_packet_result(item, entry, batch_name, model, api_key, elapsed, stage)
        archived = _archive_existing_packet_outputs(packet_dir)
        installed = []
        try:
            if archived:
                result["x_archived_previous"] = archived
                _write_state(stage / RESULT_NAME, result)
            for name in ("outputs", RAW_RESPONSE_NAME, RESULT_NAME):
                if (stage / name).exists():
                    (stage / name).replace(packet_dir / name)
                    installed.append(name)
        except OSError:
            for name in installed:
                (packet_dir / name).replace(stage / name)
            if archived:
                for previous in (packet_dir / archived).iterdir():
                    previous.replace(packet_dir / previous.name)
                (packet_dir / archived).rmdir()
            raise
        return result


def collect_batch(
    state_path: Path,
    api_key: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    opener=None,
) -> tuple[dict, int]:
    """完了した Batch ジョブの結果を取得し、各パケットへ image-job-result/0.1 を書き出す。"""
    started = time.monotonic()
    state_doc = _load_state(state_path)
    batch_name = validate_resource_name(state_doc["batch_name"], "batches")
    model = state_doc.get("model") or DEFAULT_MODEL
    items: list[dict] = list(state_doc.get("items") or [])

    raw_status = _fetch_batch_status(batch_name, api_key, timeout_s=timeout_s, opener=opener)
    state_str = _extract_batch_state(raw_status)
    state_doc["state"] = state_str
    state_doc["last_checked_at"] = _utc_now()

    if state_str not in TERMINAL_STATES:
        _write_state(state_path, state_doc)
        return {
            "collected": False,
            "batch_name": batch_name,
            "state": state_str,
            "message": "Batch ジョブはまだ完了していません",
        }, 3

    if state_str != "JOB_STATE_SUCCEEDED":
        err_detail = raw_status.get("error") or state_str
        detail = sanitize_secret(json.dumps(err_detail, ensure_ascii=False), api_key)[:600]
        reason = f"Batch ジョブが {state_str} で終了しました: {detail}"
        state_doc["error"] = reason
        _write_state(state_path, state_doc)
        return {
            "collected": False,
            "batch_name": batch_name,
            "state": state_str,
            "reason": reason,
        }, 1

    inlined = _extract_inlined_response_list(raw_status)
    resp_obj = raw_status.get("response") or raw_status.get("dest") or {}
    responses_file = resp_obj.get("responsesFile") or resp_obj.get("fileName")

    if inlined is not None:
        rows = inlined
    elif responses_file:
        clean_file = validate_resource_name(str(responses_file), "files")
        dl_url = f"{DOWNLOAD_BASE}/{clean_file}:download?alt=media"
        d_status, _, dl_bytes = _http_request("GET", dl_url, api_key, timeout_s=timeout_s, opener=opener)
        if d_status != 200:
            raise RuntimeError(f"Batch 結果ファイルの取得に失敗しました: {_api_error_message(d_status, dl_bytes, api_key)}")
        rows = [json.loads(line) for line in dl_bytes.decode("utf-8").splitlines() if line.strip()]
    else:
        raise RuntimeError("Batch 完了応答に inlinedResponses も responsesFile も見つかりません")

    expected_keys = [item["key"] for item in items]
    by_key = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Batch 応答に不正な項目があります")
        key = row.get("key") or (row.get("metadata") or {}).get("key")
        if key is not None:
            if key in by_key:
                raise ValueError(f"Batch 応答のキーが重複しています: {key}")
            by_key[key] = row
    if not by_key and inlined is not None and len(rows) == len(items):
        by_key = dict(zip(expected_keys, rows))
    if len(rows) != len(items) or len(by_key) != len(items) or set(by_key) != set(expected_keys):
        raise ValueError("Batch 応答を送信時の各項目に対応付けられません")

    elapsed = time.monotonic() - started
    per_item_summary = []
    ok_count = 0
    for item in items:
        entry = by_key[item["key"]]
        res = _write_packet_result(item, entry, batch_name, model, api_key, elapsed)
        if res["status"] == "ok":
            ok_count += 1
        per_item_summary.append({
            "key": item["key"],
            "packet_dir": item["packet_dir"],
            "status": res["status"],
            "outputs": len(res["outputs"]),
            "reason": res.get("reason"),
        })

    state_doc["collected_at"] = _utc_now()
    _write_state(state_path, state_doc)
    all_ok = ok_count == len(items)
    return {
        "collected": True,
        "batch_name": batch_name,
        "state": state_str,
        "ok": ok_count,
        "total": len(items),
        "items": per_item_summary,
    }, (0 if all_ok else 1)


def cancel_batch(state_path: Path, api_key: str, timeout_s: float = DEFAULT_TIMEOUT_S, opener=None) -> tuple[dict, int]:
    state_doc = _load_state(state_path)
    batch_name = validate_resource_name(state_doc["batch_name"], "batches")
    url = f"{API_BASE}/{batch_name}:cancel"
    status, _, body = _http_request("POST", url, api_key, body=b"{}", extra_headers={"Content-Type": "application/json"}, timeout_s=timeout_s, opener=opener)
    if status != 200:
        raise RuntimeError(f"Batch キャンセル失敗: {_api_error_message(status, body, api_key)}")
    state_doc["cancel_requested_at"] = _utc_now()
    _write_state(state_path, state_doc)
    return {"cancel_requested": True, "batch_name": batch_name}, 0


def _require_api_key() -> str | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("環境変数 GEMINI_API_KEY が設定されていません（鍵は環境変数からのみ読み込みます）", file=sys.stderr)
        return None
    return api_key


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit", help="複数パケットを Batch API へ投入する（要 --allow-send、--dry-run は無送信）")
    p_sub.add_argument("--state", required=True, type=Path, help="Batch ジョブ状態の保存先 JSON")
    p_sub.add_argument("--packet", action="append", default=[], type=Path, help="mv handoff request が書いたパケットディレクトリ（複数回指定可）")
    p_sub.add_argument("packets", nargs="*", type=Path, help="パケットディレクトリ（位置引数でも指定可）")
    p_sub.add_argument("--model", default=DEFAULT_MODEL, help=f"generateContent Batch 対応モデル名（既定: {DEFAULT_MODEL}）")
    p_sub.add_argument("--display-name", default=None, help="Batch ジョブの表示名")
    p_sub.add_argument("--mode", choices=("auto", "inline", "file"), default="auto", help="送信方式（auto: 18 MiB 以下は inline、超過時は File API JSONL）")
    p_sub.add_argument("--force", action="store_true", help="既に ok / blocked の結果があるパケットも含めて再送する")
    p_sub.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p_sub.add_argument("--dry-run", action="store_true", help="送信せず、組み立てたリクエスト概要と伏せ字ペイロードを表示")
    p_sub.add_argument("--allow-send", action="store_true", help="外部 Google Gemini API への送信を明示的に許可する")

    p_st = sub.add_parser("status", help="Batch ジョブの進行状況を確認する")
    p_st.add_argument("--state", required=True, type=Path)
    p_st.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)

    p_col = sub.add_parser("collect", help="完了した Batch ジョブの結果を各パケットへ回収する")
    p_col.add_argument("--state", required=True, type=Path)
    p_col.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)

    p_can = sub.add_parser("cancel", help="実行中の Batch ジョブをキャンセルする（要 --allow-send）")
    p_can.add_argument("--state", required=True, type=Path)
    p_can.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p_can.add_argument("--allow-send", action="store_true")

    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout は正の秒にしてください")

    if args.cmd == "submit":
        all_packets = list(args.packet) + list(args.packets)
        if not all_packets:
            parser.error("1 つ以上のパケット（--packet または位置引数）を指定してください")
        clean_model = validate_model_name(args.model)
        entries, skipped = build_batch_entries(all_packets, force=args.force)
        if args.dry_run:
            disp = args.display_name or "orpheus-batch-dry-run"
            inline_payload = build_inline_batch_payload(entries, disp)
            inline_bytes = json.dumps(inline_payload, ensure_ascii=False).encode("utf-8")
            chosen_mode = args.mode if args.mode != "auto" else ("inline" if len(inline_bytes) <= INLINE_MAX_BYTES else "file")
            preview = {
                "dry_run": True,
                "endpoint": f"{API_BASE}/models/{clean_model}:batchGenerateContent",
                "model": clean_model,
                "mode": chosen_mode,
                "payload_bytes": len(inline_bytes),
                "item_count": len(entries),
                "skipped_count": len(skipped),
                "skipped": skipped,
                "items": [
                    {
                        "key": e["key"],
                        "kind": e["kind"],
                        "request_sha256": e["request_sha256"],
                        "inputs": e["inputs"],
                        "request": redact_large_fields(e["gc_request"]),
                    }
                    for e in entries
                ],
            }
            print(json.dumps(preview, ensure_ascii=False, indent=2))
            return 0
        if not args.allow_send:
            print("--allow-send が指定されていないため、外部 API への送信を中止しました", file=sys.stderr)
            return 2
        api_key = _require_api_key()
        if not api_key:
            return 2
        summary, rc = submit_batch(
            all_packets, args.state, api_key,
            model=clean_model, display_name=args.display_name, mode=args.mode,
            force=args.force, timeout_s=args.timeout,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return rc

    if args.cmd == "status":
        api_key = _require_api_key()
        if not api_key:
            return 2
        summary, rc = check_status(args.state, api_key, timeout_s=args.timeout)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return rc

    if args.cmd == "collect":
        api_key = _require_api_key()
        if not api_key:
            return 2
        summary, rc = collect_batch(args.state, api_key, timeout_s=args.timeout)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return rc

    if args.cmd == "cancel":
        if not args.allow_send:
            print("--allow-send が指定されていないためキャンセル要求を中止しました", file=sys.stderr)
            return 2
        api_key = _require_api_key()
        if not api_key:
            return 2
        summary, rc = cancel_batch(args.state, api_key, timeout_s=args.timeout)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return rc

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
