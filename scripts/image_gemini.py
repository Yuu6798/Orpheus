"""`mv handoff run` から呼ぶ Gemini Nano Banana 3 のアダプタ（**画像を Google の Gemini API へ送る**）。

標準ライブラリだけで動く（追加の依存は要らない）。
依頼の束（request.json と入力 PNG）を読み、Interactions API（v1beta）へ送り、
返ってきた PNG 画像を保存して image-job-result/0.1 の JSON を書く。

- **送信する**: アダプタ設定（--adapter の JSON）には必ず `"sends_data": true` を書く。
  Orpheus は `--allow-send` が無いと、このプログラムを呼ばない。
- **鍵**: 環境変数 `GEMINI_API_KEY` からだけ読む。設定・記録・ログ・URL クエリには書かない。
- **形式は必ず PNG**: `response_format.mime_type` に `"image/png"` を指定する（省略すると JPEG になる）。
- **既定で Google 側に会話を残さない**: `store: false` を既定にする（`--store` で変更可）。
- **seed は付けない**: Nano Banana 3 は seed を受け付けない（付けると 400）。
- **考える途中の絵は捨てる**: `steps` のうち `type == "model_output"` の画像だけを使い、
  `layers` 以外の仕事では最後の 1 枚を採用する。
- **拒否や失敗は言い換えて回避しない**: 安全フィルター等で止まったら `status: "blocked"` または `"failed"` と
  `reason` を結果 JSON に記録して終了コード 1 を返す。
- **料金は書かない**: トークン数（`usage`）と経過秒数（`elapsed_s`）だけを記録する。

    python scripts/image_gemini.py --request REQ --output OUT --outputs-dir DIR
                                   [--model gemini-nano-banana-3] [--timeout 600] [--store] [--dry-run]

設定（--adapter に渡す JSON）の例（パスは環境に合わせて置き換える）:
    {"tool": "gemini-nano-banana-3", "version": "0.1", "sends_data": true, "timeout_s": 600,
     "argv": ["/abs/python", "/abs/Orpheus/scripts/image_gemini.py",
              "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"]}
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
from pathlib import Path

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
API_REVISION = "2026-05-20"
DEFAULT_MODEL = "gemini-nano-banana-3"
DEFAULT_TIMEOUT_S = 600.0
POLL_INTERVAL_S = 5.0
RESULT_SCHEMA = "image-job-result/0.1"
PENDING_STATUSES = frozenset({"in_progress", "queued", "running", "pending", "processing"})
BLOCKED_STATUSES = frozenset({"blocked", "refused", "safety", "content_filter"})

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

# 技術的な仕事（分解・切り抜き・深度・法線・超解像）の汎用プロンプト（ジョブに prompt が無いときの既定）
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
        "Output a pixel-aligned dense depth map of this image encoded as a clean grayscale PNG where closer surfaces are brighter (white) and farther surfaces are darker (black)."
    ),
    "normal": (
        "Output a pixel-aligned 3D surface normal map of this image encoded as an RGB PNG in tangent/camera space (R=X, G=Y, B=Z mapped from [-1,1] to [0,255])."
    ),
    "upscale": (
        "Upscale this image cleanly while strictly preserving all original structure, faces, lines, and colors without inventing new objects."
    ),
}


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


def build_payload(request: dict, packet_dir: Path, model: str, store: bool = False) -> tuple[dict, list[dict]]:
    """image-job-request/0.1 から Interactions API (v1beta) のリクエスト JSON を組み立てる。

    → (payload_dict, input_summary_list)
    """
    kind = request["kind"]
    settings = dict(request.get("settings") or {})
    inputs_spec = list(request.get("inputs") or [])

    # 入力画像の並び: base → mask → reference → prompt テキスト（編集・分解で安定する順）
    role_order = {"base": 0, "mask": 1, "reference": 2}
    ordered = sorted(enumerate(inputs_spec), key=lambda pair: (role_order.get(pair[1]["role"], 9), pair[0]))

    parts = []
    input_summary = []
    for _, item in ordered:
        img_path = (packet_dir / item["file"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"入力画像が見つかりません: {img_path}")
        raw_bytes = img_path.read_bytes()
        mime = MIME_BY_EXT.get(img_path.suffix.lower(), "image/png")
        b64 = base64.standard_b64encode(raw_bytes).decode("ascii")
        parts.append({"type": "image", "mime_type": mime, "data": b64})
        input_summary.append({
            "role": item["role"],
            "file": item["file"],
            "mime_type": mime,
            "bytes": len(raw_bytes),
            "size": item.get("size") or image_dimensions(raw_bytes),
        })

    prompt = (request.get("prompt") or "").strip()
    if not prompt:
        prompt = DEFAULT_PROMPTS.get(kind, "")
        if kind == "layers" and settings.get("layer_names"):
            names = ", ".join(settings["layer_names"])
            prompt = f"{prompt} Requested layers: {names}."
    if kind == "edit" and any(item["role"] == "mask" for item in inputs_spec):
        # 2 枚目の白黒マスクの意味を明示する（白=編集可、黒=保持）
        mask_note = "The second image is a binary mask where white pixels indicate the editable region and black pixels must remain unchanged."
        prompt = f"{mask_note}\n{prompt}".strip() if prompt else mask_note
    if not prompt:
        raise ValueError(f"kind={kind} の依頼に prompt がありません")

    parts.append({"type": "text", "text": prompt})

    # response_format: 必ず PNG を指定する（未指定だと JPEG になる罠を防ぐ）
    response_format: dict = {
        "type": "image",
        "mime_type": "image/png",
    }
    if settings.get("image_size"):
        response_format["image_size"] = str(settings["image_size"]).upper()
    elif kind == "upscale":
        response_format["image_size"] = "4K"

    if settings.get("aspect_ratio"):
        response_format["aspect_ratio"] = settings["aspect_ratio"]

    if kind == "cutout":
        response_format["background"] = "transparent"
    elif kind != "layers" and settings.get("background"):
        # layers で transparent を指定すると Layer 0 の背景まで抜けてしまうため除外する
        response_format["background"] = settings["background"]

    payload: dict = {
        "model": model,
        "store": bool(store),
        "input": parts,
        "response_format": response_format,
    }

    gen_cfg: dict = {}
    if settings.get("thinking_level"):
        gen_cfg["thinking_level"] = settings["thinking_level"]
    if kind == "upscale":
        gen_cfg["image_config"] = {"task": "upscale"}
    if gen_cfg:
        payload["generation_config"] = gen_cfg

    return payload, input_summary


def redacted_payload(payload: dict) -> dict:
    """--dry-run 表示用: base64 画像データ本体を文字数だけに置き換えた写しを返す。"""
    copy = json.loads(json.dumps(payload))
    for part in copy.get("input", []):
        if isinstance(part, dict) and "data" in part:
            part["data"] = f"<base64 {len(part['data'])} chars>"
    return copy


def _http_json(method: str, url: str, api_key: str, payload: dict | None, timeout_s: float, opener=None) -> tuple[int, bytes]:
    headers = {
        "x-goog-api-key": api_key,
        "Api-Revision": API_REVISION,
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout_s) as resp:
            return int(getattr(resp, "status", 200)), resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), err.read()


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

    # 後方互換: outputs 配列形式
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


def _is_blocked_text(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in ("safety", "blocked", "refus", "prohibited", "policy"))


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
                served_model: str | None = None) -> tuple[dict, int]:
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
        return result, (0 if status == "ok" else 1)

    try:
        http_status, body = _http_json("POST", f"{API_BASE}/interactions", api_key, payload, timeout_s, opener=opener)
    except Exception as error:
        return _finish("failed", reason=f"通信エラー: {error}")

    if http_status != 200:
        err_msg = _api_error_message(http_status, body, api_key)
        status = "blocked" if _is_blocked_text(err_msg) else "failed"
        return _finish(status, reason=err_msg)

    try:
        inter = json.loads(body.decode("utf-8"))
    except ValueError as error:
        return _finish("failed", reason=f"返答の JSON を読めません: {error}")

    inter_id = inter.get("id")
    while inter.get("status") in PENDING_STATUSES and inter_id:
        remaining = timeout_s - (time.monotonic() - started)
        if remaining <= 0:
            return _finish("failed", reason=f"タイムアウト（{timeout_s:g} 秒）", usage=_extract_usage(inter), interaction_id=inter_id)
        sleep_fn(min(POLL_INTERVAL_S, max(0.1, remaining)))
        poll_url = f"{API_BASE}/interactions/{urllib.parse.quote(str(inter_id), safe='')}"
        try:
            p_status, p_body = _http_json("GET", poll_url, api_key, None, max(10.0, remaining), opener=opener)
        except Exception as error:
            return _finish("failed", reason=f"ポーリング通信エラー: {error}", usage=_extract_usage(inter), interaction_id=inter_id)
        if p_status != 200:
            return _finish("failed", reason=_api_error_message(p_status, p_body, api_key), usage=_extract_usage(inter), interaction_id=inter_id)
        try:
            inter = json.loads(p_body.decode("utf-8"))
        except ValueError as error:
            return _finish("failed", reason=f"ポーリング返答の JSON を読めません: {error}", interaction_id=inter_id)

    inter_status = str(inter.get("status") or "").lower()
    usage = _extract_usage(inter)
    served_model = inter.get("model") or model
    if inter_status and inter_status != "completed":
        err_detail = inter.get("error") or inter_status
        reason = f"status={inter_status}: {json.dumps(err_detail, ensure_ascii=False)[:600]}"
        status = "blocked" if (inter_status in BLOCKED_STATUSES or _is_blocked_text(reason)) else "failed"
        return _finish(status, reason=reason, usage=usage, interaction_id=inter_id, served_model=served_model)

    images, texts = extract_model_images(inter)
    joined_text = "\n".join(texts).strip() or None
    if not images:
        reason = f"出力画像がありません（text={joined_text[:300] if joined_text else 'なし'}）"
        status = "blocked" if (joined_text and _is_blocked_text(joined_text)) else "failed"
        return _finish(status, reason=reason, usage=usage, interaction_id=inter_id, text=joined_text, served_model=served_model)

    # layers 以外は最後の出力画像だけを使う（考える途中の絵や前段の絵を混ぜない）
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
            try:
                u_status, img_bytes = _http_json("GET", uri, api_key, None, timeout_s, opener=opener)
            except Exception as error:
                return _finish("failed", reason=f"出力画像の取得に失敗しました: {error}", usage=usage, interaction_id=inter_id, served_model=served_model)
            if u_status != 200:
                return _finish("failed", reason=_api_error_message(u_status, img_bytes, api_key), usage=usage, interaction_id=inter_id, served_model=served_model)

        fname = f"layer_{idx:02d}{ext}" if kind == "layers" else f"out_{idx:02d}{ext}"
        dest = out_dir / fname
        dest.write_bytes(img_bytes)
        rel = dest.resolve().relative_to(packet_dir.resolve()).as_posix()
        role = ("background" if idx == 0 else "layer") if kind == "layers" else kind
        saved_outputs.append({
            "file": rel,
            "role": role,
            "sha256": hashlib.sha256(img_bytes).hexdigest(),
            "pixel_sha256": None,  # Orpheus の read_result/run_job 側で Pillow により補完する
            "size": image_dimensions(img_bytes),
            "format": ext.lstrip(".").upper(),
            "mode": None,
        })

    return _finish("ok", outputs=saved_outputs, usage=usage, interaction_id=inter_id, text=joined_text, served_model=served_model)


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
