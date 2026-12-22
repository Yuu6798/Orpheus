"""Gemini Batch API（`generateContent` batch）の要求の組み立てと、返答の読み取り（通信しない）。`image_gemini_batch.py` の部品。"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gemini_common as gc  # noqa: E402
from gemini_common import AUTO_RATIO_2K_KINDS, MIME_BY_EXT, closest_aspect_ratio, image_dimensions  # noqa: E402

MASK_MODES = ("text", "structured")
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


def _packet_file(packet_dir: Path, name: str) -> Path:
    rel = Path(name)
    full = (packet_dir / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not full.is_relative_to(packet_dir.resolve()):
        raise ValueError("ファイルがパケットの外を指しています")
    return full


def build_generate_content_request(request: dict, packet_dir: Path, mask_mode: str = "text") -> tuple[dict, list[dict]]:
    """image-job-request/0.1 から generateContent Batch API 用の GenerateContentRequest を組み立てる。"""
    if request.get("schema_version") != "image-job-request/0.1":
        raise ValueError("mv handoff request で作った image-job-request/0.1 のパケットを指定してください")
    kind = request["kind"]
    if mask_mode not in MASK_MODES:
        raise ValueError(f"--mask-mode は {' / '.join(MASK_MODES)} にしてください: {mask_mode}")
    if kind not in {"generate", "upscale", "edit", "layers", "cutout", "depth", "normal"}:
        raise ValueError(f"未対応の依頼種別です: {kind}")

    settings = dict(request.get("settings") or {})
    inputs_spec = list(request.get("inputs") or [])
    raw_prompt = (request.get("prompt") or "").strip()
    if str(settings.get("image_size") or "").upper() == "8K":
        raise ValueError("generateContent の Batch で選べる image_size は 4K までです（8K は scripts/image_gemini.py で送ってください）")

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
    mask: tuple[list[int], bytes] | None = None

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
        part: dict = {"inlineData": {"mimeType": mime, "data": b64}}
        if item["role"] == "mask":
            mask = dims, raw_bytes
        if kind == "edit" and mask_mode == "structured" and item["role"] in ("base", "mask"):
            part["imageMetadata"] = {"referenceType": {"base": "BASE_IMAGE", "mask": "MASK"}[item["role"]]}
        parts.append(part)
        input_summary.append({
            "role": item["role"],
            "file": item["file"],
            "mime_type": mime,
            "bytes": len(raw_bytes),
            "size": dims,
        })

    if kind == "upscale":
        gc.check_upscale(raw_prompt, settings, [item["size"] for item in input_summary])
    else:
        prompt = raw_prompt or gc.default_prompt(kind, settings)
        if not prompt:
            raise ValueError(f"kind={kind} の依頼に prompt がありません")
        if kind == "edit" and mask_mode == "structured":
            gc.check_mask_edit(base_size, *(mask or (None, None)))
        elif kind == "edit":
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
        image_config["imageSize"] = gc.edit_image_size(*base_size)
    elif kind == "upscale" or kind in AUTO_RATIO_2K_KINDS:
        image_config["imageSize"] = "2K"
    if kind == "upscale":
        image_config["task"] = "UPSCALE"

    if kind == "cutout":
        image_config["background"] = "TRANSPARENT"
    elif kind not in ("layers", "upscale") and settings.get("background"):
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


def _sum_usage(usages: list[dict]) -> dict:
    keys = ("total_input_tokens", "total_output_tokens", "total_thought_tokens", "total_tokens")
    return {key: sum(u[key] for u in usages if key in u) for key in keys if any(key in u for u in usages)}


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
