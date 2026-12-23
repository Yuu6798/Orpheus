r"""`mv handoff run` から呼ぶ Gemini Nano Banana 3 のアダプタ（**画像を Google の Gemini API へ送る**）。

標準ライブラリだけで動く（追加の依存は要らない）。
依頼の束（request.json と入力 PNG）を読み、Interactions API（v1beta）へ送り、
返ってきた PNG 画像を保存して image-job-result/0.1 の JSON を書く。

- **送信する**: アダプタ設定（--adapter の JSON）には必ず `"sends_data": true` を書く。
  直接動かすときも `mv handoff run` から呼ぶときも、`--allow-send` が無ければ送らずに止まる（`--dry-run` は送らない）。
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
- **料金は書かない**: トークン数（`usage`）と経過秒数（`elapsed_s`）だけを記録する。上限と累計の台帳は
  `--max-calls` / `--max-tokens` / `--max-cost` / `--ledger`（docs/external-api.md）。
- **送り直し**: 429 と 503 だけを、待ってから送り直す。送信後に通信が切れた依頼は、受け付け済みかもしれないので送り直さない。

    python scripts/image_gemini.py --request REQ --output OUT --outputs-dir DIR --allow-send
                                   [--model gemini-nano-banana-3] [--timeout 600] [--store] [--dry-run]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_api as ext
import gemini_common as gc
from gemini_common import (
    API_BASE,
    AUTO_RATIO_2K_KINDS,
    BLOCKED_STATUSES,
    EXT_BY_MIME,
    HIGH_THINKING_KINDS,
    MIME_BY_EXT,
    PENDING_STATUSES,
    closest_aspect_ratio,
    image_dimensions,
    is_allowed_api_url,
    sanitize_secret,
)

DEFAULT_MODEL = gc.DEFAULT_IMAGE_MODEL
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_RETRIES = 2
POLL_INTERVAL_S = 5.0
RESULT_SCHEMA = "image-job-result/0.1"
RAW_RESPONSE_NAME = "response_raw.json"
NOTE_NAME = "pending.json"
TOOL_NAME = "image_gemini"
_default_open = gc.default_open


def build_payload(request: dict, packet_dir: Path, model: str, store: bool = False) -> tuple[dict, list[dict]]:
    """image-job-request/0.1 から Interactions API (v1beta) のリクエスト JSON を組み立てる。"""
    kind = request["kind"]
    settings = dict(request.get("settings") or {})
    inputs_spec = list(request.get("inputs") or [])
    raw_prompt = (request.get("prompt") or "").strip()

    role_order = {"base": 0, "mask": 1, "reference": 2}
    ordered = sorted(enumerate(inputs_spec), key=lambda pair: (role_order.get(pair[1]["role"], 9), pair[0]))

    parts = []
    input_summary: list[dict[str, Any]] = []
    base_size: list[int] | None = None
    mask_size: list[int] | None = None
    mask_raw: bytes | None = None

    for _, item in ordered:
        img_path = (packet_dir / item["file"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"入力画像が見つかりません: {img_path}")
        raw_bytes = img_path.read_bytes()
        gc.check_input_digest(item["file"], hashlib.sha256(raw_bytes).hexdigest(), item.get("sha256"))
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
        gc.check_mask_edit(base_size, mask_size, mask_raw)
    if kind == "upscale":
        gc.check_upscale(raw_prompt, settings, [item["size"] for item in input_summary])

    if kind != "upscale":
        prompt = raw_prompt or gc.default_prompt(kind, settings)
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
        response_format["image_size"] = gc.edit_image_size(base_size[0], base_size[1])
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


def _headers() -> dict[str, str]:
    return {"Api-Revision": gc.API_REVISION, "Content-Type": "application/json"}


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


def _save_raw_response(packet_dir: Path, body: bytes, api_key: str) -> str:
    """返答を伏せ字にして保存し、保存した中身の sha256 を返す（控えに残し、続きを読むときに照合する）。"""
    data = sanitize_secret(body.decode("utf-8", errors="replace"), api_key).encode("utf-8")
    ext.write_atomic(packet_dir / RAW_RESPONSE_NAME, data)
    return hashlib.sha256(data).hexdigest()


def _saved_response(packet_dir: Path, note: dict) -> dict | None:
    """控えの指紋と合う生返答が手元にあれば、その中身。"""
    path = packet_dir / RAW_RESPONSE_NAME
    if not path.is_file() or hashlib.sha256(raw := path.read_bytes()).hexdigest() != note.get("raw_sha256"):
        return None
    try:
        inter = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    return inter if isinstance(inter, dict) else None


def _save_redacted_response(packet_dir: Path, inter: dict, api_key: str) -> None:
    raw_path = packet_dir / RAW_RESPONSE_NAME
    redacted = gc.redact_large_fields(inter)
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
    retries: int = DEFAULT_RETRIES,
    budget: ext.Budget | None = None,
    result_path: Path | None = None,
) -> tuple[dict, int]:
    """Interactions API を呼び出し、結果を保存して (result_dict, exit_code) を返す。

    送る前に `<packet>/pending.json` を書き、画像と結果（result_path）を保存し終えるまで残す。受け付け済みの依頼は、送り直さずに
    手元の生返答か受け付け番号から続きを取る。受け付けられたか分からない依頼と、別の依頼の途中では送らない（作り直すなら
    `mv handoff run --force`）。"""
    started = time.monotonic()
    payload, _ = build_payload(request, packet_dir, model=model, store=store)
    kind = request["kind"]
    tool = {"name": "gemini-nano-banana-3", "version": "0.1", "model": model}
    note = ext.JobNote(packet_dir / NOTE_NAME)
    budget = budget or ext.Budget()
    common: dict[str, Any] = dict(headers=_headers(), opener=opener, retries=retries, sleep_fn=sleep_fn, give_up=gc.give_up)

    def _finish(status: str, reason: str | None = None, outputs: list[dict] | None = None,
                usage: dict | None = None, interaction_id: str | None = None, text: str | None = None,
                served_model: str | None = None, raw_saved: bool = False, close: bool = False) -> tuple[dict, int]:
        """結果を書く。close は結末が分かったとき（続きを取る必要が無い）で、結果を書いた後に控えを消す。"""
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
        if result_path is not None:
            _write_result(result_path, result)
        if close:
            note.clear()
        return result, (0 if status == "ok" else 1)

    def _keep(body: bytes) -> dict:
        """解析の前に生の返答を保存し、控えに指紋と受け付け番号を残す（想定外の形でも手がかりと画像を失わない）。"""
        note.accepted(raw_sha256=_save_raw_response(packet_dir, body, api_key))
        response = json.loads(body.decode("utf-8"))
        if not isinstance(response, dict):
            raise ValueError("JSON のオブジェクトではありません")
        if response.get("id"):
            note.accepted(interaction_id=response["id"])
        return response

    redo = f"作り直すなら mv handoff run に --force を付けてください（控え: {NOTE_NAME}）"
    before = note.load()
    if before:
        why = None
        if before.get("batch_state"):
            why = f"Batch で送った依頼です。image_gemini_batch.py collect --state {before['batch_state']} で受け取ってください"
        elif before["request_sha256"] != req_sha or before.get("model") != model:
            why = "別の依頼かモデルの送信が途中です。課金した結果を失わないため送りません"
        elif before["state"] != "accepted":
            why = "前回の送信が受け付けられたか不明です。課金の重複を避けるため送り直しません。送信先の履歴を確かめてください"
        if why:
            return _finish("failed", reason=f"{why}（前回 {before['at']}）。{redo}")
        ticket, inter_id = before.get("ledger_ticket"), before.get("interaction_id")
        try:
            budget.require(ticket)
        except ValueError as error:
            return _finish("failed", reason=str(error))
        inter = _saved_response(packet_dir, before) or ({"id": inter_id, "status": "in_progress"} if inter_id else None)
        if inter is None:
            return _finish("failed", reason=f"受け付け済みの依頼の続きを読む手がかりがありません。{redo}")
    else:
        try:
            ticket = budget.reserve(tool=TOOL_NAME, model=model, request_sha256=req_sha)
        except ext.BudgetExceeded as error:
            return _finish("failed", reason=str(error))
        try:
            note.begin(req_sha, model=model, **budget.note_fields(ticket))
        except FileExistsError:
            budget.settle(ticket, "refused")
            return _finish("failed", reason=f"同じ束の別の送信が途中です（控え: {NOTE_NAME}）")
        try:
            http_status, _, body = gc.http("POST", f"{API_BASE}/interactions", api_key, paid=True,
                                           body=json.dumps(payload).encode("utf-8"), timeout_s=timeout_s, **common)
        except ext.UncertainSend as error:
            budget.settle(ticket, "unknown")
            return _finish("failed", reason=f"通信エラー: {error}")
        except (OSError, ValueError) as error:
            budget.settle(ticket, "refused")
            return _finish("failed", reason=f"通信エラー: {error}", close=True)
        # HTTP 4xx / 5xx は文面によらず failed（権限・メソッドブロック等を blocked と誤認して控えに残さない）
        if http_status != 200:
            refused = ext.refused(http_status)
            budget.settle(ticket, "refused" if refused else "unknown")
            return _finish("failed", reason=gc.api_error_message(http_status, body, api_key), close=refused)

        budget.settle(ticket, "done")
        try:
            inter = _keep(body)
        except ValueError as error:
            return _finish("failed", reason=f"返答の JSON を読めません（生返答は {RAW_RESPONSE_NAME} に保存済み）: {error}。{redo}", raw_saved=True)
        inter_id = inter.get("id")

    resume = f"同じ依頼をもう一度実行すると、送り直さずに続きを待ちます。{redo}"
    while inter.get("status") in PENDING_STATUSES and inter_id:
        remaining = timeout_s - (time.monotonic() - started)
        if remaining <= 0:
            return _finish("failed", reason=f"タイムアウト（{timeout_s:g} 秒）。{resume}", usage=_extract_usage(inter), interaction_id=inter_id, raw_saved=True)
        sleep_fn(min(POLL_INTERVAL_S, max(0.1, remaining)))
        poll_url = f"{API_BASE}/interactions/{urllib.parse.quote(str(inter_id), safe='')}"
        try:
            p_status, _, p_body = gc.http("GET", poll_url, api_key, timeout_s=max(10.0, remaining), **common)
        except (OSError, ValueError) as error:
            return _finish("failed", reason=f"ポーリング通信エラー: {error}。{resume}", usage=_extract_usage(inter), interaction_id=inter_id, raw_saved=True)
        if p_status != 200:
            return _finish("failed", reason=f"{gc.api_error_message(p_status, p_body, api_key)}。{resume}", usage=_extract_usage(inter), interaction_id=inter_id, raw_saved=True)
        try:
            inter = _keep(p_body)
        except ValueError as error:
            return _finish("failed", reason=f"ポーリング返答の JSON を読めません: {error}。{resume}", interaction_id=inter_id, raw_saved=True)
    if ticket:
        budget.finish(ticket, _extract_usage(inter))

    inter_status = str(inter.get("status") or "").lower()
    usage = _extract_usage(inter)
    served_model = inter.get("model") or model
    if inter_status and inter_status != "completed":
        err_detail = inter.get("error") or inter_status
        reason = f"status={inter_status}: {json.dumps(err_detail, ensure_ascii=False)[:600]}"
        status = "blocked" if _is_content_refusal_response(inter) else "failed"
        return _finish(status, reason=reason, usage=usage, interaction_id=inter_id, served_model=served_model, raw_saved=True, close=True)

    images, texts = extract_model_images(inter)
    joined_text = "\n".join(texts).strip() or None
    if not images:
        reason = f"出力画像がありません（生返答は {RAW_RESPONSE_NAME} に保存済み。text={joined_text[:300] if joined_text else 'なし'}）"
        status = "blocked" if _is_content_refusal_response(inter) else "failed"
        return _finish(status, reason=reason, usage=usage, interaction_id=inter_id, text=joined_text, served_model=served_model,
                       raw_saved=True, close=True)

    def _not_saved(reason: str) -> tuple[dict, int]:
        """課金した画像をまだ保存できていない。控えを残し、もう一度実行したら手元の生返答から取り直す。"""
        return _finish("failed", reason=f"{reason}。同じ依頼をもう一度実行すると、送り直さずに画像だけを取り直します。{redo}",
                       usage=usage, interaction_id=inter_id, served_model=served_model, raw_saved=True)

    # 超解像は入力 1 枚につき 1 枚を、入力の順に返す
    selected = images if kind in ("layers", "upscale") else [images[-1]]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_outputs = []
    for idx, block in enumerate(selected):
        mime = str(block.get("mime_type") or "image/png").lower()
        suffix = EXT_BY_MIME.get(mime, ".png")
        if block.get("data"):
            try:
                img_bytes = base64.standard_b64decode(block["data"])
            except ValueError as error:
                return _not_saved(f"画像データを復号できません: {error}")
        else:
            uri = str(block["uri"])
            if not is_allowed_api_url(uri):
                return _not_saved(f"許可されていないホストの画像 uri は取得しません（{urllib.parse.urlparse(uri).hostname or uri}。"
                                  f"生返答は {RAW_RESPONSE_NAME} に保存済み）")
            try:
                u_status, _, img_bytes = gc.http("GET", uri, api_key, timeout_s=timeout_s, **common)
            except Exception as error:
                return _not_saved(f"出力画像の取得に失敗しました: {error}")
            if u_status != 200:
                return _not_saved(gc.api_error_message(u_status, img_bytes, api_key))

        fname = f"layer_{idx:02d}{suffix}" if kind == "layers" else f"out_{idx:02d}{suffix}"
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
            "format": suffix.lstrip(".").upper(),
            "mode": None,
        })

    finished = _finish("ok", outputs=saved_outputs, usage=usage, interaction_id=inter_id, text=joined_text, served_model=served_model,
                       raw_saved=True, close=True)
    # 正常完了時は base64 本体を除いた構造控えに差し替える
    _save_redacted_response(packet_dir, inter, api_key)
    return finished


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--outputs-dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP timeout in seconds (default: 600)")
    parser.add_argument("--store", action="store_true", help="allow Google server-side conversation storage (default: store=false)")
    parser.add_argument("--dry-run", action="store_true", help="do not send; print request summary and redacted payload JSON")
    ext.add_send_argument(parser)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES,
                        help="429・503（取得だけの通信は 5xx も）の後に、待って送り直す回数（既定 2）")
    ext.add_budget_arguments(parser)
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        parser.error("--timeout は正の秒にしてください")
    ext.require_send(parser, args)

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
            "payload": gc.redact_large_fields(payload),
        }
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return 0

    api_key = gc.require_api_key()
    if not api_key:
        return 2

    result, exit_code = run_request(
        request, req_sha, packet_dir, out_dir, api_key,
        model=args.model, timeout_s=args.timeout, store=args.store,
        retries=args.retries, budget=ext.budget_from_args(args), result_path=args.output,
    )
    if exit_code != 0:
        print(f"[image_gemini] {result['status']}: {result.get('reason')}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
