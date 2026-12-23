"""`mv inspect check --vlm` から呼ぶ Gemini のアダプタ（**コマと設定画を Google の Gemini API へ送る**）。標準ライブラリだけで動く。

依頼の束（request.json と画像）を Interactions API（v1beta/interactions）へ送り、指摘を inspect-vlm-response/0.1 の JSON で書く。
返答の形は response_format の JSON Schema で縛り、場所は Gemini の公式の形（box_2d = [ymin, xmin, ymax, xmax]、0..1000）で聞いて 0..1 に直す。

- **送信する**: 設定（--vlm の JSON）には必ず `"sends_data": true` を書く。直接動かすときも `mv inspect check` から呼ぶときも、`--allow-send` が無ければ
  送らずに止まる（`--dry-run` は送らない）。
- 鍵は環境変数 GEMINI_API_KEY からだけ読む。鍵を付ける送り先は https://generativelanguage.googleapis.com と手元（127.0.0.1。偽のサーバーでの
  確認用）だけで、転送は追わない。会話は Google 側に残さない（store: false）。
- 上限・台帳・送り直し（--max-calls・--max-tokens・--max-cost と --prices・--ledger）は docs/external-api.md、--cache は vlm_common.py の説明。返答は推定で、合否に使わない。
- **実際の API では未確認**: 偽のサーバーで、依頼の組み立てと返答の整え方だけをテストした（tests/test_inspect_vlm_adapters.py）。

    python scripts/vlm_gemini.py --request REQ --output OUT --allow-send [--model gemini-3.8-flash] [--thinking low|medium|high] [--batch-size 6] [--cache DIR]
        [--retries 2] [--max-calls N] [--max-tokens N] [--max-cost X --prices FILE] [--ledger FILE --budget NAME] [--dry-run]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlm_common as common

HOST = "generativelanguage.googleapis.com"
API_REVISION = "2026-05-20"
DEFAULT_MODEL = "gemini-3.8-flash"
BOX = {"ja": "場所は box_2d に、その画像の [ymin, xmin, ymax, xmax] を 0〜1000 に正規化した整数で書く（上の box の指示の代わり）。言えなければ省く。",
       "en": "Give the location as box_2d = [ymin, xmin, ymax, xmax] normalized to 0-1000 (instead of box above). Omit it when unknown."}


def schema(frame_ids):
    return {"type": "object", "required": ["findings"], "properties": {"findings": {"type": "array", "items": {
        "type": "object", "required": ["frame_id", "category", "description"], "properties": {
            "frame_id": {"type": "string", "enum": list(frame_ids)}, "category": {"type": "string", "enum": list(common.CATEGORIES)},
            "description": {"type": "string"}, "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}}}}}}


def prompt(request):
    categories = "\n".join(f"- {name}: {text}" for name, text in request["categories"].items())
    return f"{request['instructions']}\n\n分類（category）:\n{categories}\n\n{BOX.get(request.get('language'), BOX['en'])}"


def _image(path):
    media, data = common.encoded(path)
    return {"type": "image", "mime_type": media, "data": data}


def batches(request, packet, size):
    head = [{"type": "text", "text": prompt(request)}]
    for index, ref in enumerate(request["reference"]):
        head += [{"type": "text", "text": common.reference_label(index, ref)}, _image(packet / ref["file"])]
    out = []
    for chunk in common.chunks(request["frames"], size):
        content = list(head)
        for item in chunk:
            content += [{"type": "text", "text": common.label(item)}, _image(packet / item["file"])]
        ids = [item["id"] for item in chunk]
        out.append((ids, {"input": content + [{"type": "text", "text": common.ASK}],
                          "response_format": {"type": "text", "mime_type": "application/json", "schema": schema(ids)}}))
    return out


def convert(item):
    """box_2d（ymin, xmin, ymax, xmax、0..1000）→ box（x0, y0, x1, y1、0..1）。"""
    box = item.get("box_2d")
    if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        item = {**item, "box": [box[1] / 1000, box[0] / 1000, box[3] / 1000, box[2] / 1000]}
    return item


def usage_of(body):
    """返答の usage → {"input_tokens", "output_tokens"}。考えた分（思考）は合計から入力を引いて、出力に入れる。"""
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    count = {k: v for k, v in usage.items() if isinstance(v, int) and not isinstance(v, bool)}
    if "total_input_tokens" not in count:
        return None
    return {"input_tokens": count["total_input_tokens"],
            "output_tokens": max(count.get("total_tokens", 0) - count["total_input_tokens"], count.get("total_output_tokens", 0))}


def text_of(body):
    """返答の最後の出力の文章（途中の考えは使わない）。無ければ None。"""
    parts = [block["text"] for step in body.get("steps") or [] if isinstance(step, dict) and step.get("type") == "model_output"
             for block in step.get("content") or [] if isinstance(block, dict) and block.get("type") == "text" and block.get("text")]
    return "".join(parts) or None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gemini で生成動画のコマを見て、inspect-vlm-response/0.1 を書く（送信する）")
    common.add_arguments(parser)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--thinking", choices=["low", "medium", "high"], help="考える量（書かなければモデルの既定）")
    parser.add_argument("--base-url", default=f"https://{HOST}/v1beta", help="確認用に手元のサーバーへ向けるとき")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)
    request, sha = common.load_request(args.request)
    settings = {"model": args.model, "store": False, **({"generation_config": {"thinking_level": args.thinking}} if args.thinking else {})}
    try:
        base = common.check_url(args.base_url, HOST)
        common.require_send(parser, args, base)
        session = common.Session.from_args("vlm_gemini", args)
        planned = batches(request, args.request.parent, args.batch_size)
    except ValueError as error:
        parser.error(str(error))
    identity = {**settings, "server": base, "revision": API_REVISION}       # 手元の偽のサーバーの返答を、本物の返答として使わない
    if args.dry_run:
        return common.dry_run(planned, request, identity, session, model=args.model)
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        print("環境変数 GEMINI_API_KEY がありません", file=sys.stderr)
        return 2

    def send(content):
        got = common.post_json(f"{base}/interactions", {**settings, **content}, {"x-goog-api-key": key, "Api-Revision": API_REVISION}, args.timeout, key)
        if "body" not in got:
            return got
        body = got["body"] if isinstance(got["body"], dict) else {}
        reply = {"model": body.get("model") or args.model, "stop_reason": body.get("status"), "request_id": body.get("id"), "usage": usage_of(body), "text": text_of(body)}
        if body.get("status") not in (None, "completed"):
            reply["error"] = f"返答の状態が completed ではありません（{body.get('status')}）"
        elif reply["text"] is None:
            reply["error"] = "返答に文章がありません"
        return reply

    result = common.review(planned, send, identity, session, lambda text: print(f"[vlm_gemini] {text}", file=sys.stderr), convert)
    return common.write_response(args.output, {"name": "gemini", "version": f"interactions {API_REVISION}", "model": result[3] or args.model}, sha, request, result,
                                 session, x_requested_model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
