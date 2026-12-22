"""`mv inspect check --vlm` から呼ぶ、手元のモデルのサーバー（OpenAI 互換の /chat/completions。Ollama・llama.cpp・vLLM・LM Studio など）のアダプタ。

依頼の束（request.json と画像）を送り、指摘を inspect-vlm-response/0.1 の JSON で書く。標準ライブラリだけで動く。モデルやサーバーは入れない・起動しない。

- **既定では手元（127.0.0.1）だけ**: ほかの相手は --allow-remote を付けた https だけ。そのときの設定（--vlm の JSON）には必ず `"sends_data": true` を書く
  （手元だけなら false。手元のサーバーがさらに外へ送るもの（クラウドのモデルなど）なら true）。
- 返答の形は response_format（json_schema）で頼む。受けないサーバーには --plain-json（文章の中の JSON を読む）。
- 画像を読めるモデルの名前を --model に書く（既定は無い）。鍵が要るサーバーなら、鍵の入った環境変数の名前を --key-env に書く。
- 上限・キャッシュ・やり直し・記録は vlm_common.py の説明。返答は推定で、合否に使わない。
- **実物のサーバーでは未確認**: 偽のサーバーでの確認だけ（tests/test_inspect_vlm_adapters.py）。

    python scripts/vlm_openai_compat.py --request REQ --output OUT --model NAME [--base-url http://127.0.0.1:11434/v1] [--batch-size 1] [--plain-json]
        [--cache DIR] [--max-calls N] [--ledger FILE] [--dry-run]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlm_common as common  # noqa: E402

MAX_TOKENS = 4000


def schema(frame_ids):
    return {"type": "object", "required": ["findings"], "additionalProperties": False, "properties": {"findings": {"type": "array", "items": {
        "type": "object", "required": ["frame_id", "category", "description", "box"], "additionalProperties": False, "properties": {
            "frame_id": {"type": "string", "enum": list(frame_ids)}, "category": {"type": "string", "enum": list(common.CATEGORIES)},
            "description": {"type": "string"}, "box": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]}}}}}}


def _image(path):
    media, data = common.encoded(path)
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def batches(request, packet, size, plain):
    categories = "\n".join(f"- {name}: {text}" for name, text in request["categories"].items())
    system = f"{request['instructions']}\n\n分類（category）:\n{categories}"
    if plain:
        system += '\n\n返答は {"findings": [{"frame_id": "…", "category": "…", "description": "…", "box": [x0, y0, x1, y1] か null}]} の JSON だけにしてください。'
    head = []
    for index, ref in enumerate(request["reference"]):
        head += [{"type": "text", "text": common.reference_label(index, ref)}, _image(packet / ref["file"])]
    out = []
    for chunk in common.chunks(request["frames"], size):
        content = list(head)
        for item in chunk:
            content += [{"type": "text", "text": common.label(item)}, _image(packet / item["file"])]
        ids = [item["id"] for item in chunk]
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content + [{"type": "text", "text": common.ASK}]}]}
        if not plain:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "findings", "strict": True, "schema": schema(ids)}}
        out.append((ids, body))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="手元の OpenAI 互換サーバーのモデルで生成動画のコマを見て、inspect-vlm-response/0.1 を書く")
    common.add_arguments(parser, batch_size=1)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--allow-remote", action="store_true", help="手元でない https の相手へ送る（設定の sends_data は true にする）")
    parser.add_argument("--key-env", help="鍵の入った環境変数の名前")
    parser.add_argument("--plain-json", action="store_true", help="response_format を使わず、文章の中の JSON を読む")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)
    request, sha = common.load_request(args.request)
    settings = {"model": args.model, "max_tokens": MAX_TOKENS, "stream": False}
    try:
        base = common.check_url(args.base_url, allow_remote=args.allow_remote)
        limits = common.Limits.from_args(args)
        planned = batches(request, args.request.parent, args.batch_size, args.plain_json)
    except ValueError as error:
        parser.error(str(error))
    identity = {**settings, "server": base}
    if args.dry_run:
        return common.dry_run(planned, request, identity, limits, model=args.model, server=base)
    key = os.environ.get(args.key_env, "") if args.key_env else ""
    if args.key_env and not key:
        print(f"環境変数 {args.key_env} がありません", file=sys.stderr)
        return 2

    def send(content):
        got = common.post_json(f"{base}/chat/completions", {**settings, **content}, {"Authorization": f"Bearer {key}"} if key else {}, args.timeout, key)
        if "body" not in got:
            return got
        try:
            body = got["body"]
            choice = body["choices"][0]
            text, reason = choice["message"].get("content"), choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            return {"error": "返答の形が /chat/completions と違います"}
        usage = {name: body["usage"][name] for name in ("prompt_tokens", "completion_tokens")
                 if isinstance(body.get("usage"), dict) and isinstance(body["usage"].get(name), int)}
        reply = {"model": body.get("model") or args.model, "stop_reason": reason, "usage": usage or None, "text": text}
        if reason == "length":
            reply["error"] = "出力が max_tokens で打ち切られました"
        elif not isinstance(text, str) or not text:
            reply["error"] = "返答に文章がありません"
        elif args.plain_json and "{" in text:
            reply["text"] = text[text.index("{"):text.rindex("}") + 1] if "}" in text else text
        return reply

    def estimate(content):
        parts = content["messages"][1]["content"]
        return sum(common.IMAGE_TOKENS if part["type"] == "image_url" else 2 * len(part["text"]) for part in parts) + 2 * len(content["messages"][0]["content"]), MAX_TOKENS

    result = common.review(planned, send, identity, limits, lambda text: print(f"[vlm_openai_compat] {text}", file=sys.stderr), estimate)
    return common.write_response(args.output, {"name": "openai-compatible", "version": base, "model": result[3] or args.model}, sha, request, result, limits,
                                 x_requested_model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
