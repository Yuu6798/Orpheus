"""`mv inspect check --vlm` から呼ぶ Claude のアダプタ（例。**コマと設定画を Anthropic の API へ送る**）。

依頼の束（request.json と画像）を読み、設定画と動画のコマを Claude（Messages API の画像入力）に見せて、
不自然な所の指摘を inspect-vlm-response/0.1 の JSON で書く。返答の形は構造化出力（output_config.format）で縛る。

- **送信する**: 設定（--vlm の JSON）には必ず `"sends_data": true` を書く。直接動かすときも `mv inspect check` から呼ぶときも、`--allow-send` が無ければ
  送らずに止まる（`--dry-run` は送らない）。
- **Orpheus の依存ではない**: anthropic の SDK を入れた別の Python で動かす（`pip install anthropic`）。鍵は ANTHROPIC_API_KEY など
  SDK の既定の探し方で読む。鍵をファイルや設定に書かない。
- **費用がかかる**: 1 回の依頼で、設定画とコマ（既定で最大 24 枚）を batch_size 枚ずつ送る。設定画は毎回送るが、API のキャッシュに載せる。
  回数・トークン・費用の上限と台帳（--max-calls・--max-tokens・--max-cost と --prices・--ledger・--budget）は docs/external-api.md、
  手元の返答のキャッシュ（--cache）は vlm_common.py の説明。
- **推定**: 返答は Claude の見立てで、Orpheus は推定（estimated）として扱い、合否に使わない。
- 拒否（stop_reason: refusal）・出力の打ち切り・API の失敗・上限で見られなかったコマは、空の指摘にせず x_unreviewed に理由つきで残す。
  1 枚も見られなければ終了コード 1。
- **確かめた範囲**: 実際の API での確認の記録は docs/inspect.md（VLM の節）。上限・送り直し・手元のキャッシュ・--boxes は、偽の client での確認だけ。

    python scripts/vlm_claude.py --request REQ --output OUT --allow-send [--model ID] [--effort high] [--batch-size 6] [--boxes normalized|pixels]
        [--cache DIR] [--retries 2] [--max-calls N] [--max-tokens N] [--max-cost X --prices FILE] [--ledger FILE --budget NAME] [--dry-run]

--model を書かなければ DEFAULT_MODEL（下の定数）を使う。ほかに claude-sonnet-5-5・claude-haiku-5-5 など、API が受けるモデルの ID をそのまま書ける
（claude-haiku-5-5 にはサーバー側の代わりのモデルが無いので、fallbacks を付けずに送る）。
--boxes pixels は、場所を画素で答えてもらい、こちらで 0..1 に直す（Claude の公式の説明では、割合より画素の方が正確。依頼の文が変わるので既定は従来のまま）。

設定の例（パスは置き換える）:
    {"tool": "claude", "version": "anthropic SDK の版", "sends_data": true, "timeout_s": 1800,
     "argv": ["/abs/venv/bin/python", "/abs/Orpheus/scripts/vlm_claude.py", "--request", "{request}", "--output", "{output}"]}
"""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlm_common as common
from vlm_common import CATEGORIES, clean_box, normalize, total_usage  # noqa: F401  （以前からの名前）

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000
VISUAL_TOKENS = 4784        # この枚数分を超える画像は API 側で縮められ、画素の場所がずれる（4.7 以降のモデル）
PIXELS = {"ja": "box は、その画像の左上を原点とした画素の [x0, y0, x1, y1] で書く（割合では書かない。上の指示より、こちらに従う）。",
          "en": "Give box in absolute pixels [x0, y0, x1, y1] of that image, origin at the top left (not normalized; this overrides the instruction above)."}


def api_schema(frame_ids):
    """構造化出力に渡す返答の形（API が受け付けない数や長さの制約は書かず、box はこちらで確かめる）。"""
    return {
        "type": "object",
        "properties": {"findings": {"type": "array", "items": {
            "type": "object",
            "properties": {"frame_id": {"type": "string", "enum": list(frame_ids)},
                           "category": {"type": "string", "enum": list(CATEGORIES)},
                           "description": {"type": "string"},
                           "box": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]}},
            "required": ["frame_id", "category", "description", "box"],
            "additionalProperties": False}}},
        "required": ["findings"],
        "additionalProperties": False,
    }


def _image(path):
    media, data = common.encoded(path)
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


NOTES = {
    "ja": ("分類（category）", "box は画像の幅と高さを 1 とした [x0, y0, x1, y1]。場所が言えないときは null。説明は日本語で短く。見た目の事実と推測を分けて書く。"),
    "en": ("Categories", "box is [x0, y0, x1, y1] normalized to the image width and height, or null when no location can be given. "
                         "Keep descriptions short and in English, and separate what is visible from what is guessed."),
}


def system_prompt(request):
    heading, note = NOTES.get(request.get("language"), NOTES["en"])
    categories = "\n".join(f"- {name}: {text}" for name, text in request["categories"].items())
    return f"{request['instructions']}\n\n{heading}:\n{categories}\n\n{note}"


def batches(request, packet, size):
    """[(コマの id の列, user の content)]。設定画を先に置いてキャッシュの印を付け（全バッチで同じ前置き）、続けてコマを並べる。"""
    head = []
    for index, ref in enumerate(request["reference"]):
        head.append({"type": "text", "text": common.reference_label(index, ref)})
        head.append(_image(packet / ref["file"]))
    if head:
        head[-1] = {**head[-1], "cache_control": {"type": "ephemeral"}}
    out = []
    for chunk in common.chunks(request["frames"], size):
        content = list(head)
        for item in chunk:
            content.append({"type": "text", "text": common.label(item)})
            content.append(_image(packet / item["file"]))
        content.append({"type": "text", "text": common.ASK})
        out.append(([item["id"] for item in chunk], content))
    return out


def _text(message):
    return next((block.text for block in message.content if getattr(block, "type", None) == "text"), None)


def _api_errors():
    """(状態の誤り, 接続の誤り) の例外の型。SDK が無い環境（テスト）では何にも当たらない型を返す。"""
    try:
        import anthropic
    except ModuleNotFoundError:
        class Never(Exception):
            pass
        return Never, Never
    return anthropic.APIStatusError, anthropic.APIConnectionError


USAGE_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def _usage(message):
    """返答のトークン数（入力・キャッシュの書き込みと読み出し・出力）。返答に無ければ None。料金はモデルの料金表で計算する。"""
    usage = getattr(message, "usage", None)
    if usage is None:
        return None
    return {field: int(getattr(usage, field, 0) or 0) for field in USAGE_FIELDS}


def _sizes(request, packet):
    """コマの id → (幅, 高さ)。API 側で縮められる大きさなら止める（画素の場所がずれるため）。"""
    from PIL import Image

    out = {}
    for item in request["frames"]:
        with Image.open(packet / item["file"]) as picture:
            width, height = out[item["id"]] = picture.size
        if math.ceil(width / 28) * math.ceil(height / 28) > VISUAL_TOKENS or max(width, height) > 2576:
            raise ValueError("--boxes pixels では、API 側で縮められる大きさの画像は使えません。設定の vlm.max_side を小さくしてください")
    return out


def review(client, request, packet, model, effort, size, say=print, errors=None, session=None, boxes="normalized"):
    """全バッチを送って (指摘, 見られなかったコマ, バッチの記録, 応えたモデル) を返す。client は anthropic.Anthropic と同じ形。"""
    status_error, connection_error = errors or _api_errors()
    settings = request_settings(request, model, effort, boxes)

    def send(content):
        try:
            message = client.beta.messages.create(messages=[{"role": "user", "content": content}], **settings)
        except status_error as error:
            status = getattr(error, "status_code", None) or 0
            return {"error": f"HTTP {status or '?'}: {getattr(error, 'message', error)}"[:400], "state": common.refused(status), "resend": common.resend(status),
                    "headers": getattr(getattr(error, "response", None), "headers", None)}
        except connection_error as error:            # つながらなかったときだけ送り直す（送った後に切れたものは、受け付けられたか分からない）
            unsent = type(error.__cause__).__name__ in ("ConnectError", "ConnectTimeout")
            return {"error": f"接続できません: {error}"[:400], "state": "refused" if unsent else "unknown", "resend": unsent}
        reply = {"model": message.model, "stop_reason": message.stop_reason, "request_id": getattr(message, "_request_id", None), "usage": _usage(message),
                 "text": _text(message)}
        if message.stop_reason == "refusal":
            reply["error"] = f"拒否されました（{getattr(getattr(message, 'stop_details', None), 'category', None)}）"
        elif message.stop_reason == "max_tokens":
            reply["error"] = "出力が max_tokens で打ち切られました"
        elif message.stop_reason not in ("end_turn", "stop_sequence"):      # 文脈の上限・スキーマに合わないなど。途中の答えを、全部見た結果にしない
            reply["error"] = f"返答が最後まで終わっていません（stop_reason: {message.stop_reason}）"
        elif reply["text"] is None:
            reply["error"] = "返答に文章がありません"
        return reply

    sizes = _sizes(request, packet) if boxes == "pixels" else {}

    def convert(item):
        width, height = sizes.get(item.get("frame_id"), (1, 1))
        box = item.get("box")
        return {**item, "box": [v / side for v, side in zip(box, (width, height) * 2, strict=True)] if isinstance(box, list) and len(box) == 4 else None}

    return common.review(batches(request, packet, size), send, identity(settings), session or common.Session("vlm_claude", model),
                         lambda text: say(f"[vlm_claude] {text}"), convert if sizes else None)


def identity(settings):
    """手元のキャッシュの鍵にする設定。コマの id の列挙は除く（ほかのバッチのコマが増えただけで、送り直さないように）。"""
    return {**settings, "output_config": {**settings["output_config"], "format": api_schema([])},
            "server": os.environ.get("ANTHROPIC_BASE_URL", "")}              # 別の送り先（中継や偽のサーバー）の返答を使い回さない


def request_settings(request, model, effort, boxes="normalized"):
    """どのバッチでも同じ、messages 以外の中身。"""
    # 返答の形はどのバッチでも同じにする（列挙は依頼の全コマ）。バッチごとに変えると、設定画の前置きのキャッシュが毎回外れた
    # （実際の API で、3 バッチとも書き込みだけで読み出しが 0 だった。2026-11-07）。バッチの外のコマの指摘は normalize で捨てる
    schema = api_schema([item["id"] for item in request["frames"]])
    system = system_prompt(request)
    if boxes == "pixels":
        system += "\n\n" + PIXELS.get(request.get("language"), PIXELS["en"])
    settings = {"model": model, "max_tokens": MAX_TOKENS, "system": system,
                "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}
    if "haiku" not in model:                         # Haiku には、拒否のときにサーバー側で代わるモデルが無い
        settings.update(betas=[FALLBACK_BETA], fallbacks="default")
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Claude で生成動画のコマを見て、inspect-vlm-response/0.1 を書く（送信する）")
    common.add_arguments(parser)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--boxes", default="normalized", choices=["normalized", "pixels"], help="場所の答え方。pixels は画素で答えてもらい 0..1 に直す")
    args = parser.parse_args(argv)
    common.require_send(parser, args)
    request, sha = common.load_request(args.request)
    packet = args.request.parent
    try:
        session = common.Session.from_args("vlm_claude", args)
        planned = batches(request, packet, args.batch_size)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        return common.dry_run(planned, request, identity(request_settings(request, args.model, args.effort, args.boxes)), session, model=args.model, effort=args.effort)
    try:
        import anthropic
    except ModuleNotFoundError:
        print("anthropic の SDK がありません。このプログラムを動かす Python に `pip install anthropic` してください", file=sys.stderr)
        return 2
    client = anthropic.Anthropic(max_retries=0)      # 送り直しは台帳と上限に数えるため、vlm_common の側だけでする
    result = review(client, request, packet, args.model, args.effort, args.batch_size, lambda text: print(text, file=sys.stderr), session=session, boxes=args.boxes)
    return common.write_response(args.output, {"name": "claude", "version": f"anthropic {anthropic.__version__}", "model": result[3] or args.model}, sha, request,
                                 result, session, x_requested_model=args.model, x_effort=args.effort)


if __name__ == "__main__":
    raise SystemExit(main())
