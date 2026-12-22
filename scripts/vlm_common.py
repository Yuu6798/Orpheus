"""`mv inspect check --vlm` のアダプタ（vlm_claude.py・vlm_gemini.py・vlm_openai_compat.py）が共有する部分。標準ライブラリだけで動く。

- 返答のキャッシュ（--cache DIR）: 送る中身（画像・指示・モデル・設定）がすべて同じバッチは、前の返答を使い、送らない。残すのは指摘だけ
  （画像・鍵・指示文は残さない）。拒否・打ち切り・失敗は残さない。
- 呼び出しの上限（--max-calls N）: やり直しも 1 回と数える。書かなければ「バッチの数 + 4」（やり直しは全体で 4 回まで）。0 ならキャッシュだけを使う。
- 金額の上限（--max-cost X）: 単価（--price 項目=100 万トークンあたりの額。項目は返答の usage の名前）を自分で書いたときだけ使える。単価は変わるので
  このファイルには書かない。1 回ごとに「使った額 + 次の 1 回の多めの見積もり」を比べ、超えそうなら送らない（見積もりは推定）。
- やり直し: 408・409・429・5xx と接続の失敗だけ。待ち時間はサーバーの retry-after か、1・2・4…秒。120 秒より長く待てと言われたら、そこでやめる。
- 記録（--ledger FILE）: 1 回の呼び出しごとに 1 行の JSON（時刻・モデル・状態・トークン数・単価があれば額）を足す。
- 上限や失敗で見られなかったコマは、空の指摘にせず x_unreviewed に理由つきで残す。
"""
import base64
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CATEGORIES = ("shape", "motion", "costume", "continuity", "other")
RETRY_STATUS = frozenset({408, 409, 429})
SPARE_CALLS = 4             # --max-calls を書かないときの、やり直しの分（全体で）
MAX_WAIT_S = 120.0
IMAGE_TOKENS = 5000         # 金額の見積もりに使う、画像 1 枚の多めのトークン数（推定）
CACHE_SCHEMA = "inspect-vlm-cache/0.1"


def add_arguments(parser, batch_size=6):
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--cache", type=Path, help="同じ中身のバッチの返答を残し、次から送らないフォルダー")
    parser.add_argument("--max-calls", type=int, help="呼び出しの上限（やり直しも数える。既定はバッチの数 + 4。0 ならキャッシュだけ）")
    parser.add_argument("--max-cost", type=float, help="金額の上限（--price が必要）")
    parser.add_argument("--price", action="append", default=[], metavar="項目=単価", help="100 万トークンあたりの単価（例: output_tokens=…）")
    parser.add_argument("--ledger", type=Path, help="呼び出しごとの記録を足していく JSONL")
    parser.add_argument("--dry-run", action="store_true", help="送らずに、バッチの数・画像の枚数・キャッシュにある数だけを表示する")


class Limits:
    """1 回の実行の、呼び出しと金額の上限・キャッシュ・記録。"""

    def __init__(self, max_calls=None, max_cost=None, prices=None, cache=None, ledger=None, sleep=time.sleep):
        if max_calls is not None and max_calls < 0:
            raise ValueError("--max-calls は 0 以上にしてください")
        if max_cost is not None and (not math.isfinite(max_cost) or max_cost <= 0 or not prices):
            raise ValueError("--max-cost は正の数で、--price 項目=単価 と一緒に使ってください")
        self.max_calls, self.max_cost, self.prices = max_calls, max_cost, prices or {}
        self.cache, self.ledger, self.sleep = cache, ledger, sleep
        self.calls, self.spent = 0, 0.0

    @classmethod
    def from_args(cls, args):
        prices = {}
        for item in args.price:
            name, _, value = item.partition("=")
            try:
                prices[name] = float(value)
            except ValueError:
                raise ValueError(f"--price は 項目=単価 の形にしてください: {item}") from None
            if not name or not math.isfinite(prices[name]) or prices[name] < 0:
                raise ValueError(f"--price は 項目=0 以上の数 にしてください: {item}")
        return cls(args.max_calls, args.max_cost, prices, args.cache, args.ledger)

    def cost(self, usage):
        """usage の額。単価の無い項目は、書かれた中でいちばん高い単価で数える（少なく見積もらない）。"""
        top = max(self.prices.values(), default=0.0)
        return sum(count * self.prices.get(name, top) for name, count in (usage or {}).items()) / 1e6

    def refuse(self, estimate):
        """次の 1 回を送らない理由。送ってよければ None。estimate は (入力の多めのトークン数, 出力の上限)。"""
        if self.max_calls is not None and self.calls >= self.max_calls:
            return f"呼び出しの上限（--max-calls {self.max_calls}）に達したため送っていません"
        if self.max_cost is not None:
            top = max(self.prices.values())
            low = max([v for k, v in self.prices.items() if "output" not in k and "completion" not in k], default=top)
            ahead = (estimate[0] * low + estimate[1] * top) / 1e6
            if self.spent + ahead > self.max_cost:
                return f"金額の上限（--max-cost）を超えるおそれがあるため送っていません（使った額 {self.spent:.4f}・次の見積もり {ahead:.4f}）"
        return None

    def note(self, row, usage):
        self.calls += 1
        cost = self.cost(usage) if self.prices and usage else None
        self.spent += cost or 0.0
        if self.ledger:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row, "usage": usage, "cost": cost}, ensure_ascii=False) + "\n")

    def _path(self, key):
        return self.cache / key[:2] / f"{key}.json" if self.cache else None

    def load(self, key, frame_ids):
        path = self._path(key)
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None                              # 壊れたキャッシュは無いものとして送り直す
        if data.get("schema_version") != CACHE_SCHEMA or data.get("key") != key or not isinstance(data.get("findings"), list):
            return None
        return {**data, "findings": normalize(data["findings"], frame_ids)}

    def save(self, key, findings, model, usage):
        path = self._path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"schema_version": CACHE_SCHEMA, "key": key, "model": model, "findings": findings, "usage": usage}, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)


def cache_key(identity, content):
    return hashlib.sha256(json.dumps([identity, content], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def clean_box(box):
    """[x0, y0, x1, y1] を 0..1 に収め、幅か高さが無ければ None。"""
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box):
        return None
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    return [x0, y0, x1, y1] if x0 < x1 and y0 < y1 else None


def normalize(findings, frame_ids):
    """返答の指摘を確かめて整える（依頼に無い id・知らない分類・空の説明は捨てる）。"""
    out = []
    for item in findings:
        if not isinstance(item, dict) or item.get("frame_id") not in frame_ids or item.get("category") not in CATEGORIES:
            continue
        text = str(item.get("description") or "").strip()[:800]
        if text:
            out.append({"frame_id": item["frame_id"], "category": item["category"], "description": text, "box": clean_box(item.get("box"))})
    return out


def total_usage(log):
    """バッチの記録のトークン数の合計（拒否・打ち切りのバッチも課金されるので数える）。どのバッチにも無ければ None。"""
    found = [record["usage"] for record in log if record.get("usage")]
    names = list(dict.fromkeys(name for usage in found for name in usage))
    return {name: sum(usage.get(name, 0) for usage in found) for name in names} if found else None


def chunks(items, size):
    if size < 1:
        raise ValueError("--batch-size は 1 以上にしてください")
    return [items[i:i + size] for i in range(0, len(items), size)]


def label(item):
    """コマの説明の 1 行。続きのコマを並べた画像（layout: strip）なら、区画の並びも書く。"""
    seconds = f"{item['t']:.3f} 秒" if item.get("t") is not None else "静止画"
    panels = "・".join(f"コマ {p['frame']}" for p in item.get("panels", []))
    return f"frame_id: {item['id']}（クリップ {item['clip']}・コマ {item['frame']}・{seconds}）" + (f" 左上から順に {panels} を並べた画像" if panels else "")


def reference_label(index, ref):
    return f"設定画 {index + 1}（{ref.get('view') or '向き不明'}・{ref['path']}）:"


ASK = "上のコマのうち、不自然な所があるものだけを findings に書いてください。無ければ空の配列。"


def encoded(path):
    """(MIME の型, base64)。"""
    return ("image/png" if path.suffix.lower() == ".png" else "image/jpeg"), base64.standard_b64encode(path.read_bytes()).decode("ascii")


def review(planned, send, identity, limits, say, estimate=None, convert=None):
    """全バッチを見て (指摘, 見られなかったコマ, バッチの記録, 応えたモデル) を返す。

    planned は [(コマの id の列, 送る中身)]。send(中身) は {"text" か "error", "retry", "wait", "usage", "model", …} を返す（x: 例外は投げない）。"""
    if limits.max_calls is None:
        limits.max_calls = limits.calls + len(planned) + SPARE_CALLS
    findings, unreviewed, log, served = [], [], [], None
    for number, (ids, content) in enumerate(planned, start=1):
        key = cache_key(identity, content)
        record = {"batch": number, "frames": ids}
        stored = limits.load(key, set(ids))
        if stored:
            findings += stored["findings"]
            served = stored.get("model") or served
            record.update(cached=True, model=stored.get("model"), calls=0)
            say(f"バッチ {number}: {len(ids)} 枚 キャッシュ")
            log.append(record)
            continue
        attempts, usages = 0, []
        while True:
            refused = limits.refuse(estimate(content) if estimate else (0, 0))
            if refused:
                record["error"] = f"{record['error']}。{refused}" if record.get("error") else refused
                break
            reply = send(content)
            attempts += 1
            usages.append({"usage": reply.get("usage")})
            limits.note({"batch": number, "model": reply.get("model"), "status": reply.get("error") or "ok"}, reply.get("usage"))
            record.pop("error", None)
            record.update({k: v for k, v in reply.items() if k in ("error", "model", "stop_reason", "request_id")})
            wait = reply.get("wait") if reply.get("wait") is not None else 2.0 ** (attempts - 1)
            if not reply.get("retry") or attempts > SPARE_CALLS or wait > MAX_WAIT_S:
                break
            limits.sleep(max(0.0, wait))
        served = record.get("model") or served
        record.update(usage=total_usage(usages), calls=attempts)
        if not record.get("error"):
            try:
                raw = json.loads(reply["text"])["findings"]
                found = normalize([convert(item) for item in raw] if convert else raw, set(ids))
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                record["error"] = f"返答の JSON を読めません: {error}"[:400]
            else:
                findings += found
                limits.save(key, found, record.get("model"), record["usage"])
        if record.get("error"):
            unreviewed += [{"frame_id": frame, "reason": record["error"]} for frame in ids]
        say(f"バッチ {number}: {len(ids)} 枚 {record.get('error') or 'ok'}")
        log.append(record)
    return findings, unreviewed, log, served


def retryable(status):
    return status in RETRY_STATUS or status >= 500


def wait_seconds(headers):
    """retry-after（秒）。無い・読めないときは None。"""
    try:
        value = float(headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None                                  # 鍵や画像を、書かれていない相手へ持ち出さない


def is_loopback(url):
    return (urllib.parse.urlsplit(url).hostname or "") in ("127.0.0.1", "::1", "localhost")


def check_url(url, allowed_host=None, allow_remote=False):
    """送り先を確かめる。手元（loopback）か、https の allowed_host だけ。allow_remote なら https のほかの相手も受ける。"""
    parts = urllib.parse.urlsplit(url)
    if parts.username or parts.password or "\\" in url or parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"送り先の URL が使えません: {parts.scheme}://{parts.hostname}")
    if is_loopback(url) or (parts.scheme == "https" and (allow_remote or parts.hostname == allowed_host)):
        return url.rstrip("/")
    raise ValueError(f"この送り先へは送りません: {parts.scheme}://{parts.hostname}（手元の 127.0.0.1 か、決められた https の相手だけ）")


def post_json(url, payload, headers, timeout_s, secret=""):
    """1 回だけ送る → {"status", "body"} か {"error", "retry", "wait"}。転送は追わず、鍵を文面に残さない。"""
    request = urllib.request.Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json", **headers}, method="POST")
    handlers = [_NoRedirect()] + ([urllib.request.ProxyHandler({})] if is_loopback(url) else [])
    try:
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout_s) as response:
            raw = response.read()
        return {"body": json.loads(raw.decode("utf-8"))}
    except urllib.error.HTTPError as error:
        text = error.read(1000).decode("utf-8", errors="replace")
        if secret:
            text = text.replace(secret, "***")
        return {"error": f"HTTP {error.code}: {text}"[:400], "retry": retryable(error.code), "wait": wait_seconds(error.headers)}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        return {"error": f"接続できません: {getattr(error, 'reason', error)}"[:400], "retry": True}
    except ValueError as error:
        return {"error": f"返答の JSON を読めません: {error}"[:400], "retry": False}


def load_request(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def dry_run(planned, request, identity, limits, **extra):
    """送らないときの要約。"""
    cached = sum(limits.load(cache_key(identity, content), set(ids)) is not None for ids, content in planned)
    print(json.dumps({"batches": len(planned), "cached": cached, "max_calls": len(planned) + SPARE_CALLS if limits.max_calls is None else limits.max_calls,
                      "frames": len(request["frames"]), "references": len(request["reference"]), **extra}, ensure_ascii=False))
    return 0


def write_response(path, tool, sha, request, result, limits, **extra):
    """返答を書いて終了コードを返す（1 枚も見られなければ 1）。"""
    findings, unreviewed, log, _ = result
    response = {"schema_version": "inspect-vlm-response/0.1", "tool": tool, "request_sha256": sha, "findings": findings, "x_unreviewed": unreviewed,
                "x_batches": log, "x_usage": total_usage(log), "x_calls": limits.calls,
                **({"x_cost": round(limits.spent, 6)} if limits.prices else {}), **extra}
    path.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if request["frames"] and len(unreviewed) == len(request["frames"]):
        print("どのコマも見られませんでした: " + "・".join(sorted({item["reason"] for item in unreviewed}))[:600], file=sys.stderr)
        return 1
    return 0
