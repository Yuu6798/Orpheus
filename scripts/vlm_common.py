"""`mv inspect check --vlm` のアダプタ（vlm_claude.py・vlm_gemini.py・vlm_openai_compat.py）が共有する部分。標準ライブラリだけで動く。

- 予算・台帳・送り直しの決まりは、ほかの外部 API の `scripts/` と同じ `external_api.py`（--max-calls・--max-tokens・--max-cost と --prices・
  --ledger・--budget。docs/external-api.md）。課金を伴う送信なので、送り直すのは 429・503 と、相手に届いていないと言える接続の失敗だけ。
- 返答のキャッシュ（--cache DIR）: 送る中身（画像・指示・モデル・設定）がすべて同じバッチは、前の返答を使い、送らない。残すのは指摘だけ
  （画像・鍵・指示文は残さない）。拒否・打ち切り・失敗は残さない。--max-calls 0 なら、キャッシュだけで答える。
- 上限や失敗で見られなかったコマは、空の指摘にせず x_unreviewed に理由つきで残す。
"""
import base64
import hashlib
import http.client
import json
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_api as ext

CATEGORIES = ("shape", "motion", "costume", "continuity", "other")
DEFAULT_RETRIES = 2
CACHE_SCHEMA = "inspect-vlm-cache/0.2"     # 返答の整え方（normalize や各アダプタの box の直し方）を変えたら上げる。前の版の返答は使わない


def add_arguments(parser, batch_size=6):
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help=f"バッチごとの送り直しの回数（既定 {DEFAULT_RETRIES}）")
    parser.add_argument("--cache", type=Path, help="同じ中身のバッチの返答を残し、次から送らないフォルダー")
    parser.add_argument("--dry-run", action="store_true", help="送らずに、バッチの数・画像の枚数・キャッシュにある数だけを表示する")
    ext.add_send_argument(parser)
    ext.add_budget_arguments(parser)


def require_send(parser, args, url=None):
    """この PC の外へ送るなら、--allow-send を求める。url が手元のサーバーなら求めない。"""
    if url is None or not is_loopback(url):
        ext.require_send(parser, args)


class Session:
    """1 回の実行の、予算・送り直し・手元のキャッシュ。"""

    def __init__(self, tool, model, budget=None, cache=None, retries=DEFAULT_RETRIES, sleep=None):
        self.tool, self.model, self.budget, self.cache = tool, model, budget or ext.Budget(), cache
        self.retries, self.sleep, self.sent = retries, sleep or time.sleep, 0
        if retries < 0:
            raise ValueError("--retries は 0 以上にしてください")
        if self.budget.max_cost is not None and model not in (self.budget.prices or {}).get("models", {}):
            raise ValueError(f"単価表に {model} がないため、--max-cost を確かめられません")

    @classmethod
    def from_args(cls, tool, args):
        return cls(tool, args.model, ext.budget_from_args(args), args.cache, args.retries)

    def call(self, send, content, key):
        """予約 → 送信 → 記録。送り直してよい失敗だけ、待って送り直す。→ (返答, 送った回数, usage の列)。"""
        attempt, usages, reply = 0, [], {}
        while True:
            try:
                ticket = self.budget.reserve(tool=self.tool, model=self.model, request_sha256=key)
            except ext.BudgetExceeded as error:
                return {"error": f"{reply['error']}。{error}" if reply.get("error") else str(error)}, attempt, usages
            attempt += 1
            self.sent += 1
            reply = {"state": "unknown", "error": "送信の途中で止まりました"}
            try:
                reply = send(content)
            finally:
                self.budget.settle(ticket, reply.get("state", "done"), counted(reply.get("usage")))
            usages.append({"usage": reply.get("usage")})
            delay = ext.retry_delay(attempt, reply.get("headers"), reply.get("raw", b"")) if reply.get("resend") and attempt <= self.retries else None
            if delay is None:
                return reply, attempt, usages
            self.sleep(delay)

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
        return {**data, "findings": normalize(data["findings"], frame_ids)[0]}

    def save(self, key, findings, model, usage, dropped=0):
        path = self._path(key)
        if path:
            ext.write_json(path, {"schema_version": CACHE_SCHEMA, "key": key, "model": model, "findings": findings, "usage": usage, "dropped": dropped})


def counted(usage):
    """アダプタの usage → 台帳の項目の名前。API のキャッシュの読み書きも、割り引かずに入力に数える（少なく見積もらない）。"""
    if not usage:
        return None
    made = sum(v for k, v in usage.items() if k in ("output_tokens", "completion_tokens"))
    return {"total_input_tokens": sum(usage.values()) - made, "total_output_tokens": made}


def refused(status):
    """HTTP の失敗の台帳での扱い: 断られた（数えない）か、受け付け不明（数える。408・499・503 以外の 5xx・状態番号が取れない 0）。

    529 は Claude の overloaded_error。公式文書（API の errors と structured outputs の later-models）は、混み合いの一時的な失敗で、SDK も
    自動で送り直すとし、スキーマの準備での 529 は「モデルが動く前」と書く。課金されないという明文は無いので、断られたとみなすのは推定。"""
    return "refused" if status == 529 or ext.refused(status) else "unknown"


def resend(status):
    return ext.may_resend(status, paid=True) or status == 529            # 529 は Claude の「混み合い」（refused の説明）


def cache_key(identity, content):
    return hashlib.sha256(json.dumps([identity, content], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def clean_box(box):
    """[x0, y0, x1, y1] を 0..1 に収め、幅か高さが無ければ None。−1..2 も外れるもの（画素や 0..1000 の答え）も、場所が分からないので None。"""
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box):
        return None
    if min(box) < -1 or max(box) > 2:
        return None
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    return [x0, y0, x1, y1] if x0 < x1 and y0 < y1 else None


def normalize(findings, frame_ids):
    """返答の指摘を確かめて整える → (指摘, 捨てた数)。依頼に無い id・空の説明は捨てて数える。知らない分類は other にする（指摘は消さない）。"""
    out, dropped = [], 0
    for item in findings:
        text = str(item.get("description") or "").strip()[:800] if isinstance(item, dict) else ""
        if not text or item.get("frame_id") not in frame_ids:
            dropped += 1
            continue
        category = item.get("category")
        out.append({"frame_id": item["frame_id"], "category": category if category in CATEGORIES else "other", "description": text, "box": clean_box(item.get("box"))})
    return out, dropped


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


def review(planned, send, identity, session, say, convert=None):
    """全バッチを見て (指摘, 見られなかったコマ, バッチの記録, 応えたモデル) を返す。

    planned は [(コマの id の列, 送る中身)]。send(中身) は例外を投げずに {"text" か "error", "state", "resend", "headers", "usage", "model", …} を返す。"""
    findings, unreviewed, log, served = [], [], [], None
    for number, (ids, content) in enumerate(planned, start=1):
        key = cache_key(identity, content)
        record = {"batch": number, "frames": ids}
        stored = session.load(key, set(ids))
        if stored:
            findings += stored["findings"]
            served = stored.get("model") or served
            log.append({**record, "cached": True, "model": stored.get("model"), "calls": 0, "dropped": stored.get("dropped", 0)})
            say(f"バッチ {number}: {len(ids)} 枚 キャッシュ")
            continue
        reply, attempts, usages = session.call(send, content, key)
        record.update({k: v for k, v in reply.items() if k in ("error", "model", "stop_reason", "request_id")}, usage=total_usage(usages), calls=attempts)
        served = record.get("model") or served
        if not record.get("error"):
            try:
                raw = json.loads(reply["text"])["findings"]
                found, record["dropped"] = normalize([convert(item) for item in raw] if convert else raw, set(ids))
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                record["error"] = f"返答の JSON を読めません: {error}"[:400]
            else:
                findings += found
                session.save(key, found, record.get("model"), record["usage"], record["dropped"])
        if record.get("error"):
            unreviewed += [{"frame_id": frame, "reason": record["error"]} for frame in ids]
        say(f"バッチ {number}: {len(ids)} 枚 {record.get('error') or 'ok'}")
        log.append(record)
    return findings, unreviewed, log, served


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
    """1 回だけ送る → {"body"} か、失敗の {"error", "state", "resend", "headers", "raw"}。転送は追わず、鍵を文面に残さない。"""
    request = urllib.request.Request(url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json", **headers}, method="POST")
    handlers = [_NoRedirect()] + ([urllib.request.ProxyHandler({})] if is_loopback(url) else [])
    try:
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout_s) as response:
            raw = response.read()
        return {"body": json.loads(raw.decode("utf-8"))}
    except urllib.error.HTTPError as error:
        try:
            raw = error.read(20000)
        except (OSError, http.client.HTTPException):
            raw = b""                                # 断られたかは状態番号で分かる。文面の途中で切れても、それで決める
        text = raw.decode("utf-8", errors="replace")
        if secret:
            text = text.replace(secret, "***")
        return {"error": f"HTTP {error.code}: {text}"[:400], "state": refused(error.code), "resend": resend(error.code), "headers": error.headers, "raw": raw}
    except (OSError, socket.timeout, http.client.HTTPException) as error:       # URLError・切断・時間切れ・返答の途中の切断
        unsent = ext.never_sent(error)
        return {"error": f"{'接続できません' if unsent else '通信が切れました（受け付けられたか分かりません）'}: {getattr(error, 'reason', error)}"[:400],
                "state": "refused" if unsent else "unknown", "resend": unsent}
    except ValueError as error:
        return {"error": f"返答の JSON を読めません: {error}"[:400]}


def load_request(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def dry_run(planned, request, identity, session, **extra):
    """送らないときの要約。"""
    cached = sum(session.load(cache_key(identity, content), set(ids)) is not None for ids, content in planned)
    print(json.dumps({"batches": len(planned), "cached": cached, "frames": len(request["frames"]), "references": len(request["reference"]), **extra},
                     ensure_ascii=False))
    return 0


def write_response(path, tool, sha, request, result, session, **extra):
    """返答を書いて終了コードを返す（1 枚も見られなければ 1）。"""
    findings, unreviewed, log, _ = result
    response = {"schema_version": "inspect-vlm-response/0.1", "tool": tool, "request_sha256": sha, "findings": findings, "x_unreviewed": unreviewed,
                "x_dropped": sum(record.get("dropped", 0) for record in log), "x_batches": log, "x_usage": total_usage(log), "x_calls": session.sent, "x_budget": session.budget.totals(), **extra}
    path.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    session.budget.close()
    if request["frames"] and len(unreviewed) == len(request["frames"]):
        print("どのコマも見られませんでした: " + "・".join(sorted({item["reason"] for item in unreviewed}))[:600], file=sys.stderr)
        return 1
    return 0
