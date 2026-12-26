r"""外部の有料 API を呼ぶ `scripts/` の共通部分（標準ライブラリだけ。自分では通信しない）。

- **予算**: `--max-calls` / `--max-tokens` / `--max-cost` を超える送信を、送る前に止める。単価は利用者が `--prices` の JSON で
  渡す（Orpheus は料金を持たない・推定しない）。
- **台帳**: `--ledger FILE`（または環境変数 `ORPHEUS_API_LEDGER`）を渡すと、回数・トークン・秒を SQLite に記録し、上限を
  累計で見る。渡さなければ、上限はその 1 回の実行の中だけで数える。送る前に 1 件を予約するので、同時に動く複数のプロセスでも
  上限を越えない。台帳はリポジトリの外か `projects/` に置く。
- **再試行の待ち**: 指数バックオフ。サーバーの `Retry-After` と `RetryInfo.retryDelay` より早くは送り直さない。
- **控え（JobNote）**: 送る前に「送信中」と書き、受け付け番号が返ったら書き足す。通信が切れた後の再実行が、受け付け済みかもしれない
  依頼を黙って送り直さないため。

台帳の集計:
    python scripts/external_api.py --ledger FILE [--budget NAME] [--prices prices.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import hashlib
import json
import math
import os
import random
import re
import socket
import sqlite3
import tempfile
import threading
import urllib.error
import uuid
from pathlib import Path
from typing import Any

LEDGER_ENV = "ORPHEUS_API_LEDGER"
NOTE_SCHEMA = "external-job-note/0.1"
MAX_SERVER_WAIT_S = 300.0
_REPO = Path(__file__).resolve().parents[1]
_PRICE_KEYS = {"per_call", "per_million_input_tokens", "per_million_output_tokens", "per_output_second"}


class BudgetExceeded(RuntimeError):
    """上限に達したので送らなかった。"""


class UncertainSend(RuntimeError):
    """送った後に通信が切れ、受け付けられたか分からない。自動では送り直さない。"""


def fingerprint(value) -> str:
    """依頼の中身の指紋（キーの順によらない JSON の sha256）。"""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    write_atomic(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


# ---- 再試行 ----------------------------------------------------------------------------------

def server_wait(headers, body: bytes = b"") -> float | None:
    """サーバーが求める待ち（秒）。Retry-After（秒か日時）と、google.rpc.RetryInfo の retryDelay の長い方。"""
    waits = []
    raw = str((headers or {}).get("retry-after") or "").strip()
    if raw.isdigit():
        waits.append(float(raw))
    elif raw:
        try:
            when = email.utils.parsedate_to_datetime(raw)
            if when.tzinfo is None:
                when = when.replace(tzinfo=dt.timezone.utc)
            waits.append(max(0.0, (when - dt.datetime.now(dt.timezone.utc)).total_seconds()))
        except (TypeError, ValueError):
            pass
    found = re.search(rb'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body or b"")
    if found:
        waits.append(float(found[1]))
    return max(waits) if waits else None


def retry_delay(attempt: int, headers=None, body: bytes = b"", *, base=2.0, cap=60.0, rand=random.random) -> float | None:
    """attempt 回目（1 から）の失敗の後の待ち。サーバーの求める待ちが長すぎるときは None（早く送り直さず、あきらめる）。"""
    delay = min(cap, base * 2 ** (attempt - 1)) * (1 + 0.25 * rand())
    wanted = server_wait(headers, body)
    if wanted is None:
        return delay
    return None if wanted > MAX_SERVER_WAIT_S else max(delay, wanted)


def may_resend(status: int, *, paid: bool) -> bool:
    """同じ要求を送り直してよい HTTP の失敗か。

    課金を伴う生成（paid）は、受け付け前に断ったと分かる 429 と 503 だけ。500・502・504 は、裏で生成が進んでいて
    二重に課金される恐れがあるので送り直さない。読むだけの要求は 408・429・5xx。"""
    return status in (429, 503) if paid else status in (408, 429) or 500 <= status < 600


def refused(status: int) -> bool:
    """生成の要求が、受け付け前に断られたと言える HTTP の失敗か（課金に数えず、控えも要らない）。

    408 と 499（途中で切れた）は、受け付けた後かもしれないので含めない。"""
    return status == 503 or 400 <= status < 500 and status not in (408, 499)


def never_sent(error: BaseException) -> bool:
    """接続そのものができず、要求が相手に届いていないと言える失敗か。"""
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, BaseException):
        error = error.reason
    return isinstance(error, (ConnectionRefusedError, socket.gaierror))


# ---- 控え ------------------------------------------------------------------------------------

class JobNote:
    """1 件の送信の途中経過。終わったら消える。state は submitting（受付不明）か accepted（受け付け済み）。"""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> dict | None:
        if not self.path.is_file():
            return None
        try:
            note = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"送信の控えを読めません。中身を確かめてください: {self.path}") from error
        if not isinstance(note, dict) or note.get("schema_version") != NOTE_SCHEMA or not {"request_sha256", "state", "at"} <= set(note):
            raise ValueError(f"送信の控えの形式が違います: {self.path}")
        return note

    def begin(self, request_sha256: str, **extra) -> None:
        """「送信中」と書く。控えが既にあれば FileExistsError（同じ出力へ同時に 2 つ送らない）。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "x", encoding="utf-8") as stream:
            json.dump({"schema_version": NOTE_SCHEMA, "request_sha256": request_sha256, "state": "submitting", "at": _now(), **extra},
                      stream, ensure_ascii=False, indent=2)

    def accepted(self, **extra) -> None:
        note = self.load() or {}
        write_json(self.path, {**note, "state": "accepted", **extra})

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


# ---- 予算と台帳 ------------------------------------------------------------------------------

def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _count(usage, *names):
    for name in names:
        value = (usage or {}).get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return int(value)
    return None


def token_counts(usage) -> tuple[int | None, int | None, int | None]:
    """usage から (入力, 出力（思考を含む）, 合計)。分からない所は None。"""
    given = _count(usage, "total_input_tokens")
    out, thought = _count(usage, "total_output_tokens"), _count(usage, "total_thought_tokens")
    total = _count(usage, "total_tokens")
    made = None if out is None and thought is None else (out or 0) + (thought or 0)
    if total is None and given is not None and made is not None:
        total = given + made
    if total is not None and given is not None:
        made = max(made or 0, total - given)
    return given, made, total


def load_prices(path: Path) -> dict:
    """利用者の単価表。{"currency": "...", "models": {"<model>": {"per_call": ..., "per_million_input_tokens": ...}}}"""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, dict) or not models:
        raise ValueError("単価表には models（モデル名 → 単価）が必要です")
    for model, row in models.items():
        if not isinstance(row, dict) or not row or set(row) - _PRICE_KEYS:
            raise ValueError(f"単価表の {model} に使える項目は {', '.join(sorted(_PRICE_KEYS))} です")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < math.inf for v in row.values()):
            raise ValueError(f"単価表の {model} は 0 以上の数にしてください")
    return data


class Budget:
    """回数・トークン・費用の上限と台帳。1 つの送信は reserve → settle の順に記録する。

    使用量がまだ分からない送信（送信中・返答待ち・受付不明）は、同じモデルの過去の 1 回あたりの最大と tokens_per_call の大きい方で
    見込む。どちらも無い送信は見込みが立たないので、トークンか費用の上限があるときは、使用量が分かるまで 1 回分しか通さない。"""

    def __init__(self, ledger: Path | None = None, *, name="default", max_calls=None, max_tokens=None, max_cost=None,
                 prices: dict | None = None, tokens_per_call: int | None = None):
        for label, value in (("--max-calls", max_calls), ("--max-tokens", max_tokens), ("--max-cost", max_cost),
                             ("--tokens-per-call", tokens_per_call)):
            if value is not None and not 0 <= value < math.inf:
                raise ValueError(f"{label} は 0 以上の数にしてください")
        if tokens_per_call == 0:
            raise ValueError("--tokens-per-call は 1 以上にしてください")
        if max_cost is not None and prices is None:
            raise ValueError("--max-cost には、利用者の単価表 --prices が必要です（Orpheus は料金を持ちません）")
        self.name, self.prices = name, prices
        self.max_calls, self.max_tokens, self.max_cost, self.tokens_per_call = max_calls, max_tokens, max_cost, tokens_per_call
        if ledger is not None:
            ledger = Path(ledger).resolve()
            if ledger.is_relative_to(_REPO) and not ledger.is_relative_to(_REPO / "projects"):
                raise ValueError(f"台帳はリポジトリの外か projects/ に置いてください: {ledger}")
            ledger.parent.mkdir(parents=True, exist_ok=True)
        self.path = ledger
        self._lock = threading.Lock()
        self._db = sqlite3.connect(ledger or ":memory:", timeout=30, isolation_level=None, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (ticket TEXT PRIMARY KEY, budget TEXT NOT NULL, at TEXT NOT NULL,"
                         " tool TEXT NOT NULL, model TEXT NOT NULL, request_sha256 TEXT, calls INTEGER NOT NULL,"
                         " state TEXT NOT NULL, input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,"
                         " seconds REAL NOT NULL DEFAULT 0)")

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _cost(self, row) -> float | None:
        price = (self.prices or {}).get("models", {}).get(row["model"])
        if price is None:
            return None
        given, made = price.get("per_million_input_tokens", 0), price.get("per_million_output_tokens", 0)
        return (price.get("per_call", 0) * row["calls"] + price.get("per_output_second", 0) * row["seconds"]
                + (given * row["input"] + made * row["output"] + max(given, made) * row["unsplit"]) / 1e6)

    def _rows(self):
        """この予算の行。使用量の分からない行には見込みを当てる。unsplit は、入力か出力か分からないトークン（高い方の単価で数える）。"""
        fields = ("model", "calls", "state", "input", "output", "total", "seconds")
        rows: list[dict[str, Any]] = [dict(zip(fields, r, strict=True)) for r in self._db.execute(
            "SELECT model, calls, state, input_tokens, output_tokens, total_tokens, seconds FROM calls"
            " WHERE budget = ? AND state != 'refused' ORDER BY rowid", (self.name,))]
        peak: dict[str, dict[str, int]] = {}
        for row in rows:
            best = peak.setdefault(row["model"], {"input": 0, "output": 0, "total": 0})
            for key in best:
                if row[key] is not None:
                    best[key] = max(best[key], math.ceil(row[key] / max(1, row["calls"])))
        for row in rows:
            best, row["measured"] = peak[row["model"]], row["total"] is not None
            row["guessed"] = row["measured"] or best["total"] > 0 or self.tokens_per_call is not None
            if not row["measured"]:
                row["total"] = max(best["total"], self.tokens_per_call or 0) * row["calls"]
                for key in ("input", "output"):
                    row[key] = best[key] * row["calls"] if row[key] is None else row[key]
            row["input"], row["output"] = row["input"] or 0, row["output"] or 0
            row["unsplit"] = max(0, row["total"] - row["input"] - row["output"])
        return rows

    def _by_tokens(self, model) -> bool:
        """上限を確かめるのに、このモデルのトークン数が要るか。"""
        price = (self.prices or {}).get("models", {}).get(model, {})
        return self.max_tokens is not None or self.max_cost is not None and any(
            price.get(key) for key in ("per_million_input_tokens", "per_million_output_tokens"))

    def _totals(self, rows=None) -> dict:
        rows = self._rows() if rows is None else rows
        costs = [self._cost(row) for row in rows]
        return {"budget": self.name, "calls": sum(r["calls"] for r in rows), "tokens": sum(r["total"] for r in rows),
                "seconds": sum(r["seconds"] for r in rows),
                "unmeasured_calls": sum(r["calls"] for r in rows if not r["measured"]),
                "unestimated_calls": sum(r["calls"] for r in rows if not r["guessed"]),      # tokens と cost に 0 で入っている分
                "cost": None if not self.prices or None in costs else round(sum(c for c in costs if c is not None), 9),
                "currency": (self.prices or {}).get("currency"),
                "unpriced_models": sorted({r["model"] for r, c in zip(rows, costs, strict=True) if c is None}) if self.prices else []}

    def totals(self) -> dict:
        with self._lock:
            return self._totals()

    def reserve(self, *, tool: str, model: str, calls: int = 1, request_sha256: str | None = None, seconds: float = 0.0) -> str:
        """送る前に 1 件を予約する。予約を足した累計が上限を越えるか、見込みの立たない送信が残るなら BudgetExceeded（送らない）。"""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                before = self._totals()
                ticket = uuid.uuid4().hex
                self._db.execute(
                    "INSERT INTO calls (ticket, budget, at, tool, model, request_sha256, calls, state, seconds)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved', ?)",
                    (ticket, self.name, _now(), tool, model, request_sha256, calls, seconds))
                rows = self._rows()
                after = self._totals(rows)
                if self.max_cost is not None and after["unpriced_models"]:
                    raise ValueError(f"単価表に {', '.join(after['unpriced_models'])} がないため、--max-cost を確かめられません")
                for label, key, limit in (("--max-calls", "calls", self.max_calls), ("--max-tokens", "tokens", self.max_tokens),
                                          ("--max-cost", "cost", self.max_cost)):
                    if limit is None:
                        continue
                    if after[key] > limit + 1e-9 or (key != "calls" and before[key] >= limit):
                        raise BudgetExceeded(f"{label} {limit:g} に達するため送信しません（これまで {before[key]:g}、"
                                             f"今回を足すと {after[key]:g} の見込み。予算 {self.name}）")
                blind = sum(r["calls"] for r in rows if not r["guessed"] and self._by_tokens(r["model"]))
                if blind > 1:
                    raise BudgetExceeded(self._blind_reason(rows[:-1], blind))
                self._db.execute("COMMIT")
                return ticket
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def _blind_reason(self, before, blind: int) -> str:
        """見込みが立たずに断る理由と、待てばよいのか、待っても使用量が入らないのか。before は今回の予約より前の行。"""
        left = {state: sum(r["calls"] for r in before if r["state"] == state and not r["guessed"] and self._by_tokens(r["model"]))
                for state in ("reserved", "done", "unknown", "no_usage")}
        parts = [f"{label} {left[state]}" for state, label in (("reserved", "送信中"), ("done", "使用量待ち"), ("unknown", "受付不明"),
                                                                ("no_usage", "使用量が返らずに終わった")) if left[state]]
        text = (f"使用量の見込みが立たない送信が {blind} 回分になり、トークンと費用の上限を確かめられないため送信しません"
                f"（予算 {self.name}。これまでの内訳: {'・'.join(parts) or 'なし'}）。")
        if left["reserved"] or left["done"]:
            text += "送信中と使用量待ちの分は、終わるか、Batch を collect すれば台帳に入ります。"
        if left["unknown"] or left["no_usage"]:
            text += "受付不明と、使用量が返らずに終わった分は、待っても台帳に入りません（課金されたかは送信先の利用状況で確かめてください）。"
        return text + "先に進めるには、1 回あたりのトークン数の最大を --tokens-per-call で指定してください"

    def finish(self, ticket: str, usage=None, measured: int | None = None) -> None:
        """送信の結末が分かり、使用量がもう増えないときに書く。usage が無ければ no_usage（数える。課金の有無は不明のまま）。

        一括の一部（measured 回分）だけ使用量が分かれば、残りの回数を使用量の無い行に分ける（分かった分だけを全体の使用量にしない）。"""
        given, made, total = token_counts(usage)
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute("SELECT calls FROM calls WHERE ticket = ?", (ticket,)).fetchone()
                if row is None:
                    raise ValueError(self._missing(ticket))
                known = 0 if total is None else row[0] if measured is None else min(measured, row[0])
                if not known:
                    self._db.execute("UPDATE calls SET state = 'no_usage' WHERE ticket = ? AND total_tokens IS NULL", (ticket,))
                else:
                    if known < row[0]:
                        self._db.execute(
                            "INSERT INTO calls (ticket, budget, at, tool, model, request_sha256, calls, state)"
                            " SELECT ticket || '-rest', budget, at, tool, model, request_sha256, ?, 'no_usage' FROM calls WHERE ticket = ?",
                            (row[0] - known, ticket))
                    self._db.execute("UPDATE calls SET state = 'done', calls = ?, input_tokens = ?, output_tokens = ?, total_tokens = ?"
                                     " WHERE ticket = ?", (known, given, made, total, ticket))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def settle(self, ticket: str, state: str, usage=None) -> None:
        """結果を書く。done（受け付けられた）・refused（断られた。数えない）・unknown（受付不明。数える）。分かっている使用量は消さない。"""
        if state not in ("done", "refused", "unknown"):
            raise ValueError(state)
        given, made, total = token_counts(usage)
        with self._lock:
            found = self._db.execute(
                "UPDATE calls SET state = ?, input_tokens = COALESCE(?, input_tokens), output_tokens = COALESCE(?, output_tokens),"
                " total_tokens = COALESCE(?, total_tokens) WHERE ticket = ?", (state, given, made, total, ticket)).rowcount
        if not found:
            raise ValueError(self._missing(ticket))

    def _missing(self, ticket) -> str:
        return (f"この送信の予約（{ticket}）が台帳 {self.path or '（指定なし）'} にありません。送ったときと同じ --ledger を指定してください"
                "（台帳を失ったときは、控えか状態ファイルの ledger_ticket を消すと、使用量を記録せずに続けられます）")

    def note_fields(self, ticket: str) -> dict:
        """控えに残す予約の番号。台帳を使わない実行の予約は、次の実行からは見えないので残さない。"""
        return {"ledger_ticket": ticket} if self.path else {}

    def require(self, ticket: str | None) -> None:
        """前の実行の予約がこの台帳にあることを、通信の前に確かめる。"""
        if ticket is None:
            return
        with self._lock:
            found = self._db.execute("SELECT 1 FROM calls WHERE ticket = ?", (ticket,)).fetchone()
        if not found:
            raise ValueError(self._missing(ticket))


def add_budget_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("予算と台帳", "上限に達する送信は、送る前に止まる。--ledger が無ければこの実行の中だけで数える")
    group.add_argument("--ledger", type=Path, default=os.environ.get(LEDGER_ENV) or None,
                       help=f"累計の台帳（SQLite）。リポジトリの外か projects/ に置く（既定: 環境変数 {LEDGER_ENV}）")
    group.add_argument("--budget", default="default", help="台帳の中で累計を分ける名前（既定 default）")
    group.add_argument("--max-calls", type=int, help="送信回数の上限")
    group.add_argument("--max-tokens", type=int, help="トークン数の上限")
    group.add_argument("--max-cost", type=float, help="費用の上限（--prices の通貨。--prices が必要）")
    group.add_argument("--tokens-per-call", type=int, metavar="N",
                       help="1 回の送信のトークン数の最大の見込み（入力と出力の合計）。使用量の実績が無いモデルを、続けて送るときに要る")
    group.add_argument("--prices", type=Path, help="利用者の単価表 JSON（docs/external-api.md）")


def add_send_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--allow-send", action="store_true", help="外部の API への送信を明示的に許可する（無ければ送らずに止まる）")


def require_send(parser: argparse.ArgumentParser, args) -> None:
    """--allow-send も --dry-run も無ければ、何も読み書きせずに終了コード 2 で止まる。"""
    if not (args.allow_send or args.dry_run):
        parser.error("素材を外部の API へ送るので、--allow-send が必要です（送らずに確かめるなら --dry-run）。"
                     "mv handoff run・mv inspect から呼ぶときは、そちらに --allow-send を付ければ渡ります")


def budget_from_args(args) -> Budget:
    return Budget(args.ledger, name=args.budget, max_calls=args.max_calls, max_tokens=args.max_tokens,
                  max_cost=args.max_cost, tokens_per_call=args.tokens_per_call, prices=load_prices(args.prices) if args.prices else None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="外部 API の台帳の累計を表示する（送信しない）")
    add_budget_arguments(parser)
    args = parser.parse_args(argv)
    if args.ledger is None or not Path(args.ledger).is_file():
        parser.error("既存の台帳を --ledger で指定してください")
    print(json.dumps(budget_from_args(args).totals(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
