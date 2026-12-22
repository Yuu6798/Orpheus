"""手元の側で共通に使う、パス・JSON・時刻・表示の部品。"""

import json
import os
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .agent import JobError, is_link, require

DOC_LIMIT = 1024 * 1024
MANIFEST_LIMIT = 256 * 1024 * 1024
TEXT_LIMIT = 4096


class TransportError(JobError):
    """相手に届かない・返事が無い。相手の状態は分からない。"""


class StopUnconfirmed(JobError):
    """止めたことを読み直して確かめられない。課金が続いているおそれがある。"""


def now_ms():
    return time.time_ns() // 1_000_000


def stamp(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def moment(word):
    """2026-12-23T10:00:00Z の形の時刻をミリ秒にする。"""
    try:
        return int(datetime.strptime(word, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()) * 1000
    except ValueError:
        raise JobError("時刻は 2026-12-23T10:00:00Z の形（UTC）で指定してください") from None


def plain(path):
    """リンクと共有フォルダーを通らない、手元の絶対パス。"""
    path = Path(os.path.abspath(path))
    require(not str(path).startswith(("//", "\\\\")), "手元のパスを指定してください")
    for one in (path, *path.parents):
        try:
            require(not is_link(os.lstat(one)), f"リンクを含むパスは使えません: {one.name!r}")
        except FileNotFoundError:
            continue
    return path


def parse(data, name="JSON"):
    def unique(pairs):
        require(len(pairs) == len(dict(pairs)), f"{name}に重複したキーがあります")
        return dict(pairs)

    def bad_number(_):
        raise JobError(f"{name}に有限でない数があります")

    try:
        doc = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique, parse_constant=bad_number)
    except (ValueError, RecursionError) as exc:
        raise JobError(f"{name}を読めません（{type(exc).__name__}）") from None
    require(isinstance(doc, dict), f"{name}はオブジェクトで指定してください")
    return doc


def document(path, limit=DOC_LIMIT):
    path = plain(path)
    require(path.is_file(), f"ファイルがありません: {path.name!r}")
    require(path.stat().st_size <= limit, f"{path.name!r} が大きすぎます")
    return parse(path.read_bytes(), path.name)


def fields(doc, where, required, optional=()):
    require(isinstance(doc, dict), f"{where} はオブジェクトで指定してください")
    missing, extra = set(required) - set(doc), set(doc) - set(required) - set(optional)
    require(not missing, f"{where} に足りない項目: {', '.join(sorted(missing))}")
    require(not extra, f"{where} に知らない項目: {', '.join(sorted(map(str, extra)))}")


def whole(value, where, low, high):
    require(type(value) is int and low <= value <= high, f"{where} は {low}〜{high} の整数で指定してください")
    return value


def text(value, where, limit=TEXT_LIMIT):
    require(isinstance(value, str) and 0 < len(value) <= limit and "\0" not in value, f"{where} は 1〜{limit} 文字の文字列です")
    return value


def money(value, where):
    """金額は二進の小数で足し引きしない。"""
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        amount = None
    require(type(value) in (int, float, str) and amount is not None and amount.is_finite() and 0 <= amount < 1_000_000,
            f"{where} は 0 以上の数で指定してください")
    return amount


def secret_values(names):
    """環境変数の名前から値を読む。無い名前は名前だけを知らせる。"""
    lost = [n for n in names if not os.environ.get(n)]
    require(not lost, f"環境変数がありません: {', '.join(lost)}")
    short = [n for n in names if len(os.environ[n]) < 8]
    require(not short, f"8 文字未満の値はログから安全に消せません: {', '.join(short)}")
    return {n: os.environ[n] for n in names}


def say(message):
    """途中経過は標準エラーへ。標準出力は最後の JSON だけにする。端末が閉じて書けなくても、止める作業は続ける。"""
    try:
        print(message, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass
