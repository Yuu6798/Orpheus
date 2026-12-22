"""起動の台帳。作る前に書くので、手元が落ちても「作ったかもしれないもの」が残る。鍵や素材の中身は書かない。"""

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from uuid import uuid4

from .agent import require
from .common import money, now_ms, plain

PREFIX = "orpheus-gpujob"
# creating: 作成の返事待ち（作られたか不明を含む） / active / stop_unconfirmed: 止めたと言えない / stopped / never_created
OPEN = ("creating", "active", "stop_unconfirmed")
DRIVER_ALIVE_MS = 90_000


def default_path():
    return Path(os.environ.get("GPU_JOB_LEDGER") or Path.home() / ".orpheus" / "gpu_jobs.sqlite3")


class Ledger:
    def __init__(self, path=None):
        self.path = plain(path or default_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.open() as db:
            db.execute("create table if not exists meta (name text primary key, value text)")
            db.execute("create table if not exists launches (tag text primary key, job_id text, job_dir text, provider text, "
                       "config text, state text, outcome text, instance text, key_id text, per_hour text, currency text, "
                       "created_ms integer, hard_stop_ms integer, ready_ms integer, stopped_ms integer, driver text, "
                       "driver_ms integer, stop_requested integer default 0)")
            db.execute("insert or ignore into meta values ('id', ?)", (uuid4().hex[:8],))
            self.id = db.execute("select value from meta where name = 'id'").fetchone()[0]

    @contextmanager
    def open(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def label(self, tag):
        """提供元に付ける名前。この台帳が作ったものだけを、あとで見分ける。"""
        return f"{PREFIX}-{self.id}-{tag}"

    def tag_of(self, name):
        """自分の台帳の札なら tag。別の台帳の札なら "" 。無関係なら None。"""
        if not isinstance(name, str) or not name.startswith(PREFIX + "-"):
            return None
        mine = f"{PREFIX}-{self.id}-"
        return name[len(mine):] if name.startswith(mine) else ""

    def begin(self, **row):
        row = {"state": "creating", "created_ms": now_ms(), "driver_ms": now_ms(), **row}
        row["config"] = json.dumps(row["config"], ensure_ascii=False, sort_keys=True)
        with self.open() as db:
            db.execute(f"insert into launches ({', '.join(row)}) values ({', '.join('?' * len(row))})", list(row.values()))

    def update(self, tag, **values):
        with self.open() as db:
            db.execute(f"update launches set {', '.join(f'{k} = ?' for k in values)} where tag = ?", [*values.values(), tag])

    def get(self, tag):
        with self.open() as db:
            row = db.execute("select * from launches where tag = ?", (tag,)).fetchone()
        require(row is not None, "この札の起動は台帳にありません")
        return unpack(row)

    def rows(self, job_id=None, states=None):
        with self.open() as db:
            rows = [unpack(r) for r in db.execute("select * from launches order by created_ms")]
        return [r for r in rows if (job_id is None or r["job_id"] == job_id) and (states is None or r["state"] in states)]

    def take(self, tag, driver, force=False):
        """1 つの起動を面倒見るのは 1 つの道具だけ。"""
        with self.open() as db:
            limit = now_ms() + 1 if force else now_ms() - DRIVER_ALIVE_MS
            done = db.execute("update launches set driver = ?, driver_ms = ? where tag = ? and "
                              "(driver is null or driver_ms < ?)", (driver, now_ms(), tag, limit))
            require(done.rowcount == 1, "ほかの道具がこの起動を見ています（落ちた直後なら 90 秒待つか --takeover）")

    def beat(self, tag, driver):
        """自分がまだ担当なら True。"""
        with self.open() as db:
            done = db.execute("update launches set driver_ms = ? where tag = ? and driver = ?", (now_ms(), tag, driver))
            return done.rowcount == 1

    def release(self, tag, driver):
        with self.open() as db:
            db.execute("update launches set driver = null where tag = ? and driver = ?", (tag, driver))

    def boot_seconds(self, provider):
        """これまでに実際にかかった、作成から使えるまでの秒の中央値。記録が無ければ None（推測で埋めない）。"""
        spans = [(r["ready_ms"] - r["created_ms"]) / 1000 for r in self.rows() if r["provider"] == provider and r["ready_ms"]]
        return round(median(spans), 1) if spans else None

    def spent(self, job_id):
        return sum((cost_of(r) for r in self.rows(job_id)), money(0, "費用"))


def unpack(row):
    row = dict(row)
    row["config"] = json.loads(row["config"])
    return row


def driver_alive(row):
    return bool(row["driver"]) and now_ms() - (row["driver_ms"] or 0) < DRIVER_ALIVE_MS


def cost_of(row):
    """単価 × 時間の推定。止めたと言えないものは、必ず止まるはずの時刻まで（過ぎていれば今まで）数える。"""
    if not row["per_hour"] or row["state"] == "never_created":
        return money(0, "費用")
    end = row["stopped_ms"] or max(now_ms(), row["hard_stop_ms"])
    return money(row["per_hour"], "単価") * max(0, end - row["created_ms"]) / 3_600_000
