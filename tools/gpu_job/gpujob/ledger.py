"""起動の台帳。作る前に書くので、手元が落ちても「作ったかもしれないもの」が残る。鍵や素材の中身は書かない。

runs は `run` / `recover` の 1 回（再試行をまとめた単位）、launches は提供元に作るもの 1 つ。停止の指示と担当は runs に置く。
空き待ち・再試行の待ち時間のように、止める相手がまだ無い間の指示も残すため。

launches の状態の移り変わり（矢印の右の条件は、確かめと書き込みを 1 つの処理で行う）:

    （無し）→ creating            前の起動が残っていない・指示が無い・担当が自分・上限に収まる（begin）
    creating → creating          作成の要求を送る直前（送り直しも毎回）。指示が無い・担当が自分なら posted_ms を書く（may_post）
    creating → active            作成の直後。同じ条件（adopt）。満たさなければ、作った側が番号を残して自分で止める
    never_created → stop_unconfirmed   無いと言ったあとで、作った側が番号を持ち帰った（adopt）か、一覧に現れた
    creating / stop_unconfirmed → never_created   要求を送っていないか、断られた。または、最後の要求から十分あとの一覧に無い
    creating / active → stop_unconfirmed   止める要求は出したが、まだ確かめていない
    開いている状態 → stopped      提供元の状態を読み直して確かめた
    stop_unconfirmed → closed_by_hand   人が提供元の画面で確かめたと言った。道具は確かめていない。一覧に出れば stop_unconfirmed に戻す
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from uuid import uuid4

from .agent import JobError, require
from .common import money, now_ms, plain

PREFIX = "orpheus-gpujob"
OPEN = ("creating", "active", "stop_unconfirmed")
DRIVER_ALIVE_MS = 90_000


class LedgerError(JobError):
    """台帳を読み書きできない。止める作業は、これに妨げられずに続ける。"""


class StopRequested(JobError):
    """停止の指示が出ているか、担当が替わっている。新しく作ってはいけない。"""

    def __init__(self, found, message=None):
        super().__init__(message or ("停止の指示を受けました" if found == "stopped" else "ほかの道具がこの束を引き取りました"))
        self.found = found


def default_path():
    return Path(os.environ.get("GPU_JOB_LEDGER") or Path.home() / ".orpheus" / "gpu_jobs.sqlite3")


class Ledger:
    def __init__(self, path=None):
        self.path = plain(path or default_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:  # 出来ている台帳は読むだけ。書けなくなった台帳でも、止める相手は読める
            self.id = self.read_id()
        except LedgerError:
            self.create()
            self.id = self.read_id()

    def read_id(self):
        with self.open() as db:
            db.execute("select 1 from runs limit 1")
            return db.execute("select value from meta where name = 'id'").fetchone()[0]

    def create(self):
        with self.open(write=True) as db:
            db.execute("create table if not exists meta (name text primary key, value text)")
            db.execute("create table if not exists runs (id text primary key, job_id text, driver_ms integer, "
                       "stop_requested integer default 0, closed integer default 0)")
            db.execute("create table if not exists launches (tag text primary key, run text, job_id text, job_dir text, provider text, "
                       "config text, state text, outcome text, instance text, key_id text, per_hour text, currency text, "
                       "created_ms integer, posted_ms integer, hard_stop_ms integer, ready_ms integer, stopped_ms integer, "
                       "out text)")
            db.execute("insert or ignore into meta values ('id', ?)", (uuid4().hex[:8],))

    @contextmanager
    def open(self, write=False):
        """write なら最初に書き込みの権利を取り、確かめてから書くまでに他の道具を割り込ませない。"""
        try:
            db = sqlite3.connect(self.path, timeout=20, isolation_level=None)
            try:
                db.row_factory = sqlite3.Row
                if write:
                    db.execute("begin immediate")
                yield db
                if write:
                    db.execute("commit")
            finally:
                db.close()  # commit していなければ取り消される
        except sqlite3.Error as exc:
            raise LedgerError(f"台帳を読み書きできません（{exc}）") from None

    def label(self, tag):
        """提供元に付ける名前。この台帳が作ったものだけを、あとで見分ける。"""
        return f"{PREFIX}-{self.id}-{tag}"

    def tag_of(self, name):
        """自分の台帳の札なら tag。別の台帳の札なら "" 。無関係なら None。"""
        if not isinstance(name, str) or not name.startswith(PREFIX + "-"):
            return None
        mine = f"{PREFIX}-{self.id}-"
        return name[len(mine):] if name.startswith(mine) else ""

    # ---- run: 担当と停止の指示 ----

    def open_run(self, job_id):
        """同じ束を 2 つの道具が同時に動かさない。返事の途絶えた道具の担当は、ここで終わらせる。"""
        with self.open(write=True) as db:
            left = open_launches(db, job_id)
            require(not left, f"この束の前の起動が残っています（{', '.join(left)}）。recover か reconcile で片付けてください")
            live = [r for r in db.execute("select * from runs where job_id = ? and closed = 0", (job_id,)) if alive(r)]
            require(not live, "この束は、ほかの道具が動かしています（落ちた直後なら 90 秒待ってください）")
            db.execute("update runs set closed = 1 where job_id = ? and closed = 0", (job_id,))
            return new_run(db, job_id)

    def take(self, tag, force=False):
        """落ちた道具の起動を引き取る。前の担当は、気づいた時点で手を引く。(新しい run, 停止の指示が残っていたか) を返す。"""
        with self.open(write=True) as db:
            row = one(db, tag)
            require(row["state"] in OPEN, f"この起動は終わっています（{row['state']}）")
            old = db.execute("select * from runs where id = ?", (row["run"],)).fetchone()
            require(old is None or force or not alive(old), "ほかの道具がこの起動を見ています（落ちた直後なら 90 秒待つか --takeover）")
            db.execute("update runs set closed = 1 where id = ?", (row["run"],))
            run = new_run(db, row["job_id"])
            db.execute("update launches set run = ? where tag = ?", (run, tag))
            return run, bool(old and old["stop_requested"])

    def beat(self, run):
        """自分がまだ担当なら True。"""
        with self.open(write=True) as db:
            return db.execute("update runs set driver_ms = ? where id = ? and closed = 0", (now_ms(), run)).rowcount == 1

    def close_run(self, run):
        with self.open(write=True) as db:
            db.execute("update runs set closed = 1 where id = ?", (run,))

    def orders(self, run):
        """続けてよいなら None。停止の指示なら "stopped"、担当が替わっていれば "taken_over"。"""
        with self.open() as db:
            return orders(db, run)

    def go_on(self, run):
        """待っている間に見る。続けてはいけなければ StopRequested。"""
        with self.open() as db:
            may_go(db, run)

    def request_stop(self, run):
        """これ以降、この run は何も作れない。取り消しは無い（やり直すなら新しい run）。"""
        with self.open(write=True) as db:
            db.execute("update runs set stop_requested = 1 where id = ?", (run,))

    def live_runs(self):
        """今も印を付けている run。印が古いだけでは、もう居ないとは言えない（PC が眠っていただけのことがある）。"""
        with self.open() as db:
            return {r["id"] for r in db.execute("select * from runs") if alive(r)}

    def open_runs(self):
        """閉じておらず、停止の指示も受けていない run。印が古くても、起きれば次を作るかもしれない。"""
        with self.open() as db:
            return {r["id"] for r in db.execute("select id from runs where closed = 0 and stop_requested = 0")}

    # ---- launches ----

    def begin(self, tag, run=None, budget=None, **row):
        """作る前の記入。前の起動・停止の指示・上限を、記入と同じ処理の中で確かめる。

        run の無い行は、台帳の記録を失ったものを書き直すとき。要求を送った時刻が分からないので、今とみなす。
        """
        now = now_ms()
        row = {"tag": tag, "run": run, "state": "creating", "created_ms": now, "posted_ms": now if run is None else None, **row}
        row["config"] = json.dumps(row["config"], ensure_ascii=False, sort_keys=True)
        with self.open(write=True) as db:
            if run is not None:
                may_go(db, run)
                left = open_launches(db, row["job_id"])
                require(not left, f"この束の前の起動が残っています（{', '.join(left)}）")
            if budget:
                budget(total(unpack(r) for r in db.execute("select * from launches where job_id = ?", (row["job_id"],))))
            db.execute(f"insert into launches ({', '.join(row)}) values ({', '.join('?' * len(row))})", list(row.values()))

    def may_post(self, tag, run, created_ms, posted_ms, hard_stop_ms):
        """作成の要求を 1 つ送る直前に、毎回通す。断るときは StopRequested で、その要求は送らない。"""
        with self.open(write=True) as db:
            may_go(db, run)
            done = db.execute("update launches set created_ms = ?, posted_ms = ?, hard_stop_ms = ? where tag = ? and run = ? and "
                              "state = 'creating'", (created_ms, posted_ms, hard_stop_ms, tag, run))
            if done.rowcount != 1:
                raise StopRequested("stopped", "ほかの道具がこの起動を終わらせました")

    def adopt(self, tag, run, instance, per_hour):
        """作れたものの番号を必ず残す。続けてよければ active にして True。False なら、作った側が自分で止める。"""
        with self.open(write=True) as db:
            row = one(db, tag)
            good = row["state"] == "creating" and row["run"] == run and orders(db, run) is None
            db.execute("update launches set instance = ?, per_hour = ?, state = ? where tag = ?",
                       (instance, per_hour, "active" if good else row["state"] if row["state"] == "stopped" else "stop_unconfirmed", tag))
            return good

    def update(self, tag, **values):
        with self.open(write=True) as db:
            db.execute(f"update launches set {', '.join(f'{k} = ?' for k in values)} where tag = ?", [*values.values(), tag])

    def stopping(self, tag, outcome, instance=None):
        """止め始めたことを残す。ほかの道具が止まったと確かめ終えていれば、そちらを変えない。"""
        with self.open(write=True) as db:
            db.execute("update launches set instance = coalesce(instance, ?), outcome = coalesce(outcome, ?) where tag = ?",
                       (instance, outcome, tag))
            db.execute("update launches set state = 'stop_unconfirmed' where tag = ? and (state in ('creating', 'active') or "
                       "(state = 'never_created' and instance is not null))", (tag,))

    def settle(self, tag, state, outcome, instance=None):
        """確かめ終えた。番号の付いたものを「作られていない」にはしない。残った状態を返す。"""
        with self.open(write=True) as db:
            row = one(db, tag)
            if state == "never_created" and row["instance"]:
                return row["state"]
            ended = (row["stopped_ms"] or now_ms()) if state == "stopped" else None
            db.execute("update launches set state = ?, outcome = coalesce(outcome, ?), instance = coalesce(instance, ?), "
                       "stopped_ms = ? where tag = ?", (state, outcome, instance, ended, tag))
            return state

    def close_by_hand(self, tag, stopped_ms):
        """道具では確かめられなかったものを、人の確認で閉じる。道具の確かめ（settle）とは別の状態にする。"""
        with self.open(write=True) as db:
            row = one(db, tag)
            old = db.execute("select * from runs where id = ?", (row["run"],)).fetchone()
            require(row["state"] == "stop_unconfirmed" and not (old and alive(old)), "まだ道具が確かめている途中か、状態が変わりました")
            db.execute("update runs set stop_requested = 1 where id = ?", (row["run"],))
            db.execute("update launches set state = 'closed_by_hand', stopped_ms = ? where tag = ?", (stopped_ms, tag))

    def get(self, tag):
        with self.open() as db:
            return unpack(one(db, tag))

    def rows(self, job_id=None, states=None, run=None):
        with self.open() as db:
            rows = [unpack(r) for r in db.execute("select * from launches order by created_ms, rowid")]
        return [r for r in rows if (job_id is None or r["job_id"] == job_id) and (states is None or r["state"] in states)
                and (run is None or r["run"] == run)]

    def boot_seconds(self, provider):
        """これまでに実際にかかった、作成から使えるまでの秒の中央値。記録が無ければ None（推測で埋めない）。"""
        spans = [(r["ready_ms"] - r["created_ms"]) / 1000 for r in self.rows() if r["provider"] == provider and r["ready_ms"]]
        return round(median(spans), 1) if spans else None

    def spent(self, job_id):
        return total(self.rows(job_id))


def new_run(db, job_id):
    run = uuid4().hex
    db.execute("insert into runs (id, job_id, driver_ms) values (?, ?, ?)", (run, job_id, now_ms()))
    return run


def open_launches(db, job_id):
    rows = db.execute("select tag, state from launches where job_id = ?", (job_id,))
    return [r["tag"] for r in rows if r["state"] in OPEN]


def orders(db, run):
    row = db.execute("select * from runs where id = ?", (run,)).fetchone()
    return "taken_over" if row is None or row["closed"] else "stopped" if row["stop_requested"] else None


def may_go(db, run):
    found = orders(db, run)
    if found:
        raise StopRequested(found)


def one(db, tag):
    row = db.execute("select * from launches where tag = ?", (tag,)).fetchone()
    require(row is not None, "この札の起動は台帳にありません")
    return row


def alive(run):
    return not run["closed"] and now_ms() - run["driver_ms"] < DRIVER_ALIVE_MS


def unpack(row):
    row = dict(row)
    row["config"] = json.loads(row["config"])
    return row


def total(rows):
    return sum((cost_of(r) for r in rows), money(0, "費用"))


def cost_of(row):
    """単価 × 時間の推定。止めたと言えないものは、必ず止まるはずの時刻まで（過ぎていれば今まで）数える。"""
    if not row["per_hour"] or row["state"] == "never_created":
        return money(0, "費用")
    end = row["stopped_ms"] or max(now_ms(), row["hard_stop_ms"])
    return money(row["per_hour"], "単価") * max(0, end - row["created_ms"]) / 3_600_000
