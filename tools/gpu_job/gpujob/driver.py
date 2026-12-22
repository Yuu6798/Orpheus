"""1 つのジョブを、作る → 渡す → 見る → 受け取る → 止めて確かめる、まで通す。どの終わり方でも最後に止める。"""

import base64
import os
import re
import shutil
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from .agent import LIVE, JobError, digest_of, encode, missing, move_all, read_json, require, run_key
from .common import StopUnconfirmed, TransportError, now_ms, say, secret_values
from .contract import STOP_WHEN
from .cost import STOP_MARGIN, check_budget, cost_of_rate, estimate, paid_seconds, show
from .ledger import OPEN, cost_of
from .providers import NotCreated, NotReady, build
from .receive import deliver, read_result
from .stopping import shut_down

RUN_VERSION = "gpu-job-run/0.1"
BATCH = 8


class Outcome(Exception):
    """1 回の起動の終わり方。"""

    def __init__(self, state, *problems):
        super().__init__(state)
        self.state, self.problems = state, [str(p) for p in problems]


class Keeper(threading.Thread):
    """手元が動いている間だけ、提供元の自動停止の期限を延ばす。手元が落ちれば、延びずに止まる。"""

    def __init__(self, driver, row):
        super().__init__(daemon=True)
        self.driver, self.row = driver, row
        self.done = threading.Event()
        self.owner = True

    def run(self):
        driver, lease = self.driver, self.driver.contract["stop"]["lease_seconds"]
        renewed = time.monotonic()
        while not self.done.wait(min(15.0, lease / 6)):
            try:
                self.owner = driver.ledger.beat(self.row["tag"], driver.name)
                if not self.owner:
                    return
                if time.monotonic() - renewed >= lease / 3:
                    driver.provider.renew(self.row["instance"], min(self.row["hard_stop_ms"], now_ms() + lease * 1000))
                    renewed = time.monotonic()
            except Exception as exc:  # 延ばせなければ提供元が止める。安全な側なので続ける
                say(f"[見張り] 期限を延ばせません（{type(exc).__name__}）")


class Driver:
    def __init__(self, bundle, config, ledger, per_hour=None, relay=None, poll_seconds=5.0, accept_unsigned=False):
        self.bundle, self.contract, self.ledger = bundle, bundle.contract, ledger
        self.provider = build(config, per_hour)
        self.config, self.relay = self.provider.config, relay
        self.poll, self.accept_unsigned = poll_seconds, accept_unsigned
        self.name = f"{os.getpid()}-{uuid4().hex[:8]}"
        self.keeper: Any = None
        self.link: Any = None

    # ---- 計画 ----

    def plan(self, mbps=None):
        """作る前に見せる計画。digest が、利用者が確かめた内容と実行の内容を結び付ける。"""
        self.quote = self.provider.quote(self.contract)
        spec, spent = self.contract, self.ledger.spent(self.bundle.id)
        cost = estimate(self.bundle, self.quote, spent, self.ledger.boot_seconds(self.provider.name), mbps)
        fixed = {"job": self.bundle.digest, "provider": self.config, "relay": self.relay and self.relay.doc,
                 "per_hour": cost["per_hour"], "gpu": [[r["type"], r["per_hour"]] for r in self.quote["gpu"]]}
        return {"provider": self.provider.name, "paid": self.provider.paid, "job_id": self.bundle.id, "signed": self.bundle.signed,
                "name": spec["name"], "command": spec["command"], "image": spec["image"], "gpu": spec["gpu"],
                "gpu_candidates": self.quote["gpu"], "files": len(self.bundle.doc["files"]), "outputs": spec["outputs"],
                "limits": spec["limits"], "retry": spec["retry"], "stop": spec["stop"], "always_stop_when": STOP_WHEN,
                "secret_env": spec["secret_env"], "estimate": cost, "digest": digest_of(encode(fixed))}

    def approve(self, plan, confirm, allow_spend):
        if self.provider.paid:
            require(allow_spend, "課金のある起動です。plan の estimate を確かめてから --allow-spend を付けてください")
            check_budget(self.contract, self.quote["per_hour"], self.ledger.spent(self.bundle.id))
        if self.provider.name != "local":
            require(confirm == plan["digest"], "--confirm が今の計画の digest と違います（単価や内容が変わったら確かめ直してください）")

    # ---- 起動の繰り返し ----

    def run(self, out, confirm=None, allow_spend=False):
        self.bundle.check_payload()
        self.secrets()
        require(not os.path.lexists(out), "出力先が既にあります")
        left = self.ledger.rows(self.bundle.id, states=OPEN)
        require(not left, f"この束の前の起動が残っています（{', '.join(r['tag'] for r in left)}）。recover か reconcile で片付けてください")
        self.approve(self.plan(), confirm, allow_spend)
        attempts, retry = [], self.contract["retry"]
        for number in range(1, retry["max_attempts"] + 1):
            if number > 1:  # 前の起動が止まったことは確認済み
                say(f"[再試行] {retry['wait_seconds']} 秒待って {number} 回目を始めます")
                try:
                    time.sleep(retry["wait_seconds"])
                    if self.provider.paid:
                        check_budget(self.contract, self.quote["per_hour"], self.ledger.spent(self.bundle.id))
                except (JobError, KeyboardInterrupt) as exc:
                    attempts[-1]["problems"].append(f"再試行しません: {exc or '中断しました'}")
                    break
            attempts.append(self.attempt(out))
            last = attempts[-1]
            if last["state"] == "completed" or not last["stopped"] or last["state"] not in retry["on"]:
                break
        return self.summary(attempts)

    def summary(self, attempts):
        last = attempts[-1]
        return {"schema_version": RUN_VERSION, "job_id": self.bundle.id, "provider": self.provider.name, "state": last["state"],
                "stopped": last["stopped"], "attempts": attempts, "currency": self.contract["currency"],
                "cost_estimate": show(self.ledger.spent(self.bundle.id)),
                "cost_basis": "単価 × 時間の推定。請求額は提供元の画面で確かめてください" if self.provider.paid else "課金の扱いなし"}

    def attempt(self, out):
        tag = uuid4().hex[:16]
        folder = self.folder(tag)
        rate = self.quote["per_hour"]
        self.ledger.begin(tag=tag, job_id=self.bundle.id, job_dir=str(self.bundle.folder), provider=self.provider.name,
                          config=self.config, key_id=self.provider.key_id, currency=self.contract["currency"],
                          per_hour=None if rate is None else str(rate), driver=self.name,
                          hard_stop_ms=now_ms() + paid_seconds(self.contract) * 1000)
        self.provider.known_key = self.provider.key_id
        say(f"[起動] {tag}")
        try:
            made = self.create(tag)
        except NotCreated as exc:
            self.ledger.update(tag, state="never_created", outcome="not_created", driver=None)
            return self.report(tag, "not_created", [str(exc)], True)
        except (JobError, KeyboardInterrupt) as exc:
            say("[起動] 作成の返事を確かめられません。名前で探して、あれば止めます")
            state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "start_failed"
            return self.close(tag, Outcome(state, exc or "手元で中断しました"))
        self.ledger.update(tag, instance=made["id"], state="active",
                           per_hour=None if made["per_hour"] is None else str(made["per_hour"]))
        if made.get("problem"):
            return self.close(tag, Outcome("cost_limit", made["problem"]))
        return self.close(tag, self.drive(tag, folder, out))

    def folder(self, tag):
        path = self.bundle.folder / "runs" / tag
        path.mkdir(parents=True, exist_ok=True)
        return path

    def create(self, tag):
        """空きを queue_seconds まで待つ。機械が無い間は課金されないので、時計は作る直前に合わせ直す。"""
        limit = time.monotonic() + self.contract["limits"]["queue_seconds"]
        lease = self.contract["stop"]["lease_seconds"] * 1000
        while True:
            start = now_ms()
            hard = start + (paid_seconds(self.contract) - STOP_MARGIN) * 1000
            self.ledger.update(tag, created_ms=start, driver_ms=start, hard_stop_ms=hard)
            try:
                return self.provider.create(tag, self.ledger.label(tag), self.contract, self.quote, min(hard, start + lease))
            except NotReady as exc:
                pause = self.provider.capacity_wait
                if time.monotonic() + pause > limit:
                    raise NotCreated(f"{exc}（queue_seconds まで待ちました）") from None
                say(f"[空き待ち] {exc}")
                try:
                    time.sleep(pause)
                except KeyboardInterrupt:
                    raise NotCreated("空きを待っている間に中断しました") from None

    # ---- 1 回の起動 ----

    def drive(self, tag, folder, out, resumed=False):
        """作られた実行先で最後まで進める。復旧のときも同じ道を通り、済んだ段は飛ばす。"""
        self.row = self.ledger.get(tag)
        self.tag, self.run_dir, self.link = tag, folder, None
        self.spent_before = self.ledger.spent(self.bundle.id) - cost_of(self.row)
        self.keeper = Keeper(self, self.row)
        self.keeper.start()
        phase = "start_failed"
        try:
            limits = self.contract["limits"]
            setup = limits["setup_seconds"] - (now_ms() - self.row["created_ms"]) / 1000
            setup = time.monotonic() + (max(setup, 60) if resumed else setup)
            self.steady(self.ready, setup, "起動")
            if not self.row["ready_ms"]:
                self.ledger.update(tag, ready_ms=now_ms())
            if self.steady(lambda: self.link.call("poll"), setup, "確認")["state"] == "new":
                phase = "transfer_failed"
                self.upload(setup)
                phase = "start_failed"
                self.start(setup)
            phase = "lost"
            last = self.monitor()
            if last["state"] != "completed":
                return Outcome(last["state"], *last.get("problems", []))
            phase = "transfer_failed"
            self.collect(out, time.monotonic() + limits["collect_seconds"])
            return Outcome("completed")
        except Outcome as outcome:
            return outcome
        except KeyboardInterrupt:
            return Outcome("interrupted", "手元で中断しました")
        except (JobError, OSError) as exc:
            return Outcome(phase, exc)
        except BaseException:
            self.close(tag, Outcome("failed", "道具の中で予期しない失敗がありました"))
            raise

    def check(self):
        """待つたびに見る、続けてよいかの条件。"""
        if not self.keeper.owner:
            raise Outcome("taken_over", "別の道具がこの起動を引き取りました")
        row = self.ledger.get(self.tag)
        if row["stop_requested"]:
            raise Outcome("stopped", "停止の指示を受けました")
        if self.provider.paid:
            if now_ms() >= row["hard_stop_ms"]:
                raise Outcome("timed_out", "全体の時間の上限に達しました")
            cap = self.contract["limits"]["max_cost"]
            if self.spent_before + cost_of_rate(row["per_hour"], now_ms() - row["created_ms"]) >= Decimal(cap):
                raise Outcome("cost_limit", f"推定の費用が上限 {cap} {row['currency']} に達しました")

    def steady(self, step, limit, what):
        """通信断だけを、期限まで間を空けてやり直す。機械が消えていたら待たない。"""
        pause, error = min(1.0, self.poll), None
        while True:
            self.check()
            if time.monotonic() >= limit:
                raise JobError(f"{what}が時間内に終わりません{f'（{error}）' if error else ''}")
            try:
                return step()
            except (TransportError, NotReady) as exc:
                if str(exc) != str(error):
                    say(f"[{what}] {exc}")
                error = exc
            if self.provider.machine and isinstance(error, TransportError):
                self.reconnect()
            time.sleep(min(pause, max(0.0, limit - time.monotonic())))
            pause = min(pause * 2, max(self.poll, 30.0))

    def reconnect(self):
        try:
            if self.provider.state(self.row["instance"]) in ("stopped", "gone"):
                raise Outcome("lost", "実行先の機械が止まっていました")
            self.link = self.provider.connect(self.row["instance"], self.run_dir)
        except (TransportError, NotReady):
            pass

    def ready(self):
        self.link = self.link or self.provider.connect(self.row["instance"], self.run_dir)
        self.link.prepare(self.bundle, self.tag)

    @staticmethod
    def remaining(limit):
        return max(5.0, limit - time.monotonic())

    def secrets(self):
        return secret_values(self.contract["secret_env"])

    def upload(self, limit):
        """実行先が持っていない断片だけを送る。途中で切れても、届いた断片は送り直さない。"""
        rows, total = self.bundle.doc["parts"], self.bundle.doc["bytes"]
        if self.relay and "input" in self.relay.pairs:
            up, down = self.relay.pair("input", self.bundle, self.tag, len(rows))
            say(f"[転送] 入力 {total} バイトを物置きへ")
            move_all(up, rows, self.bundle.parts, None, True, sent=self.run_dir / "input-sent.json")
            self.steady(lambda: self.link.call("fetch", {"leg": down, "secrets": self.secrets()}, self.remaining(limit)),
                        limit, "物置きからの受け取り")
        shown = None
        while True:
            left = self.steady(lambda: self.link.call("have", expect=self.bundle.digest, timeout=self.remaining(limit)),
                               limit, "転送")["missing"]
            if len(left) != shown:
                say(f"[転送] 入力 {total} バイト: 残り {len(left)} / {len(rows)} 断片")
                shown = len(left)
            if not left:
                break
            batch = left[:BATCH]
            self.steady(lambda: self.link.send(self.bundle.parts, batch, "incoming", self.remaining(limit)), limit, "転送")
        self.steady(lambda: self.link.call("unpack", expect=self.bundle.digest, timeout=self.remaining(limit)), limit, "展開")

    def start(self, limit):
        key = self.bundle.key and run_key(self.bundle.key, self.tag).hex()
        config = {"tag": self.tag, "secrets": self.secrets(), "key": key, "container": self.provider.container,
                  "check_gpu": bool(self.contract["gpu"]) and self.provider.check_gpu, "image_used": self.provider.image_used,
                  **self.provider.extra}
        self.steady(lambda: self.link.call("start", config, 120, expect=self.bundle.digest,
                                           lease=self.contract["stop"]["lease_seconds"]), limit, "開始")
        say("[実行] 命令を始めました")

    def monitor(self):
        """ログと進み具合を流しながら待つ。つながらない間も、見張りの期限までは待つ。"""
        lease = self.contract["stop"]["lease_seconds"]
        log = self.run_dir / "log.txt"
        offset, shown = log.stat().st_size if log.exists() else 0, None
        waiting = time.monotonic()
        while True:
            got = self.steady(lambda: self.link.call("poll", offset=offset, lease=lease), time.monotonic() + lease, "接続")
            data = base64.b64decode(got["log"])
            if data:
                with open(log, "ab") as stream:
                    stream.write(data)
                offset += len(data)
                # 端末を操る文字は表示しない（記録には残る）
                say(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", data.decode("utf-8", "replace")).rstrip("\n"))
            if got["progress"] and got["progress"] != shown:
                shown = got["progress"]
                say(f"[進み具合] {shown.get('done')} / {shown.get('total')}（{got['elapsed']} 秒）")
            if data and offset < got["log_bytes"]:
                continue
            state = got["state"]
            if state == "supervisor_lost" or (state == "new" and time.monotonic() - waiting > 60):
                raise Outcome("lost", "実行先の見張り役が応答しません")
            if state not in LIVE and state != "new":
                say(f"[実行] {state}（{got['elapsed']} 秒）")
                return got
            time.sleep(self.poll)

    def collect(self, out, limit):
        """一覧 → 断片 → 照合の順に受け取る。途中で切れても、済んだ断片は取り直さない。"""
        folder = self.run_dir / "result"
        incoming, ready = folder / "incoming", folder / "parts"
        incoming.mkdir(parents=True, exist_ok=True)
        names = ["result.json", *(["result.sig"] if self.bundle.key else [])]
        self.steady(lambda: self.link.fetch("out", names, folder, self.remaining(limit)), limit, "結果の一覧")
        result, signed = read_result(self.bundle, folder, self.tag, self.accept_unsigned)
        rows = result["parts"]
        if self.relay and "output" in self.relay.pairs:
            up, down = self.relay.pair("output", self.bundle, self.tag, len(rows))
            self.steady(lambda: self.link.call("push", {"leg": up, "secrets": self.secrets()}, self.remaining(limit)),
                        limit, "物置きへの送り出し")
            move_all(down, rows, incoming, ready, False)
        stuck = 0
        while True:
            left = missing(rows, incoming, ready)
            say(f"[回収] 残り {len(left)} / {len(rows)} 断片")
            if not left:
                break
            batch = left[:BATCH]
            self.steady(lambda: self.link.fetch("out/parts", batch, incoming, self.remaining(limit)), limit, "回収")
            stuck = stuck + 1 if len(missing(rows, incoming, ready)) == len(left) else 0
            require(stuck < 5, "回収した断片の sha256 が合いません")
        try:
            deliver(self.bundle, result, signed, ready, out, self.run_dir / "log.txt", self.provider.name)
        except JobError as exc:
            raise Outcome("output_invalid", exc) from None
        shutil.rmtree(ready, ignore_errors=True)  # 出力先と同じ中身なので残さない

    # ---- 終わり ----

    def close(self, tag, outcome):
        """必ず通る終わり。止めて、状態を読み直して、台帳に書く。"""
        stopped = False
        try:
            if outcome.state != "taken_over":
                shut_down(self.provider, self.ledger, tag, outcome.state, self.contract["stop"]["verify_seconds"], self.poll)
                stopped = True
        except StopUnconfirmed as exc:
            outcome.problems.append(str(exc))
        finally:
            if self.keeper:
                self.keeper.done.set()
        row = self.ledger.get(tag)
        if stopped and outcome.state == "completed" and row["instance"]:
            self.provider.cleanup(row["instance"], tag)
        return self.report(tag, outcome.state, outcome.problems, stopped)

    def report(self, tag, state, problems, stopped):
        row = self.ledger.get(tag)
        end = row["stopped_ms"] or now_ms()
        seconds = 0 if row["state"] == "never_created" else round((end - row["created_ms"]) / 1000, 1)
        result = {"tag": tag, "state": state, "stopped": stopped, "problems": problems, "instance": row["instance"],
                  "per_hour": row["per_hour"], "seconds": seconds, "cost_estimate": show(cost_of(row)),
                  "log": str(self.folder(tag) / "log.txt")}
        (self.folder(tag) / "run.json").write_bytes(encode(result))
        return result


def recover(bundle, ledger, tag, out, takeover=False, **options):
    """手元が落ちたあとの続き。実行先が残っていれば、済んだ段を飛ばして最後まで進める。"""
    row = ledger.get(tag)
    require(row["job_id"] == bundle.id, "この束の起動ではありません")
    require(row["state"] in OPEN, f"この起動は終わっています（{row['state']}）")
    # 受け取った直後、止める前に落ちた場合。あとは止めるだけでよい
    received = read_json(Path(out) / "receipt.json", {}).get("tag") == tag
    require(received or not os.path.lexists(out), "出力先が既にあります")
    driver = Driver(bundle, row["config"], ledger, **options)
    driver.provider.known_key = row["key_id"]
    ledger.take(tag, driver.name, takeover)
    if received:
        return driver.summary([driver.close(tag, Outcome("completed"))])
    if row["instance"] is None or row["state"] == "stop_unconfirmed":
        note = "作成の途中か停止の途中で切れていたので、続けずに止めました"
        return driver.summary([driver.close(tag, Outcome(row["outcome"] or "lost", note))])
    if driver.provider.machine:
        try:
            if driver.provider.state(row["instance"]) in ("stopped", "gone"):
                return driver.summary([driver.close(tag, Outcome("lost", "実行先は既に止まっていました"))])
        except TransportError as exc:
            say(f"[復旧] 状態を読めません（{exc}）")
    return driver.summary([driver.close(tag, driver.drive(tag, driver.folder(tag), out, resumed=True))])
