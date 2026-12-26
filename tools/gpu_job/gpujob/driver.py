"""1 つのジョブを、作る → 渡す → 見る → 受け取る → 止めて確かめる、まで通す。どの終わり方でも最後に止める。"""

import base64
import os
import re
import shutil
import threading
import time
import traceback
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

from .agent import LIVE, JobError, digest_of, encode, missing, move_all, read_json, require, run_key
from .common import StopUnconfirmed, TransportError, now_ms, say, secret_values
from .contract import RETRY_ON, STOP_WHEN
from .cost import STOP_MARGIN, check_budget, cost_of_rate, estimate, paid_seconds, show
from .ledger import OPEN, LedgerError, StopRequested, cost_of
from .providers import NotCreated, NotReady, build
from .receive import deliver, read_result
from .stopping import shut_down

RUN_VERSION = "gpu-job-run/0.1"
BATCH = 8


class Outcome(Exception):
    """1 回の起動の終わり方。hands_off は、ほかの道具が同じ実行先を引き取って動かしているので止めないとき。"""

    def __init__(self, state, *problems, hands_off=False):
        super().__init__(state)
        self.state, self.problems, self.hands_off = state, [str(p) for p in problems], hands_off


class Keeper(threading.Thread):
    """run の間（空き待ちや再試行の待ち時間も）、担当が生きている印を台帳に付け続ける。

    実行先がある間は、提供元の自動停止の期限も延ばす。手元が落ちれば、延びずに止まる。
    """

    def __init__(self, driver):
        super().__init__(daemon=True)
        self.driver, self.row, self.renewed = driver, None, 0.0
        self.done = threading.Event()

    def watch(self, row):
        """row の期限を延ばし始める。None なら延ばすのをやめる。"""
        self.renewed, self.row = time.monotonic(), row

    def run(self):
        driver, lease = self.driver, self.driver.contract["stop"]["lease_seconds"]
        while not self.done.wait(min(15.0, lease / 6)):
            try:
                if not driver.ledger.beat(driver.run_id):
                    return
                row = self.row
                if row and time.monotonic() - self.renewed >= lease / 3:
                    driver.provider.renew(row["instance"], min(row["hard_stop_ms"], now_ms() + lease * 1000))
                    self.renewed = time.monotonic()
            except Exception as exc:  # 延ばせなければ提供元が止める。安全な側なので続ける
                say(f"[見張り] 期限を延ばせません（{type(exc).__name__}）")


class Driver:
    def __init__(self, bundle, config, ledger, per_hour=None, relay=None, poll_seconds=5.0, accept_unsigned=False):
        self.bundle, self.contract, self.ledger = bundle, bundle.contract, ledger
        self.provider = build(config, per_hour)
        self.config, self.relay = self.provider.config, relay
        self.poll, self.accept_unsigned = poll_seconds, accept_unsigned
        self.run_id: Any = None
        self.row: Any = None  # 今の起動。台帳を読み書きできなくなっても止められるように、手元でも覚えておく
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

    def enter(self, run):
        """run の担当になる。leave するまで、生きている印を付け続ける。"""
        self.run_id, self.keeper = run, Keeper(self)
        self.keeper.start()

    def leave(self):
        self.keeper.done.set()
        try:
            self.ledger.close_run(self.run_id)
        except LedgerError as exc:  # 印が途絶えるので、90 秒で担当なしになる
            say(f"[台帳] {exc}")

    def run(self, out, confirm=None, allow_spend=False):
        self.bundle.check_payload()
        self.secrets()
        require(not os.path.lexists(out), "出力先が既にあります")
        self.approve(self.plan(), confirm, allow_spend)
        self.enter(self.ledger.open_run(self.bundle.id))  # 前の起動が残っていれば、ここで断る
        return self.guard(lambda: self.tries(out))

    def guard(self, work):
        """始めたあとの失敗を「始める前に断った」にしない。止めたかどうかが残らない終わり方は StopUnconfirmed にする。"""
        try:
            return self.summary(work())
        except (Exception, KeyboardInterrupt) as exc:
            if self.row is None:
                raise
            raise StopUnconfirmed(f"後片付けの途中で終わりました（{type(exc).__name__}: {exc}）。{self.ledger.label(self.row['tag'])} が"
                                  "残っているおそれがあります。reconcile で確かめてください") from exc
        finally:
            self.leave()

    def tries(self, out):
        attempts, retry = [], self.contract["retry"]
        while True:
            try:
                attempts.append(self.attempt(out))
            except (JobError, OSError, KeyboardInterrupt) as exc:  # 次の起動を記入する前に断られた
                if not attempts:
                    raise
                attempts[-1]["problems"].append(f"再試行しません: {exc or '中断しました'}")
                return attempts
            last = attempts[-1]
            if last["state"] not in retry["on"] or not last["stopped"] or not last["ledger_written"] or len(attempts) >= retry["max_attempts"]:
                return attempts
            if last["creation_unanswered"]:  # 後から出てくれば 2 台になる。人が見て run し直すのを待つ
                last["problems"].append("再試行しません: 作成の要求の返事が無く、今の一覧に無いことしか確かめられていません")
                return attempts
            say(f"[再試行] {retry['wait_seconds']} 秒待って {len(attempts) + 1} 回目を始めます")  # 前の起動が止まったことは確認済み
            try:
                self.pause(retry["wait_seconds"])
            except (JobError, KeyboardInterrupt) as exc:
                last["problems"].append(f"再試行しません: {exc or '中断しました'}")
                return attempts

    def pause(self, seconds):
        """待っている間も、停止の指示と担当の交代を見る。"""
        limit = time.monotonic() + seconds
        while (left := limit - time.monotonic()) > 0:
            time.sleep(min(left, 1.0))
            self.ledger.go_on(self.run_id)

    def summary(self, attempts):
        last = attempts[-1]
        try:
            spent = show(self.ledger.spent(self.bundle.id))
        except LedgerError:
            spent = None
        return {"schema_version": RUN_VERSION, "job_id": self.bundle.id, "provider": self.provider.name, "state": last["state"],
                "stopped": last["stopped"], "ledger_written": all(a["ledger_written"] for a in attempts), "attempts": attempts,
                "currency": self.contract["currency"], "cost_estimate": spent,
                "cost_basis": "単価 × 時間の推定。請求額は提供元の画面で確かめてください" if self.provider.paid else "課金の扱いなし"}

    def attempt(self, out):
        """1 回分。台帳に記入できるまでは例外、記入したあとは、どう終わっても止めてから報告を返す。"""
        tag, rate = uuid4().hex[:16], self.quote["per_hour"]
        folder = self.folder(tag)
        row = {"tag": tag, "job_id": self.bundle.id, "job_dir": str(self.bundle.folder), "provider": self.provider.name,
               "config": self.config, "key_id": self.provider.key_id, "currency": self.contract["currency"],
               "per_hour": None if rate is None else str(rate), "created_ms": now_ms(),
               "hard_stop_ms": now_ms() + paid_seconds(self.contract) * 1000, "out": os.path.abspath(out)}
        self.ledger.begin(run=self.run_id, budget=self.within_budget, **row)
        self.row = {**row, "state": "creating", "instance": None, "posted_ms": None, "outcome": None, "ready_ms": None, "stopped_ms": None}
        self.provider.known_key = self.provider.key_id
        say(f"[起動] {tag}")
        return self.finish(tag, lambda: self.launch(tag, folder, out))

    def within_budget(self, spent):
        if self.provider.paid:
            check_budget(self.contract, self.quote["per_hour"], spent)

    def finish(self, tag, work):
        """work の終わり方を 1 つの形にそろえ、必ず止める。"""
        try:
            outcome = work()
        except Outcome as exc:
            outcome = exc
        except KeyboardInterrupt:
            outcome = Outcome("interrupted", "手元で中断しました")
        except StopRequested as exc:
            outcome = Outcome(exc.found, exc)
        except NotCreated as exc:
            outcome = Outcome("not_created", exc)
        except (JobError, OSError) as exc:
            outcome = Outcome("start_failed", exc)
        except Exception as exc:
            say(traceback.format_exc())
            outcome = Outcome("failed", f"道具の中で予期しない失敗がありました（{type(exc).__name__}: {exc}）")
        except BaseException:
            self.close(tag, Outcome("failed", "道具が途中で終わりました"))
            raise
        return self.close(tag, outcome)

    def folder(self, tag):
        path = self.bundle.folder / "runs" / tag
        path.mkdir(parents=True, exist_ok=True)
        return path

    def launch(self, tag, folder, out):
        made = self.create(tag)
        rate = None if made["per_hour"] is None else str(made["per_hour"])
        self.row.update(instance=made["id"], per_hour=rate)
        if not self.ledger.adopt(tag, self.run_id, made["id"], rate):  # 作っている間に、続けてはいけなくなった
            self.ledger.go_on(self.run_id)
            raise StopRequested("stopped", "ほかの道具がこの起動を終わらせました")
        self.row["state"] = "active"
        if made.get("problem"):
            return Outcome("cost_limit", made["problem"])
        return self.drive(tag, folder, out)

    def create(self, tag):
        """空きを queue_seconds まで待つ。機械が無い間は課金されないので、時計は作る直前に合わせ直す。

        row の posted_ms は「返事の分からない作成の要求があるか」。確かに断られたら None に戻す。
        """
        limit = time.monotonic() + self.contract["limits"]["queue_seconds"]
        lease = self.contract["stop"]["lease_seconds"] * 1000

        def before_post(unsure=False):
            now = now_ms()
            if not unsure:
                self.row["posted_ms"] = None  # 前の要求は全部、確かに断られている
            # 送り直しのとき、前の要求でもう出来ているかもしれないので、課金の始まりは動かさない
            times = {"created_ms": self.row["created_ms"] if unsure else now, "posted_ms": now, "hard_stop_ms": hard}
            self.ledger.may_post(tag, self.run_id, **times)
            self.row.update(times)

        self.provider.before_post = before_post
        while True:
            start = now_ms()
            hard = start + (paid_seconds(self.contract) - STOP_MARGIN) * 1000
            try:
                before_post()
                return self.provider.create(tag, self.ledger.label(tag), self.contract, self.quote, min(hard, start + lease))
            except NotReady as exc:
                self.row["posted_ms"] = None
                self.ledger.update(tag, posted_ms=None)
                pause = self.provider.capacity_wait
                if time.monotonic() + pause > limit:
                    raise NotCreated(f"{exc}（queue_seconds まで待ちました）") from None
                say(f"[空き待ち] {exc}")
            except NotCreated:
                self.row["posted_ms"] = None
                raise
            except BaseException:
                self.lost_reply(tag)
                raise
            self.pause(pause)

    def lost_reply(self, tag):
        """返事を失ったと分かった時点に、「最後の要求」の時刻を合わせ直す。要求はこの瞬間まで飛んでいたかもしれない。"""
        if self.row["posted_ms"] is None:
            return
        self.row["posted_ms"] = now_ms()
        try:
            self.ledger.update(tag, posted_ms=self.row["posted_ms"])
        except LedgerError as exc:
            say(f"[台帳] {exc}")

    # ---- 1 回の起動 ----

    def drive(self, tag, folder, out, resumed=False):
        """作られた実行先で最後まで進める。復旧のときも同じ道を通り、済んだ段は飛ばす。"""
        self.tag, self.run_dir, self.link = tag, folder, None
        phase = "start_failed"
        try:
            self.spent_before = self.ledger.spent(self.bundle.id) - cost_of(self.row)
            self.keeper.watch(self.row)
            limits = self.contract["limits"]
            setup = limits["setup_seconds"] - (now_ms() - self.row["created_ms"]) / 1000
            setup = time.monotonic() + (max(setup, 60) if resumed else setup)
            self.steady(lambda: self.ready(setup), setup, "起動")
            if not self.row["ready_ms"]:
                self.ledger.update(tag, ready_ms=now_ms())
            if self.steady(lambda: self.link.call("poll", timeout=min(60, self.remaining(setup))), setup, "確認")["state"] == "new":
                phase = "transfer_failed"
                self.upload(setup)
                phase = "start_failed"
                self.start(setup)
            phase = "lost"
            last = self.monitor()
            if last["state"] != "completed":
                return Outcome(last["state"], *last.get("problems", []))
            phase = "transfer_failed"
            self.collect(out, time.monotonic() + limits["collect_seconds"], last.get("signed", True))
            return Outcome("completed")
        except Outcome as outcome:
            return outcome
        except (JobError, OSError) as exc:
            return Outcome(phase, exc)

    def check(self):
        """待つたびに見る、続けてよいかの条件。"""
        found, row = self.ledger.orders(self.run_id), self.row
        if found == "taken_over":
            raise Outcome(found, "別の道具がこの起動を引き取りました", hands_off=True)
        if found:
            raise Outcome(found, "停止の指示を受けました")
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
            self.connect()
        except (TransportError, NotReady):
            pass

    def connect(self):
        self.link = self.provider.connect(self.row["instance"], self.run_dir)
        self.link.check = self.check

    def ready(self, limit):
        """つないで道具と一覧を置く。段の間ごとに、停止の指示と期限を見る。"""
        def left(most):
            self.check()
            require(time.monotonic() < limit, "起動が時間内に終わりません")
            return min(most, self.remaining(limit))

        if not self.link:
            self.connect()
        self.link.prepare(self.bundle, self.tag, left)

    @staticmethod
    def remaining(limit):
        return max(5.0, limit - time.monotonic())

    def secrets(self):
        return secret_values(self.contract["secret_env"])

    def remote_move(self, command, leg, limit):
        """実行先に物置きとやり取りさせる。長くかかるので、返事を待つ間も停止の指示を見る。

        指示が来たら待つのをやめる。実行先の側は、このあとの停止の指示か期限で自分から転送をやめる。
        """
        left, link, got = self.remaining(limit), self.link, []

        def work():
            try:
                got.append((link.call(command, {"leg": leg, "secrets": self.secrets()}, left, limit=round(left, 1)), None))
            except Exception as exc:
                got.append((None, exc))

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        while thread.is_alive():
            thread.join(1)
            if thread.is_alive():
                self.check()
        reply, error = got[0]
        if error:
            raise error
        return reply

    def upload(self, limit):
        """実行先が持っていない断片だけを送る。途中で切れても、届いた断片は送り直さない。"""
        rows, total = self.bundle.doc["parts"], self.bundle.doc["bytes"]
        if self.relay and "input" in self.relay.pairs:
            up, down = self.relay.pair("input", self.bundle, self.tag, len(rows))
            say(f"[転送] 入力 {total} バイトを物置きへ")
            move_all(up, rows, self.bundle.parts, None, True, sent=self.run_dir / "input-sent.json",
                     limit=limit, check=self.check)
            self.steady(lambda: self.remote_move("fetch", down, limit), limit, "物置きからの受け取り")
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
            self.steady(lambda batch=batch: self.link.send(self.bundle.parts, batch, "incoming", self.remaining(limit)), limit, "転送")
        self.steady(lambda: self.link.call("unpack", expect=self.bundle.digest, timeout=self.remaining(limit)), limit, "展開")

    def start(self, limit):
        key = self.bundle.key and run_key(self.bundle.key, self.tag).hex()
        config = {"tag": self.tag, "secrets": self.secrets(), "key": key, "container": self.provider.container,
                  "check_gpu": bool(self.contract["gpu"]) and self.provider.check_gpu, "image_used": self.provider.image_used,
                  **self.provider.extra}
        self.steady(lambda: self.link.call("start", config, min(120, self.remaining(limit)), expect=self.bundle.digest,
                                           lease=self.contract["stop"]["lease_seconds"]), limit, "開始")
        say("[実行] 命令を始めました")

    def monitor(self):
        """ログと進み具合を流しながら待つ。つながらない間も、見張りの期限までは待つ。"""
        lease = self.contract["stop"]["lease_seconds"]
        log = self.run_dir / "log.txt"
        offset, shown = log.stat().st_size if log.exists() else 0, None
        waiting = time.monotonic()
        while True:
            got = self.steady(lambda offset=offset: self.link.call("poll", offset=offset, lease=lease), time.monotonic() + lease, "接続")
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

    def collect(self, out, limit, has_signature):
        """一覧 → 断片 → 照合の順に受け取る。途中で切れても、済んだ断片は取り直さない。

        署名が実行先に無ければ取りに行かず、受け取ってよいかは read_result が決める（あるのに合わないものは、いつも断る）。
        """
        folder = self.run_dir / "result"
        incoming, ready = folder / "incoming", folder / "parts"
        incoming.mkdir(parents=True, exist_ok=True)
        names = ["result.json", *(["result.sig"] if self.bundle.key and has_signature else [])]
        self.steady(lambda: self.link.fetch("out", names, folder, self.remaining(limit)), limit, "結果の一覧")
        result, signed = read_result(self.bundle, folder, self.tag, self.accept_unsigned)
        if self.bundle.key and not signed:
            say("[回収] 署名のない結果です。書き換えられていないことは確かめられません")
        rows = result["parts"]
        if self.relay and "output" in self.relay.pairs:
            up, down = self.relay.pair("output", self.bundle, self.tag, len(rows))
            self.steady(lambda: self.remote_move("push", up, limit), limit, "物置きへの送り出し")
            move_all(down, rows, incoming, ready, False, limit=limit, check=self.check)
        stuck = 0
        while True:
            left = missing(rows, incoming, ready)
            say(f"[回収] 残り {len(left)} / {len(rows)} 断片")
            if not left:
                break
            batch = left[:BATCH]
            self.steady(lambda batch=batch: self.link.fetch("out/parts", batch, incoming, self.remaining(limit)), limit, "回収")
            stuck = stuck + 1 if len(missing(rows, incoming, ready)) == len(left) else 0
            require(stuck < 5, "回収した断片の sha256 が合いません")
        try:
            deliver(self.bundle, result, signed, ready, out, self.run_dir / "log.txt", self.provider.name)
        except JobError as exc:
            raise Outcome("output_invalid", exc) from None
        shutil.rmtree(ready, ignore_errors=True)  # 出力先と同じ中身なので残さない

    # ---- 終わり ----

    def close(self, tag, outcome):
        """必ず通る終わり。止めて、状態を読み直して、台帳に書く。どの段が壊れても次の段へ進む。"""
        self.keeper.watch(None)
        stopped, faults, problems, unanswered = False, [], outcome.problems, False
        for again in (True, False):
            if outcome.hands_off:
                break
            try:
                ended = shut_down(self.provider, self.ledger, tag, outcome.state, self.contract["stop"]["verify_seconds"], self.poll, self.row)
                stopped, faults = True, ended["faults"]
                unanswered = ended["state"] == "never_created" and self.row["posted_ms"] is not None and self.provider.settle > 0
                self.row.update(state=ended["state"], instance=ended["instance"], stopped_ms=now_ms())
                break
            except StopUnconfirmed as exc:
                problems.append(str(exc))
                break
            except KeyboardInterrupt:
                if not again:
                    problems.append("止まったことを確かめる前に中断しました。課金が続いているおそれがあります。reconcile で確かめてください")
            except Exception as exc:
                problems.append(f"止まったことを確かめられません（{type(exc).__name__}: {exc}）。reconcile で確かめてください")
                break
        if not stopped:
            self.row["state"] = "stop_unconfirmed"
        if outcome.state in RETRY_ON:  # 止められたために失敗したように見えることがある
            try:
                self.ledger.go_on(self.run_id)
            except StopRequested as exc:
                outcome.state = exc.found
                problems.append(str(exc))
            except LedgerError as exc:
                faults.append(str(exc))
        if stopped and outcome.state == "completed" and self.row["instance"]:
            try:
                self.provider.cleanup(self.row["instance"], tag)
            except Exception as exc:
                say(f"[片付け] 作業場所を消せません（{type(exc).__name__}）")
        return self.report(tag, outcome.state, problems, stopped, faults, unanswered)

    def report(self, tag, state, problems, stopped, faults, unanswered):
        try:
            row = self.row if faults else self.ledger.get(tag)
        except LedgerError as exc:
            row = self.row
            faults.append(str(exc))
        problems += [f"台帳に残せませんでした（{f}）。直してから reconcile を実行してください" for f in dict.fromkeys(faults)]
        end = row["stopped_ms"] or now_ms()
        folder = self.bundle.folder / "runs" / tag
        result = {"tag": tag, "state": state, "stopped": stopped, "ledger_written": not faults, "creation_unanswered": unanswered, "problems": problems,
                  "instance": row["instance"], "per_hour": row["per_hour"],
                  "seconds": 0 if row["state"] == "never_created" else round((end - row["created_ms"]) / 1000, 1),
                  "cost_estimate": show(cost_of(row)), "log": str(folder / "log.txt")}
        try:
            (self.folder(tag) / "run.json").write_bytes(encode(result))
        except OSError as exc:
            problems.append(f"run.json を書けません（{type(exc).__name__}）")
        return result


def receipt_of(out):
    """出力先に受け取った起動の札。無ければ None。"""
    return read_json(Path(out) / "receipt.json", {}).get("tag") if out else None


def recover(bundle, ledger, tag, out, takeover=False, **options):
    """手元が落ちたあとの続き。実行先が残っていれば、済んだ段を飛ばして最後まで進める。"""
    row = ledger.get(tag)
    require(row["job_id"] == bundle.id, "この束の起動ではありません")
    require(row["state"] in OPEN, f"この起動は終わっています（{row['state']}）")
    # 受け取った直後、止める前に落ちた場合。あとは止めるだけでよい
    received = receipt_of(out) == tag
    require(received or not os.path.lexists(out), "出力先が既にあります")
    driver = Driver(bundle, row["config"], ledger, **options)
    driver.provider.known_key = row["key_id"]
    run, ordered = ledger.take(tag, takeover)
    driver.row = ledger.get(tag)
    driver.enter(run)

    def work():
        row = driver.row
        if received:
            return Outcome("completed")
        if row["outcome"] == "completed" or receipt_of(row["out"]) == tag:  # 回収まで済んでいる。残っているのは止めることだけ
            there = f"{row['out']} にあります" if receipt_of(row["out"]) == tag else f"{row['out']} に作りましたが、今はありません"
            return Outcome("output_elsewhere", f"この起動の出力は回収済みで、{there}。今回の --out には作っていません")
        if ordered:
            return Outcome("stopped", "前の道具に停止の指示が出ていたので、続けずに止めました")
        if row["instance"] is None or row["state"] == "stop_unconfirmed":
            return Outcome(row["outcome"] or "lost", "作成の途中か停止の途中で切れていたので、続けずに止めました")
        if driver.provider.machine:
            try:
                if driver.provider.state(row["instance"]) in ("stopped", "gone"):
                    return Outcome("lost", "実行先は既に止まっていました")
            except TransportError as exc:
                say(f"[復旧] 状態を読めません（{exc}）")
        ledger.update(tag, out=os.path.abspath(out))
        return driver.drive(tag, driver.folder(tag), out, resumed=True)

    return driver.guard(lambda: [driver.finish(tag, work)])
