"""止める指示・同時の起動・台帳の故障が重なっても、有料のものを残さず、残したかもしれないときはそう言うこと。

RunPod と ssh は手元の代役（test_gpu_job_run.py と同じもの）で、外へはつながない。
"""
# ruff: noqa: F811

import json
import os
import stat
import sys
import threading
import time

import pytest
from test_gpu_job_run import (  # noqa: F401
    KEY,
    Bundle,
    Driver,
    JobError,
    StopUnconfirmed,
    TransportError,
    case,
    cli,
    cloud,
    host,
    inline,
    links,
    now_ms,
    paid,
    quick,
    recover,
    runpod_module,
    stamp,
    stopping,
)


def until(ready, seconds=30):
    limit = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < limit
        time.sleep(0.02)


class Behind:
    """run を別のスレッドで動かし、終わりの要約か例外を持ち帰る。"""

    def __init__(self, work):
        self.summary = self.error = None
        self.thread = threading.Thread(target=self.go, args=(work,))
        self.thread.start()

    def go(self, work):
        try:
            self.summary = work()
        except Exception as exc:
            self.error = exc

    def result(self):
        self.thread.join(60)
        assert not self.thread.is_alive() and self.error is None, self.error
        return self.summary


def halt(case, how):
    """別の端末からの停止。stop と、ほかの道具が見ているものまで含める reconcile。"""
    if how == "stop":
        done = stopping.stop(case.ledger, case.ledger.rows()[0]["tag"], 0.05)
        assert done["stopped"]
        return
    seen = stopping.reconcile(case.ledger, include_active=True)
    done = stopping.reconcile(case.ledger, apply=True, confirm=seen["digest"], include_active=True, poll=0.05)
    assert not done["unconfirmed"]


@pytest.fixture
def slow_queue(monkeypatch):
    monkeypatch.setattr(runpod_module.RunPodProvider, "capacity_wait", 2.0)


# ---- 停止の指示と、次を作る判断 ----

@pytest.mark.parametrize("how", ["stop", "reconcile"])
@pytest.mark.parametrize("word,on", [(" poll", "lost"), (" have", "transfer_failed"), ("agent.py", "start_failed")])
def test_a_stop_during_a_call_is_not_followed_by_a_retry(case, cloud, host, monkeypatch, how, word, on):
    """やり取りの最中に止められると、機械が消えたようにも見える。それを「失われた」と取り違えて作り直さない。"""
    inside, stopped = threading.Event(), threading.Event()

    def execute(link, argv, stdin=b"", timeout=60, cwd=None):
        if word in " ".join(argv) and not inside.is_set() and (on != "lost" or list((host / "jobs").glob("*/work/outputs/child.pid"))):
            inside.set()
            assert stopped.wait(30)
        return inline(argv[1:], stdin, cwd)

    monkeypatch.setattr(links.SshLink, "execute", execute)
    job = paid(case, "hang", retry={"max_attempts": 2, "on": ["lost", "start_failed", "transfer_failed"], "wait_seconds": 0},
               limits={"run_seconds": 5, "setup_seconds": 20})
    run = Behind(lambda: case.run(job, cloud.config))
    assert inside.wait(30)
    halt(case, how)
    assert not cloud.running()
    stopped.set()
    summary = run.result()
    assert len(cloud.pods) == 1 and not cloud.running()
    assert summary["state"] == "stopped" and summary["stopped"] and cli.finished(summary)[1] == 1


@pytest.mark.parametrize("how", ["stop", "reconcile"])
def test_a_stop_during_the_retry_wait_is_kept(case, cloud, how):
    job = paid(case, "fail", retry={"max_attempts": 2, "on": ["failed"], "wait_seconds": 2})
    run = Behind(lambda: case.run(job, cloud.config))
    until(lambda: case.ledger.rows() and case.ledger.rows()[0]["state"] == "stopped")
    if how == "reconcile":
        assert stopping.reconcile(case.ledger)["waiting_runs"] == 1  # 止める相手が無くても、次を作る道具がいることは見える
    halt(case, how)
    summary = run.result()
    assert len(cloud.pods) == 1 and "停止の指示" in summary["attempts"][-1]["problems"][-1]


@pytest.mark.parametrize("how", ["stop", "reconcile"])
def test_a_stop_during_the_queue_reaches_the_creator(case, cloud, slow_queue, how):
    cloud.full = 2
    run = Behind(lambda: case.run(paid(case, limits={"queue_seconds": 30}), cloud.config))
    until(lambda: cloud.full == 0)
    halt(case, how)
    summary = run.result()
    assert not cloud.pods and summary["state"] == "stopped" and summary["stopped"]
    assert case.ledger.rows()[0]["state"] == "never_created" and summary["cost_estimate"] == "0.0000"


@pytest.mark.parametrize("how", ["stop", "reconcile"])
def test_a_stop_while_the_create_request_is_in_flight(case, cloud, how):
    """要求が飛んでいる間は、作ったかどうかを送った側しか知らない。送った側が、できたものを自分で止める。"""
    sent, answer = threading.Event(), cloud.create

    def create(body, key):
        sent.set()
        time.sleep(1.0)
        return answer(body, key)

    cloud.create, cloud.lock = create, threading.RLock()
    run = Behind(lambda: case.run(paid(case, "hang"), cloud.config))
    assert sent.wait(30)
    halt(case, how)
    summary = run.result()
    assert len(cloud.pods) == 1 and not cloud.running()
    assert summary["state"] == "stopped" and summary["stopped"] and case.ledger.rows()[0]["state"] == "stopped"


def test_a_takeover_during_the_queue_prevents_the_creation(case, cloud, slow_queue):
    cloud.full = 2
    job = paid(case, "hang", limits={"queue_seconds": 30})
    run = Behind(lambda: case.run(job, cloud.config))
    until(lambda: cloud.full == 0)
    case.out = case.folder / "second"
    recover(job, case.ledger, case.ledger.rows()[0]["tag"], case.out, takeover=True, poll_seconds=0.05)
    run.result()
    assert not cloud.pods


def test_a_pod_made_after_the_driver_lost_its_claim_is_stopped_by_its_maker(case, cloud):
    """手元の PC が眠っている間に別の端末が片付けた、の形。起きた側の要求で後からできたものも残さない。"""
    job = paid(case, "hang")
    driver = case.driver(job, cloud.config)
    confirm, create = driver.plan()["digest"], cloud.create

    def late(body, key):  # 要求が届いてから、返事が戻るまでの間
        case.ledger.update(case.ledger.rows()[0]["tag"], state="never_created")
        return create(body, key)

    cloud.create = late
    summary = driver.run(case.out, confirm, True)
    assert len(cloud.pods) == 1 and not cloud.running() and summary["stopped"]
    row = case.ledger.rows()[0]
    assert row["state"] == "stopped" and row["instance"] == "pod001" and float(summary["cost_estimate"]) >= 0


@pytest.mark.parametrize("how", ["stop", "reconcile"])
def test_a_stop_right_after_the_pc_woke_up_is_kept(case, cloud, how):
    """眠っていた PC では、run は動いているのに印だけが古い。古いことを「もう居ない」の証拠にしない。"""
    job = paid(case, "fail", retry={"max_attempts": 2, "on": ["failed"], "wait_seconds": 3}, stop={"lease_seconds": 900})
    run = Behind(lambda: case.run(job, cloud.config))
    until(lambda: case.ledger.rows() and case.ledger.rows()[0]["state"] == "stopped")
    with case.ledger.open(write=True) as db:
        db.execute("update runs set driver_ms = driver_ms - 600000")
    halt(case, how)
    assert stopping.reconcile(case.ledger)["waiting_runs"] == 0  # 指示を受けた run は、もう次を作らない
    assert "停止の指示" in run.result()["attempts"][-1]["problems"][-1] and len(cloud.pods) == 1


def lossy(driver, cloud, monkeypatch, settle, sends=4, held=0.0, late=None):
    """作成の要求の返事を sends 回失う。late 秒あとに、最後の要求だけがサーバーで通る。"""
    monkeypatch.setattr(runpod_module.RunPodProvider, "settle", settle)
    api, sent = driver.provider.api, []
    api.wait, once = 0.01, api.once

    def slow(method, path, body, headers):
        if (method, path) != ("POST", "/pods") or len(sent) >= sends:
            return once(method, path, body, headers)
        sent.append(time.monotonic())
        time.sleep(held)
        if late is not None and len(sent) == sends:
            threading.Timer(late, lambda: cloud.create(body, headers["Idempotency-Key"])).start()
        raise TransportError("timeout")

    api.once = slow
    return sent


@pytest.mark.parametrize("verify", [1, 4])
def test_the_clock_starts_at_the_last_send(case, cloud, monkeypatch, verify):
    """送り直しが長引いても、「最後の要求から」を最初の要求から数えない。"""
    driver = case.driver(paid(case, stop={"verify_seconds": verify}), cloud.config)
    confirm = driver.plan()["digest"]
    lossy(driver, cloud, monkeypatch, 3.0, held=1.0, late=2.0)
    summary = driver.run(case.out, confirm, True)
    # 遅い機械では、短い確かめ（1 秒）の間にも見つかる。見つけて止めたときだけ「確かめた」と言えばよい
    found = case.ledger.rows()[0]["instance"]
    assert summary["stopped"] is (found is not None) and (found is not None or verify == 1)
    time.sleep(2.5)
    assert not (summary["stopped"] and cloud.running())


def test_an_unanswered_creation_is_not_retried(case, cloud, monkeypatch):
    """一覧に無いことは、作られないことの証明ではない。人が見ていない自動の再試行では、次を作らない。"""
    job = paid(case, "hang", stop={"verify_seconds": 1}, retry={"max_attempts": 2, "on": ["start_failed"], "wait_seconds": 0})
    driver = case.driver(job, cloud.config)
    confirm = driver.plan()["digest"]
    sent = lossy(driver, cloud, monkeypatch, 0.5)
    summary = driver.run(case.out, confirm, True)
    assert len(sent) == 4 and len(summary["attempts"]) == 1 and not cloud.pods
    assert case.ledger.rows()[0]["state"] == "never_created" and "再試行しません" in summary["attempts"][0]["problems"][-1]


def test_a_stop_between_two_sends_cancels_the_next_one(case, cloud, monkeypatch):
    driver = case.driver(paid(case, stop={"verify_seconds": 3}), cloud.config)
    confirm = driver.plan()["digest"]
    sent = lossy(driver, cloud, monkeypatch, 2.0, sends=1, late=0.8)
    driver.provider.api.wait = 1.5
    run = Behind(lambda: driver.run(case.out, confirm, True))
    until(lambda: sent)
    halt(case, "stop")
    summary = run.result()
    assert summary["state"] == "stopped" and summary["stopped"]
    assert len(cloud.pods) == 1 and not cloud.running()  # 送ってしまった 1 つは探して止め、2 つ目は送らない
    assert sum(q == ("POST", "/v2/pods") for q in cloud.requests) == 0


def test_every_pod_with_the_label_is_stopped(case, cloud):
    """要求が重なったときの Idempotency-Key の扱いは文書に無い。同じ札が 2 つできていても残さない。"""
    tag = abandoned(case, cloud)
    cloud.create(cloud.pods["pod001"]["body"], "another")
    assert len(cloud.running()) == 2
    stopping.stop(case.ledger, tag, 0.05)
    assert not cloud.running()


# ---- 同時の起動 ----

def test_two_runs_of_one_job_make_one_launch(case, cloud, monkeypatch):
    from gpujob.driver import Outcome
    job = paid(case, limits={"max_cost": 0.05})  # 最悪 0.0417 なので、1 回分しか入らない
    both, drivers = threading.Barrier(2), [case.driver(job, cloud.config) for _ in range(2)]
    digest, approve = [d.plan()["digest"] for d in drivers][0], Driver.approve

    def together(self, *args):
        approve(self, *args)
        both.wait(10)

    monkeypatch.setattr(Driver, "approve", together)
    monkeypatch.setattr(Driver, "drive", lambda self, *args, **more: (time.sleep(0.5), Outcome("failed"))[1])
    runs = [Behind(lambda d=d, i=i: d.run(case.folder / f"out{i}", digest, True)) for i, d in enumerate(drivers)]
    for run in runs:
        run.thread.join(30)
    refused = [run.error for run in runs if run.error]
    assert len(cloud.pods) == 1 and len(case.ledger.rows(job.id)) == 1
    assert len(refused) == 1 and isinstance(refused[0], JobError)


def test_the_entry_itself_checks_the_order_the_owner_and_the_cap(case):
    """確かめと記入の間に、ほかの道具が割り込めない。"""
    ledger = case.ledger
    entry = {"job_id": "j", "job_dir": "", "provider": "local", "config": {}, "hard_stop_ms": now_ms() + 3_600_000, "per_hour": "1"}
    run = ledger.open_run("j")
    with pytest.raises(JobError, match="動かしています"):
        ledger.open_run("j")

    def cap(spent):
        if spent > 0.5:
            raise JobError("上限")

    ledger.begin("a", run, cap, **entry)
    with pytest.raises(JobError, match="残っています"):
        ledger.begin("b", run, cap, **entry)
    ledger.settle("a", "stopped", "failed", "x")
    ledger.update("a", stopped_ms=now_ms() + 3_600_000)  # 1 時間動いた
    with pytest.raises(JobError, match="上限"):
        ledger.begin("b", run, cap, **entry)
    ledger.request_stop(run)
    with pytest.raises(JobError, match="停止の指示"):
        ledger.begin("b", run, None, **entry)
    ledger.close_run(run)
    with pytest.raises(JobError, match="引き取りました"):
        ledger.begin("b", run, None, **entry)
    assert [r["tag"] for r in ledger.rows()] == ["a"]


def test_a_driver_that_slept_does_not_go_on_beside_a_new_one(case, cloud, monkeypatch):
    """PC が眠って印が途絶えた間に、同じ束を別の端末が始めた。起きた側は 2 台目を作らない。"""
    job = paid(case, "fail", retry={"max_attempts": 2, "on": ["failed"], "wait_seconds": 2})
    run = Behind(lambda: case.run(job, cloud.config))
    until(lambda: case.ledger.rows() and case.ledger.rows()[0]["state"] == "stopped")
    monkeypatch.setattr("gpujob.ledger.DRIVER_ALIVE_MS", -1)
    case.ledger.open_run(job.id)
    assert "引き取りました" in run.result()["attempts"][-1]["problems"][-1] and len(cloud.pods) == 1


# ---- 台帳やファイルの故障 ----

@pytest.fixture
def frozen(case):
    """台帳に書けなくする。戻すのは試験のあと。"""
    yield lambda: os.chmod(case.ledger.path, stat.S_IREAD)
    os.chmod(case.ledger.path, stat.S_IWRITE | stat.S_IREAD)


def test_a_broken_ledger_does_not_keep_the_pod_alive(case, cloud, frozen):
    driver = case.driver(paid(case, "hang", retry={"max_attempts": 2, "on": ["lost"], "wait_seconds": 0}), cloud.config)
    confirm = driver.plan()["digest"]

    def full():
        frozen()
        raise OSError(28, "No space left on device")

    driver.monitor = full
    summary = driver.run(case.out, confirm, True)
    assert len(cloud.pods) == 1 and not cloud.running()  # 先に止めた
    assert cli.finished(summary)[1] == 3 and "台帳" in " ".join(summary["attempts"][-1]["problems"])


def test_a_closed_terminal_does_not_keep_the_pod_alive(case, cloud, monkeypatch):
    """端末が閉じると、途中経過の 1 行を書くだけで失敗する。それで停止の手前に落ちてはいけない。"""
    driver = case.driver(paid(case, "hang"), cloud.config)
    confirm = driver.plan()["digest"]

    class Closed:
        def write(self, _):
            raise BrokenPipeError(32, "Broken pipe")

        flush = write

    def closed():
        monkeypatch.setattr(sys, "stderr", Closed())
        raise KeyboardInterrupt

    driver.monitor = closed
    summary = driver.run(case.out, confirm, True)
    assert not cloud.running() and summary["stopped"] and summary["state"] == "interrupted"


def test_a_ledger_that_breaks_during_the_creation(case, cloud, frozen):
    driver = case.driver(paid(case, "hang"), cloud.config)
    confirm, create = driver.plan()["digest"], driver.provider.create

    def creating(*args):
        made = create(*args)
        frozen()  # 作れたのに、番号を書けない
        return made

    driver.provider.create = creating
    summary = driver.run(case.out, confirm, True)
    assert not cloud.running() and cli.finished(summary)[1] == 3 and summary["attempts"][0]["instance"] == "pod001"


def test_stop_works_with_a_ledger_that_cannot_be_written(case, cloud, frozen, capsys):
    tag = abandoned(case, cloud)
    assert cloud.running()
    frozen()
    assert cli.main(["--ledger", str(case.ledger.path), "stop", tag]) == 3
    assert not cloud.running() and "台帳" in capsys.readouterr().err


def test_reconcile_stops_with_a_ledger_that_cannot_be_written(case, cloud, frozen):
    tag = abandoned(case, cloud)
    seen = stopping.reconcile(case.ledger)
    frozen()
    done = stopping.reconcile(case.ledger, apply=True, confirm=seen["digest"], poll=0.05)
    assert not cloud.running() and [r["tag"] for r in done["unconfirmed"]] == [tag]


def test_a_stop_that_cannot_reach_the_provider_is_not_a_refusal(case, cloud, monkeypatch, capsys):
    tag = abandoned(case, cloud)
    monkeypatch.delenv("RUNPOD_API_KEY")
    assert cli.main(["--ledger", str(case.ledger.path), "stop", tag]) == 3
    said = capsys.readouterr()
    assert json.loads(said.out)["stopped"] is False and "止められません" in said.err
    assert cli.main(["--ledger", str(case.ledger.path), "stop", "f" * 16]) == 2  # 札の書き間違い


def test_interrupting_the_check_twice_is_reported_as_unconfirmed(case, cloud, monkeypatch):
    driver = case.driver(paid(case, "hang"), cloud.config)
    confirm = driver.plan()["digest"]
    interrupt = lambda *_: (_ for _ in ()).throw(KeyboardInterrupt)  # noqa: E731
    driver.monitor, driver.provider.state = interrupt, interrupt
    summary = driver.run(case.out, confirm, True)
    assert summary["state"] == "interrupted" and not summary["stopped"] and cli.finished(summary)[1] == 3
    assert case.ledger.rows()[0]["state"] == "stop_unconfirmed"


@pytest.mark.parametrize("ignored,code", [(False, 1), (True, 3)])
def test_a_file_error_after_the_launch_is_not_called_a_refusal(case, cloud, monkeypatch, capsys, ignored, code):
    """終了コード 2 は「始める前に断った」。課金のあとで記録のファイルが書けなくても 2 にはせず、要約を出す。"""
    job = paid(case, "hang", stop={"verify_seconds": 1})
    config = case.folder / "provider.json"
    config.write_text(json.dumps(cloud.config), encoding="utf-8")
    cloud.ignore_delete = ignored

    def monitor(self):
        (self.run_dir / "run.json").mkdir()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Driver, "monitor", monitor)
    confirm = case.driver(job, cloud.config).plan()["digest"]
    args = ["--ledger", case.ledger.path, "run", job.folder, "--provider", config, "--out", case.out, "--allow-spend",
            "--confirm", confirm, "--poll-seconds", 0.05]
    assert cli.main([str(a) for a in args]) == code
    summary = json.loads(capsys.readouterr().out)
    assert summary["stopped"] is not ignored and any("run.json" in p for p in summary["attempts"][0]["problems"])


def test_an_unexpected_failure_after_the_launch_still_stops_and_reports(case, cloud):
    driver = case.driver(paid(case, "hang"), cloud.config)
    confirm = driver.plan()["digest"]
    driver.monitor = lambda: {}["bug"]
    summary = driver.run(case.out, confirm, True)
    assert not cloud.running() and summary["state"] == "failed" and "KeyError" in summary["attempts"][0]["problems"][0]


# ---- 「作られていない」と言う条件 ----

def abandoned(case, cloud, tag="a" * 16):
    """作った直後、番号を台帳に書く前に道具が落ちた。"""
    job = paid(case)
    driver = case.driver(job, cloud.config)
    driver.plan()
    case.ledger.begin(tag=tag, job_id=job.id, job_dir="", provider="runpod", config=driver.config, key_id=driver.provider.key_id,
                      per_hour="0.5", currency="USD", hard_stop_ms=now_ms() + 600_000)
    driver.provider.create(tag, case.ledger.label(tag), job.contract, driver.quote, now_ms() + 600_000)
    return tag


def test_another_accounts_empty_list_proves_nothing(case, cloud, monkeypatch):
    tag, answer = abandoned(case, cloud), cloud.answer

    def two_accounts(method, path, query, body, headers):
        if headers.get("Authorization") == "Bearer other-account-key":
            return (200, {"pods": [], "pagination": {"hasNextPage": False}}, {}) if path == "/v2/pods" else cloud.problem(404, "none")
        return answer(method, path, query, body, headers)

    cloud.answer = two_accounts
    monkeypatch.setenv("RUNPOD_API_KEY", "other-account-key")
    with pytest.raises(StopUnconfirmed, match="鍵が違う"):
        stopping.stop(case.ledger, tag, 0.05)
    row = case.ledger.get(tag)
    assert row["state"] == "stop_unconfirmed" and case.ledger.spent(row["job_id"]) > 0
    monkeypatch.setenv("RUNPOD_API_KEY", KEY)
    assert stopping.stop(case.ledger, tag, 0.05)["state"] == "stopped" and not cloud.running()


@pytest.mark.parametrize("appears", [True, False])
def test_a_slow_creation_is_waited_for(case, cloud, monkeypatch, appears):
    """返事を待たずに中断した要求は、しばらく後に通ることがある。"""
    monkeypatch.setattr(runpod_module.RunPodProvider, "settle", 2.0, raising=False)
    job = paid(case, stop={"verify_seconds": 3})
    driver = case.driver(job, cloud.config)
    confirm = driver.plan()["digest"]

    def create(tag, label, contract, quote, until_ms):
        body = driver.provider.body(label, contract, quote["gpu"][0]["type"], until_ms)
        if appears:
            threading.Timer(1.0, lambda: cloud.create(body, "late")).start()
        raise KeyboardInterrupt

    driver.provider.create = create
    summary = driver.run(case.out, confirm, True)
    time.sleep(1.2)
    assert summary["state"] == "interrupted" and summary["stopped"] and not cloud.running()
    assert case.ledger.rows()[0]["state"] == ("stopped" if appears else "never_created")


def test_too_short_a_check_does_not_claim_that_nothing_was_made(case, cloud):
    job = paid(case, stop={"verify_seconds": 1})
    driver = case.driver(job, cloud.config)
    confirm = driver.plan()["digest"]
    driver.provider.create = lambda *_: (_ for _ in ()).throw(KeyboardInterrupt)
    summary = driver.run(case.out, confirm, True)
    assert not summary["stopped"] and case.ledger.rows()[0]["state"] == "stop_unconfirmed" and cli.finished(summary)[1] == 3
    assert summary["cost_estimate"] != "0.0000"


def test_a_lost_key_can_be_settled_only_by_a_person(case, cloud, monkeypatch, capsys):
    """鍵を替えたあとに消えた Pod は、道具では確かめられない。人が画面で見て、札を名指しして閉じる。"""
    def call(*args):
        code = cli.main(["--ledger", str(case.ledger.path), *args])
        return code, json.loads(capsys.readouterr().out or "null")

    tag = abandoned(case, cloud)
    assert call("close-by-hand", tag)[0] == 2  # まず道具で止めてみる
    case.ledger.update(tag, instance="pod001", state="active")
    cloud.end("pod001")
    monkeypatch.setattr("gpu_job_fakes.KEY", "rotated-key-000")
    monkeypatch.setenv("RUNPOD_API_KEY", "rotated-key-000")
    monkeypatch.setattr(stopping, "VERIFY", 0.3)
    code, said = call("stop", tag)
    assert code == 3 and "close-by-hand" in said["reason"]
    driver = case.driver(Bundle(case.folder / "job"), cloud.config)
    with pytest.raises(JobError, match="残っています"):
        driver.run(case.out, driver.plan()["digest"], True)

    code, seen = call("close-by-hand", tag)
    assert code == 0 and seen["look_for"] == {"name": case.ledger.label(tag), "instance": "pod001"} and not seen["closed"]
    assert case.ledger.get(tag)["state"] == "stop_unconfirmed"  # 見せるだけでは変えない
    assert call("close-by-hand", tag, "--confirm", "0" * 64)[0] == 2
    assert call("close-by-hand", tag, "--confirm", seen["digest"], "--stopped-at", "2001-01-01T00:00:00Z")[0] == 2
    case.ledger.update(tag, created_ms=now_ms() - 36_000_000, hard_stop_ms=now_ms() - 30_000_000)  # 10 時間前に作り、3 分で止まっていた
    ended = stamp(case.ledger.get(tag)["created_ms"] + 180_000)
    code, done = call("close-by-hand", tag, "--confirm", seen["digest"], "--stopped-at", ended)
    assert 0.024 < case.ledger.spent(driver.bundle.id) <= 0.025
    assert code == 0 and done["closed"] and done["checked_by"] == "人" and "stopped" not in done
    assert case.ledger.get(tag)["state"] == "closed_by_hand" and case.ledger.get(tag)["stopped_ms"]
    assert call("stop", tag)[1]["stopped"] is False  # 道具が確かめたとは言わない
    assert next(r for r in call("list")[1]["launches"] if r["tag"] == tag)["checked_by"] == "人"
    case.good(driver.run(case.out, driver.plan()["digest"], True))  # 同じ束をまた動かせる


def test_a_hand_closed_pod_that_is_still_listed_comes_back(case, cloud):
    tag = abandoned(case, cloud)
    case.ledger.update(tag, state="stop_unconfirmed")
    stopping.close_by_hand(case.ledger, tag, stopping.close_by_hand(case.ledger, tag)["digest"])
    seen = stopping.reconcile(case.ledger)
    assert [t["ledger"] for t in seen["targets"]] == ["closed_by_hand"]
    assert stopping.reconcile(case.ledger, apply=True, confirm=seen["digest"], poll=0.05)["stopped"] == [tag] and not cloud.running()


def test_recover_does_not_claim_an_output_that_is_elsewhere(case, cloud):
    """回収したあと、止まったことだけを確かめられなかった起動。"""
    cloud.ignore_delete = True
    job = paid(case, stop={"verify_seconds": 1})
    tag = case.run(job, cloud.config)["attempts"][0]["tag"]
    summary = recover(job, case.ledger, tag, case.folder / "other", takeover=True, poll_seconds=0.05)
    assert not summary["stopped"]
    cloud.ignore_delete = False
    summary = recover(job, case.ledger, tag, case.folder / "other", takeover=True, poll_seconds=0.05)
    assert summary["stopped"] and not cloud.running() and not (case.folder / "other").exists()
    assert summary["state"] == "output_elsewhere" and cli.finished(summary)[1] == 1
    assert str(case.out) in summary["attempts"][0]["problems"][0]


def test_recover_with_the_same_output_is_complete(case, cloud):
    cloud.ignore_delete = True
    job = paid(case, stop={"verify_seconds": 1})
    tag = case.run(job, cloud.config)["attempts"][0]["tag"]
    cloud.ignore_delete = False
    summary = recover(job, case.ledger, tag, case.out, takeover=True, poll_seconds=0.05)
    case.good(summary)
    assert cli.finished(summary)[1] == 0 and not cloud.running()


def test_a_driver_that_died_while_nothing_was_asked_leaves_nothing(case, cloud):
    """確かに断られたあと（空き待ち）に落ちたなら、待たずに「作られていない」と言える。"""
    cloud.full = 2
    job = paid(case, limits={"queue_seconds": 30})
    driver = case.driver(job, cloud.config)
    driver.plan()
    driver.enter(case.ledger.open_run(job.id))
    driver.pause = lambda _: (_ for _ in ()).throw(SystemExit("driver died"))
    driver.close = lambda *_: None
    with pytest.raises(SystemExit):
        driver.attempt(case.out)
    driver.keeper.done.set()
    tag = case.ledger.rows()[0]["tag"]
    summary = recover(job, case.ledger, tag, case.out, takeover=True, poll_seconds=0.05)
    assert summary["stopped"] and case.ledger.get(tag)["state"] == "never_created" and not cloud.pods


def test_recover_keeps_an_order_to_stop(case, cloud):
    job = paid(case, "hang")
    driver = case.driver(job, cloud.config)
    driver.plan()
    driver.enter(case.ledger.open_run(job.id))
    driver.monitor = lambda: (_ for _ in ()).throw(SystemExit("driver died"))
    driver.close = lambda *_: None
    with pytest.raises(SystemExit):
        driver.attempt(case.out)
    driver.keeper.done.set()
    case.ledger.request_stop(driver.run_id)  # 指示だけ残して、止める側も落ちた
    summary = recover(job, case.ledger, case.ledger.rows()[0]["tag"], case.out, takeover=True, poll_seconds=0.05)
    assert summary["state"] == "stopped" and summary["stopped"] and not cloud.running()


# ---- 要求の識別子 ----

def test_each_different_request_has_its_own_idempotency_key(case, cloud, monkeypatch):
    """同じ識別子で本文の違う要求は 409 になると公式文書にある。空き待ちの 1 周ごとに期限（stopAt）が変わる。"""
    monkeypatch.setattr(runpod_module.RunPodProvider, "capacity_wait", 1.1)
    sent, create = {}, cloud.create

    def record(body, key):
        sent.setdefault(key, []).append(body)
        return create(body, key)

    cloud.create, cloud.full, cloud.lose_create = record, 4, 0
    case.good(case.run(paid(case, limits={"queue_seconds": 20}), cloud.config))
    assert len({body["stopAt"] for bodies in sent.values() for body in bodies}) >= 2
    assert all(body == bodies[0] for bodies in sent.values() for body in bodies)
