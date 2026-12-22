"""実ジョブの通し試験。命令は本当に別プロセスで動かす。ssh・RunPod・物置き・Colab は手元の代役で、外へはつながない。"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import pytest
from gpu_job_fakes import HOST_KEY, KEY, FakeRunPod, Store, inline, runpod_server, store_server

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "gpu_job"
sys.path.insert(0, str(TOOL))

from gpujob import agent, bundle, cli, colab, links, providers, stopping  # noqa: E402
from gpujob import runpod as runpod_module  # noqa: E402
from gpujob.agent import JobError  # noqa: E402
from gpujob.bundle import Bundle  # noqa: E402, F401  (test_gpu_job_stop が使う)
from gpujob.common import StopUnconfirmed, TransportError, now_ms, stamp  # noqa: E402, F401
from gpujob.driver import Driver, recover  # noqa: E402
from gpujob.ledger import Ledger  # noqa: E402
from gpujob.relay import Relay  # noqa: E402

REMOTE = str(Path(__file__).parent / "data" / "gpu_job" / "fake_remote.py")
IMAGE = "docker.io/example/tool@sha256:" + "b" * 64
WORK = '''
import json, os, subprocess, sys, time
from pathlib import Path
mode, inputs, outputs = sys.argv[1:4]
data = b"".join(p.read_bytes() for p in sorted((Path(inputs) / "src" / "data").iterdir()))
print("mode", mode, "token", os.environ.get("JOB_TOKEN"), "leak", os.environ.get("NOT_FOR_JOBS"), flush=True)
def save():
    out = Path(outputs) / "結果"
    out.mkdir()
    (out / "reversed.bin").write_bytes(data[::-1])
    (out / "sum.json").write_text(json.dumps({"bytes": len(data)}))
if mode == "ok":
    save()
elif mode == "slow":
    for i in range(20):
        Path(os.environ["JOB_PROGRESS"]).write_text(json.dumps({"done": i, "total": 20}))
        print("tick", i, flush=True)
        time.sleep(0.15)
    save()
elif mode == "fail":
    print("before the failure"); sys.exit(7)
elif mode == "hang":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    Path(outputs, "child.pid").write_text(str(child.pid)); time.sleep(120)
elif mode == "missing":
    pass
elif mode == "big":
    (Path(outputs) / "結果").mkdir(); (Path(outputs) / "結果" / "a.bin").write_bytes(b"0" * 3_000_000); time.sleep(60)
elif mode == "broken":
    save(); (Path(outputs) / "結果" / "sum.json").write_text("{")
elif mode == "once":  # 1 回目だけ失敗する
    mark = Path(sys.argv[4])
    if not mark.exists():
        mark.touch(); sys.exit(1)
    save()
'''


def alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, check=False).stdout
        return str(pid).encode() in out
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def enter(driver, job):
    """run を通さずに 1 回だけ起動する試験で、担当になる。"""
    driver.enter(driver.ledger.open_run(job.id))
    return driver


class Case:
    def __init__(self, folder):
        self.folder = folder
        self.ledger = Ledger(folder / "ledger.sqlite3")
        self.out = folder / "out"
        self.data = bytes(range(256)) * 40

    def job(self, mode="ok", name="job", extra=(), part_bytes=1500, **changes):
        source = self.folder / "src"
        (source / "data").mkdir(parents=True, exist_ok=True)
        (source / "work.py").write_text(WORK, encoding="utf-8")
        (source / "data" / "a.bin").write_bytes(self.data[:5000])
        (source / "data" / "b.bin").write_bytes(self.data[5000:])
        limits = {"max_input_bytes": 100_000, "max_output_bytes": 100_000, "run_seconds": 60, "setup_seconds": 60,
                  "collect_seconds": 60, "queue_seconds": 0, **changes.pop("limits", {})}
        doc = {"schema_version": "gpu-job/0.1", "name": "case", "inputs": [{"source": "src", "path": "src"}], "limits": limits,
               "command": ["{python}", "{inputs}/src/work.py", mode, "{inputs}", "{outputs}", *extra],
               "outputs": [{"path": "結果", "type": "dir", "max_bytes": 90_000}], **changes}
        path = self.folder / f"{name}.contract.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return bundle.pack(path, self.folder / name, part_bytes=part_bytes)

    def driver(self, job, config, **options):
        return Driver(job, config, self.ledger, poll_seconds=0.05, **options)

    def run(self, job, config=None, **options):
        driver = self.driver(job, config or self.local(), **options)
        confirm = driver.plan()["digest"]
        return driver.run(self.out, confirm, allow_spend=True)

    def local(self, **more):
        return {"provider": "local", "root": str(self.folder / "rooms"), **more}

    def good(self, summary):
        assert summary["state"] == "completed" and summary["stopped"], summary
        assert (self.out / "outputs" / "結果" / "reversed.bin").read_bytes() == self.data[::-1]
        return json.loads((self.out / "receipt.json").read_text(encoding="utf-8"))

    def bad(self, summary, state):
        assert summary["state"] == state and summary["stopped"], summary
        assert not self.out.exists() and not list(self.folder.glob(".gpujob-*"))
        return summary["attempts"][-1]


@pytest.fixture
def case(tmp_path, monkeypatch):
    for name in (bundle.KEY_ENV, "GPU_JOB_LEDGER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTHONUTF8", "1")
    return Case(tmp_path)


@pytest.fixture
def quick(monkeypatch):
    """流れだけを見る試験では、やり取りの 1 回ごとに Python を起動しない。"""
    def call(link, command, stdin=None, timeout=60, **options):
        data = b"" if stdin is None else json.dumps(stdin).encode()
        done = inline([str(link.folder / "agent.py"), *link.arguments(command, stdin, options)], data)
        return link.reply(done.returncode, done.stdout, done.stderr)

    monkeypatch.setattr(links.LocalLink, "call", call)
    monkeypatch.setattr(links.SshLink, "execute", lambda link, argv, stdin=b"", timeout=60, cwd=None: inline(argv[1:], stdin, cwd))


# ---- 手元のプロセス ----

def test_new_outputs_secrets_and_signature(case, monkeypatch, capfd):
    monkeypatch.setenv("JOB_TOKEN", "sesame-open-1234")
    monkeypatch.setenv("NOT_FOR_JOBS", "private-value")
    monkeypatch.setenv(bundle.KEY_ENV, "s" * 40)
    job = case.job(secret_env=["JOB_TOKEN"])
    receipt = case.good(case.run(job))
    assert receipt["signed"] and not receipt["image_used"] and receipt["exit_code"] == 0
    log = (case.out / "log.txt").read_text(encoding="utf-8")
    assert "token *** leak None" in log  # 渡した値は伏せ、契約に無い変数は見せない
    everything = b"".join(p.read_bytes() for p in case.folder.rglob("*") if p.is_file())
    for value in ("sesame-open-1234", "private-value", "s" * 40):
        assert value.encode() not in everything and value not in capfd.readouterr().err
    assert not list((case.folder / "rooms").iterdir())  # 回収できた作業場所は片付く
    assert case.ledger.rows()[0]["state"] == "stopped"


def test_failure_and_retry(case, quick):
    last = case.bad(case.run(case.job("fail", retry={"max_attempts": 3, "on": ["lost"]})), "failed")
    assert "7" in last["problems"][0] and "before the failure" in Path(last["log"]).read_text(encoding="utf-8")
    assert len(case.ledger.rows()) == 1  # retry.on に無い失敗は繰り返さない
    summary = case.run(case.job("once", "second", [str(case.folder / "mark")],
                                retry={"max_attempts": 3, "on": ["failed"], "wait_seconds": 0}))
    case.good(summary)
    assert [a["state"] for a in summary["attempts"]] == ["failed", "completed"]
    assert len({a["tag"] for a in summary["attempts"]}) == 2


@pytest.mark.parametrize("mode,state,change", [
    ("hang", "timed_out", {"limits": {"run_seconds": 1}}), ("hang", "stalled", {"stop": {"stall_seconds": 1}}),
    ("big", "output_limit", {}), ("missing", "output_invalid", {})])
def test_limits_stop_the_whole_tree(case, quick, mode, state, change):
    job = case.job(mode, **change)
    last = case.bad(case.run(job), state)
    pid = case.folder / "rooms" / last["tag"] / "work" / "outputs" / "child.pid"
    if mode == "hang":
        assert not alive(int(pid.read_text()))  # 命令が起こした子も残らない


def test_broken_output_is_not_delivered(case, quick):
    rule = [{"path": "結果", "type": "dir", "max_bytes": 90_000, "suffixes": [".json"], "format": "json"}]
    last = case.bad(case.run(case.job("ok", outputs=rule)), "output_invalid")
    assert "拡張子" in last["problems"][0]
    whole = [{"path": "結果/sum.json", "type": "file", "max_bytes": 100, "format": "json"}]
    last = case.bad(case.run(case.job("broken", "second", outputs=whole)), "output_invalid")
    assert "JSON" in last["problems"][0]


def test_stop_from_another_terminal(case):
    job = case.job("hang")
    found = {}

    def stopper():
        while not (rows := [r for r in case.ledger.rows() if r["ready_ms"]]) or \
                not (case.folder / "rooms" / rows[0]["tag"] / "work" / "outputs" / "child.pid").exists():
            time.sleep(0.05)
        found.update(stopping.stop(case.ledger, rows[0]["tag"], 0.05))

    thread = threading.Thread(target=stopper)
    thread.start()
    case.bad(case.run(job), "stopped")
    thread.join(30)
    assert found["stopped"] and case.ledger.rows()[0]["state"] == "stopped"


def cli_run(case, *args):
    env = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.Popen([sys.executable, str(TOOL / "job.py"), "--ledger", str(case.ledger.path), *map(str, args)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, encoding="utf-8", errors="replace")


def crash_while_running(case, job, config):
    file = case.folder / "provider.json"
    file.write_text(json.dumps(config), encoding="utf-8")
    process = cli_run(case, "run", job.folder, "--provider", file, "--out", case.out, "--poll-seconds", "0.05")
    limit = time.monotonic() + 60
    log = None
    while not (log and log.exists() and "tick" in log.read_text(encoding="utf-8")):
        assert time.monotonic() < limit and process.poll() is None, process.communicate()
        rows = case.ledger.rows()
        log = rows and job.folder / "runs" / rows[0]["tag"] / "log.txt"
        time.sleep(0.05)
    process.kill()  # 後片付けの機会なしに落とす
    process.communicate()
    return case.ledger.rows()[0]["tag"]


def test_recover_after_the_driver_dies(case):
    job = case.job("slow")
    tag = crash_while_running(case, job, case.local())
    row = case.ledger.get(tag)
    assert row["state"] == "active" and row["run"] in case.ledger.live_runs()
    with pytest.raises(JobError, match="recover か reconcile"):  # 二重に始めない
        case.run(job)
    with pytest.raises(JobError, match="ほかの道具"):
        recover(job, case.ledger, tag, case.out, poll_seconds=0.05)
    case.good(recover(job, case.ledger, tag, case.out, takeover=True, poll_seconds=0.05))
    log = (case.out / "log.txt").read_text(encoding="utf-8")
    assert [log.count(f"tick {i}\n") for i in range(20)] == [1] * 20  # 切れ目でログが欠けず、重ならない
    with pytest.raises(JobError, match="終わっています"):
        recover(job, case.ledger, tag, case.folder / "again")


def test_lease_ends_the_job_when_nobody_watches(case, quick):
    job = case.job("hang", stop={"lease_seconds": 2})
    driver = case.driver(job, case.local())
    driver.quote = driver.provider.quote(job.contract)
    driver.monitor = lambda: (_ for _ in ()).throw(SystemExit("driver died"))
    driver.close = lambda *_: None
    with pytest.raises(SystemExit):
        enter(driver, job).attempt(case.out)
    driver.keeper.done.set()
    row = case.ledger.rows()[0]
    limit = time.monotonic() + 30
    while driver.provider.connect(row["instance"], None).call("poll")["state"] in agent.LIVE:
        assert time.monotonic() < limit
        time.sleep(0.2)
    case.bad(recover(job, case.ledger, row["tag"], case.out, takeover=True, poll_seconds=0.05), "lease_expired")


def test_a_dead_supervisor_is_not_called_stopped(case):
    """見張り役だけが落ちた場合。開始時刻で同じ命令だと言えるとき（Linux）だけ止め、言えなければ触らず「不明」にする。"""
    room = agent.Room(case.folder / "room")
    (room.root / "work").mkdir(parents=True)
    group = {} if os.name == "nt" else {"start_new_session": True}
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **group)
    try:
        room.put(state="running", child=child.pid, child_mark=agent.pid_mark(child.pid), beat=time.time() - 100)
        assert cli_agent(room, "poll")["state"] == "supervisor_lost"
        linux = Path("/proc/self/stat").exists()
        assert cli_agent(room, "stop", "--wait", "1")["stopped"] is linux
        assert (child.poll() is None) is not linux
    finally:
        child.kill()
        child.wait()


def cli_agent(room, *args):
    done = subprocess.run([sys.executable, "-B", agent.__file__, "--root", str(room.root), *args], capture_output=True, check=False)
    return json.loads(done.stdout.decode().split(agent.MARK)[1])


def test_container_runs_the_pinned_image_without_exposing_values(case, monkeypatch):
    host = case.folder / "host"
    host.mkdir()
    monkeypatch.setenv("FAKE_HOST", str(host))
    monkeypatch.setattr(links, "LOCAL_ENV", (*links.LOCAL_ENV, "FAKE_HOST"))
    monkeypatch.setenv("JOB_TOKEN", "sesame-open-1234")
    job = case.job(image=IMAGE, secret_env=["JOB_TOKEN"], gpu={"types": ["any"]})
    receipt = case.good(case.run(job, case.local(container=[sys.executable, REMOTE, "docker"])))
    assert receipt["image_used"]
    calls = (host / "calls.txt").read_text(encoding="utf-8")
    assert IMAGE in calls and "--gpus all" in calls and "-e JOB_TOKEN" in calls and "sesame" not in calls
    assert re.search(r"docker rm -f gpujob-\w+", calls)  # 終わったあとに残さない


def test_gpu_requirement_is_checked_before_the_command(case, quick):
    tool = case.folder / "smi.py"
    tool.write_text("print('Fake GPU, 24564')", encoding="utf-8")
    config = case.local(check_gpu=True, nvidia_smi=[sys.executable, str(tool)])
    last = case.bad(case.run(case.job(gpu={"types": ["x"], "min_vram_gb": 48}), config), "gpu_mismatch")
    assert "48 GB" in last["problems"][0] and not Path(last["log"]).exists()
    receipt = case.good(case.run(case.job(name="second", gpu={"types": ["x"], "min_vram_gb": 24}), config))
    assert receipt["gpus"] == [{"name": "Fake GPU", "memory_mib": 24564}]


def test_command_line_round_trip(case):
    def call(*args, code=0):
        process = cli_run(case, *args)
        out, err = process.communicate(timeout=120)
        assert process.returncode == code and "Traceback" not in err, err
        return json.loads(out) if out else err

    job = case.folder / "job"
    call("pack", TOOL / "example_job" / "job.json", job)
    config = case.folder / "p.json"
    config.write_text(json.dumps(case.local()), encoding="utf-8")
    assert call("plan", job, "--provider", config, "--mbps", 100)["estimate"]["upload_seconds"] == 0
    summary = call("run", job, "--provider", config, "--out", case.out, "--poll-seconds", 0.05)
    assert summary["state"] == "completed" and len(list((case.out / "outputs" / "frames").iterdir())) == 12
    assert json.loads((case.out / "receipt.json").read_text(encoding="utf-8"))["format_checked_files"] == 13
    call("run", job, "--provider", config, "--out", case.out, code=2)
    assert call("list", "--open")["launches"] == [] and call("reconcile")["targets"] == []
    config.write_text(json.dumps({"provider": "runpod", "key_env": "sk-" + "a" * 40}), encoding="utf-8")
    assert "環境変数で渡して" in call("plan", job, "--provider", config, code=2)


# ---- SSH ----

@pytest.fixture
def host(case, monkeypatch):
    path = case.folder / "host"
    path.mkdir()
    monkeypatch.setenv("FAKE_HOST", str(path))
    monkeypatch.setattr("gpujob.driver.BATCH", 3)
    return path


def programs():
    return {name: [sys.executable, REMOTE, name] for name in ("ssh", "scp")}


def ssh_config(**more):
    return {"provider": "ssh", "host": "gpu-box", "user": "worker", "root": "/srv/jobs", "check_gpu": False, "programs": programs(), **more}


def test_ssh_resumes_cut_transfers(case, host):
    job = case.job()
    (host / "cut").write_text("3")
    (host / "drop").write_text("2")
    receipt = case.good(case.run(job, ssh_config()))
    assert receipt["provider"] == "ssh"
    calls = (host / "calls.txt").read_text(encoding="utf-8")
    sent = [name for line in calls.splitlines() if line.startswith("scp ./0") for name in re.findall(r"\./(\d+\.part)", line)]
    parts = len(job.doc["parts"])
    assert parts <= len(sent) <= parts + 6 and calls.count("start") == 1  # 届いた断片は送り直さず、命令は 1 回だけ
    assert not list((host / "jobs").iterdir())


def test_ssh_needs_the_confirmed_plan(case, host):
    job = case.job()
    for confirm in (None, "0" * 64):
        with pytest.raises(JobError, match="--confirm"):
            case.driver(job, ssh_config()).run(case.out, confirm)
    assert not (host / "calls.txt").exists() and not case.ledger.rows()


def test_ssh_unreachable_is_never_reported_as_stopped(case, host, quick):
    job = case.job(limits={"setup_seconds": 1}, stop={"verify_seconds": 1})
    (host / "down").touch()
    summary = case.run(job, ssh_config())
    assert summary["state"] == "start_failed" and not summary["stopped"]
    assert case.ledger.rows()[0]["state"] == "stop_unconfirmed" and cli.finished(summary)[1] == 3
    (host / "down").unlink()  # つながるようになれば、照合で片付く
    seen = stopping.reconcile(case.ledger)
    assert [t["tag"] for t in seen["targets"]] == [summary["attempts"][0]["tag"]] and seen["stopped"] == []
    done = stopping.reconcile(case.ledger, apply=True, confirm=seen["digest"], poll=0.05)
    assert done["stopped"] and not done["unconfirmed"] and not stopping.reconcile(case.ledger)["targets"]


def test_rented_ssh_machine_uses_the_given_stop_commands(case, host, quick):
    state = case.folder / "machine"
    state.write_text("running")
    stop = [sys.executable, "-c", f"open({str(state)!r}, 'w').write('stopped')"]
    read = [sys.executable, "-c", f"print(open({str(state)!r}).read())"]
    with pytest.raises(JobError, match="stop_command"):
        case.driver(case.job(name="x"), ssh_config(per_hour=1))
    job = case.job(limits={"max_cost": 5})
    summary = case.run(job, ssh_config(per_hour=1, stop_command=stop, state_command=read))
    case.good(summary)
    assert state.read_text() == "stopped" and float(summary["cost_estimate"]) > 0


# ---- 物置き ----

@pytest.mark.parametrize("bad", [False, True])
def test_presigned_urls_resume_and_stay_out_of_the_records(case, host, quick, monkeypatch, bad):
    store = Store()
    store.fail = 2
    monkeypatch.setattr(agent.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.05)))
    with store_server(store) as base:
        sign = "evil" if bad else "good"
        for name, leg in (("IN_URLS", "in"), ("OUT_URLS", "out")):
            monkeypatch.setenv(name, "\n".join(f"{base}/{leg}/{i}?sig={sign}" for i in range(80)))
        relay = Relay({"input_upload": {"urls_env": "IN_URLS"}, "input_fetch": {"urls_env": "IN_URLS"},
                       "output_upload": {"urls_env": "OUT_URLS"}, "output_fetch": {"urls_env": "OUT_URLS"}})
        summary = case.run(case.job(), ssh_config(), relay=relay)
    records = b"".join(p.read_bytes() for p in case.folder.rglob("*") if p.is_file())
    assert f"sig={sign}".encode() not in records and "sig=" not in json.dumps(summary)
    if bad:
        assert "403" in case.bad(summary, "transfer_failed")["problems"][0]
        return
    case.good(summary)
    assert store.ranges and min(store.ranges) > 0  # 切れた断片は続きから
    assert not re.search(r"scp .*part", (host / "calls.txt").read_text(encoding="utf-8"))


def test_external_copy_program(case, host, quick):
    shelf = case.folder / "shelf"
    shelf.mkdir()
    copy = "import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])"

    def leg(up):
        there = f"{shelf.as_posix()}/{{job}}-{{tag}}-{{name}}"
        return {"command": [sys.executable, "-c", copy, *(("{file}", there) if up else (there, "{file}"))]}

    case.good(case.run(case.job(part_bytes=6000), ssh_config(), relay=Relay({"input_upload": leg(True), "input_fetch": leg(False)})))
    assert len(list(shelf.iterdir())) == len(list((case.folder / "job" / "parts").iterdir())) == 2
    with pytest.raises(JobError, match="一緒に"):
        Relay({"input_upload": leg(True)})


# ---- RunPod ----

@pytest.fixture
def cloud(case, host, quick, monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", KEY)
    monkeypatch.setattr(runpod_module.RunPodProvider, "min_lease", 1)
    monkeypatch.setattr(runpod_module.RunPodProvider, "capacity_wait", 0.1)
    monkeypatch.setattr(runpod_module.RunPodProvider, "check_gpu", False)
    fake = FakeRunPod(host)
    with runpod_server(fake) as base:
        fake.config = {"provider": "runpod", "api": base, "root": "/srv/jobs", "programs": programs()}
        yield fake
    for room in (host / "jobs").glob("*"):  # 止まらない Pod を装った試験でも、命令は残さない
        (room / "stop").touch()


def paid(case, mode="ok", name="job", **more):
    more["limits"] = {"max_cost": 5, **more.get("limits", {})}
    return case.job(mode, name, image=IMAGE, gpu={"types": ["Fake GPU A", "Fake GPU B"], "min_vram_gb": 24}, **more)


def test_runpod_whole_trip(case, cloud, host, monkeypatch):
    monkeypatch.setenv("JOB_TOKEN", "sesame-open-1234")
    job = paid(case, "slow", secret_env=["JOB_TOKEN"], stop={"lease_seconds": 2})
    driver = case.driver(job, cloud.config)
    plan = driver.plan()
    assert plan["estimate"]["per_hour"] == "0.5000" and plan["estimate"]["max_paid_seconds"] == 300
    assert plan["estimate"]["worst_cost_per_attempt"] == "0.0417" and "応答" in plan["estimate"]["rate_source"]
    for confirm, spend in ((plan["digest"], False), ("0" * 64, True), (None, True)):
        with pytest.raises(JobError):
            driver.run(case.out, confirm, spend)
    assert not cloud.pods and all(method == "GET" for method, _ in cloud.requests)  # 確認がそろうまで何も作らない

    summary = driver.run(case.out, plan["digest"], True)
    receipt = case.good(summary)
    assert receipt["image_used"] and receipt["provider"] == "runpod"
    (pod,) = cloud.pods.values()
    body = pod["body"]
    assert pod["status"] == "TERMINATED" and body["image"] == IMAGE and body["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert "env" not in body and "sesame" not in json.dumps(body)  # 秘密の値は Pod の設定に書かない
    assert body["name"] == case.ledger.label(summary["attempts"][0]["tag"])
    assert len(cloud.patches) >= 1 and cloud.patches == sorted(cloud.patches)  # 見ている間だけ期限を延ばす
    known = next((job.folder / "runs").glob("*/known_hosts")).read_text(encoding="ascii")
    assert known == f"[127.0.0.1]:2222 {HOST_KEY}\n"
    assert KEY.encode() not in b"".join(p.read_bytes() for p in case.folder.rglob("*") if p.is_file())
    assert 0 < float(summary["cost_estimate"]) < 0.0417
    assert case.driver(paid(case, name="next"), cloud.config).plan()["estimate"]["boot_seconds_measured"] >= 0


def test_runpod_budget_is_checked_before_creating(case, cloud):
    with pytest.raises(JobError, match="残りの上限"):
        case.run(paid(case, limits={"max_cost": 0.01}), cloud.config)
    with pytest.raises(JobError, match="max_cost"):
        case.run(case.job(name="b", image=IMAGE, gpu={"types": ["Fake GPU A"]}), cloud.config)
    cloud.memory = 16
    with pytest.raises(JobError, match="メモリ"):
        case.run(paid(case, name="c"), cloud.config)
    assert not cloud.pods


def test_runpod_higher_price_after_creation_stops_at_once(case, cloud):
    cloud.created_price = 0.9
    last = case.bad(case.run(paid(case), cloud.config), "cost_limit")
    assert not cloud.running() and "0.9" in last["problems"][0]


def test_runpod_retries_only_within_the_remaining_budget(case, cloud):
    job = paid(case, "fail", retry={"max_attempts": 5, "on": ["failed"], "wait_seconds": 0}, limits={"max_cost": 0.0418})
    summary = case.run(job, cloud.config)
    assert summary["state"] == "failed" and len(summary["attempts"]) < 5 and not cloud.running()
    assert "残りの上限" in summary["attempts"][-1]["problems"][-1]


def test_runpod_waits_for_capacity_and_gives_up_without_cost(case, cloud):
    cloud.full = 3  # 2 候補 + 1 候補目
    summary = case.run(paid(case, limits={"queue_seconds": 5}), cloud.config)
    case.good(summary)
    assert next(iter(cloud.pods.values()))["body"]["gpu"]["id"] == "Fake GPU B"
    cloud.full = 100
    case.out = case.folder / "second"
    last = case.bad(case.run(paid(case, name="next"), cloud.config), "not_created")
    assert last["cost_estimate"] == "0.0000" and case.ledger.rows()[-1]["state"] == "never_created"


def test_runpod_lost_create_reply_does_not_make_two(case, cloud, monkeypatch):
    monkeypatch.setattr(runpod_module.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.02)))
    cloud.lose_create = 1
    case.good(case.run(paid(case), cloud.config))
    assert len(cloud.pods) == 1
    cloud.lose_create = 99  # 返事が最後まで届かない。名前で探して止める
    case.out = case.folder / "second"
    last = case.bad(case.run(paid(case, name="next"), cloud.config), "start_failed")
    assert len(cloud.pods) == 2 and not cloud.running() and last["instance"] == "pod002"


def test_runpod_stop_is_retried_and_never_assumed(case, cloud, monkeypatch):
    monkeypatch.setattr(runpod_module.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.02)))
    cloud.delete_errors = 6
    case.good(case.run(paid(case), cloud.config))
    assert not cloud.running()
    cloud.ignore_delete = True  # 204 を返すのに消えない
    case.out = case.folder / "second"
    summary = case.run(paid(case, name="next", stop={"verify_seconds": 1}), cloud.config)
    assert summary["state"] == "completed" and not summary["stopped"] and cli.finished(summary)[1] == 3
    assert "課金が続いている" in summary["attempts"][0]["problems"][-1]
    row = case.ledger.rows()[-1]
    assert row["state"] == "stop_unconfirmed" and summary["cost_estimate"] == "0.0250"  # 止まったと言えない分は上限の時刻まで数える
    with pytest.raises(StopUnconfirmed):
        stopping.shut_down(providers.build(row["config"]), case.ledger, row["tag"], "completed", 0.3, 0.05)
    cloud.ignore_delete = False
    assert stopping.stop(case.ledger, row["tag"], 0.05)["state"] == "stopped" and not cloud.running()


def test_runpod_vanished_pod_is_lost(case, cloud, host):
    job = paid(case, "hang", stop={"lease_seconds": 30})

    def vanish():
        while not list((host / "jobs").glob("*/work/outputs/child.pid")):
            time.sleep(0.05)
        with cloud.lock:
            cloud.end("pod001")

    thread = threading.Thread(target=vanish)
    thread.start()
    case.bad(case.run(job, cloud.config), "lost")
    thread.join(30)


def test_reconcile_touches_only_this_ledgers_labels(case, cloud):
    job = paid(case)
    driver = case.driver(job, cloud.config)
    driver.plan()
    tag = "a" * 16
    case.ledger.begin(tag=tag, job_id=job.id, job_dir="", provider="runpod", config=driver.config, key_id=driver.provider.key_id,
                      per_hour="0.5", currency="USD", hard_stop_ms=now_ms() + 60_000)
    made = driver.provider.create(tag, case.ledger.label(tag), job.contract, driver.quote, now_ms() + 60_000)  # 台帳に番号を書く前に落ちた
    lost = "b" * 16  # 台帳の行そのものが無い
    driver.provider.create(lost, case.ledger.label(lost), job.contract, driver.quote, now_ms() + 60_000)
    driver.provider.create("c", "orpheus-gpujob-deadbeef-" + "c" * 16, job.contract, driver.quote, now_ms() + 60_000)
    driver.provider.create("d", "someone-elses-pod", job.contract, driver.quote, now_ms() + 60_000)
    seen = stopping.reconcile(case.ledger)
    assert [t["tag"] for t in seen["targets"]] == [tag, lost] and seen["targets"][0]["id"] == made["id"]
    assert seen["targets"][1]["ledger"] == "記録なし"
    assert seen["other_ledgers"] == ["orpheus-gpujob-deadbeef-" + "c" * 16] and seen["unlabelled"] == 1
    assert len(cloud.running()) == 4  # 一覧を出すだけでは止めない
    with pytest.raises(JobError, match="digest"):
        stopping.reconcile(case.ledger, apply=True, confirm="0" * 64)
    run, _ = case.ledger.take(tag)
    busy = stopping.reconcile(case.ledger)
    assert busy["being_driven"] == [tag] and [t["tag"] for t in busy["targets"]] == [lost]
    case.ledger.close_run(run)
    done = stopping.reconcile(case.ledger, apply=True, confirm=seen["digest"], poll=0.05)
    assert sorted(done["stopped"]) == [tag, lost] and cloud.running() == ["pod003", "pod004"]


def test_a_different_key_cannot_prove_a_pod_is_gone(case, cloud):
    provider = providers.build(cloud.config)
    provider.known_key = "another-key"
    with pytest.raises(JobError, match="鍵が違う"):
        provider.state("pod999")
    provider.known_key = provider.key_id
    assert provider.state("pod999") == "gone"


def test_recover_continues_on_the_same_pod(case, cloud):
    job = paid(case, "slow")
    driver = case.driver(job, cloud.config)
    driver.plan()
    driver.collect = lambda *_: (_ for _ in ()).throw(SystemExit("driver died"))
    driver.close = lambda *_: None
    with pytest.raises(SystemExit):
        enter(driver, job).attempt(case.out)
    driver.keeper.done.set()
    tag = case.ledger.rows()[0]["tag"]
    summary = recover(job, case.ledger, tag, case.out, takeover=True, poll_seconds=0.05)
    case.good(summary)
    assert len(cloud.pods) == 1 and not cloud.running()


def test_recover_a_pod_that_already_ended(case, cloud):
    job = paid(case, "slow")
    driver = case.driver(job, cloud.config)
    driver.plan()
    driver.monitor = lambda: (_ for _ in ()).throw(SystemExit("driver died"))
    driver.close = lambda *_: None
    with pytest.raises(SystemExit):
        enter(driver, job).attempt(case.out)
    driver.keeper.done.set()
    cloud.end("pod001")  # 期限（stopAt）が来て、提供元の側で終わった
    tag = case.ledger.rows()[0]["tag"]
    case.bad(recover(job, case.ledger, tag, case.out, takeover=True, poll_seconds=0.05), "lost")


def test_interrupt_stops_the_pod(case, cloud, monkeypatch):
    job = paid(case, "hang")
    driver = case.driver(job, cloud.config)
    confirm = driver.plan()["digest"]
    driver.monitor = lambda: (_ for _ in ()).throw(KeyboardInterrupt)
    case.bad(driver.run(case.out, confirm, True), "interrupted")
    assert not cloud.running()


# ---- Colab ----

def test_colab_notebook_runs_and_the_result_is_checked(case, monkeypatch, capsys):
    monkeypatch.setenv(bundle.KEY_ENV, "s" * 40)
    monkeypatch.setenv("JOB_TOKEN", "sesame-open-1234")
    job = case.job(secret_env=["JOB_TOKEN"])
    made = colab.export(job, case.folder / "notebook", poll=0.1)
    text = (case.folder / "notebook" / "job.ipynb").read_text(encoding="utf-8")
    assert "sesame" not in text and "s" * 40 not in text and made["secrets_to_register"] == ["JOB_TOKEN", bundle.KEY_ENV]

    # Colab の代役で、書き出したセルを順にそのまま実行する
    secrets = {"JOB_TOKEN": "sesame-open-1234", bundle.KEY_ENV: "s" * 40}
    google, module = ModuleType("google"), ModuleType("google.colab")
    ended = []
    module.userdata = type("U", (), {"get": staticmethod(secrets.__getitem__)})
    module.runtime = type("R", (), {"unassign": staticmethod(lambda: ended.append(True))})
    google.colab = module
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    saved = sys.modules.pop("agent", None)
    space = {}
    try:
        for i, one in enumerate(c for c in json.loads(text)["cells"] if c["cell_type"] == "code"):
            code = "".join(one["source"])
            if i == 0:
                code = re.sub(r'WORK = ".*?"', f"WORK = {(case.folder / 'notebook').as_posix()!r}", code)
                code = re.sub(r'ROOT = ".*?"', f"ROOT = {(case.folder / 'content').as_posix()!r}", code)
            exec(compile(code, f"cell{i}", "exec"), space)  # noqa: S102 （このリポジトリが作ったノートブックのセル）
    finally:
        sys.modules.pop("agent", None)
        if saved:
            sys.modules["agent"] = saved
    assert ended == [True] and "token ***" in capsys.readouterr().out
    result = case.folder / "notebook" / f"result-{made['tag']}"
    receipt = colab.bring_back(job, result, case.out)
    assert receipt["signed"] and (case.out / "outputs" / "結果" / "reversed.bin").read_bytes() == case.data[::-1]

    other = case.job(name="other")
    with pytest.raises(JobError, match="この束から"):
        colab.bring_back(other, result, case.folder / "x")
    part = result / "parts" / "00000.part"
    part.write_bytes(part.read_bytes()[:-1])
    with pytest.raises(JobError, match="断片"):
        colab.bring_back(job, result, case.folder / "x")
    (result / "result.sig").unlink()
    with pytest.raises(JobError, match="署名"):
        colab.bring_back(job, result, case.folder / "x")
    assert not (case.folder / "x").exists()
