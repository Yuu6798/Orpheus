"""結果をまとめている間の見張り役、SSH の準備の期限、署名の無い結果の受け取り。"""
# ruff: noqa: F811

import os
import subprocess
import sys
import threading
import time

import pytest
from test_gpu_job_leftovers import until
from test_gpu_job_run import (  # noqa: F401
    JobError,
    agent,
    bundle,
    case,
    cli_agent,
    host,
    links,
    programs,
    quick,
    ssh_config,
)

# ---- 結果をまとめている間 ----

SEAL = '''
import os, sys, time
sys.path.insert(0, sys.argv[1])
import agent
agent.pack_blob = lambda *args: time.sleep(60)
agent.main(["--root", sys.argv[2], "supervise"])
'''


def test_a_supervisor_lost_while_sealing_is_noticed(tmp_path):
    """命令が終わったあとに見張り役が落ちても、いつまでも「まとめている」と言わない。"""
    room = agent.Room(tmp_path / "room")
    room.root.mkdir()
    room.put(state="sealing", cleared=True, beat=time.time() - 5)
    assert cli_agent(room, "poll")["state"] == "sealing"
    room.put(beat=time.time() - 100)
    assert cli_agent(room, "poll")["state"] == "supervisor_lost"
    assert cli_agent(room, "stop", "--wait", "0.2") == {"ok": True, "stopped": True, "state": "stopped"}


def test_a_long_sealing_is_not_mistaken_for_a_loss(case, monkeypatch):
    """まとめるのに時間がかかっても、見張り役が生きている間は待つ。落ちたら気付く。"""
    monkeypatch.setattr(agent, "SILENT", 3, raising=False)
    job = case.job(command=["{python}", "-c", "import pathlib, sys; p = pathlib.Path(sys.argv[1], '結果'); p.mkdir(); (p / 'a').write_text('x')",
                            "{outputs}"])
    room = agent.Room(case.folder / "room")
    for name in ("inputs", "outputs"):
        (room.work / name).mkdir(parents=True)
    room.manifest_file.write_bytes(job.raw)
    room.lease(600)

    def poll():
        return agent.do_poll(room, type("N", (), {"lease": 0, "offset": -1, "max": 0}), {})["state"]

    boss = subprocess.Popen([sys.executable, "-B", "-c", SEAL, os.path.dirname(agent.__file__), str(room.root)], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL)
    try:
        assert boss.stdin
        boss.stdin.write(b'{"tag": "t"}')
        boss.stdin.close()
        until(lambda: poll() == "sealing")
        end = time.monotonic() + 5
        while time.monotonic() < end:
            assert poll() == "sealing"
            time.sleep(0.2)
    finally:
        boss.kill()
        boss.wait()
    until(lambda: poll() == "supervisor_lost", 10)


# ---- SSH の準備 ----

def slow_copy(note):
    code = "import sys, time; open(sys.argv[1], 'a').close(); time.sleep(60)"
    return ssh_config(programs={**programs(), "scp": [sys.executable, "-c", code, note.as_posix()]})


def test_ssh_preparation_keeps_the_setup_limit(case, host):
    began = time.monotonic()
    last = case.bad(case.run(case.job(limits={"setup_seconds": 6}), slow_copy(case.folder / "slow.txt")), "start_failed")
    assert "時間内" in last["problems"][0] and time.monotonic() - began < 30


def test_ssh_preparation_obeys_a_stop(case, host):
    note, seen = case.folder / "slow.txt", []

    def order():
        until(note.exists, 60)
        seen.append(time.monotonic())
        case.ledger.request_stop(case.ledger.rows()[0]["run"])

    thread = threading.Thread(target=order)
    thread.start()
    case.bad(case.run(case.job(), slow_copy(note)), "stopped")
    thread.join()
    assert time.monotonic() - seen[0] < 20


@pytest.mark.parametrize("again", [False, True])
def test_every_step_of_the_preparation_gets_the_time_left(case, host, quick, monkeypatch, again):
    """初めての準備と、復旧のときの照合（have）の両方。"""
    job = case.job()
    link = links.SshLink("gpu-box", "/srv/jobs/x", programs=programs())
    if again:
        link.prepare(job, "x")
    given, asked, real = [], [], links.SshLink.execute
    monkeypatch.setattr(links.SshLink, "execute", lambda self, argv, stdin=b"", timeout=60, cwd=None:
                        given.append(timeout) or real(self, argv, stdin, timeout, cwd))
    link.prepare(job, "x", lambda most: asked.append(most) or 7)
    assert given == [7] * len(asked) and len(given) == (2 if again else 5)

    def ended(most):
        raise JobError("時間切れ")

    given.clear()
    with pytest.raises(JobError, match="時間切れ"):
        link.prepare(job, "x", ended)
    assert not given


# ---- 署名の無い結果 ----

def finish(case, monkeypatch, config, key, accept):
    """実行先が、署名を付けない（key が None）か、別の鍵で付ける。"""
    monkeypatch.setenv(bundle.KEY_ENV, "s" * 40)
    driver = case.driver(case.job(limits={"collect_seconds": 5}), config, accept_unsigned=accept)
    driver.provider.extra = {"key": key}
    return driver.run(case.out, driver.plan()["digest"], allow_spend=True)


@pytest.mark.parametrize("where", ["local", "ssh"])
def test_a_missing_signature_is_accepted_only_when_asked(case, host, quick, monkeypatch, where):
    config = case.local() if where == "local" else ssh_config()
    assert case.good(finish(case, monkeypatch, config, None, True))["signed"] is False


@pytest.mark.parametrize("key,accept,why", [(None, False, "--accept-unsigned"), ("00" * 32, True, "署名が合いません")])
def test_a_missing_or_wrong_signature_is_refused_at_once(case, host, quick, monkeypatch, key, accept, why):
    last = case.bad(finish(case, monkeypatch, ssh_config(), key, accept), "transfer_failed")
    assert why in last["problems"][0]


def test_a_relative_folder_is_kept_as_an_absolute_one(tmp_path, monkeypatch):
    """作業場所を相対で書いても、別のフォルダーからの停止・照合が同じ場所を見る。"""
    from gpujob import providers

    monkeypatch.chdir(tmp_path)
    provider = providers.build({"provider": "local", "root": "rooms"})
    provider.create("run-1", "x", None, None, 0)
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    again = providers.build(provider.config)
    assert provider.config["root"] == str(tmp_path / "rooms") and again.root == provider.root and again.state("run-1") == "stopped"
