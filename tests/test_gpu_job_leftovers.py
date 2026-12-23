"""命令の子孫まで止まったと確かめることと、物置き経由の転送が期限と停止の指示に従うこと。

Linux の /proc を使う判断は、作り物の /proc でどの OS でも試し、同じ場面を Linux では本物のプロセスでも動かす。
"""
# ruff: noqa: F811

import ast
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from gpu_job_fakes import serve
from test_gpu_job_run import (  # noqa: F401
    JobError,
    Relay,
    agent,
    alive,
    bundle,
    case,
    cli_agent,
    host,
    providers,
    quick,
    ssh_config,
    stopping,
)

processes = importlib.import_module("gpujob.processes")
LINUX = Path("/proc/self/stat").exists()


def until(ready, seconds=30):
    limit = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < limit
        time.sleep(0.02)


# ---- 命令の子孫 ----

LEAVE = '''
import json, os, subprocess, sys
from pathlib import Path
own = {} if os.name == "nt" else {"start_new_session": True}
quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **quiet, **own)
Path(sys.argv[2]).write_text(str(child.pid))
out = Path(sys.argv[1], "結果"); out.mkdir(); (out / "a.json").write_text("{}")
'''


def test_a_finished_command_leaves_no_descendant(case):
    """命令がふつうに終わっても、切り離された子は残る。親の番号からはもう辿れない。"""
    note = case.folder / "child.pid"
    job = case.job(command=["{python}", "-c", LEAVE, "{outputs}", str(note)])
    summary = case.run(job)
    assert summary["state"] == "completed" and summary["stopped"]
    until(lambda: not alive(int(note.read_text())), 5)


def test_without_proc_a_descendant_in_another_session_is_found_with_ps(tmp_path, monkeypatch):
    """/proc の無い OS（macOS）の代役。グループには誰も居なくても、印を持つものが残っている間は「止まった」と言わない。"""
    room, asked, sent = "/tmp/作業 場所/room", [], []
    day = "Wed Dec 23 08:00:00 2026"
    alive_now = {501: f"/usr/bin/python3 -c x A=1 GPUJOB_ROOM={room} B=2", 502: f"sleep 60 NOTE=1\n2 3 4 5 6 7 8\nGPUJOB_ROOM={room}",
                 503: f"python3 GPUJOB_ROOM={room}2", 504: f"python3 {room}", os.getpid(): f"python3 GPUJOB_ROOM={room}"}

    def ps(command, **options):
        asked.append((command, options["env"]))
        rows = "\n".join(f"{pid:5d} {day} {words}" for pid, words in alive_now.items())
        return subprocess.CompletedProcess(command, 0, rows.encode())

    def killpg(*_):
        raise ProcessLookupError

    def kill(pid, sig):
        sent.append((pid, sig))
        if pid != 502 or sig == 9:                                       # 502 は SIGTERM を聞かない
            alive_now.pop(pid)

    monkeypatch.setattr(processes, "WINDOWS", False)
    monkeypatch.setattr(processes, "PROC", tmp_path / "none")
    monkeypatch.setattr(processes.subprocess, "run", ps)
    monkeypatch.setattr(processes.os, "killpg", killpg, raising=False)
    monkeypatch.setattr(processes.os, "kill", kill)
    monkeypatch.setattr(processes.os, "waitpid", lambda *_: (0, 0))
    monkeypatch.setattr(processes.os, "WNOHANG", 1, raising=False)
    monkeypatch.setattr(processes.signal, "SIGKILL", 9, raising=False)
    assert processes.kill_tree(500, None, room, grace=0.3, sure=True)
    assert set(alive_now) == {503, 504, os.getpid()} and {pid for pid, _ in sent} == {501, 502}
    assert asked[0][0][0] == "ps" and "GPUJOB_ROOM" not in asked[0][1]
    alive_now[501] = f"python3 GPUJOB_ROOM={room}"
    monkeypatch.setattr(processes.os, "kill", lambda *_: None)
    assert not processes.kill_tree(500, None, room, grace=-4.5, sure=True)
    monkeypatch.setattr(processes.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 1, b""))
    assert not processes.kill_tree(500, None, room, sure=True)           # 調べられなければ、止まったと言わない


class FakeProc:
    """/proc の代役。processes は {番号: (状態, グループ, セッション, 開始, 環境変数)}。"""

    put: Any
    stop: Any

    def __init__(self, folder, monkeypatch, room):
        self.folder, self.room, self.sent, self.immune, self.hidden = folder, room, [], set(), set()
        (folder / "sys/kernel/random").mkdir(parents=True)
        self.boot("boot-1")
        self.add("self", 1, 1, 1)
        for name, value in (("WINDOWS", False), ("PROC", folder)):
            monkeypatch.setattr(processes, name, value)
        monkeypatch.setattr(processes.os, "kill", self.kill)
        monkeypatch.setattr(processes.os, "killpg", self.killpg, raising=False)
        monkeypatch.setattr(processes.os, "waitpid", self.waitpid)
        monkeypatch.setattr(processes.os, "WNOHANG", 1, raising=False)
        monkeypatch.setattr(processes.signal, "SIGKILL", 9, raising=False)

    def boot(self, word):
        (self.folder / "sys/kernel/random/boot_id").write_text(word + "\n")

    def add(self, pid, group, session, start, env=b"", state="S", threads=1):
        path = self.folder / str(pid)
        for i in range(threads):
            (path / "task" / str(i)).mkdir(parents=True)
        words = [state, "1", str(group), str(session), *["0"] * 15, str(start), "0"]
        (path / "stat").write_text(f"{pid} (a b) c) {' '.join(words)}")
        (path / "environ").write_bytes(env)
        return pid

    def job(self, room=None):
        return b"A=1\0GPUJOB_ROOM=" + str(room or self.room).encode() + b"\0B=2\0"

    def end(self, pid):
        import shutil
        shutil.rmtree(self.folder / str(pid))

    def pids(self):
        return {int(p.name) for p in self.folder.iterdir() if p.name.isdigit()}

    def kill(self, pid, sig):
        if pid not in self.pids():
            raise ProcessLookupError
        self.sent.append((pid, int(sig)))
        if pid not in self.immune or sig == 9 and self.immune != {"all"}:
            self.end(pid)

    def killpg(self, group, sig):
        if group in self.hidden:
            raise PermissionError
        mine = [p for p in self.pids() if (self.folder / str(p) / "stat").read_text().rpartition(")")[2].split()[2] == str(group)]
        if not mine:
            raise ProcessLookupError
        for pid in mine if sig else []:
            self.kill(pid, sig)

    @staticmethod
    def waitpid(*_):
        raise ChildProcessError


@pytest.fixture
def proc(tmp_path, monkeypatch):
    room = agent.Room(tmp_path / "room")
    room.work.mkdir(parents=True)
    fake = FakeProc(tmp_path / "proc", monkeypatch, room.root)
    fake.put = room.put
    # 命令は番号 500・開始 77 で、見張り役は落ちている
    fake.add(500, 500, 500, 77, fake.job())
    room.put(state="running", child=500, child_mark=agent.pid_mark(500), beat=time.time() - 100)

    def stop():
        reply = agent.do_stop(room, type("N", (), {"wait": 0.2}), {})
        return reply["stopped"]

    fake.stop = stop
    return fake


def test_descendants_are_ended_after_their_parent_is_gone(proc):
    proc.add(501, 500, 500, 80, proc.job())
    proc.add(502, 502, 502, 81, proc.job())  # 自分のセッションを作って抜けたもの
    proc.add(600, 600, 600, 90, proc.job(proc.room.parent / "other"))
    proc.end(500)
    assert proc.stop()
    assert proc.pids() == {600} and {pid for pid, _ in proc.sent} == {501, 502}


def test_a_group_member_without_the_mark_is_left_alone_and_unconfirmed(proc):
    """親の番号がもう無いと、同じグループでも、番号が使い回された後の他人かもしれない。"""
    proc.add(501, 500, 500, 80)
    proc.end(500)
    assert not proc.stop()
    assert proc.pids() == {501} and not proc.sent
    proc.end(501)
    assert proc.stop()


def test_a_member_seen_beside_its_parent_is_followed_to_the_end(proc, monkeypatch):
    """親と一緒に居るのを見たものは、印が無くても、親が先に終わったあとまで止め切る。"""
    proc.add(501, 500, 500, 80)
    proc.immune = {501}  # SIGTERM では終わらない
    monkeypatch.setattr(agent, "kill_tree", lambda *args, real=agent.kill_tree: real(*args, grace=0.3))
    assert proc.stop()
    assert proc.pids() == set() and (501, 9) in proc.sent


def test_a_reused_number_is_not_touched_and_proves_the_group_ended(proc):
    proc.end(500)
    proc.add(500, 500, 500, 999)
    proc.add(501, 500, 500, 1000)
    assert proc.stop() and proc.pids() == {500, 501} and not proc.sent


def test_a_restarted_machine_has_nothing_of_the_job(proc):
    proc.boot("boot-2")  # 起動し直すと、番号も開始時刻も偶然そろうことがある
    assert proc.stop() and proc.pids() == {500} and not proc.sent


def test_only_the_dead_do_not_count(proc):
    proc.end(500)
    proc.add(500, 500, 500, 77, state="Z")
    proc.add(501, 500, 500, 80, proc.job(), state="Z")
    proc.add(502, 502, 502, 81, state="Z")
    assert proc.stop() and proc.pids() == {500, 501, 502} and not proc.sent
    proc.put(state="running", cleared=False)
    proc.add(503, 500, 500, 82)  # ゾンビの親がまだ番号を持っているので、同じグループの生きたものは自分のもの
    assert proc.stop() and proc.pids() == {500, 501, 502} and {pid for pid, _ in proc.sent} == {503}
    proc.put(state="running", cleared=False)
    proc.end(500)
    proc.add(500, 500, 500, 77, state="Z", threads=2)  # 主スレッドだけが終わり、ほかのスレッドは動いている
    assert proc.stop() and proc.pids() == {501, 502}


def test_a_hidden_or_unkillable_descendant_is_unconfirmed(proc, monkeypatch):
    proc.end(500)
    proc.hidden = {500}  # 別の利用者として動いていて、一覧にも見えない
    assert not proc.stop()
    proc.hidden = set()
    proc.add(501, 500, 500, 80, proc.job())
    monkeypatch.setattr(processes.os, "kill", lambda *_: None)
    monkeypatch.setattr(agent, "kill_tree", lambda *args, real=agent.kill_tree: real(*args, grace=-4.5))
    assert not proc.stop()


def test_leftovers_of_a_finished_command_are_reported(proc, monkeypatch):
    """命令が終わったあとの止め残しを、「終わったのだから止まった」と言わない。"""
    proc.put(state="completed", cleared=False)
    proc.end(500)
    proc.add(501, 500, 500, 80)
    assert not proc.stop()
    provider = providers.build({"provider": "local", "root": str(proc.room.parent)})
    monkeypatch.setattr(provider, "connect", lambda *_: type("L", (), {"call": lambda *_: {"state": "completed", "cleared": False}})())
    with pytest.raises(JobError, match="残っている"):
        provider.job_state("x")
    proc.end(501)
    assert proc.stop()


def test_a_container_is_removed_when_the_supervisor_is_lost(proc, tmp_path):
    """コンテナの中のものは、命令（docker の呼び出し）の子孫ではない。"""
    tool = tmp_path / "docker.py"
    tool.write_text("import sys, pathlib\nroom = pathlib.Path(sys.argv[1])\n"
                    "if sys.argv[2] == 'rm' and not (room / 'stuck').exists(): (room / 'box').unlink(missing_ok=True)\n"
                    "if sys.argv[2] == 'ps' and (room / 'box').exists(): print('abc123')\n", encoding="utf-8")
    (tmp_path / "box").touch()
    (tmp_path / "stuck").touch()
    proc.put(container=[[sys.executable, str(tool), str(tmp_path)], "gpujob-x"])
    assert not proc.stop()
    (tmp_path / "stuck").unlink()
    assert proc.stop() and not (tmp_path / "box").exists()


PARENT = '''
import os, subprocess, sys, time
from pathlib import Path
kind, folder = sys.argv[1], Path(sys.argv[2])
options = {"plain": {}, "session": {"start_new_session": True}, "stubborn": {}, "unmarked": {"env": {}}}[kind]
code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)" if kind == "stubborn" else "import time; time.sleep(60)"
child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, **options)
(folder / "child.pid").write_text(str(child.pid))
time.sleep(0.5)
'''


@pytest.mark.skipif(os.name == "nt", reason="プロセスグループと /proc の検査は Linux で行う")
@pytest.mark.parametrize("reaped", [True, False])
@pytest.mark.parametrize("kind", ["plain", "session", "stubborn", "unmarked"])
def test_real_descendants_on_linux(tmp_path, kind, reaped):
    """見張り役が落ち、命令の親も終わり（片付いたか、ゾンビのまま）、子孫だけが動いている。"""
    if not LINUX:
        assert agent.pid_mark(os.getpid()) is None  # /proc の無い OS では、止まったとは言わない
        return
    room = agent.Room(tmp_path / "room")
    room.work.mkdir(parents=True)
    parent = subprocess.Popen([sys.executable, "-c", PARENT, kind, str(tmp_path)], start_new_session=True,
                              env={**os.environ, "GPUJOB_ROOM": str(room.root)})
    room.put(state="running", child=parent.pid, child_mark=agent.pid_mark(parent.pid), beat=time.time() - 100)
    until(lambda: (tmp_path / "child.pid").exists() and (tmp_path / "child.pid").read_text())
    child = int((tmp_path / "child.pid").read_text())
    if reaped:
        parent.wait()
        assert agent.pid_mark(parent.pid) is None
    else:
        until(lambda: processes.stat_of(parent.pid)[0] == "Z")
    assert processes.stat_of(child)[0] not in "ZX"
    try:
        stopped = cli_agent(room, "stop", "--wait", "0.2")["stopped"]
        words = processes.stat_of(child)
        ended = words is None or words[0] in "ZX"
        # 印の無いものは、親の番号が残っている間だけ自分のものと言える。言えなければ触らず未確認
        assert (stopped, ended) == ((False, False) if kind == "unmarked" and reaped else (True, True))
    finally:
        parent.wait()
        try:
            os.kill(child, 9)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(os.name == "nt", reason="/proc の検査は Linux で行う")
def test_real_zombies_on_linux_are_ended(tmp_path):
    """片付ける親が居なくて残っているだけのものを、「止められない」と言い続けない。名前に括弧や空白があっても読める。"""
    if not LINUX:
        return
    room = agent.Room(tmp_path / "room")
    room.work.mkdir(parents=True)
    code = "open('/proc/self/comm', 'w').write('a) R (b c'); import sys; sys.stdin.read()"
    dead = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, start_new_session=True,
                            env={**os.environ, "GPUJOB_ROOM": str(room.root)})
    try:
        until(lambda: "a) R (b c" in Path(f"/proc/{dead.pid}/stat").read_text())
        room.put(state="running", child=dead.pid, child_mark=agent.pid_mark(dead.pid), beat=time.time() - 100)
        assert dead.stdin
        dead.stdin.close()
        until(lambda: processes.stat_of(dead.pid)[0] == "Z")
        assert cli_agent(room, "stop", "--wait", "0.2")["stopped"]
        assert processes.stat_of(dead.pid)[0] == "Z"  # この試験が片付けるまで、番号は残っている
    finally:
        dead.kill()
        dead.wait()


# ---- 物置き経由の転送 ----

SLOW = [sys.executable, "-c", "import time; time.sleep(60)", "{file}", "{name}"]


def shelf(case, slow):
    """slow の道だけが、いつまでも終わらない物置き。"""
    folder = case.folder / "shelf"
    folder.mkdir(exist_ok=True)
    copy = "import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])"
    there = f"{folder.as_posix()}/{{job}}-{{tag}}-{{name}}"
    legs = {}
    for name in ("input_upload", "input_fetch", "output_upload", "output_fetch"):
        up = name.endswith("upload")
        legs[name] = {"command": SLOW if name == slow else [sys.executable, "-c", copy, *(("{file}", there) if up else (there, "{file}"))]}
    return Relay(legs)


@pytest.mark.parametrize("slow,limits", [("input_upload", {"setup_seconds": 4}), ("output_fetch", {"collect_seconds": 4})])
def test_the_relay_keeps_the_time_limits(case, host, quick, slow, limits):
    began = time.monotonic()
    summary = case.run(case.job(part_bytes=100_000, limits=limits), ssh_config(), relay=shelf(case, slow))
    assert "時間内" in case.bad(summary, "transfer_failed")["problems"][0] and time.monotonic() - began < 25


@pytest.mark.parametrize("slow", ["input_upload", "output_fetch"])
def test_the_relay_obeys_a_stop(case, host, quick, slow, monkeypatch):
    began, relay = [], shelf(case, slow)
    real = agent.move_all

    def moving(leg, *args, **more):
        if leg["command"][:3] == SLOW[:3]:
            began.append(time.monotonic())
            threading.Timer(0.5, lambda: case.ledger.request_stop(case.ledger.rows()[0]["run"])).start()
        return real(leg, *args, **more)

    monkeypatch.setattr("gpujob.driver.move_all", moving)
    case.bad(case.run(case.job(part_bytes=100_000), ssh_config(), relay=relay), "stopped")
    assert time.monotonic() - began[0] < 15


@pytest.mark.parametrize("slow", ["input_fetch", "output_upload"])
def test_a_stop_is_seen_while_the_remote_side_moves(case, slow):
    """実行先が物置きとやり取りする 1 回の呼び出しは長い。返事を待つ間も停止の指示を見る。"""
    note = case.folder / "slow.txt"
    relay = shelf(case, slow)
    relay.doc[slow]["command"] = [sys.executable, "-c", "import sys, time; open(sys.argv[1], 'w').close(); time.sleep(60)",
                                   note.as_posix(), "{file}", "{name}"]
    seen = []

    def order():
        until(note.exists, 60)
        seen.append(time.monotonic())
        case.ledger.request_stop(case.ledger.rows()[0]["run"])

    thread = threading.Thread(target=order)
    thread.start()
    case.bad(case.run(case.job(part_bytes=100_000), relay=relay), "stopped")
    thread.join()
    assert time.monotonic() - seen[0] < 20


def test_an_ended_mover_leaves_no_child(tmp_path):
    note = tmp_path / "child.pid"
    code = ("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
            "f = open(sys.argv[1], 'w'); f.write(str(c.pid)); f.close(); time.sleep(60)")
    with pytest.raises(JobError, match="時間内"):
        agent.move_part({"command": [sys.executable, "-c", code, str(note), "{file}", "{name}"]}, 0, tmp_path / "x", True,
                        watch=agent.Watch(time.monotonic() + 3))
    until(lambda: not alive(int(note.read_text())), 5)


def test_the_sent_tool_is_one_old_enough_python_file(tmp_path):
    code = bundle.agent_bytes()
    ast.parse(code, feature_version=(3, 8))
    (tmp_path / "agent.py").write_bytes(code)
    (tmp_path / "room").mkdir()
    done = subprocess.run([sys.executable, "-I", "-B", str(tmp_path / "agent.py"), "--root", str(tmp_path / "room"), "--tag", "t", "init"],
                          capture_output=True, check=False)
    assert json.loads(done.stdout.decode().split(agent.MARK)[1])["agent"] == agent.digest_of(code)


@pytest.mark.parametrize("waits", [True, False])
def test_a_stop_during_the_gpu_check_means_the_command_never_starts(tmp_path, monkeypatch, waits):
    """GPU の確認が長引く間に止める。「止まった」と答えたあとに、命令が始まってはいけない。"""
    room = agent.Room(tmp_path / "room")
    room.work.mkdir(parents=True)
    contract = {"command": ["{python}", "-c", "open('ran', 'w')"], "env": {}, "gpu": {"count": 1}, "outputs": [],
                "limits": {"run_seconds": 60, "max_output_bytes": 1000}, "stop": {"stall_seconds": 0}}
    room.manifest_file.write_text(json.dumps({"contract": contract, "part_bytes": 10}))
    room.lease(60)
    asked, go = threading.Event(), threading.Event()

    def slow(program, halted=None):
        asked.set()
        go.wait(20)
        return [{"name": "Fake", "memory_mib": 24564}]

    monkeypatch.setattr(agent, "gpus", slow)
    room.put(state="running", beat=time.time())
    boss = threading.Thread(target=agent.Supervisor(room, {"tag": "t", "check_gpu": True}).run)
    boss.start()
    assert asked.wait(10)
    if waits:
        threading.Timer(0.5, go.set).start()
    done = agent.do_stop(room, SimpleNamespace(wait=0.2 if not waits else 20), {})
    go.set()
    boss.join(20)
    assert done == {"stopped": True, "state": "stopped"} and room.state()["state"] == "stopped" and room.state().get("cleared", True)
    assert not (room.work / "ran").exists() and json.loads((room.out / "result.json").read_text(encoding="utf-8"))["state"] == "stopped"


def test_a_stop_ends_the_gpu_question(tmp_path):
    began = time.monotonic()
    assert agent.gpus([sys.executable, "-c", "import time; time.sleep(60)"], lambda: time.monotonic() - began > 1) is None
    assert time.monotonic() - began < 20


@pytest.mark.parametrize("command", ["fetch", "push"])
def test_the_remote_side_stops_moving_too(tmp_path, command):
    """手元の接続が切れても、実行先の転送は残る。期限と停止の指示は、実行先の側でも見る。"""
    room = agent.Room(tmp_path / "room")
    (room.out / "parts").mkdir(parents=True)
    data = b"x" * 10
    parts = [{"name": agent.part_name(0), "bytes": 10, "sha256": agent.digest_of(data)}]
    (room.out / "parts" / parts[0]["name"]).write_bytes(data)
    room.manifest_file.write_text(json.dumps({"parts": parts}))
    (room.out / "result.json").write_text(json.dumps({"parts": parts}))

    def go(*options):
        began = time.monotonic()
        argv = [sys.executable, "-B", agent.__file__, "--root", str(room.root), "--stdin", *options, command]
        done = subprocess.run(argv, input=json.dumps({"leg": {"command": SLOW}}).encode(), capture_output=True, timeout=40, check=False)
        return json.loads(done.stdout.decode().split(agent.MARK)[1])["error"], time.monotonic() - began

    error, spent = go("--limit=1")
    assert "時間内" in error and spent < 15
    (room.root / "stop").touch()
    error, spent = go("--limit=60")
    assert "停止" in error and spent < 15


@pytest.mark.parametrize("upload", [False, True])
def test_a_slow_url_is_cut_at_the_limit(tmp_path, upload):
    """1 回の待ちが短くても、少しずつ進む相手だと全体はいくらでも延びる。"""
    class Trickle(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "100000")
            self.end_headers()
            try:
                for _ in range(200):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass

        def do_PUT(self):
            time.sleep(8)

    part = {"name": agent.part_name(0), "bytes": 100_000, "sha256": "0" * 64}
    (tmp_path / part["name"]).write_bytes(b"y" * 100_000 if upload else b"")
    with serve(Trickle) as base:
        began = time.monotonic()
        with pytest.raises(JobError):
            agent.move_all({"urls": [base]}, [part], tmp_path, tmp_path / "ready", upload, limit=began + 1.5)
        assert time.monotonic() - began < 6


def test_a_wait_between_tries_ends_with_the_order(tmp_path):
    part = {"name": agent.part_name(0), "bytes": 1, "sha256": "0" * 64}
    orders = []

    def check():
        orders.append(1)
        if len(orders) > 1:
            raise KeyError("stop")

    began = time.monotonic()
    fail = {"command": [sys.executable, "-c", "raise SystemExit(1)", "{file}", "{name}"]}
    with pytest.raises(KeyError):
        agent.move_all(fail, [part], tmp_path, None, True, wait=30, check=check)
    assert time.monotonic() - began < 10
