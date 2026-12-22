"""同時実行の排他。使用者の案内・待機・途中で止まった処理の片付け。別のプロセスを実際に動かして確かめる。"""

import json
import os
import subprocess
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path

import pytest

from mv_pipeline import cli, locks
from mv_pipeline.io import RecoveryError, atomic_json, read_json
from mv_pipeline.runner import Runner, project_lock

HOLD = """
import sys, time
from pathlib import Path
from mv_pipeline import locks
with locks.session("mv render"), getattr(locks, sys.argv[1])(Path(sys.argv[2])):
    print("held", flush=True)
    time.sleep(float(sys.argv[3]))
"""


def holder(kind, target, seconds=30.0):
    child = subprocess.Popen([sys.executable, "-c", HOLD, kind, str(target), str(seconds)], stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline().strip() == "held"
    return child


@pytest.fixture(params=["project_lock", "output_lock"])
def kind(request):
    return request.param


def test_blocked_error_names_the_running_command(tmp_path, kind):
    child = holder(kind, tmp_path / "work")
    try:
        with pytest.raises(RecoveryError) as caught, getattr(locks, kind)(tmp_path / "work"):
            pass
    finally:
        child.kill()
        child.wait(20)
    item = caught.value.recovery_inputs[0]
    # Windows の venv の python.exe は、実体の Python を子として起動する
    assert f"PID {item['evidence']['owner']['pid']}" in str(caught.value) and "mv render" in str(caught.value)
    assert item["kind"] == "lock" and item["evidence"]["owner"]["command"] == "mv render"


def test_waits_for_a_running_command_then_continues(tmp_path, kind, capsys):
    child = holder(kind, tmp_path / "work", 1.0)
    began = time.monotonic()
    with locks.session("mv verify", 20), getattr(locks, kind)(tmp_path / "work") as leftover:
        assert leftover is None and time.monotonic() - began > 0.3
    child.wait(20)
    assert "最大 20 秒" in capsys.readouterr().err


def test_a_killed_holder_does_not_need_manual_cleanup(tmp_path, kind):
    child = holder(kind, tmp_path / "work")
    child.kill()
    child.wait(20)
    # 子の子（Windows の venv）が終わるまでの短い間は、まだ持っていることがある
    with locks.session("mv resume", 10), getattr(locks, kind)(tmp_path / "work") as leftover:
        assert leftover["command"] == "mv render"
    with getattr(locks, kind)(tmp_path / "work") as leftover:
        assert leftover is None


def test_released_lock_file_is_the_single_old_byte(tmp_path):
    with project_lock(tmp_path):
        assert (tmp_path / ".lock").stat().st_size > 1
    assert (tmp_path / ".lock").read_bytes() == b"0"


def test_foreign_lock_content_is_kept(tmp_path):
    (tmp_path / ".lock").write_bytes(b"other tool")
    with project_lock(tmp_path):
        pass
    assert (tmp_path / ".lock").read_bytes() == b"other tool"


def test_same_command_can_nest_an_output_but_another_thread_cannot(tmp_path):
    errors = []

    def other():
        try:
            with locks.output_lock(tmp_path / "a.mp4"):
                pass
        except RecoveryError as error:
            errors.append(error.recovery_code)

    with locks.output_lock(tmp_path / "a.mp4"), locks.output_lock(tmp_path / "a.mp4"):
        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
        with locks.output_lock(tmp_path / "b.mp4"):
            pass
    assert errors == ["OUTPUT_LOCKED"] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", ["-1", "nan", "soon"])
def test_wait_must_be_a_duration(tmp_path, monkeypatch, value):
    monkeypatch.setenv(locks.WAIT_ENV, value)
    with pytest.raises(RecoveryError, match=locks.WAIT_ENV), project_lock(tmp_path):
        pass
    monkeypatch.delenv(locks.WAIT_ENV)
    if value != "soon":
        assert cli.main(["--lock-wait", value, "status", str(tmp_path)]) == 2


def test_status_reads_during_a_render_and_says_who_is_running(tmp_path, capsys):
    atomic_json(tmp_path / "job.json", {"stages": {"render": {"status": "running"}}, "current_run_id": None})
    child = holder("project_lock", tmp_path)
    try:
        assert cli.main(["status", str(tmp_path)]) == 0
        out = capsys.readouterr()
        assert json.loads(out.out)["stages"]["render"]["status"] == "running"
        assert "mv render" in out.err
        assert cli.main(["confirm-assets", str(tmp_path)]) == 1
        assert not (tmp_path / "work").exists()
    finally:
        child.kill()
        child.wait(20)
    time.sleep(0.3)
    capsys.readouterr()
    assert cli.main(["status", str(tmp_path)]) == 0
    assert "途中で止まって" in capsys.readouterr().err


def test_status_does_not_create_a_missing_project(tmp_path):
    assert cli.main(["status", str(tmp_path / "typo")]) == 1
    assert not (tmp_path / "typo").exists()


def test_interrupted_stage_is_never_a_cache_hit(tmp_path):
    (tmp_path / "out").write_text("partial", encoding="utf-8")
    from mv_pipeline.io import sha256
    atomic_json(tmp_path / "job.json", {"stages": {"analyze": {"status": "running", "key": "k", "outputs": {"out": sha256(tmp_path / "out")}}},
                                        "current_run_id": None})
    calls = []
    runner = Runner(tmp_path)
    assert runner.job["stages"]["analyze"]["error"].startswith("interrupted")
    runner.execute("analyze", "k", lambda: calls.append(1) or ["out"])
    assert calls == [1] and read_json(tmp_path / "job.json")["stages"]["analyze"]["status"] == "succeeded"


def test_commands_lock_what_they_write_and_reads_do_not(tmp_path):
    def targets(*argv):
        return cli.write_targets(cli.parser().parse_args([str(a) for a in argv]))

    song = tmp_path / "song.wav"
    assert targets("deliver", "join", "a.mp4", "--out", tmp_path / "m.mp4") == [tmp_path / "m.mp4"]
    assert targets("audio", "hits", song) == targets("audio", "hits", song) != targets("audio", "end", song)
    assert targets("gate", "voice", song) == []
    assert targets("song-history", "list", "h.zip") == [] and targets("song-history", "pack", "h.zip", "p") == [Path("h.zip")]
    assert targets("inspect", "cuts", "a.mp4") == []


def test_group_command_refuses_a_concurrent_writer(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setitem(cli.GROUP_COMMANDS, "sheet", lambda args: ran.append(args.out))
    args = Namespace(command="sheet", out=tmp_path / "sheet.png")
    child = holder("output_lock", args.out)
    try:
        with pytest.raises(RecoveryError, match="保存中"):
            cli.group_command(args)
    finally:
        child.kill()
        child.wait(20)
    assert not ran
    with locks.session(wait=10):
        cli.group_command(args)
    assert ran == [args.out]


@pytest.mark.skipif(os.name != "nt", reason="Windows の置き換えだけの制約")
def test_a_reader_does_not_make_the_journal_fail(tmp_path):
    path = tmp_path / "job.json"
    atomic_json(path, {"a": 1})
    reader = path.open("rb")
    timer = threading.Timer(0.3, reader.close)
    timer.start()
    atomic_json(path, {"a": 2})
    timer.join()
    assert read_json(path) == {"a": 2}
