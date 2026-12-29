"""長い外部処理のログが、終わる前から読め、強制終了でも残ること。"""

import subprocess
import sys
import time

import pytest

from mv_pipeline import adapter_process, process
from mv_pipeline.io import RecoveryError, run
from mv_pipeline.live_log import LiveLog


def wait_for(path, text, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if path.is_file() and text in path.read_text(encoding="utf-8", errors="replace"):
            return
        time.sleep(0.02)
    pytest.fail(f"{text!r} did not reach the log")


def test_log_survives_a_killed_parent(tmp_path):
    log = tmp_path / "render.log"
    child = "import sys,time\nprint('一つ目', flush=True)\nprint('二つ目', file=sys.stderr, flush=True)\ntime.sleep(30)"
    parent = ("import sys\nfrom pathlib import Path\nfrom mv_pipeline.io import run\n"
              "run([sys.executable, '-c', sys.argv[1]], log=Path(sys.argv[2]))")
    owner = subprocess.Popen([sys.executable, "-c", parent, child, str(log)])
    try:
        wait_for(log, "二つ目")
        assert owner.poll() is None and "一つ目" in log.read_text(encoding="utf-8")
    finally:
        owner.kill()
        owner.wait(20)
    text = log.read_text(encoding="utf-8")
    assert "一つ目" in text and "二つ目" in text


def test_finished_log_keeps_the_documented_order(tmp_path):
    log = tmp_path / "out.log"
    script = ("import sys\nprint('err', file=sys.stderr, flush=True)\nimport time; time.sleep(0.2)\nprint('out', flush=True)")
    assert run([sys.executable, "-c", script], log=log) == "out\n"
    assert log.read_text(encoding="utf-8") == "out\nerr\n"


def test_launch_failure_keeps_the_previous_log(tmp_path):
    log = tmp_path / "out.log"
    log.write_text("前回", encoding="utf-8")
    with pytest.raises(RecoveryError) as caught:
        run([tmp_path / "absent-program"], log=log)
    assert caught.value.recovery_code == "DEPENDENCY_ERROR"
    assert log.read_text(encoding="utf-8") == "前回"


def test_split_characters_and_newlines_are_joined(tmp_path):
    log = LiveLog(tmp_path / "log", newline="\n")
    log.open()
    data = "声\r\n次".encode()
    for i in range(len(data)):
        log.feed("stdout", data[i:i + 1])
    log.feed("stdout", b"", final=True)
    log.finish("使われない（1 本だけなら届いた順のまま）")
    assert (tmp_path / "log").read_bytes() == "声\n次".encode()


def test_append_and_heading(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b"$ command\n")
    log = LiveLog(path, append=True, newline="\n")
    log.open()
    log.feed("stderr", b"b\n")
    log.feed("stdout", b"a\n")
    log.finish("a\nb\n", head="timeout\n")
    assert path.read_bytes() == b"$ command\ntimeout\na\nb\n"


def test_adapter_timeout_log_starts_with_the_reason(tmp_path):
    log = tmp_path / "adapter.log"
    with pytest.raises(RecoveryError):
        adapter_process.run([sys.executable, "-c", "import time;print('途中', flush=True);time.sleep(9)"], 1.5, log, "アダプタ")
    assert log.read_text(encoding="utf-8") == "timeout after 1.5 s\n途中\n"


def test_cli_says_where_the_whole_log_is(tmp_path, monkeypatch, capsys):
    from mv_pipeline import cli

    log = tmp_path / "long.log"
    script = "import sys;sys.stderr.write('x'*4000);sys.exit(3)"
    monkeypatch.setitem(cli.GROUP_COMMANDS, "audio", lambda args: run([sys.executable, "-c", script], log=log))
    assert cli.main(["audio", "end", "unused.wav"]) == 1
    text = capsys.readouterr().err
    assert text.startswith("Error: ") and text.splitlines()[-1] == f"ログの全文  {log}"
    assert len(log.read_text(encoding="utf-8")) == 4000


def test_interrupt_while_waiting_leaves_the_partial_log(tmp_path, monkeypatch):
    log = LiveLog(tmp_path / "log")

    def interrupted(output, timeout):
        wait_for(log.path, "途中")
        raise KeyboardInterrupt

    monkeypatch.setattr(process, "_communicate", interrupted)
    child = [sys.executable, "-X", "utf8", "-c", "import time;print('途中', flush=True);time.sleep(9)"]
    with pytest.raises(KeyboardInterrupt):
        process.capture(child, None, None, 30, log=log)
    assert "途中" in log.path.read_text(encoding="utf-8")
