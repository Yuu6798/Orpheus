"""複数ファイルの置き換えの途中でプロセスが止まっても、次の実行の初めに前の組へ戻ること。"""
import os
import subprocess
import sys

import pytest

from mv_pipeline.publish import JOURNAL, stage_outputs

NAMES = ("a.txt", "b.txt", "record.json")
KILLED = """
import os, sys
from pathlib import Path
from mv_pipeline import publish
root, stop = Path(sys.argv[1]), int(sys.argv[2])
real, count = os.replace, 0
def replace(a, b):
    global count
    if Path(b).name != "journal.json":
        if count == stop:
            os._exit(9)
        count += 1
    real(a, b)
targets = [root / n for n in ("a.txt", "b.txt", "record.json")]
with publish.stage_outputs(targets, prefix=".t-") as new:
    for t in targets:
        (new / t.name).write_text("new " + t.name)
    publish.os.replace = replace
    if stop == 3:                                  # 全部を置き換えた後、控えを消す直前
        publish.Path.unlink = lambda *_, **__: os._exit(9)
"""


def _write(folder, text, names=NAMES):
    with stage_outputs([folder / name for name in names], prefix=".t-") as new:
        for name in names:
            (new / name).write_text(f"{text} {name}")


def _state(folder):
    return {p.name: p.read_text() for p in folder.iterdir() if p.is_file()}


def _kill(folder, stop):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    assert subprocess.run([sys.executable, "-c", KILLED, str(folder), str(stop)], env=env).returncode == 9


@pytest.mark.parametrize("stop", [0, 1, 2])
@pytest.mark.parametrize("existing", [NAMES, ("b.txt",), ()])
def test_killed_group_is_put_back_by_the_next_run(tmp_path, stop, existing):
    for name in existing:
        (tmp_path / name).write_text(f"old {name}")
    before = _state(tmp_path)
    _kill(tmp_path, stop)
    assert (stop == 0) == (_state(tmp_path) == before)          # 途中で止まると、組が混ざっている
    with pytest.raises(RuntimeError):                          # 次の実行が書く前に止まっても、前の組は戻っている
        with stage_outputs([tmp_path / name for name in NAMES], prefix=".t-"):
            assert _state(tmp_path) == before
            raise RuntimeError
    assert _state(tmp_path) == before and not list(tmp_path.glob(".t-*"))


@pytest.mark.parametrize("existing", [NAMES, ("b.txt",), ()])
@pytest.mark.parametrize("removed", [False, True])
def test_a_group_replaced_completely_before_the_kill_is_kept(tmp_path, existing, removed):
    for name in existing:
        (tmp_path / name).write_text(f"old {name}")
    _kill(tmp_path, 3)
    if removed:                                                # 次の実行の前に、利用者が 1 つ消した
        (tmp_path / "a.txt").unlink()
    after = _state(tmp_path)
    assert all(text.startswith("new ") for text in after.values()) and len(after) == 3 - removed
    with pytest.raises(RuntimeError):
        with stage_outputs([tmp_path / name for name in NAMES], prefix=".t-"):
            raise RuntimeError
    assert _state(tmp_path) == after and not list(tmp_path.glob(".t-*"))


def test_later_edits_are_kept_with_the_backups(tmp_path):
    _write(tmp_path, "old")
    _kill(tmp_path, 1)
    (tmp_path / "a.txt").write_text("edited by hand")
    with pytest.warns(UserWarning, match="前の版"):
        with stage_outputs([tmp_path / "other.txt"], prefix=".t-") as new:
            (new / "other.txt").write_text("x")
    assert (tmp_path / "a.txt").read_text() == "edited by hand"
    kept, = tmp_path.glob(".t-*/old/a.txt")
    assert kept.read_text() == "old a.txt"
    _write(tmp_path, "next")                                   # 2 回目は警告を繰り返さない
    assert _state(tmp_path)["a.txt"] == "next a.txt" and kept.is_file()


def test_running_group_and_other_prefixes_are_left_alone(tmp_path):
    _write(tmp_path, "old")
    with stage_outputs([tmp_path / "a.txt"], prefix=".t-") as new:
        (new / "a.txt").write_text("outer")
        (new.parent / JOURNAL).write_text("{}")                # 動いている組の控えに見せる
        _write(tmp_path, "inner", ("b.txt",))
        assert new.is_dir()
    assert _state(tmp_path)["a.txt"] == "outer a.txt"[:5] and _state(tmp_path)["b.txt"] == "inner b.txt"
    _kill(tmp_path, 1)
    with stage_outputs([tmp_path / "z.txt"], prefix=".other-") as new:
        (new / "z.txt").write_text("z")
    assert len(list(tmp_path.glob(".t-*"))) == 1
