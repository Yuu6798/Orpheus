"""The four independent wheels must implement the same file and directory guarantees."""

import importlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture(params=["daedalus", "aether", "athena", "terpsichore"])
def engine(request, monkeypatch):
    name = request.param
    monkeypatch.syspath_prepend(str(TOOLS / name / "src"))
    api = importlib.import_module(name + (".jobs" if name == "terpsichore" else ".contract"))
    start = api.new_output if name == "terpsichore" else api.destination
    return name, start, api.write, importlib.import_module(name + "._staging")


def _link(path, target):
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_json_bytes_fsync_and_failed_publication_leave_no_partial_json(engine, tmp_path, monkeypatch):
    name, _, write, _ = engine
    path = tmp_path / "data.json"
    data = {"z": [1.25], "a": "日本語"}
    expected = (
        '{\n  "z": [\n    1.25\n  ],\n  "a": "日本語"\n}\n'
        if name == "terpsichore"
        else '{"a":"日本語","z":[1.25]}\n'
    ).encode()
    first = [] if name == "terpsichore" else [path]
    if first:
        path.write_bytes(b"previous")
    fsync = os.fsync
    calls = []

    def checkpoint(fd):
        tmp, = tmp_path.glob("*.tmp")
        assert os.path.samestat(os.fstat(fd), tmp.stat())
        assert tmp.read_bytes() == expected
        if first:
            assert path.read_bytes() == b"previous"
        else:
            assert not path.exists()
        fsync(fd)
        calls.append(tmp)
        if len(calls) == 1:
            raise OSError("simulated failed sync")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", checkpoint)
        with pytest.raises(OSError, match="failed sync"):
            write(path, data)
        assert list(tmp_path.iterdir()) == first
        write(path, data)
    assert len(calls) == 2 and list(tmp_path.iterdir()) == [path]
    if name == "terpsichore":
        with pytest.raises(FileExistsError):
            write(path, {"changed": True})
    assert path.read_bytes() == expected and not list(tmp_path.glob("*.tmp"))


def test_staging_ownership_reservation_and_clean_commit(engine, tmp_path):
    name, start, write, staging = engine
    target = tmp_path / "out"
    with start(target) as work:
        assert work.name == "take" and work.parent.name.startswith(f".{name}-")
        owner = json.loads((work.parent / ".owner.json").read_bytes())
        assert owner == {"pid": os.getpid(), "host": socket.gethostname(), "created_ns": owner["created_ns"]}
        assert 0 < owner["created_ns"] <= time.time_ns()
        assert not target.exists()
        with pytest.raises(ValueError, match="already in use"), start(tmp_path / "." / "out"):
            pytest.fail("second writer")
        # A second process using the same OS lock must fail without ever opening the output.
        command = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from orpheus_catalog._storage import try_lock
with try_lock(Path(sys.argv[2])) as held:
    assert not held
"""
        subprocess.run(
            [sys.executable, "-c", command, str(TOOLS.parent / "src"), str(staging._lock_path(target))],
            check=True, timeout=15,
        )
        write(work / "payload.json", {"ok": True})
        before = (work / "payload.json").read_bytes()
    assert list(tmp_path.iterdir()) == [target]
    assert list(target.iterdir()) == [target / "payload.json"]
    assert (target / "payload.json").read_bytes() == before
    with pytest.raises(ValueError, match="empty"), start(target):
        pytest.fail("a nonempty output must never be replaced")


def test_crash_recovery_is_local_conservative_and_never_follows_links(engine, tmp_path):
    name, start, _, staging = engine
    target = tmp_path / "result"
    prefix = f".{name}-"
    # Bypass all context-manager cleanup. The OS must release the output lock on its own.
    crash = """
import importlib, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
staging = importlib.import_module(sys.argv[2] + "._staging")
with staging.output_folder(Path(sys.argv[3]), "." + sys.argv[2] + "-", os.replace) as work:
    fsync = os.fsync
    def interrupt(fd):
        fsync(fd)
        print(os.getpid(), flush=True)
        os._exit(19)
    os.fsync = interrupt
    staging.write_parts(work / "partial.json", (b'{"ready":true}',))
"""
    proc = subprocess.run(
        [sys.executable, "-c", crash, str(TOOLS / name / "src"), name, str(target)],
        stdout=subprocess.PIPE, timeout=20,
    )
    assert proc.returncode == 19
    # Windows venv launchers can have a different PID from the interpreter doing the work.
    worker = int(proc.stdout)
    leftover, = tmp_path.glob(prefix + "*")
    marker = leftover / ".owner.json"
    info = json.loads(marker.read_bytes())
    assert info["pid"] == worker and staging._dead(worker) and not staging._dead(os.getpid())
    tmp, = (leftover / "take").glob("*.tmp")
    assert tmp.read_bytes() == b'{"ready":true}'
    assert not (leftover / "take" / "partial.json").exists()
    assert not target.exists()
    old = dict(info, created_ns=time.time_ns() - 120 * 10**9)

    def folder(label, **changes):
        path = tmp_path / (prefix + label)
        path.mkdir()
        (path / ".owner.json").write_text(json.dumps({**old, **changes}), encoding="utf-8")
        return path

    live = folder("live", pid=os.getpid())
    fresh = folder("fresh", created_ns=info["created_ns"])
    foreign = folder("foreign", host=info["host"] + "-remote")
    future = folder("future", created_ns=time.time_ns() + 10**12)
    broken = folder("corrupt")
    (broken / ".owner.json").write_bytes(b"{")
    duplicate = folder("duplicate")
    (duplicate / ".owner.json").write_text('{"pid":1,' + json.dumps(old)[1:], encoding="utf-8")
    unmarked = folder("unknown")
    (unmarked / ".owner.json").unlink()
    invalid = folder("invalid", pid=True)
    external = tmp_path / "other"
    external.mkdir()
    (external / ".owner.json").write_text(json.dumps(old), encoding="utf-8")
    (external / "safe").write_bytes(b"do not follow")
    link = tmp_path / (prefix + "link")
    _link(link, external)
    linked_marker = folder("linked-marker")
    (linked_marker / ".owner.json").unlink()
    if sys.platform == "win32":
        (linked_marker / ".owner.json").hardlink_to(external / ".owner.json")
    else:
        (linked_marker / ".owner.json").symlink_to(external / ".owner.json")
    _link(leftover / "take" / "nested", external)
    marker.write_text(json.dumps(old), encoding="utf-8")
    with start(target) as work:
        assert not leftover.exists()
        protected = [live, fresh, foreign, future, broken, duplicate, unmarked, invalid, link, linked_marker]
        assert all(p.is_dir() for p in protected)
        assert (link / "safe").read_bytes() == b"do not follow"
        (work / "ok").touch()
    assert list(target.iterdir()) == [target / "ok"]


def test_unavailable_recovery_and_body_failure_leave_existing_empty_target_alone(engine, tmp_path, monkeypatch):
    name, start, _, staging = engine
    target = tmp_path / "out"
    target.mkdir()
    old = tmp_path / f".{name}-unavailable"
    old.mkdir()
    real = staging.shutil.rmtree

    def refuse(path, *args, **kwargs):
        if Path(path) == old:
            raise PermissionError("busy")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(staging, "_abandoned", lambda *args: True)
    monkeypatch.setattr(staging.shutil, "rmtree", refuse)
    with pytest.raises(RuntimeError, match="cancelled"), start(target) as work:
        (work / "unfinished").touch()
        raise RuntimeError("cancelled")
    assert set(tmp_path.iterdir()) == {old, target}
    assert not list(target.iterdir())
    with start(target) as work:
        (work / "done").touch()
    assert (target / "done").exists()
