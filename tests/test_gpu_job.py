"""Only local, synthetic handoffs. No renderer, account, or network needed."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "gpu_job" / "run.py"
SETTINGS = json.loads(SCRIPT.with_name("example.json").read_text(encoding="utf-8"))


@pytest.fixture
def app():
    spec = importlib.util.spec_from_file_location("rehearsal", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def inputs(tmp_path):
    a = tmp_path / "first.bin"
    b = tmp_path / "second.bin"
    a.write_bytes(bytes(range(64)))
    b.write_bytes(b"two")
    return [a, b]


def test_cli_round_trip(tmp_path, inputs):
    def run(*args, error=False):
        output = subprocess.run([sys.executable, str(SCRIPT), *args], check=False, timeout=30,
                                capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
        if error:
            assert output.returncode == 2 and "Traceback" not in output.stderr
        else:
            assert output.returncode == 0, output.stderr
            return json.loads(output.stdout)

    job, result = tmp_path / "job", tmp_path / "received"
    plan = run("pack", "--settings", SCRIPT.with_name("example.json"), "--input", inputs[0],
               "--input", inputs[1], "--out", job)
    assert plan["local_only"] and plan["state"] == "ready" and plan["bytes"] == 67
    assert plan["units"] == 8 and len(plan["files"]) == 2
    assert plan == run("status", job)
    for bad in ("", plan["digest"][:-1]):
        run("simulate", job, "--confirm", bad, error=True)
    run("collect", job, "--out", result, error=True)
    assert not result.exists()
    summary = run("simulate", job, "--confirm", plan["digest"])
    assert summary == {**plan, "state": "completed"}
    assert run("status", job) == run("stop", job) == run("collect", job, "--out", result) == summary
    assert json.loads((result / "receipt.json").read_text()) == summary
    for i, path in enumerate(inputs):
        assert (result / f"{i:03d}.bin").read_bytes() == path.read_bytes()
        assert path.name not in (result / "receipt.json").read_text()
    run("simulate", job, "--confirm", plan["digest"], error=True)
    run("collect", job, "--out", result, error=True)


def test_accounting_ceil_once_per_direction(app):
    opts = {**SETTINGS, "max_seconds": 60}
    assert app.estimate(opts, app.CHUNK) == 5
    assert app.estimate(opts, app.CHUNK + 1) == 7
    assert app.estimate({**opts, "max_seconds": 61, "max_units": 10}, app.CHUNK + 1) == 10


@pytest.mark.parametrize("change", [
    {"max_bytes": 66}, {"max_units": 7}, {"max_seconds": True}, {"units_per_mib": 0},
    {"valid_seconds": -1}, {"units_per_minute": 0.5}, {"command": "unexpected"},
])
def test_reject_before_pack(app, inputs, tmp_path, change):
    target = tmp_path / "job"
    with pytest.raises(app.JobError):
        app.pack(target, {**SETTINGS, **change}, inputs)
    assert not target.exists()


def test_invalid_or_duplicate_sources(app, inputs, tmp_path):
    target = tmp_path / "job"
    empty = tmp_path / "empty"
    empty.touch()
    same = tmp_path / "duplicate"
    os.link(inputs[0], same)
    for bad in ([], [empty], [tmp_path], [target], [inputs[0], same], inputs * 33):
        with pytest.raises(app.JobError):
            app.pack(target, SETTINGS, bad)
    assert not target.exists()


def test_job_specific_decision_and_one_start(app, inputs, tmp_path):
    job, second = tmp_path / "job", tmp_path / "second"
    first = app.pack(job, SETTINGS, inputs)
    other = app.pack(second, SETTINGS, inputs)
    assert first["digest"] != other["digest"]
    with pytest.raises(app.JobError):
        app.simulate(job, other["digest"])
    assert app.status(job) == first

    def launch(_):
        try:
            return app.simulate(job, first["digest"])["state"]
        except (OSError, app.JobError):
            return "refused"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(launch, range(4)))
    assert sorted(results) == ["completed", "refused", "refused", "refused"]


def test_before_and_midflight_stop(app, inputs, tmp_path, monkeypatch):
    job = tmp_path / "job"
    first = app.pack(job, SETTINGS, inputs)
    assert app.stop(job) == app.stop(job) == {**first, "state": "stopped"}
    with pytest.raises(app.JobError):
        app.simulate(job, first["digest"])
    assert not (job / "claim").exists()
    other = tmp_path / "other"
    second = app.pack(other, SETTINGS, inputs)
    original = app.transfer

    def interrupt(*args):
        assert app.status(other)["state"] == "running"
        copied = original(*args)
        assert app.stop(other)["state"] == "stopped"
        return copied

    monkeypatch.setattr(app, "transfer", interrupt)
    with pytest.raises(app.JobError):
        app.simulate(other, second["digest"])
    assert app.status(other)["state"] == "stopped"
    assert not list((other / "final").glob("*.bin"))
    with pytest.raises(app.JobError):
        app.collect(other, tmp_path / "result")


def test_crossing_a_second_does_not_consume_a_one_second_window(app, inputs, tmp_path, monkeypatch):
    now = [100_995]
    monkeypatch.setattr(app, "time", SimpleNamespace(time_ns=lambda: now[0] * 1_000_000, monotonic=lambda: now[0] / 1000))
    job = tmp_path / "job"
    plan = app.pack(job, {**SETTINGS, "valid_seconds": 1, "max_seconds": 1}, inputs)
    assert plan["expires_ms"] == 101_995
    now[0] += 10
    assert app.status(job)["state"] == "ready"
    now[0] = plan["expires_ms"] - 1
    assert app.status(job)["state"] == "ready"
    now[0] += 1
    assert app.status(job)["state"] == "expired"


def test_elapsed_wall_time_countdown_matches_status(app, inputs, tmp_path, monkeypatch):
    now = [100_995]
    monkeypatch.setattr(app, "time", SimpleNamespace(time_ns=lambda: now[0] * 1_000_000, monotonic=lambda: 0))
    job = tmp_path / "job"
    plan = app.pack(job, {**SETTINGS, "max_seconds": 1}, inputs)
    original = app.transfer

    def advance(*args):
        now[0] += 999
        assert app.status(job)["state"] == "running"
        copied = original(*args)
        now[0] += 1
        assert app.status(job)["state"] == "timed_out"
        return copied

    monkeypatch.setattr(app, "transfer", advance)
    with pytest.raises(app.JobError):
        app.simulate(job, plan["digest"])
    assert app.status(job)["state"] == "timed_out"
    assert not list((job / "final").glob("*.bin"))


@pytest.mark.parametrize("mode", ["before", "expired", "timed_out"])
def test_deadlines(app, inputs, tmp_path, monkeypatch, mode):
    now = [100_995, 0]
    monkeypatch.setattr(app, "time", SimpleNamespace(time_ns=lambda: now[0] * 1_000_000, monotonic=lambda: now[1]))
    job = tmp_path / "job"
    plan = app.pack(job, SETTINGS, inputs)
    original = app.transfer

    def advance(*args):
        value = original(*args)
        if mode == "expired":
            now[0] = plan["expires_ms"]
        else:
            now[1] = SETTINGS["max_seconds"]
        return value

    if mode == "before":
        now[0] = plan["expires_ms"]
    monkeypatch.setattr(app, "transfer", advance)
    with pytest.raises(app.JobError):
        app.simulate(job, plan["digest"])
    assert app.status(job)["state"] == ("expired" if mode == "before" else mode)
    assert not list((job / "final").glob("*.bin"))
    assert (job / "claim").exists() == (mode != "before")


@pytest.mark.parametrize("problem", ["payload", "extra", "larger", "smaller", "settings", "record", "state"])
def test_no_partial_collection(app, inputs, tmp_path, problem):
    job, result = tmp_path / "job", tmp_path / "result"
    plan = app.pack(job, SETTINGS, inputs)
    if problem == "settings":
        record = app.document(job / "job.json")
        record["settings"]["max_units"] += 1
        save(job / "job.json", record)
    if problem == "payload":
        (job / "payload" / "001.bin").write_bytes(b"bad")
    if problem in ("settings", "payload"):
        with pytest.raises(app.JobError):
            app.simulate(job, plan["digest"])
        assert app.status(job)["state"] == ("ready" if problem == "settings" else "failed")
    else:
        app.simulate(job, plan["digest"])
        if problem == "extra":
            (job / "final" / "unused").touch()
        elif problem == "state":
            save(job / "final" / "state.json", {"state": "completed", "digest": "0" * 64})
        else:
            (job / "final" / "001.bin").write_bytes({"larger": b"more", "smaller": b"x", "record": b"bad"}[problem])
    with pytest.raises(app.JobError):
        app.collect(job, result)
    assert not result.exists()
    assert not list(tmp_path.glob(".rehearse-*"))


def test_paths_and_invalid_json(app, inputs, tmp_path):
    record = tmp_path / "record.json"
    for bad in ("[]", '{"x":NaN}', '{"x":0,"x":1}', '0' * (app.CHUNK + 1)):
        record.write_text(bad, encoding="utf-8")
        with pytest.raises(app.JobError):
            app.document(record)
    with pytest.raises(app.JobError):
        app.local("//example.invalid/share/file")
    job = tmp_path / "job"
    plan = app.pack(job, SETTINGS, inputs)
    with pytest.raises(app.JobError):
        app.pack(job, SETTINGS, inputs)
    app.simulate(job, plan["digest"])
    with pytest.raises(app.JobError):
        app.collect(job, job / "nested")
    assert not (job / "nested").exists()


def test_reject_symlinks(app, inputs, tmp_path):
    link = tmp_path / "pointer"
    try:
        link.symlink_to(inputs[0])
    except OSError:
        pytest.skip("this system does not allow file symlinks")
    job = tmp_path / "job"
    with pytest.raises(app.JobError):
        app.pack(job, SETTINGS, [link])
    plan = app.pack(job, SETTINGS, inputs)
    (job / "payload" / "000.bin").unlink()
    (job / "payload" / "000.bin").symlink_to(inputs[0])
    with pytest.raises(app.JobError):
        app.simulate(job, plan["digest"])
    assert app.status(job)["state"] == "failed"


def test_only_explicit_input_matches_validated_handoff(app, inputs, tmp_path):
    pytest.importorskip("model3d")
    file = inputs[0]
    artifact = {"name": "report", "step": "camera", "path": str(file.resolve()),
                "bytes": 64, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    doc = {"schema_version": "model3d-handoff/0.1", "created_at": "2026-01-01T00:00:00Z", "run_id": "example",
           "run_dir": str(tmp_path), "run_status": "succeeded", "recipe": {"name": "example", "sha256": "a" * 64},
           "artifact": artifact, "environment": {}, "adopted": None}
    src = tmp_path / "handoff.json"
    job = tmp_path / "job"
    for change in ({"run_status": "needs_review"}, {"recipe": {}}, {"artifact": {**artifact, "bytes": 63}},
                   {"artifact": {**artifact, "sha256": "e" * 64}},
                   {"artifact": {**artifact, "path": "//example.invalid/share/extra"}}):
        save(src, {**doc, **change})
        with pytest.raises(app.JobError):
            app.pack(job, SETTINGS, inputs, [src])
        assert not job.exists()
    save(src, doc)
    with pytest.raises(app.JobError):
        app.pack(job, SETTINGS, inputs[1:], [src])
    plan = app.pack(job, SETTINGS, inputs, [src])
    assert [p["handoff"] for p in plan["files"]] == [True, False]
    assert "environment" not in (job / "job.json").read_text()
    assert len(list((job / "payload").iterdir())) == len(inputs)
