"""The producer is injected here so a different result can be forced without modifying engine files."""

import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest

from aether import cli, contract


@pytest.fixture
def spec(tmp_path):
    path = tmp_path / "設計.json"
    contract.write(path, dict(schema_version=contract.SPEC, cameras="cameras.json", stage="部屋.ply"))
    (tmp_path / "部屋.ply").write_bytes(b"stage bytes")
    (tmp_path / "cameras.json").write_bytes(b"{}")
    return path


def produce(command, design, folder):
    assert command == "stage"
    assert design.files["spec.json"].parent == folder / "source"
    (folder / "test.bin").write_bytes(design.files[design.data["stage"]].read_bytes())
    return {"frames": 1}


def test_seal_relocate_and_freeze(spec, tmp_path):
    ref = tmp_path / "stage"
    result = contract.build("stage", spec, ref, produce)
    assert result == {"frames": 1, "accepted": False}
    manifest = contract.read(ref / "manifest.json")
    assert manifest["schema_version"] == contract.MANIFEST
    assert manifest["accepted"] is False
    assert set(manifest["inputs"]) == {"spec.json", "cameras.json", "部屋.ply"}
    assert manifest["files"]["test.bin"] == manifest["inputs"]["部屋.ply"]
    assert "contract.py" in manifest["code"]
    info = manifest["environment"].copy()
    env_sha = info.pop("sha256")
    assert env_sha == hashlib.sha256(contract.canonical(info).encode()).hexdigest()
    assert str(tmp_path) not in contract.canonical(manifest)
    sealed = contract.hashes(ref)
    assert contract.verify(ref, spec)["technical_pass"]
    frozen = tmp_path / "frozen"
    assert contract.freeze(spec, ref, frozen, produce)["identical"]
    snapshot = contract.hashes(frozen)
    moved = frozen.rename(tmp_path / "別の場所")
    spec.unlink()
    assert contract.verify(moved)["frozen"]
    again = tmp_path / "again"
    assert contract.replay(moved / "take/source/spec.json", moved, again, produce)["identical"]
    assert sealed == contract.hashes(ref) == contract.hashes(again)
    assert snapshot == contract.hashes(moved)
    (moved / "src/aether/cli.py").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="file mismatch"):
        contract.verify(moved)


def test_agent_cli_handles_parse_and_runtime_errors(spec, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    assert cli.main(["render"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "ARGUMENT_ERROR"
    assert cli.main(["render", "spec.json", "out", "--backnd", "numpy"]) == 2
    assert "--backend" in json.loads(capsys.readouterr().err)["error"]["details"]["candidates"]
    assert cli.main(["verify", str(tmp_path / "missing")]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "TOOL_ERROR"
    monkeypatch.setattr(cli, "produce", produce)
    assert cli.main(["stage", str(spec), str(tmp_path / "output")]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["accepted"] is False


def test_cli_exit_codes_and_mismatch(spec, tmp_path, monkeypatch, capsys):
    def changed(command, design, folder):
        (folder / "test.bin").write_bytes(b"other")
        return {}

    def run(args, expected):
        assert cli.main([str(arg) for arg in args]) == expected
        stdout, stderr = capsys.readouterr()
        report = json.loads(stderr if expected == 2 else stdout)
        assert report["accepted"] is False and report["ok"] is (expected == 0)
        return report

    monkeypatch.setattr(cli, "produce", produce)
    ref = tmp_path / "ref"
    run(["stage", spec, ref], 0)
    run(["verify", ref, "--spec", spec], 0)
    monkeypatch.setattr(cli, "produce", changed)
    bad = run(["replay", spec, ref, tmp_path / "other"], 1)
    assert bad["changed"] == ["manifest.json", "test.bin"]
    run(["freeze", spec, ref, tmp_path / "bundle"], 2)
    assert not (tmp_path / "bundle").exists()
    (ref / "unexpected").write_bytes(b"")
    run(["verify", ref], 2)


@pytest.mark.parametrize("field", ["code", "environment", "inputs", "accepted", "context_sha256", "schema_version"])
def test_modified_manifest(spec, tmp_path, field):
    ref = tmp_path / "sealed"
    contract.build("stage", spec, ref, produce)
    path = ref / "manifest.json"
    contract.write(path, {**contract.read(path), field: True})
    with pytest.raises(ValueError):
        contract.verify(ref)


def test_snapshots_independent_and_existing_output_preserved(spec, tmp_path):
    ref = tmp_path / "ref"
    contract.build("stage", spec, ref, produce)
    (tmp_path / "部屋.ply").write_bytes(b"changed")
    assert contract.verify(ref)["technical_pass"]
    with pytest.raises(ValueError, match="input mismatch"):
        contract.verify(ref, spec)
    with pytest.raises(ValueError, match="new or empty"):
        contract.build("stage", spec, ref, produce)
    assert (ref / "test.bin").read_bytes() == b"stage bytes"


@pytest.mark.parametrize("change", ["snapshot", "extra", "removed", "original"])
def test_failed_snapshot_is_not_published(spec, tmp_path, change):
    def bad(command, design, folder):
        if change == "original":
            (tmp_path / "部屋.ply").write_bytes(b"new input")
        elif change == "extra":
            (folder / "source" / "unexpected").write_bytes(b"added")
        elif change == "removed":
            design.files["部屋.ply"].unlink()
        else:
            design.files["部屋.ply"].write_bytes(b"modified")
        return {}

    with pytest.raises(ValueError, match="changed"):
        contract.build("stage", spec, tmp_path / "out", bad)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name", ["", ".", "..", "x/../y", "/a", "d:/a", "a\\b", "a.", "a//b", "COM1", "NUL.png"])
def test_paths(name):
    with pytest.raises(ValueError, match="unsafe"):
        contract.relative(name)


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', '{"x":1e309}', '{"x":NaN}', "[]", '{"schema_version":"old"}'])
def test_bad_json(spec, raw):
    spec.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        contract.Design.load(spec, "stage")


def test_missing_optional_backend_does_not_affect_default_and_cannot_publish(
    character, tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, "numba", None)
    assert cli.main(["render", str(character), str(tmp_path / "base")]) == 0
    assert contract.read(tmp_path / "base/render.json")["backend"] == "numpy"
    target = tmp_path / "fast"
    assert cli.main(["render", str(character), str(target), "--backend", "numba"]) == 2
    assert "--extra fast" in capsys.readouterr().err
    assert not target.exists()


def test_independence_and_commands():
    for path in Path(contract.ENGINE).rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert name.split(".")[0] not in {"mv_pipeline", "daedalus", "terpsichore", "random"}
                assert name != "time" or path.name == "waiting.py"
    help_text = cli.parser().format_help()
    for cmd in ("demo", "bake", "stage", "render", "verify", "replay", "freeze"):
        assert cmd in help_text
