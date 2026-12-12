"""The shell's locale must not decide whether a file or a pipe can carry Japanese text."""
import json
import os
import subprocess
import sys

import pytest

from orpheus_catalog import capabilities_cli, console


def _run(module, *args, encoding="cp1252", stdout=subprocess.PIPE):
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": encoding}
    return subprocess.run([sys.executable, "-m", module, *args], env=env,
                          stdout=stdout, stderr=subprocess.PIPE, timeout=60)


@pytest.mark.parametrize("encoding", ["cp932", "cp1252"])
def test_catalog_json_and_errors_are_utf8_on_legacy_streams(encoding):
    found = _run("orpheus_catalog.capabilities_cli", "show", "mv.song", encoding=encoding)
    assert found.returncode == 0, found.stderr
    assert "歌詞" in json.loads(found.stdout.decode("utf-8"))["result"]["summary"]
    missing = "mv.架空🌙"
    result = _run("orpheus_catalog.capabilities_cli", "show", missing, encoding=encoding)
    assert result.returncode == 2 and not result.stdout
    error = json.loads(result.stderr.decode("utf-8"))["error"]
    assert missing in json.dumps(error, ensure_ascii=False)


@pytest.mark.parametrize("module, args", [
    ("orpheus_catalog.capabilities_cli", ["docs", "mv.song", "--text"]),
    ("mv_pipeline.start", ["--help"]),
    ("mv_pipeline.cli", ["--help"]),
])
def test_human_output_is_readable_when_redirected(module, args):
    result = _run(module, *args)
    assert result.returncode == 0, result.stderr
    assert "歌詞" in result.stdout.decode("utf-8")


def test_catalog_does_not_retry_a_disconnected_pipe_when_python_exits():
    reader, writer = os.pipe()
    os.close(reader)
    try:
        result = _run("orpheus_catalog.capabilities_cli", "workflows", stdout=writer)
    finally:
        os.close(writer)
    assert result.returncode == 1
    assert result.stderr == b""


def test_caller_supplied_streams_are_not_reconfigured(monkeypatch):
    class Recorder:
        def reconfigure(self, **kwargs):
            raise AssertionError("Caller owns its stream")

        def write(self, text):
            parts.append(text)

        def flush(self):
            pass

    parts = []
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", Recorder())
        console.configure_output()
        assert capabilities_cli.main(["validate"]) == 0
    assert json.loads("".join(parts))["ok"]
