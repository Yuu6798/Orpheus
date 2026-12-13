"""Explicit FFmpeg choices fail closed; defaults fall back only when necessary."""
import subprocess
from pathlib import Path

import pytest

from mv_pipeline import ffmpeg_runtime as runtime
from mv_pipeline import media
from mv_pipeline.io import PipelineError


@pytest.fixture
def binaries(tmp_path, monkeypatch):
    bundle, system = tmp_path / "bundled", tmp_path / "system"
    for path in (bundle, system):
        path.write_text("executable fixture", encoding="utf-8")
        path.chmod(0o755)
    monkeypatch.delenv("ORPHEUS_FFMPEG", raising=False)
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(tmp_path / "unrelated-override"))
    monkeypatch.setattr(runtime, "bundled_ffmpeg", lambda: str(bundle))
    monkeypatch.setattr(runtime.shutil, "which", lambda value: str(system) if value == "ffmpeg" else None)
    return bundle, system


def test_passive_discovery_prefers_bundle_without_processes(binaries, monkeypatch):
    monkeypatch.setattr(runtime, "_probe", lambda *args: pytest.fail("passive discovery ran a process"))
    result = runtime.resolve_ffmpeg()
    assert result["path"] == str(binaries[0]) and result["source"] == "bundled"
    assert result["runnable"] is None and not result["fallbacks"]


def test_blocked_bundle_falls_back_with_a_reason(binaries, monkeypatch):
    monkeypatch.setattr(runtime, "_probe", lambda path, timeout: (None, "execution blocked")
                        if path == str(binaries[0]) else ("6.1.1", None))
    result = runtime.resolve_ffmpeg(probe=True)
    assert result["path"] == str(binaries[1]) and result["runnable"] is True
    assert result["version"] == "6.1.1" and result["fallbacks"][0]["reason"] == "execution blocked"


def test_explicit_system_and_path_override_the_bundle(binaries, monkeypatch):
    monkeypatch.setattr(runtime, "_probe", lambda *args: ("fixture", None))
    monkeypatch.setenv("ORPHEUS_FFMPEG", "system")
    assert media.ffmpeg() == str(binaries[1])
    monkeypatch.setenv("ORPHEUS_FFMPEG", str(binaries[0]))
    assert runtime.resolve_ffmpeg(probe=True)["source"] == "override"
    monkeypatch.setattr(runtime, "_probe", lambda *args: (None, "blocked override"))
    with pytest.raises(PipelineError, match="blocked override"):
        media.ffmpeg()
    monkeypatch.setenv("ORPHEUS_FFMPEG", str(binaries[0].with_name("missing")))
    assert runtime.resolve_ffmpeg()["path"] is None


def test_system_mode_never_uses_the_bundle_when_path_is_missing(binaries, monkeypatch):
    monkeypatch.setenv("ORPHEUS_FFMPEG", "system")
    monkeypatch.setattr(runtime.shutil, "which", lambda value: None)
    result = runtime.resolve_ffmpeg(probe=True)
    assert result["runnable"] is False and result["source"] == "system"


def test_probe_timeout_and_changed_binary_do_not_reuse_success(binaries, monkeypatch):
    runtime._PROBED.clear()
    calls = []
    def run(args, **kwargs):
        calls.append(kwargs["timeout"])
        return subprocess.CompletedProcess(args, 0, "ffmpeg version 9.0.2 fixture\n")
    monkeypatch.setattr(runtime.subprocess, "run", run)
    path = str(binaries[0])
    assert runtime._probe(path, 0.5) == ("9.0.2", None)
    assert runtime._probe(path, 0.5) == ("9.0.2", None)
    assert calls == [0.5]
    Path(path).write_text("changed executable fixture", encoding="utf-8")
    assert runtime._probe(path, 0.5) == ("9.0.2", None) and calls == [0.5, 0.5]
    runtime._PROBED.clear()
    def timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(runtime.subprocess, "run", timeout)
    assert "timed out" in runtime._probe(path, 0.2)[1]


def test_malformed_version_is_an_explained_failure(binaries, monkeypatch):
    runtime._PROBED.clear()
    monkeypatch.setattr(runtime.subprocess, "run", lambda args, **kwargs:
                        subprocess.CompletedProcess(args, 0, "ffmpeg version \n"))
    assert runtime.resolve_ffmpeg(probe=True)["runnable"] is False
    assert "version probe failed" in runtime.resolve_ffmpeg(probe=True)["error"]
