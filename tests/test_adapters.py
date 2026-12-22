import os
import sys

import pytest

from mv_pipeline import cli, demo, pipeline
from mv_pipeline.adapters import external
from mv_pipeline.adapters.external import invoke
from mv_pipeline.io import PipelineError, RecoveryError, atomic_json, read_json


def test_external_adapter_uses_literal_argv_and_declared_output(tmp_path):
    script = tmp_path / "adapter.py"
    script.write_text('import json,sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_text(json.dumps(sys.argv[2:]))\n')
    output = tmp_path / "output.json"
    literal = "$(should-not-run); & echo secret"
    invoke({"tool": "fixture", "version": "1", "argv": [sys.executable, str(script), "{output}", "{audio}", literal]},
           audio="a b.wav", lyrics="lyrics.txt", output=output, log=tmp_path / "log")
    assert read_json(output) == ["a b.wav", literal]


def executable(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (f"{name}.exe" if os.name == "nt" else name)
    path.write_bytes(b"")
    path.chmod(0o755)
    return path


def test_a_name_is_found_in_the_same_environment_then_on_path(tmp_path, monkeypatch):
    own, other = executable(tmp_path / "venv", "aligner"), executable(tmp_path / "path", "aligner")
    monkeypatch.setattr(external.sys, "executable", str(tmp_path / "venv/python"))
    monkeypatch.setenv("PATH", str(other.parent))
    assert external.resolve_executable("aligner") == own
    own.unlink()
    assert external.resolve_executable("aligner") == other
    assert external.resolve_executable(str(other)) == other
    assert external.resolve_executable("{python}") == tmp_path / "venv/python"


@pytest.mark.parametrize("name", ["aligner", "tools/aligner", "./aligner", "missing", "script"])
def test_the_current_folder_and_batch_files_are_never_picked(tmp_path, monkeypatch, name):
    executable(tmp_path, "aligner")
    executable(tmp_path / "tools", "aligner")
    (tmp_path / "path").mkdir()
    (tmp_path / "path/script.cmd").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(tmp_path / "path")]))
    with pytest.raises(RecoveryError, match="実行ファイル") as error:
        external.resolve_executable(name)
    assert error.value.recovery_code == "DEPENDENCY_ERROR"


FAKE_ALIGNER = """import json, sys
from pathlib import Path
analysis = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
state = Path(__file__).with_name('state.txt')
if state.exists() and state.read_text() == 'fail':
    raise SystemExit('stopped halfway')
with Path(__file__).with_name('calls.txt').open('a') as stream:
    stream.write('x')
rows = [{'id': r['id'], 'text': r['text'], 'start_s': i * 1.0, 'end_s': i + .9} for i, r in enumerate(analysis['lyrics'])]
Path(sys.argv[2]).write_text(json.dumps({'audio_sha256': analysis['audio']['sha256'], 'offset_s': 0,
    'tool': {'name': 'fixture', 'version': '1'}, 'lyrics': rows}), encoding='utf-8')
"""


@pytest.fixture
def aligned(tmp_path, monkeypatch):
    root = demo.create(tmp_path / "song", 320, 180)
    script = tmp_path / "aligner.py"
    script.write_text(FAKE_ALIGNER, encoding="utf-8")
    atomic_json(root / "aligner.json", {"tool": "fixture", "version": "1", "argv": ["{python}", str(script), "{analysis}", "{output}"]})
    monkeypatch.setattr(pipeline, "render", lambda root, profile: "rendered")
    return root, script


def test_resume_never_starts_an_adapter_unless_named(aligned, capsys):
    root, script = aligned
    pipeline.run_adapter(root, root / "aligner.json", "alignment")
    provenance = read_json(root / "work/alignment.provenance.json")
    assert provenance["executable"] == str(external.Path(sys.executable))
    before = (root / "analysis.json").read_bytes()
    atomic_json(root / "aligner.json", {**read_json(root / "aligner.json"), "version": "2"})
    assert pipeline.resume(root) == "rendered"
    assert script.with_name("calls.txt").read_text() == "x"
    assert pipeline.resume(root, "alignment") == "rendered"
    assert script.with_name("calls.txt").read_text() == "xx"
    assert pipeline.resume(root, "alignment") == "rendered"              # 同じ設定なら保存済みの結果を使う
    assert script.with_name("calls.txt").read_text() == "xx"
    assert (root / "analysis.json").read_bytes() == before              # 同じ結果なら絵コンテの結び付きも切れない


def test_resume_after_a_failed_adapter_uses_the_same_settings(aligned):
    root, script = aligned
    script.with_name("state.txt").write_text("fail")
    with pytest.raises(PipelineError):
        pipeline.run_adapter(root, root / "aligner.json", "alignment")
    assert read_json(root / "job.json")["stages"]["alignment"]["config_path"] == "aligner.json"
    script.with_name("state.txt").write_text("ok")
    assert cli.main(["resume", str(root), "--from", "alignment"]) == 0
    assert read_json(root / "work/analysis.raw.json")["lyrics"][0]["timing_source"] == "model"


def test_resume_needs_a_recorded_config(aligned):
    with pytest.raises(RecoveryError, match="設定ファイル") as error:
        pipeline.resume(aligned[0], "separation")
    assert error.value.recovery_inputs[0]["id"] == "adapter_config"
