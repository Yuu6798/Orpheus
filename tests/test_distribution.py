"""Source and wheel share data, but a caller's CWD never supplies the runtime contracts."""
import tomllib
from pathlib import Path

import pytest

from mv_pipeline import handoff_assets, io, media, pipeline
from orpheus_catalog import docs_reader, resources, runtime


def test_build_backend_and_shared_dependency_pins_match():
    root = Path(__file__).resolve().parents[1]

    def config(path):
        with (path / "pyproject.toml").open("rb") as stream:
            return tomllib.load(stream)

    main, model = config(root), config(root / "tools/model3d")
    assert main["build-system"] == model["build-system"]
    assert all("==" in pin for pin in main["build-system"]["requires"])

    def dependencies(project):
        return dict(pin.split("==", 1) for pin in project["project"]["dependencies"])

    primary, external = dependencies(main), dependencies(model)
    for name in primary.keys() & external.keys():
        assert primary[name] == external[name], name
    assert f'orpheus-model3d=={model["project"]["version"]}' in main["project"]["optional-dependencies"]["model3d"]


def test_source_layout_and_explicit_docs_override(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert io.REPO == runtime.ROOT == resources.ROOT == root
    assert handoff_assets._CONTRACTS_SCHEMA == root / "contracts/assets.schema.json"
    (tmp_path / "docs").mkdir()
    (tmp_path / "contracts").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ORPHEUS_DOCS_ROOT", raising=False)
    assert docs_reader.docs_root() == root
    monkeypatch.setenv("ORPHEUS_DOCS_ROOT", str(tmp_path))
    assert docs_reader.docs_root() == tmp_path
    assert io.REPO == root


def test_python_distribution_explains_source_only_features(monkeypatch, tmp_path):
    monkeypatch.setattr(io, "REPO", tmp_path)
    with pytest.raises(io.RecoveryError, match="Remotion") as error:
        pipeline.renderer_fingerprint()
    assert error.value.recovery_code == "DEPENDENCY_ERROR"
    result = runtime.RuntimeProbe(root=tmp_path).tool({"name": "remotion"})
    assert result["status"] == "fail" and "pnpm" in result["reason"]


def test_ffprobe_override_works_without_node(monkeypatch, tmp_path):
    monkeypatch.setattr(media, "REPO", tmp_path)
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    assert media._ffprobe_cached("my-ffprobe", None, str(tmp_path)) == ("my-ffprobe", False)
    monkeypatch.setenv("ORPHEUS_FFPROBE", "my-ffprobe")
    assert media.ffprobe() == "my-ffprobe"
    with pytest.raises(io.RecoveryError, match="ORPHEUS_FFPROBE"):
        media._ffprobe_cached(None, None, str(tmp_path))
