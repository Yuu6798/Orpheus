"""Source and wheel share data, but a caller's CWD never supplies the runtime contracts."""
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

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


@pytest.mark.parametrize("tool", ["tools/terpsichore", "tools/daedalus", "tools/aether", "tools/athena"])
def test_independent_tools_share_the_pins_and_cooldown_and_are_watched_by_dependabot(tool):
    """独立した lock でも、numpy 以外の共有する直接依存・ビルド・待機日数は本体とそろえる。"""
    root = Path(__file__).resolve().parents[1]
    paths = ("", tool)
    projects = [tomllib.loads((root / path / "pyproject.toml").read_text(encoding="utf-8")) for path in paths]

    def pins(project):
        groups = [project["project"]["dependencies"], *project["project"].get("optional-dependencies", {}).values(),
                  *project["dependency-groups"].values()]
        result = {}
        for group in groups:
            for pin in group:
                dep = Requirement(pin)
                if dep.marker and not dep.marker.evaluate({"python_version": "3.13", "python_full_version": "3.13.0"}):
                    continue
                spec, = dep.specifier
                assert spec.operator == "==" and "*" not in spec.version, pin
                assert result.setdefault(dep.name, spec.version) == spec.version, pin
        return result

    # Compare the common interpreter even on a Python 3.11/3.12 CI runner.
    assert all("3.13" in SpecifierSet(p["project"]["requires-python"]) for p in projects)
    primary, separate = map(pins, projects)
    shared = primary.keys() & separate.keys() - {"numpy"}  # numba が本体の numpy を 2.3.5 に留める
    assert {"Pillow", "pytest", "ruff"} <= shared and ("scipy" in shared or tool == "tools/athena")  # athena は numpy だけで解く
    assert {name: primary[name] for name in shared} == {name: separate[name] for name in shared}
    assert projects[0]["build-system"] == projects[1]["build-system"]
    dependabot = (root / ".github/dependabot.yml").read_text(encoding="utf-8")
    for project, path in zip(projects, paths, strict=True):
        lock = tomllib.loads((root / path / "uv.lock").read_text(encoding="utf-8"))
        assert project["tool"]["uv"]["exclude-newer"] == "7 days" and lock["options"]["exclude-newer-span"] == "P7D"
        assert f'- "/{path}"\n' in dependabot
    assert dependabot.count("default-days: 7\n") == 2


@pytest.mark.parametrize("package", ["daedalus", "aether", "athena"])
def test_independent_tool_module_list_matches_runtime_sources(package):
    """Editable installs can mask a missing module in both the sdist and wheel."""
    root = Path(__file__).resolve().parents[1] / "tools" / package
    with (root / "pyproject.toml").open("rb") as stream:
        included = tomllib.load(stream)["tool"]["hatch"]["build"]["only-include"]
    sources = {path.relative_to(root).as_posix() for path in (root / "src" / package).rglob("*.py")}
    assert sources
    assert {item for item in included if item.startswith("src/") and item.endswith(".py")} == sources


def test_every_page_is_in_each_list_of_the_distribution(monkeypatch):
    """画面のファイルを足したら、sdist・試用キット・wheel の検査の 3 つの一覧にも足す。"""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from tools.preview import windows

    pages = {path.relative_to(root / "src").as_posix() for kind in ("*.html", "*.mjs") for path in (root / "src").rglob(kind)}
    included = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    checked = (root / ".github/check-distribution.py").read_text(encoding="utf-8")
    assert len(pages) >= 11 and windows.PAGES == pages
    assert {item.removeprefix("/src/") for item in included if item.endswith((".html", ".mjs"))} == pages
    assert not [page for page in pages if f'"{page}"' not in checked]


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


def test_media_probe_needs_neither_node_nor_ffprobe(monkeypatch, tmp_path):
    monkeypatch.delenv("ORPHEUS_FFPROBE", raising=False)
    monkeypatch.setenv("ORPHEUS_NODE", str(tmp_path / "no-node"))
    video = tmp_path / "a.mp4"
    media.run([media.ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x48:r=30000/1001:d=2", "-f", "lavfi",
               "-i", "sine=r=44100:d=2.013", "-ac", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", video])
    monkeypatch.setenv("PATH", str(tmp_path))
    picture, sound = media.probe(video)["streams"]
    # ffprobe 7.1 で同じ作り方の動画を調べた値
    assert {k: picture[k] for k in ("codec_name", "width", "height", "avg_frame_rate", "nb_frames", "start_time", "duration", "pix_fmt")} == {
        "codec_name": "h264", "width": 64, "height": 48, "avg_frame_rate": "30000/1001", "nb_frames": "60",
        "start_time": "0.000000", "duration": "2.002000", "pix_fmt": "yuv420p"}
    assert {k: sound[k] for k in ("codec_name", "sample_rate", "channels", "start_time", "duration")} == {
        "codec_name": "aac", "sample_rate": "44100", "channels": 2, "start_time": "0.000000", "duration": "2.012993"}


def test_ffprobe_is_used_only_when_named(monkeypatch):
    calls = []
    monkeypatch.setenv("ORPHEUS_FFPROBE", "my-ffprobe")
    monkeypatch.setattr(media, "run", lambda argv, **kw: calls.append(argv[0]) or "{}")
    assert media.probe("demo.wav") == {} and calls == ["my-ffprobe"]


def test_media_probe_explains_an_unreadable_file(monkeypatch, tmp_path):
    monkeypatch.delenv("ORPHEUS_FFPROBE", raising=False)
    (tmp_path / "broken.mp4").write_bytes(b"not a movie")
    with pytest.raises(io.RecoveryError, match="broken.mp4") as error:
        media.probe(tmp_path / "broken.mp4")
    assert error.value.recovery_inputs[0]["id"] == "media"
