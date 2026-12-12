"""Installed commands need no sibling checkout or shell-specific mv alias."""
import json
import tomllib
from pathlib import Path

import pytest

from mv_pipeline import __version__, cli
from orpheus_catalog import capabilities_cli, capability_catalog, resources
from orpheus_catalog.capability_workflows import WORKFLOWS


def test_version_alias_and_envelope(capsys):
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert config["scripts"]["orpheus-mv"] == config["scripts"]["mv"] == "mv_pipeline.cli:main"
    assert config["version"] == __version__
    for program, main in (("mv", cli.main), ("orpheus", capabilities_cli.main)):
        with pytest.raises(SystemExit) as exit_:
            main(["--version"])
        assert exit_.value.code == 0
        assert capsys.readouterr().out.strip() == f"{program} {__version__}"
    assert cli.main(["--response-json", "--version"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["result"] == {"version": __version__}


def test_installed_starters_use_only_bundled_commands_and_leave_sources_intact(monkeypatch):
    monkeypatch.setattr(resources, "SOURCE_TREE", False)
    catalog = capability_catalog.build_catalog(runtime=False)
    starters = {item["id"]: item["starters"] for item in catalog["workflows"]}
    assert not starters["workflow.lyric_mv"]
    song, = starters["workflow.lyric_mv_fx"]
    assert song["commands"] == [["orpheus-mv", "song", "PROJECT_DIR", "--demo", "--size", "640x360"]]
    assert "PROJECT_DIR/review.html" in song["expected_outputs"]
    assert starters["workflow.one_image"][0]["commands"][1][-2:] == ["--preview", "--render"]
    for items in starters.values():
        for starter in items:
            assert (resources.ROOT / starter["docs"]).is_file()
            for command in starter["commands"]:
                assert command[0] in {"orpheus-mv", "model3d"}
                assert not any(arg.startswith("examples/") for arg in command)
                if command[0] == "orpheus-mv":
                    cli.parser().parse_args(command[1:])
    assert capability_catalog.validate_catalog(catalog)["valid"]
    original = next(item for item in WORKFLOWS if item["id"] == "workflow.lyric_mv_fx")
    assert "examples/fx_mv/run.py" in original["starters"][0]["commands"][1]


def test_missing_model3d_has_no_installed_starter(monkeypatch):
    monkeypatch.setattr(resources, "SOURCE_TREE", False)
    missing = {"available": False, "state": "missing", "reason": "not installed", "operations": 0}
    monkeypatch.setattr(capability_catalog, "_model3d_capabilities", lambda: (missing, []))
    catalog = capability_catalog.build_catalog(runtime=False)
    workflow = next(w for w in catalog["workflows"] if w["id"] == "workflow.character_3d")
    assert not workflow["availability"]["available"] and not workflow["starters"]
