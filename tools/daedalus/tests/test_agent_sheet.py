"""Tests for Daedalus VLM diagnostic sheet (`daedalus look --agent-sheet`) and ORPHEUS_AGENT CLI hints."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from daedalus import api, cli
from daedalus.agent_sheet import _turned_mesh
from daedalus.coords import Coords
from daedalus.exporters.model3d import execute


def test_nested_model3d_command_keeps_its_native_output(tmp_path, monkeypatch):
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    command = [sys.executable, "-c", "import os; print(os.environ.get('ORPHEUS_AGENT', 'native'))"]
    assert execute(command, tmp_path).strip() == "native"
    assert os.environ["ORPHEUS_AGENT"] == "1"


def test_overhead_views_fit_the_rotated_geometry_including_off_centre_parts():
    coords = Coords(0.01, 165)
    vertices = np.array([[-0.3, -0.2, 0], [0.3, 0.2, 1.65], [1.0, 0.1, 0.9], [0.1, 0.3, 0.1]])
    mesh = {"vertices": vertices, "normals": np.ones_like(vertices)}
    for turn, tilt in ((0.0, 90.0), (35.0, 30.0)):
        rotated, cam = _turned_mesh(mesh, coords, turn, tilt, height_px=340)
        pixels = coords.project(rotated["vertices"], "front", cam["origin"], cam["scale"])
        assert pixels.min() > 0 and pixels.max() < 340
        assert np.allclose((pixels.max(axis=0) + pixels.min(axis=0)) / 2, [170, 170])
        assert np.ptp(pixels, axis=0).max() > 270


def test_daedalus_look_agent_sheet_writes_top_and_xor_without_changing_look_json(
    tmp_path: Path, monkeypatch, capsys
):
    demo_dir = tmp_path / "demo"
    assert cli.main(["demo", str(demo_dir)]) == 0
    capsys.readouterr()

    spec = demo_dir / "spec.json"
    plain_out = tmp_path / "look_plain"
    sheet_out = tmp_path / "look_agent"

    plain_res = api.run_look(api.LookRequest(spec=spec, target=plain_out, agent_sheet=False))
    sheet_res = api.run_look(api.LookRequest(spec=spec, target=sheet_out, agent_sheet=True))

    assert "agent_sheet" not in plain_res
    assert "agent_sheet" in sheet_res
    assert (sheet_out / "agent_sheet.png").is_file()
    assert (sheet_out / "agent_sheet.json").is_file()
    # Deterministic look.json and board.png remain untouched when --agent-sheet is enabled
    assert (plain_out / "look.json").read_bytes() == (sheet_out / "look.json").read_bytes()
    assert (plain_out / "board.png").read_bytes() == (sheet_out / "board.png").read_bytes()

    meta = json.loads((sheet_out / "agent_sheet.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == "daedalus-agent-sheet/0.1"
    assert {diff["view"] for diff in meta["xor_diffs"]} >= {"front", "left", "back"}
    assert meta["bounds_m"]["crown_depth_over_width"] > 0
    with Image.open(sheet_out / "agent_sheet.png") as im:
        assert im.width >= 600 and im.height >= 350

    # ORPHEUS_AGENT=1 unknown flag hint check
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    assert cli.main(["look", str(spec), str(tmp_path / "err"), "--agent-shet"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["ok"] is False and "--agent-sheet" in err["error"]["details"]["candidates"]
    assert cli.main(["look", str(spec), str(tmp_path / "bad"), "--height", "bad"]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "ARGUMENT_ERROR"
    assert cli.main(["look", str(tmp_path / "missing.json"), str(tmp_path / "bad")]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "TOOL_ERROR"
