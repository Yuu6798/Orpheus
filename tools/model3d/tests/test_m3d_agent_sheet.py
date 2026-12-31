"""Tests for VLM diagnostic agent sheet (`model3d generate inspect --agent-sheet`)."""
import json
from pathlib import Path

import numpy as np
from model3d import cli
from model3d.agent_sheet import AGENT_SHEET_SCHEMA, render_agent_sheet
from model3d.mesh import Mesh
from PIL import Image


def _box_mesh() -> Mesh:
    verts = [
        [-0.2, -0.15, 0.0],
        [0.2, -0.15, 0.0],
        [0.2, 0.15, 0.0],
        [-0.2, 0.15, 0.0],
        [-0.2, -0.15, 1.6],
        [0.2, -0.15, 1.6],
        [0.2, 0.15, 1.6],
        [-0.2, 0.15, 1.6],
    ]
    faces = [
        [0, 1, 2, 3],
        [4, 7, 6, 5],
        [0, 4, 5, 1],
        [1, 5, 6, 2],
        [2, 6, 7, 3],
        [3, 7, 4, 0],
    ]
    return Mesh(verts, faces, name="test_figure")


def test_render_agent_sheet_includes_top_view_crown_metrics_and_xor_diff(tmp_path: Path, capsys):
    mesh = _box_mesh()
    obj_path = tmp_path / "figure.obj"
    mesh.save(obj_path)

    # Create a reference RGBA front sheet slightly narrower than the box so spill & overlap appear
    ref_rgba = np.zeros((200, 200, 4), dtype=np.uint8)
    ref_rgba[20:180, 75:125] = (80, 90, 110, 255)
    ref_path = tmp_path / "front_ref.png"
    Image.fromarray(ref_rgba, "RGBA").save(ref_path)

    sheet_png = tmp_path / "diag" / "agent_sheet.png"
    summary = render_agent_sheet(mesh, sheet_png, references={"front": ref_path}, tile_size=240)
    assert summary["schema_version"] == AGENT_SHEET_SCHEMA
    assert sheet_png.is_file()
    assert sheet_png.with_suffix(".json").is_file()
    assert set(summary["views"]) == {"front", "left", "back", "right", "top", "oblique-top"}
    assert summary["crown_top_15pct"]["depth_over_width"] == 0.75
    assert len(summary["xor_diffs"]) == 1
    xor = summary["xor_diffs"][0]
    assert xor["view"] == "front" and xor["overlap_px"] > 0 and xor["spill_px"] > 0

    # Verify CLI integration via `model3d generate inspect --agent-sheet`
    cli_sheet = tmp_path / "cli_sheet.png"
    code = cli.main([
        "generate",
        "inspect",
        str(obj_path),
        "--agent-sheet",
        str(cli_sheet),
        "--reference",
        f"front={ref_path}",
    ])
    assert code == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["agent_sheet"]["schema_version"] == AGENT_SHEET_SCHEMA
    assert cli_sheet.is_file()
