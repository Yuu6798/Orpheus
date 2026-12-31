"""Tests for Daedalus VLM diagnostic sheet (`daedalus look --agent-sheet`) and ORPHEUS_AGENT CLI hints."""
import json
from pathlib import Path

from PIL import Image

from daedalus import api, cli


def test_daedalus_look_agent_sheet_writes_top_and_xor_without_changing_look_json(tmp_path: Path, monkeypatch, capsys):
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
    assert meta["bounds_m"]["crown_depth_over_width"] > 0
    with Image.open(sheet_out / "agent_sheet.png") as im:
        assert im.width >= 600 and im.height >= 350

    # ORPHEUS_AGENT=1 unknown flag hint check
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    assert cli.main(["look", str(spec), str(tmp_path / "err"), "--agent-shet"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["ok"] is False and "--agent-sheet" in err["error"]["details"]["candidates"]
