"""Tests for P0-P1 Agent-Native capabilities:
- ORPHEUS_AGENT=1 unified envelopes & fuzzy flag candidates across CLIs
- separate-python subproject environment inspection & `orpheus exec`
- `orpheus template` dynamic file vocabulary extraction (.glb, .obj, .wav, .json) & schema synthesis
- `orpheus mcp` stdio JSON-RPC 2.0 server (both JSONL and Content-Length framing)
"""
from __future__ import annotations

import io
import json
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from mv_pipeline import cli as mv_cli
from orpheus_catalog import capabilities_cli, mcp_server, runtime, templates
from orpheus_catalog.schemas import validation_errors


def _make_minimal_glb(path: Path) -> Path:
    gltf = {
        "asset": {"version": "2.0"},
        "nodes": [{"name": "Hips"}, {"name": "Spine"}, {"name": "Head"}],
        "skins": [{"joints": [0, 1, 2]}],
        "materials": [{"name": "Mat_Hair"}, {"name": "Mat_Skin"}],
        "meshes": [{"name": "BodyMesh", "extras": {"targetNames": ["Blink", "Smile"]}}],
        "animations": [{"name": "IdleLoop"}],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * pad
    total_len = 12 + 8 + len(json_bytes)
    header = struct.pack("<IIIII", 0x46546C67, 2, total_len, len(json_bytes), 0x4E4F534A)
    path.write_bytes(header + json_bytes)
    return path


def _make_minimal_wav(path: Path, *, duration_s: float = 0.5, rate: int = 8000) -> Path:
    frames = int(duration_s * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * frames)
    return path


def test_fuzzy_flag_candidates_remain_response_schema_valid(capsys):
    # Passing --limit instead of --per-kind to `orpheus evaluations` should suggest --per-kind
    code = capabilities_cli.main(["evaluations", "--brief", "--limit", "10"])
    assert code == 2
    payload = json.loads(capsys.readouterr().err)
    assert validation_errors("response", payload) == []
    assert payload["error"]["code"] == "ARGUMENT_ERROR"
    assert payload["error"]["retryable"] is True
    assert "--per-kind" in payload["error"]["details"]["candidates"]
    assert "fix_hint" in payload["error"]["details"]


def test_orpheus_agent_env_auto_enables_mv_and_model3d_json_envelopes(monkeypatch, capsys):
    monkeypatch.setenv("ORPHEUS_AGENT", "1")
    # `mv features` without explicit --response-json emits mv-cli-response/0.1 when ORPHEUS_AGENT=1
    exit_code = mv_cli.main(["features"])
    assert exit_code == 0
    mv_out = json.loads(capsys.readouterr().out)
    assert mv_out["schema_version"] == "mv-cli-response/0.1"
    assert mv_out["ok"] is True

    # `mv` invalid flag under ORPHEUS_AGENT=1 emits structured error with candidates
    err_code = mv_cli.main(["features", "--limt", "5"])
    assert err_code != 0
    mv_err = json.loads(capsys.readouterr().out)
    assert mv_err["ok"] is False
    assert mv_err["error"]["code"] == "ARGUMENT_ERROR"

    # `model3d` under ORPHEUS_AGENT=1 wraps output and structured errors
    m3d_cli = pytest.importorskip("model3d.cli")
    assert m3d_cli.main(["ops", "render", "--brief"]) == 0
    m3d_out = json.loads(capsys.readouterr().out)
    assert m3d_out["ok"] is True and m3d_out["command"] == "model3d ops"
    assert m3d_cli.main(["ops", "--bref"]) == 2
    m3d_err = json.loads(capsys.readouterr().err)
    assert m3d_err["ok"] is False
    assert "--brief" in m3d_err["error"]["details"]["candidates"]


def test_separate_python_workspace_probe_distinguishes_synced_and_missing_venvs(tmp_path):
    proj = tmp_path / "tools" / "daedalus"
    proj.mkdir(parents=True)
    (proj / "pyproject.toml").write_text('[project]\nname = "orpheus-daedalus"\nversion = "0.1.0"\n', encoding="utf-8")

    avail: dict[str, Any] = {"available": True, "reason": None}
    item: dict[str, Any] = {
        "id": "daedalus.demo",
        "kind": "command",
        "maturity": "experimental",
        "summary": "demo",
        "entrypoint": {"argv": ["uv", "run", "--no-sync", "--project", "tools/daedalus", "daedalus", "demo"], "docs": "docs/daedalus.md"},
        "requires": {
            "extras": [],
            "tools": ["separate-python"],
            "tool_requirements": [{"name": "separate-python", "resolution": "separate-environment", "required_on_path": None}],
            "network": {"mode": "never"},
            "external_process": {"mode": "never"},
        },
        "availability": avail,
    }
    cat = {"capabilities": [item], "workflows": []}
    runtime.apply_runtime(cat, probe=runtime.RuntimeProbe(root=tmp_path))
    assert item["availability"]["runnable"] is False
    assert "uv sync --locked --project tools/daedalus" in item["availability"]["blocked_by"][0]["reason"]

    # Create mock venv binaries
    import sys

    scripts_dir = proj / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")
    scripts_dir.mkdir(parents=True)
    for name in ("python", "daedalus"):
        bin_file = scripts_dir / (f"{name}.exe" if sys.platform == "win32" else name)
        bin_file.write_bytes(b"stub")
    item["availability"].pop("runnable", None)
    runtime.apply_runtime(cat, probe=runtime.RuntimeProbe(root=tmp_path))
    assert item["availability"]["runnable"] is True
    assert item["availability"]["blocked_by"] == []


def test_orpheus_template_extracts_glb_obj_wav_vocabulary_and_synthesizes_schema(tmp_path, capsys):
    glb = _make_minimal_glb(tmp_path / "char.glb")
    wav = _make_minimal_wav(tmp_path / "song.wav", duration_s=0.25)
    obj = tmp_path / "part.obj"
    obj.write_text("g HairFront\nusemtl HairInk\nv 0 0 0\nv 1 0 0\nv 0 1 1.6\nf 1 2 3\n", encoding="utf-8")
    out_json = tmp_path / "fx_template.json"

    code = capabilities_cli.main([
        "template",
        "fx-shot",
        "--for",
        str(glb),
        "--for",
        str(wav),
        "--for",
        str(obj),
        "--out",
        str(out_json),
    ])
    assert code == 0
    envelope = json.loads(capsys.readouterr().out)
    res = envelope["result"]
    assert res["schema_version"] == templates.TEMPLATE_SCHEMA
    assert res["target_kind"] == "format"
    assert out_json.is_file()
    vocab = res["vocabulary"]
    assert vocab["bones"] == ["Hips", "Spine", "Head"]
    assert "Mat_Hair" in vocab["materials"] and "HairInk" in vocab["materials"]
    assert "BodyMesh" in vocab["parts"] and "HairFront" in vocab["parts"]
    assert vocab["expressions"] == ["Blink", "Smile"]
    assert any(m.get("duration_s") == 0.25 for m in vocab["media"])

    # Capability, workflow, and model3d operation templates also resolve cleanly
    assert capabilities_cli.main(["template", "workflow.lyric_mv_draft"]) == 0
    wf_res = json.loads(capsys.readouterr().out)["result"]
    assert wf_res["target_kind"] == "workflow" and len(wf_res["steps"]) >= 1

    pytest.importorskip("model3d")
    assert capabilities_cli.main(["template", "check.sheet_match"]) == 0
    op_res = json.loads(capsys.readouterr().out)["result"]
    assert op_res["target_kind"] == "model3d-operation"
    assert op_res["json_template"]["schema_version"] == "model3d-recipe/0.1"

    # Mistyped ID returns NOT_FOUND with fuzzy candidates
    assert capabilities_cli.main(["template", "daedalus.looks"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "NOT_FOUND"
    assert "daedalus.look" in err["details"]["candidates"]


def test_orpheus_exec_invokes_capability_and_parses_structured_output(capsys):
    code = capabilities_cli.main(["exec", "orpheus.formats", "--", "--role", "input"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["result"]["target"] == "orpheus.formats"
    assert payload["result"]["child_ok"] is True
    assert payload["result"]["output"]["ok"] is True

    # Workflow ID passed to `orpheus exec` returns retryable NOT_EXECUTABLE with step candidates
    assert capabilities_cli.main(["exec", "workflow.lyric_mv_draft"]) == 2
    err = json.loads(capsys.readouterr().err)["error"]
    assert err["code"] == "NOT_EXECUTABLE" and err["retryable"] is True
    assert err["details"]["candidates"]


def test_mcp_stdio_lifecycle_and_tool_calls(tmp_path):
    glb = _make_minimal_glb(tmp_path / "avatar.glb")
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1.0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "orpheus_search", "arguments": {"query": "歌詞付きMVの下書き", "limit": 2, "brief": True}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "orpheus_template", "arguments": {"id": "daedalus.look", "for_paths": [str(glb)]}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "orpheus_docs", "arguments": {"targets": ["orpheus.template"], "as_text": True}}},
        {"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": "orpheus://architecture/roles"}},
    ]
    in_buf = io.BytesIO("".join(json.dumps(r) + "\n" for r in requests).encode("utf-8"))
    out_buf = io.BytesIO()
    assert mcp_server.serve_stdio(in_buf, out_buf) == 0

    lines = [json.loads(line.decode("utf-8")) for line in out_buf.getvalue().splitlines() if line.strip()]
    # Notification produces no reply, so 6 replies for 6 requests with id
    assert [msg["id"] for msg in lines] == [1, 2, 3, 4, 5, 6]
    assert lines[0]["result"]["serverInfo"]["name"] == "orpheus"
    tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert {"orpheus_search", "orpheus_docs", "orpheus_template", "orpheus_doctor"} <= tool_names

    search_sc = lines[2]["result"]["structuredContent"]
    assert search_sc["results"][0]["id"] == "workflow.lyric_mv_draft"

    tpl_sc = lines[3]["result"]["structuredContent"]
    assert tpl_sc["vocabulary"]["bones"] == ["Hips", "Spine", "Head"]

    docs_text = lines[4]["result"]["content"][0]["text"]
    assert "orpheus template" in docs_text

    arch_res = json.loads(lines[5]["result"]["contents"][0]["text"])
    assert len(arch_res["packages"]) == 6

    # Also test Content-Length header framing compatibility
    ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
    framed_in = io.BytesIO(f"Content-Length: {len(ping_bytes)}\r\n\r\n".encode("ascii") + ping_bytes)
    framed_out = io.BytesIO()
    assert mcp_server.serve_stdio(framed_in, framed_out) == 0
    raw_reply = framed_out.getvalue()
    assert raw_reply.startswith(b"Content-Length:")
    body = json.loads(raw_reply.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
    assert body == {"jsonrpc": "2.0", "id": 99, "result": {}}
