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
    assert mv_cli.main(["workflow", "plan", "test", "--purpose", "lyric-mv", "--bref"]) == 2
    hints = json.loads(capsys.readouterr().out)["error"]["details"]
    assert "--brief" in hints["candidates"] and "--brief" in hints["fix_hint"]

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
    (proj / "pyproject.toml").write_text(
        '[project]\nname = "orpheus-daedalus"\nversion = "0.1.0"\n', encoding="utf-8"
    )

    avail: dict[str, Any] = {"available": True, "reason": None}
    item: dict[str, Any] = {
        "id": "daedalus.demo",
        "kind": "command",
        "maturity": "experimental",
        "summary": "demo",
        "entrypoint": {
            "argv": ["uv", "run", "--no-sync", "--project", "tools/daedalus", "daedalus", "demo"],
            "docs": "docs/daedalus.md",
        },
        "requires": {
            "extras": [],
            "tools": ["separate-python"],
            "tool_requirements": [
                {"name": "separate-python", "resolution": "separate-environment", "required_on_path": None}
            ],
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

    code = capabilities_cli.main(
        [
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
        ]
    )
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


@pytest.mark.parametrize("wait_for_worker", [True, False])
def test_exec_timeout_stops_the_worker_before_retry(tmp_path, wait_for_worker):
    import time

    from orpheus_catalog import agent_mode

    worker = """
import pathlib, sys, time
root = pathlib.Path(sys.argv[1])
(root / "ready").touch()
for _ in range(120):
    if (root / "release").exists():
        break
    time.sleep(0.05)
(root / "late-write").touch()
"""
    launcher = """
import subprocess, sys
waiting = sys.argv[3] == "wait"
redirect = {"stdout":subprocess.DEVNULL, "stderr":subprocess.DEVNULL} if waiting else {}
child = subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]], **redirect)
if waiting:
    child.wait()
"""
    argv = ["python", "-c", launcher, worker, str(tmp_path), "wait" if wait_for_worker else "exit"]
    item = {"id": "test.worker", "kind": "command", "entrypoint": {"argv": argv}}
    with pytest.raises(agent_mode.CatalogError) as caught:
        agent_mode.exec_capability({"capabilities": [item]}, "test.worker", timeout=2.0)
    assert caught.value.code == "PROCESS_TIMEOUT"
    assert caught.value.details["process_ended"] is True and caught.value.details["timeout_s"] == 2.0
    assert (tmp_path / "ready").is_file()
    (tmp_path / "release").touch()
    time.sleep(0.4)
    assert not (tmp_path / "late-write").exists()


def test_mcp_stdio_lifecycle_and_tool_calls(tmp_path):
    glb = _make_minimal_glb(tmp_path / "avatar.glb")
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "orpheus_search",
                "arguments": {"query": "歌詞付きMVの下書き", "limit": 2, "brief": True},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "orpheus_template", "arguments": {"id": "daedalus.look", "for_paths": [str(glb)]}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "orpheus_docs", "arguments": {"targets": ["orpheus.template"], "as_text": True}},
        },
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
    assert {p["package"] for p in arch_res["packages"]} >= {"terpsichore", "daedalus", "aether", "athena"} and len(arch_res["packages"]) == 7

    # Also test Content-Length header framing compatibility
    ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
    framed_in = io.BytesIO(f"Content-Length: {len(ping_bytes)}\r\n\r\n".encode("ascii") + ping_bytes)
    framed_out = io.BytesIO()
    assert mcp_server.serve_stdio(framed_in, framed_out) == 0
    raw_reply = framed_out.getvalue()
    assert raw_reply.startswith(b"Content-Length:")
    body = json.loads(raw_reply.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
    assert body == {"jsonrpc": "2.0", "id": 99, "result": {}}


def test_all_registered_schema_versions_generate_valid_examples():
    from jsonschema.validators import validator_for

    from orpheus_catalog import formats

    pytest.importorskip("model3d")
    registry = formats.load()
    names = [f"{row['name']}/{version}" for row in registry["formats"] for version in row["schemas"]]
    names.extend(row["name"] for row in registry["unversioned"] if row.get("schema"))
    catalog = capabilities_cli._build_static_catalog()
    for name in names:
        schema = formats.schema(name)["schema"]
        report = templates.generate_template(catalog, name)
        assert report["format_version"] == name
        assert validator_for(schema)(schema).is_valid(report["json_template"]), name


def test_generated_recipes_plan_for_every_installed_model3d_operation(tmp_path):
    ops = pytest.importorskip("model3d.ops")
    planning = pytest.importorskip("model3d.planning")
    catalog = capabilities_cli._build_static_catalog()
    recipe = tmp_path / "example.json"
    for name, spec in ops.load_all().items():
        report = templates.generate_template(catalog, f"model3d.{name}", out_path=recipe)
        step = report["json_template"]["steps"][0]
        assert step["operation"] == name
        assert set(step["inputs"]) == set(spec.inputs)
        assert set(step["outputs"]) == set(spec.outputs)
        planned = planning.plan_recipe(recipe)
        assert not planned["parameter_issues"], name
        assert planned["steps"][0]["operation"] == name


def test_template_binds_matching_inputs_without_treating_outputs_as_inputs(tmp_path):
    import numpy as np
    from PIL import Image

    from orpheus_catalog import formats

    catalog = capabilities_cli._build_static_catalog()
    media = tmp_path / "material"
    media.mkdir()
    glb = _make_minimal_glb(media / "char.glb")
    wav = _make_minimal_wav(media / "song.wav", duration_s=0.5)
    image = media / "frame.png"
    Image.new("RGBA", (240, 140)).save(image)
    np.savez(media / "rig.npz", joint_names=np.array(["Wrist"]), morph_names=np.array(["Laugh"]))
    (media / "mesh.gltf").write_text('{"meshes":[{"name":"Belt"}]}', encoding="utf-8")
    (media / "rig.json").write_text('{"expressions":["Wave"]}', encoding="utf-8")
    report = templates.generate_template(
        catalog, "mv.fx.render", for_paths=[media], out_path=tmp_path / "spec.json"
    )
    shot = report["json_template"]
    assert report["argv_template"] == ["mv", "fx", "render", str(tmp_path / "spec.json")]
    assert shot["schema_version"] == f"fx-shot/{formats.show('fx-shot')['current']}"
    assert shot["output"] == {"width": 240, "height": 140}
    assert shot["assets"]["base"] == "material/frame.png"
    assert shot["audio"]["path"] == "material/song.wav"
    assert shot["duration_s"] == 0.5
    assert "Wrist" in report["vocabulary"]["bones"]
    assert "Belt" in report["vocabulary"]["parts"]
    assert {"Laugh", "Blink", "Wave"} <= set(report["vocabulary"]["expressions"])
    assert any(p["pointer"] == "/output/width" and p["minimum"] > 0 for p in report["parameter_guide"])
    outside = templates.generate_template(
        catalog, "fx-shot", for_paths=[image], out_path=tmp_path / "elsewhere" / "shot.json"
    )
    assert "path_hint" in outside and outside["json_template"]["assets"]["base"] == "<BASE>"
    look = templates.generate_template(catalog, "daedalus.look", for_paths=[glb, wav])
    assert look["argv_template"][-2:] == ["<SPEC>", "<TARGET>"]
    assert "input_json_templates" not in look
    original = glb.read_bytes()
    with pytest.raises(templates.CatalogError, match="--out"):
        templates.generate_template(catalog, "fx-shot", for_paths=[glb], out_path=glb)
    assert glb.read_bytes() == original


def test_generated_command_arguments_parse_without_executing_any_command():
    catalog = capabilities_cli._build_static_catalog()
    parsers = {"mv": mv_cli.parser(), "orpheus": capabilities_cli.parser()}
    checked = set()
    for item in catalog["capabilities"]:
        if item["kind"] != "command" or item["entrypoint"]["argv"][0] not in parsers:
            continue
        argv = templates.generate_template(catalog, item["id"])["argv_template"]
        # Only exercise argparse. A numeric string works for Path, string, int and float slots.
        args = ["1" if token.startswith("<") and token.endswith(">") else token for token in argv[1:]]
        parsed = parsers[argv[0]].parse_args(args)
        if item["id"] in {"mv.archive.upload", "mv.archive.bind", "mv.archive.send"}:
            assert parsed.allow_send and "<ALLOW_SEND>" not in argv
            assert argv.count("--allow-send") == 1 and "--live" not in argv
        if item["id"] == "mv.gate.track":
            assert argv[argv.index("--box") + 1:][:4] == ["<X0>", "<Y0>", "<X1>", "<Y1>"]
        checked.add(item["id"])
    assert {"mv.archive.upload", "mv.archive.bind", "mv.archive.send", "mv.gate.track", "orpheus.exec"} <= checked
    preview = templates.generate_template(catalog, "tool.preview")
    assert preview["argv_template"] == ["python", "-m", "tools.preview", "--out", "<OUT>"]


def test_written_template_replaces_the_input_bound_by_for(tmp_path):
    catalog = capabilities_cli._build_static_catalog()
    old = tmp_path / "old" / "spec.json"
    old.parent.mkdir()
    old.write_text('{"name":"original"}', encoding="utf-8")
    cases = {
        "mv.fx.render": (old, ["mv", "fx", "render", None]),
        "mv.fx.stills": (old.parent, ["mv", "fx", "stills", None, "--times", "<TIMES>"]),
        "mv.fx.clips": (old, ["mv", "fx", "clips", None]),
        "mv.fx.timeline.camera3d": (old, ["mv", "fx", "timeline", "camera3d", None, "--out", "<OUT>"]),
        "model3d.plan": (old, ["model3d", "plan", None]),
        "mv.overlay": (old, ["mv", "overlay", "--base", "<BASE>", "--layers", None]),
    }
    for target, (source, command) in cases.items():
        dest = tmp_path / "new" / f"{target}.json"
        report = templates.generate_template(catalog, target, for_paths=[source], out_path=dest)
        assert report["argv_template"] == [str(dest.resolve()) if arg is None else arg for arg in command]
        assert json.loads(dest.read_text(encoding="utf-8")) == report["json_template"]
        if target == "mv.overlay":
            assert report["json_template"]["schema_version"] == "fx-overlay-layers/0.1"
    assert templates.generate_template(catalog, "mv.fx.render", for_paths=[old])["argv_template"][-1] == str(old)
    with pytest.raises(templates.CatalogError, match="--out"):
        templates.generate_template(catalog, "mv.fx.render", for_paths=[old.parent], out_path=old)
    assert old.read_text(encoding="utf-8") == '{"name":"original"}'


def test_sheet_match_uses_supplied_images_in_order(tmp_path):
    from PIL import Image

    pytest.importorskip("model3d")
    paths = [tmp_path / f"{key}.png" for key in ("sheet", "render")]
    for path in paths:
        Image.new("RGBA", (60, 110)).save(path)
    report = templates.generate_template(
        {}, "check.sheet_match", for_paths=paths, out_path=tmp_path / "recipe.json"
    )
    assert [i["path"] for i in report["json_template"]["inputs"].values()] == list(map(str, paths))
    assert report["json_template"]["steps"][0]["outputs"] == {"report": "report.json", "overlay": "overlay.png"}


def test_exec_resolves_entrypoint_without_changing_the_callers_directory(tmp_path, monkeypatch, capsys):
    from orpheus_catalog import agent_mode

    monkeypatch.chdir(tmp_path)
    assert (
        capabilities_cli.main(
            ["exec", "mv.workflow.plan", "--timeout", "60", "--", "work", "--purpose", "lyric-mv"]
        )
        == 0
    )
    answer = json.loads(capsys.readouterr().out)
    assert answer["result"]["argv"] == ["mv", "workflow", "plan", "work", "--purpose", "lyric-mv"]
    assert (tmp_path / "work/workflow.json").is_file()
    assert capabilities_cli.main(["exec", "orpheus.evaluations", "--", "--limit", "1"]) == 1
    failure = json.loads(capsys.readouterr().err)
    assert validation_errors("response", failure) == []
    assert failure["error"]["details"]["child_ok"] is False
    assert failure["error"]["details"]["candidates"] == ["--per-kind"]
    with pytest.raises(agent_mode.CatalogError, match="仮想環境"):
        agent_mode.resolve_capability_argv(
            ["uv", "run", "--no-sync", "--project", "tools/aether", "aether"], root=tmp_path
        )
    for value in ("0", "nan", "inf"):
        assert capabilities_cli.main(["exec", "orpheus.formats", "--timeout", value]) == 2
        assert json.loads(capsys.readouterr().err)["error"]["code"] == "ARGUMENT_ERROR"


def test_exec_preview_verifies_a_zip_relative_to_the_callers_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.preview import archive, browser

    monkeypatch.chdir(tmp_path)
    path = Path("sample files") / "trial.zip"
    written = archive.publish(path, {name: b"sample" for name in browser.ALLOWED}, browser.ALLOWED)
    code = capabilities_cli.main(["exec", "tool.preview", "--", "--verify", str(path)])
    assert code == 0, capsys.readouterr().err
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["output"]["sha256"] == written["sha256"]
    assert Path.cwd() == tmp_path


def test_mcp_print_config_and_invalid_requests_are_machine_readable(capsys):
    assert capabilities_cli.main(["mcp", "--print-config"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert set(config) == {"mcpServers"}
    assert config["mcpServers"]["orpheus"]["args"][-1] == "mcp"
    server = mcp_server.OrpheusMcpServer()

    def call(method, **params):
        return server.handle_message({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})

    assert call("resources/read", uri="orpheus://unknown")["error"]["code"] == -32002
    assert call("tools/call", name="missing")["error"]["code"] == -32602
    assert call("tools/call", name="orpheus_search", arguments=[])["error"]["code"] == -32602
    bad = call("tools/call", name="orpheus_search", arguments={"query": "test", "limit": "5"})
    assert bad["result"]["isError"] and bad["result"]["structuredContent"]["error"]["code"] == "ARGUMENT_ERROR"
    tools = {tool["name"]: tool for tool in call("tools/list")["result"]["tools"]}
    assert len(tools) == 8 and not tools["orpheus_template"]["annotations"]["readOnlyHint"]
    resources = call("resources/list")["result"]["resources"]
    assert len(resources) == 3
    for item in resources:
        contents = call("resources/read", uri=item["uri"])["result"]["contents"]
        assert contents[0]["uri"] == item["uri"] and json.loads(contents[0]["text"])


def test_mcp_parse_errors_preserve_framing_and_do_not_interrupt_next_request():
    data = b'Content-Length: 1\r\n\r\n{\nnull\n{"jsonrpc":"2.0","id":42,"method":"ping"}\n'
    output = io.BytesIO()
    assert mcp_server.serve_stdio(io.BytesIO(data), output) == 0
    header, raw = output.getvalue().split(b"\r\n\r\n", 1)
    length = int(header.split(b":", 1)[1])
    assert json.loads(raw[:length])["error"]["code"] == -32700
    invalid, ping = [json.loads(line) for line in raw[length:].splitlines()]
    assert invalid["error"]["code"] == -32600
    assert ping == {"jsonrpc": "2.0", "id": 42, "result": {}}
