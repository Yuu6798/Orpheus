import json
import sys
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from orpheus_catalog import capabilities_cli
from orpheus_catalog.capability_catalog import build_catalog, filter_items, get_item, search_catalog
from orpheus_catalog.capability_validation import validate_catalog
from orpheus_catalog.schemas import load_schema, names, validation_errors


def test_public_schemas_are_valid_and_cover_real_outputs(capsys):
    for name in names():
        Draft202012Validator.check_schema(load_schema(name))

    catalog = build_catalog()
    assert validation_errors("catalog", catalog) == []
    search = search_catalog(catalog, "既存の資産で短い歌詞MVを作る", limit=5)
    assert validation_errors("search", search) == []

    assert capabilities_cli.main(["schema", "catalog"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is True
    assert envelope["result"]["schema"]["$id"] == "orpheus-capability-catalog/0.7"
    assert validation_errors("response", envelope) == []


def test_lyric_workflow_points_to_a_runnable_existing_starter():
    workflow = get_item(build_catalog(), "workflow.lyric_mv")
    assert workflow["asset_expectations"]
    starter = workflow["starters"][0]
    assert starter["id"] == "starter.synthetic_lyric_mv"
    assert starter["commands"] == [
        ["uv", "sync", "--locked", "--extra", "analysis"],
        ["pnpm", "install", "--frozen-lockfile"],
        ["uv", "run", "--no-sync", "python", "examples/workflow/run.py", "PROJECT_DIR"],
    ]
    assert "verification.json" in " ".join(starter["expected_outputs"])
    result = search_catalog(build_catalog(), "既存の資産で短い歌詞MVを作る", limit=3)
    assert result["results"][0]["item"]["id"] == "workflow.lyric_mv_fx"


def test_tool_resolution_distinguishes_path_and_bundled_fallbacks():
    render = get_item(build_catalog(), "mv.render")
    tools = {row["name"]: row for row in render["requires"]["tool_requirements"]}
    assert tools["ffmpeg"] == {"name": "ffmpeg", "resolution": "override-or-bundled-or-path",
                                "environment": "ORPHEUS_FFMPEG", "required_on_path": False,
                                "bundled_by": "imageio-ffmpeg"}
    assert tools["ffprobe"]["required_on_path"] is False
    assert tools["ffprobe"]["bundled_by"] == "remotion"
    assert tools["node"]["required_on_path"] is False
    assert tools["browser"]["network_on_first_use"] is True
    assert render["requires"]["network"]["mode"] == "environment-dependent"


def test_parameter_readiness_makes_undocumented_model3d_visible_and_filterable(monkeypatch):
    # An older plugin can register a working operation without parameter metadata.
    names = ("check.eyes", "model.eye_rig", "model.eye_keys", "vrm.look_at", "render.eye_sheet")
    declared = {"parameters": {"status": "schema", "schema": {"type": "object"}}}
    rows = [{"operation": name, "capability": {} if name == "check.eyes" else declared} for name in names]
    monkeypatch.setitem(sys.modules, "model3d.ops", SimpleNamespace(describe=lambda: rows))
    catalog = build_catalog(runtime=False)
    eye = get_item(catalog, "workflow.eye_rebuild")
    lyric = get_item(catalog, "workflow.lyric_mv")
    assert eye["parameter_readiness"]["required"]["machine_readable_complete"] is False
    assert eye["availability"]["available"] is True
    assert eye["parameter_readiness"]["required"]["undocumented"] == ["model3d.check.eyes"]
    assert lyric["parameter_readiness"]["required"]["machine_readable_complete"] is True

    ready = {item["id"] for item in filter_items(catalog, kind="workflow", machine_readable_only=True)}
    assert "workflow.lyric_mv" in ready
    assert "workflow.eye_rebuild" not in ready
    undocumented = {item["id"] for item in filter_items(catalog, kind="workflow", parameter_status="undocumented")}
    assert "workflow.eye_rebuild" in undocumented


def test_eye_workflow_exposes_all_required_parameters_with_current_model3d():
    pytest.importorskip("model3d.ops")
    catalog = build_catalog(runtime=False)
    eye = get_item(catalog, "workflow.eye_rebuild")
    status = eye["parameter_readiness"]["required"]
    assert status["machine_readable"] == status["total"] == 5
    assert status["machine_readable_complete"] is True
    assert status["undocumented"] == []
    assert eye["id"] in {item["id"] for item in filter_items(catalog, kind="workflow", machine_readable_only=True)}
    for step in eye["steps"]:
        item = get_item(catalog, step["capability"])
        assert item["parameters"]["status"] == "schema"
        Draft202012Validator.check_schema(item["parameters"]["schema"])
        assert item["requires"]["external_process"]["mode"] == ("never" if item["id"] == "model3d.check.eyes" else "always")


def test_catalog_validation_includes_public_json_schema():
    report = validate_catalog(build_catalog())
    assert report["valid"] is True, report
    broken = build_catalog()
    del broken["workflows"][0]["starters"]
    report = validate_catalog(broken)
    assert report["valid"] is False
    assert any(error["code"] == "SCHEMA_VALIDATION" for error in report["errors"])


def test_model3d_ffmpeg_resolution_matches_assemble_operation():
    catalog = build_catalog()
    if not catalog["components"]["model3d"]["available"]:
        return
    assemble = get_item(catalog, "model3d.render.assemble")
    ffmpeg = {row["name"]: row for row in assemble["requires"]["tool_requirements"]}["ffmpeg"]
    assert ffmpeg["resolution"] == "parameter-or-context-or-bundled-or-path"
    assert ffmpeg["parameter"] == "ffmpeg"
    assert ffmpeg["context_tool"] == "ffmpeg"
    assert ffmpeg["required_on_path"] is False
    assert ffmpeg["bundled_by"] == "imageio-ffmpeg"
    assert "environment" not in ffmpeg


def test_all_synthetic_starters_install_their_optional_extras():
    catalog = build_catalog()
    expected = {
        "workflow.dance_edit": "fx",
        "workflow.inspect_and_repair": "fx",
        "workflow.character_3d": "model3d",
    }
    for workflow_id, extra in expected.items():
        starter = get_item(catalog, workflow_id)["starters"][0]
        assert starter["commands"][0] == ["uv", "sync", "--locked", "--extra", extra]
        assert all("--no-sync" in command for command in starter["commands"][1:])


def test_local_gpu_rehearsal_is_only_offered_in_the_source_tree(monkeypatch):
    from orpheus_catalog import resources

    catalog = build_catalog(runtime=False)
    for query in ("GPUジョブ管理", "予算と荷造り", "GPUの仕事を模擬実行", "外部GPUへ送る前に必要な予算を知りたい"):
        result = search_catalog(catalog, query, limit=1)["results"]
        assert result[0]["item"]["id"] == "workflow.character_3d"
    source = get_item(catalog, "workflow.character_3d")
    assert source["aliases"].count("GPUジョブ管理") == 1
    assert get_item(build_catalog(runtime=False), source["id"])["aliases"] == source["aliases"]
    item, = [s for s in source["starters"] if s["id"] == "starter.gpu_rehearsal"]
    assert [c[5] for c in item["commands"]] == ["pack", "status"]
    assert (resources.ROOT / item["docs"]).is_file()
    monkeypatch.setattr(resources, "SOURCE_TREE", False)
    installed = get_item(build_catalog(runtime=False), "workflow.character_3d")
    assert "GPUジョブ管理" not in installed["aliases"]
    assert all(s["id"] != item["id"] for s in installed["starters"])


def test_visual_repairs_lead_to_the_recipe_in_the_source_tree():
    catalog = build_catalog(runtime=False)
    for query in ("閉眼のアイライン", "肩ひも", "手相"):
        result = search_catalog(catalog, query, limit=1)["results"]
        assert result[0]["item"]["id"] == "workflow.character_3d"
    starters = get_item(catalog, "workflow.character_3d")["starters"]
    demo, = [s for s in starters if s["id"] == "starter.visual_finish"]
    assert demo["commands"][0] == ["uv", "sync", "--locked", "--extra", "model3d"]
    for command, action in zip(demo["commands"][1:], ("plan", "run"), strict=True):
        assert command[:6] == ["uv", "run", "--no-sync", "model3d", action, "examples/model3d_visual_finish/demo.json"]


def test_brief_search_and_workflows_are_small_and_follow_their_schema(capsys):
    assert capabilities_cli.main(["search", "一枚の画像から動画を作る", "--limit", "3", "--brief"]) == 0
    text = capsys.readouterr().out
    assert len(text.encode("utf-8")) <= 3000 and "\n " not in text                  # 字下げなし・3 KB まで
    envelope = json.loads(text)
    assert validation_errors("response", envelope) == [] and validation_errors("brief", envelope["result"]) == []
    results = envelope["result"]["results"]
    assert [row["id"] for row in results[:2]] == ["workflow.one_image", "mv.fx.quick"]
    assert results[0]["docs"] == results[1]["docs"] == "docs/recipes/one-image.md" and results[0]["available"] is True
    assert results[0]["starters"][0][0] == ["uv", "sync", "--locked", "--extra", "fx"] and "starters" not in results[1]
    assert capabilities_cli.main(["search", "一枚の画像から動画を作る", "--limit", "3"]) == 0     # 既定の出力は今までどおり
    full = json.loads(capsys.readouterr().out)
    assert validation_errors("search", full["result"]) == [] and full["result"]["results"][0]["item"]["id"] == "workflow.one_image"
    assert capabilities_cli.main(["workflows", "--brief"]) == 0
    listing = json.loads(capsys.readouterr().out)["result"]
    assert validation_errors("brief", listing) == [] and listing["count"] == len(listing["results"]) >= 10
    assert all(row["kind"] == "workflow" and "score" not in row for row in listing["results"])


def test_brief_items_say_why_a_tool_cannot_run():
    tool = {"id": "mv.x", "kind": "command", "maturity": "experimental", "summary": "s", "entrypoint": {"argv": ["mv", "x"], "docs": "docs/x.md"},
            "availability": {"available": False, "reason": "optional extra が現在のPython環境にありません",
                             "missing_extras": [{"extra": "fx", "import": "cv2"}]}}
    assert capabilities_cli.brief_item(tool, 12.345) == {
        "id": "mv.x", "kind": "command", "maturity": "experimental", "score": 12.3, "summary": "s", "docs": "docs/x.md",
        "available": False, "reason": "optional extra が現在のPython環境にありません", "missing": ["fx"]}
    flow = {"id": "workflow.x", "kind": "workflow", "maturity": "stable", "summary": "s", "docs": "docs/w.md", "starters": [],
            "availability": {"available": False, "reason": "必須の道具が現在の環境で使えません", "unavailable": ["mv.x"]}}
    assert capabilities_cli.brief_item(flow)["missing"] == ["mv.x"] and "starters" not in capabilities_cli.brief_item(flow)
