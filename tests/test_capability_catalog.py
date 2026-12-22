import json
import sys
from types import ModuleType

import pytest

from orpheus_catalog import capabilities_cli
from orpheus_catalog import capability_catalog as catalog_module
from orpheus_catalog.capability_catalog import build_catalog, get_item, search_catalog, validate_catalog
from orpheus_catalog.capability_workflows import WORKFLOWS


def _without_model3d(monkeypatch):
    component = {"available": False, "state": "missing", "reason": "ModuleNotFoundError: model3d", "operations": 0}
    monkeypatch.setattr(catalog_module, "_model3d_capabilities", lambda: (component, []))


def _fake_requirements():
    return catalog_module._requirements()


def _with_fake_mv(monkeypatch):
    refs = sorted({step["capability"] for workflow in WORKFLOWS for step in workflow["steps"]
                   if step["capability"].startswith("mv.")})
    capabilities = []
    for id in refs:
        domain = ("delivery" if id.startswith("mv.deliver") else
                  "quality" if id.startswith(("mv.gate", "mv.inspect", "mv.sheet", "mv.handoff")) else "video")
        aliases = ["区間を結合", "納品"] if id == "mv.deliver.join" else []
        capabilities.append({
            "id": id, "kind": "command", "domain": domain, "maturity": "experimental", "summary": id,
            "aliases": aliases, "tags": id.split(".")[1:], "entrypoint": {"argv": id.split("."), "docs": "docs/test.md"},
            "inputs": [], "outputs": [], "parameters": {"status": "cli", "schema": {"type": "object"}},
            "requires": _fake_requirements(), "availability": {"available": True, "reason": None},
        })
    component = {"available": True, "state": "available", "reason": None, "commands": len(capabilities)}
    monkeypatch.setattr(catalog_module, "_mv_capabilities", lambda: (component, capabilities))


def test_catalog_is_valid_and_keeps_optional_model3d_visible(monkeypatch):
    _with_fake_mv(monkeypatch)
    _without_model3d(monkeypatch)
    catalog = build_catalog()
    report = validate_catalog(catalog)
    assert report["valid"], report
    assert catalog["components"]["mv"]["state"] == "available"
    assert catalog["components"]["model3d"]["state"] == "missing"
    assert get_item(catalog, "model3d.render.eye_sheet")["availability"]["available"] is False
    assert get_item(catalog, "workflow.eye_rebuild")["availability"]["available"] is False


def test_model3d_registered_operations_are_merged_with_runtime_effects(monkeypatch):
    _with_fake_mv(monkeypatch)
    package = ModuleType("model3d")
    package.__path__ = []
    ops = ModuleType("model3d.ops")
    ops.describe = lambda: [
        {"operation": "check.eyes", "inputs": ["mesh", "texture"], "outputs": ["report"],
         "summary": "raw eye check", "cacheable": True, "selectable": []},
        {"operation": "render.eye_sheet", "inputs": ["blend", "eye_geometry"], "outputs": ["sheet", "report"],
         "summary": "raw summary", "cacheable": False, "selectable": []},
        {"operation": "external.run", "inputs": [], "outputs": [], "summary": "external",
         "cacheable": False, "selectable": [], "capability": {"tools": ["configured-process"],
             "network_mode": "recipe-defined", "external_process_mode": "always"}},
        {"operation": "check.custom_motion", "inputs": ["track"], "outputs": ["report"],
         "summary": "動きの独自検査", "cacheable": True, "selectable": ["track"]},
    ]
    package.ops = ops
    monkeypatch.setitem(sys.modules, "model3d", package)
    monkeypatch.setitem(sys.modules, "model3d.ops", ops)

    catalog = build_catalog()
    eyes = get_item(catalog, "model3d.check.eyes")
    sheet = get_item(catalog, "model3d.render.eye_sheet")
    external = get_item(catalog, "model3d.external.run")
    custom = get_item(catalog, "model3d.check.custom_motion")
    assert catalog["components"]["model3d"] == {
        "available": True, "state": "available", "reason": None, "operations": 4}
    assert eyes["requires"]["tools"] == []
    assert eyes["requires"]["external_process"]["mode"] == "never"
    assert sheet["summary"].startswith("目を姿勢×見る向き")
    assert sheet["requires"]["tools"] == ["blender"]
    assert sheet["requires"]["external_process"]["mode"] == "always"
    assert external["requires"]["network"]["mode"] == "recipe-defined"
    assert external["requires"]["external_process"]["mode"] == "always"
    assert custom["summary"] == "動きの独自検査"
    assert custom["parameters"]["status"] == "undocumented"


def test_goal_search_prefers_workflow_then_specific_tool(monkeypatch):
    _with_fake_mv(monkeypatch)
    _without_model3d(monkeypatch)
    result = search_catalog(build_catalog(), "目の破綻を確認して直したい", limit=5)
    ids = [row["item"]["id"] for row in result["results"]]
    assert ids[0] == "workflow.eye_rebuild"
    assert "model3d.render.eye_sheet" in ids


def test_production_check_headings_find_the_verified_command():
    catalog = build_catalog()
    goals = {
        "演出制限": "mv.story.check",
        "配役と参照画像": "mv.story.plan",
        "絵コンテ変換": "mv.story.compile",
        "字幕配置": "mv.fx.draft",
        "発音の下書き": "mv.mora-draft",
        "振付の移植": "mv.story.compile",
        "完成動画の明滅を調べる": "mv.gate.flashes",
    }
    for query, expected in goals.items():
        hits = search_catalog(catalog, query, limit=1)["results"]
        assert hits and hits[0]["item"]["id"] == expected, query
        assert hits[0]["item"]["maturity"] == "verified", query


@pytest.mark.parametrize("missing", [False, True])
def test_image_to_stage_goals(monkeypatch, missing):
    if missing:
        _without_model3d(monkeypatch)
    catalog = build_catalog(runtime=False)
    pairs = {
        "画像から2Dと3Dの制作工程をつなぐ": "mv.fx.timeline.camera3d",
        "カメラ演出を再利用する": "mv.fx.timeline.camera3d",
        "絵コンテのカメラを3Dに渡す": "mv.fx.timeline.camera3d",
        "踊り手の見切れを描く前に調べる": "model3d.check.on_screen",
        "手足の見切れ": "model3d.check.on_screen",
        "髪や袖を揺らす": "model3d.motion.spring_bones",
        "髪に揺れをつける": "model3d.motion.spring_bones",
        "袖を動かす": "model3d.motion.sleeve_bones",
        "動きの手直し": "model3d.motion.edit_keypoints",
        "骨の移し替え": "model3d.motion.retarget",
        "動きの検査": "model3d.check.animation",
        "ステージを描く": "model3d.render.stage",
        "マスクを作る": "mv.fx.masks",
        "透過連番を重ねる": "mv.overlay",
        "つなぎをずらす": "mv.dance.render",
        "前後移動": "mv.fx.render",
        "回転中心": "mv.dance.render",
        "顔の見切れ": "mv.gate.faces",
    }
    for query, expected in pairs.items():
        hit, = search_catalog(catalog, query, limit=1)["results"]
        assert hit["item"]["id"] == expected, query
        if missing and expected.startswith("model3d."):
            assert hit["item"]["availability"]["available"] is False
            assert hit["item"]["availability"]["component_state"] == "missing"
    workflow = get_item(catalog, "workflow.character_3d")
    assert [step["capability"] for step in workflow["steps"] if step["required"]] == ["model3d.run"]
    assert "starter.image_to_stage" in [entry["id"] for entry in workflow["starters"]]


def test_refinish_goals_find_the_recipe_or_the_specific_tool_first():
    catalog = build_catalog()
    pairs = {
        "既存の動画を背景にして仕上げ直す": ["workflow.video_refinish", "mv.fx.timeline.render"],
        "色タグを揃える": ["mv.fx.clips", "mv.inspect.cuts"],
        "カットの位置を出す": ["mv.inspect.cuts", "mv.sheet"],
    }
    for query, expected in pairs.items():
        ids = [row["item"]["id"] for row in search_catalog(catalog, query, limit=2)["results"]]
        assert ids == expected, (query, ids)
    goals = {
        "workflow.video_refinish": ["完成した動画を部分的に直したい", "手元のMP4にエフェクトを足したい"],
        "mv.fx.clips": ["動画の色タグの統一", "色空間タグを統一したい"],
        "mv.inspect.cuts": ["動画の切り替わりを調べたい", "動画の色タグを調べたい", "カットが変わる秒数を一覧にしたい"],
        "mv.sheet": ["カットの中央を一覧にしたい", "動画のピクセル座標を調べる"],
        "mv.fx.timeline.render": ["区間だけ再描画したい"],
        "mv.deliver.join": ["動画を再圧縮せずに結合したい"],
        "mv.fx.timeline.plan": ["ショットの時刻"],
        "mv.overlay": ["背景に歌詞"],
    }
    for wanted, queries in goals.items():
        for query in queries:
            ids = [row["item"]["id"] for row in search_catalog(catalog, query, limit=3)["results"]]
            assert ids[:1] == [wanted], (query, ids)
    assert "直接" in get_item(catalog, "mv.fx.clips")["summary"]
    assert "mv.inspect.cuts" not in [row["item"]["id"] for row in search_catalog(catalog, "カット表と歌詞", limit=3)["results"]]


def test_delivery_workflow_names_each_output_stage():
    workflow = next(item for item in WORKFLOWS if item["id"] == "workflow.delivery")
    ids = [step["capability"] for step in workflow["steps"]]
    assert "mv.deliver.join" in ids
    assert "mv.deliver.review-copy" in ids
    assert "mv.deliver.split" in ids
    assert "必要に応じて" in workflow["summary"]


def test_search_filters_and_parameter_coverage(monkeypatch):
    _with_fake_mv(monkeypatch)
    _without_model3d(monkeypatch)
    catalog = build_catalog()
    result = search_catalog(catalog, "納品用に区間を結合", domain="delivery", available_only=True)
    ids = [row["item"]["id"] for row in result["results"]]
    assert "workflow.delivery" in ids
    assert "mv.deliver.join" in ids
    assert catalog["coverage"]["parameters"]["undocumented"] >= 5


def test_cli_returns_json_and_structured_not_found(monkeypatch, capsys):
    _with_fake_mv(monkeypatch)
    _without_model3d(monkeypatch)
    assert capabilities_cli.main(["--compact", "search", "動画の破綻を探す", "--limit", "2"]) == 0
    success = json.loads(capsys.readouterr().out)
    assert success["ok"] is True
    assert success["result"]["results"][0]["item"]["id"] == "workflow.inspect_and_repair"

    assert capabilities_cli.main(["show", "missing.item"]) == 2
    failure = json.loads(capsys.readouterr().err)
    assert failure == {"ok": False, "error": {"code": "NOT_FOUND",
        "message": "能力または workflow が見つかりません: missing.item",
        "details": {"id": "missing.item"}, "retryable": True}}


def test_cli_argument_errors_are_json(monkeypatch, capsys):
    _with_fake_mv(monkeypatch)
    _without_model3d(monkeypatch)
    assert capabilities_cli.main(["search"]) == 2
    failure = json.loads(capsys.readouterr().err)
    assert failure["ok"] is False
    assert failure["error"]["code"] == "ARGUMENT_ERROR"
    assert failure["error"]["retryable"] is True


def test_boolean_optional_argument_becomes_a_boolean_schema():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--feature", action=argparse.BooleanOptionalAction, default=None)
    action = next(item for item in parser._actions if item.dest == "feature")
    argument = catalog_module._argument(action)
    assert argument["type"] == "bool"
    assert catalog_module._schema([argument])["properties"]["feature"]["type"] == "boolean"


def test_append_argument_becomes_a_repeatable_array_schema():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--region", action="append", default=[])
    action = next(item for item in parser._actions if item.dest == "region")
    schema = catalog_module._schema([catalog_module._argument(action)])
    prop = schema["properties"]["region"]
    assert prop["type"] == "array"
    assert prop["items"]["type"] == "string"
    assert prop["x-repeatable"] is True


def test_missing_optional_extra_is_reported(monkeypatch):
    monkeypatch.setattr(catalog_module.importlib_util, "find_spec", lambda name: None)
    availability = catalog_module._availability_for_extras(["fx"])
    assert availability == {"available": False,
                            "reason": "optional extra が現在のPython環境にありません",
                            "missing_extras": [{"extra": "fx", "import": "cv2"}]}


def test_component_failure_treats_missing_submodule_as_broken():
    top = ModuleNotFoundError("No module named 'model3d'")
    top.name = "model3d"
    sub = ModuleNotFoundError("No module named 'model3d.ops'")
    sub.name = "model3d.ops"
    dependency = ModuleNotFoundError("No module named 'numpy'")
    dependency.name = "numpy"

    known = {"model3d", "model3d.ops"}
    assert catalog_module._component_failure(top, known)[0] == "missing"
    assert catalog_module._component_failure(sub, known)[0] == "broken"
    assert catalog_module._component_failure(dependency, known)[0] == "broken"


def test_optional_extras_follow_the_actual_subcommand():
    assert catalog_module._mv_extras(("analyze",)) == ["analysis"]
    assert catalog_module._mv_extras(("audio", "grid")) == ["analysis"]
    assert catalog_module._mv_extras(("audio", "keys")) == []
    assert catalog_module._mv_extras(("story", "prepare")) == ["analysis", "fx"]
    assert catalog_module._mv_extras(("story", "plan")) == []
    assert catalog_module._mv_extras(("audio", "end")) == []
    assert catalog_module._mv_extras(("fx", "legacy")) == []
    assert catalog_module._mv_extras(("fx", "timeline", "plan")) == []
    assert catalog_module._mv_extras(("fx", "timeline", "render")) == ["fx"]
    assert catalog_module._mv_extras(("dance", "plan")) == []
    assert catalog_module._mv_extras(("dance", "render")) == ["fx"]
    assert catalog_module._mv_extras(("gate", "voice")) == ["analysis"]
    assert catalog_module._mv_extras(("gate", "check")) == []
    assert catalog_module._mv_extras(("overlay",)) == ["fx"]


def test_runtime_effects_distinguish_send_and_configured_tools():
    assert catalog_module.MV_RUNTIME[("inspect", "check")]["network"] == "opt-in"
    assert catalog_module.MV_RUNTIME[("run-adapter",)]["network"] == "recipe-defined"
    assert catalog_module.MV_RUNTIME[("fx", "legacy")]["external_process"] == "always"
    assert catalog_module.MV_RUNTIME[("audio", "end")]["external_process"] == "always"
    assert catalog_module.MV_RUNTIME[("audio", "end")]["tools"] == ["ffmpeg"]


def test_real_mv_parser_exposes_workflow_commands():
    try:
        import mv_pipeline.cli  # noqa: F401
    except ImportError:
        pytest.skip("最小単体試験には既存のmv CLIを置いていない")
    component, capabilities = catalog_module._mv_capabilities()
    assert component["state"] == "available"
    by_id = {item["id"]: item for item in capabilities}
    expected = {step["capability"] for workflow in WORKFLOWS for step in workflow["steps"]
                if step["capability"].startswith("mv.")}
    assert expected <= set(by_id)
    assert by_id["mv.audio.grid"]["parameters"]["schema"]["type"] == "object"
    assert by_id["mv.workflow.plan"]["parameters"]["schema"]["properties"]["lyrics"]["type"] == "boolean"
    assert by_id["mv.inspect.check"]["requires"]["network"]["mode"] == "opt-in"
    assert validate_catalog(build_catalog())["valid"] is True


def test_motion_goals_find_the_operation_before_and_after_editing():
    pytest.importorskip("model3d.ops")
    catalog = build_catalog(runtime=False)
    goals = {
        "点のフレームレートを動画に合わせたい": "motion.resample_keypoints",
        "VRMで動きの転写用の骨を用意する": "vrm.motion_rig",
        "顔の向きを区間で修正する": "motion.edit_keypoints",
        "頭の基準角を固定": "motion.retarget",
        "動きを元の骨名に戻す": "vrm.apply_motion",
        "髪が揺れるようにしたい": "motion.spring_bones",
        "袖口に少し遅れをつけたい": "motion.sleeve_bones",
        "帯の揺れの対象を選ぶ": "motion.ribbon_bones",
    }
    for query, operation in goals.items():
        best = search_catalog(catalog, query, limit=1)["results"]
        assert best and best[0]["item"]["id"] == "model3d." + operation, query


def test_real_model3d_registry_exposes_workflow_operations():
    try:
        import model3d.ops  # noqa: F401
    except ImportError:
        pytest.skip("最小単体試験にはmodel3d extraを置いていない")
    component, capabilities = catalog_module._model3d_capabilities()
    if not component["available"]:
        pytest.skip(component["reason"] or "model3d registryを読み込めない")
    by_id = {item["id"]: item for item in capabilities}
    expected = {step["capability"] for workflow in WORKFLOWS for step in workflow["steps"]
                if step["capability"].startswith("model3d.")}
    assert expected <= set(by_id)
    assert by_id["model3d.check.eyes"]["requires"]["tools"] == []
    assert by_id["model3d.external.run"]["requires"]["network"]["mode"] == "recipe-defined"


def test_track_comparison_is_discoverable_by_goal_and_lists_real_parameters():
    match_ops = pytest.importorskip("model3d.ops.match_ops")
    catalog = build_catalog()
    query = "3Dのカメラトラックを前の版と比較して変更区間を検出する"
    for goal, domain in [(query, None), (query, "model3d"), ("台本の値を比べる", None), ("カメラ軌道の差分", None)]:
        first = search_catalog(catalog, goal, domain=domain, limit=1)["results"][0]["item"]
        assert first["id"] == "model3d.check.track_match"
    item = get_item(catalog, "model3d.check.track_match")
    assert item["inputs"] == ["left", "right"] and item["outputs"] == ["report"]
    assert item["parameters"]["status"] == "schema"
    schema = item["parameters"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == match_ops.PARAMETERS
    assert schema["properties"]["tolerance"]["default"] == 0
    assert schema["properties"]["top"]["minimum"] == 1
    assert item["requires"]["network"]["mode"] == item["requires"]["external_process"]["mode"] == "never"


@pytest.mark.parametrize("query", ["一枚絵を動かす", "一枚の画像から動画", "静止画から動画", "一枚の画像から動画を作りたい",
                                   "静止画を動画にしたい", "一枚の画像から動画生成してください"])
def test_one_image_goals_find_the_quick_command_and_the_recipe_first(query):
    try:
        import mv_pipeline.cli  # noqa: F401
    except ImportError:
        pytest.skip("最小単体試験には既存のmv CLIを置いていない")
    catalog = build_catalog()
    top = [row["item"]["id"] for row in search_catalog(catalog, query, limit=3)["results"]]
    assert top[0] in {"workflow.one_image", "mv.fx.quick"}               # 最初に出るのは、レシピを指す workflow か命令
    assert {"workflow.one_image", "mv.fx.quick"} <= set(top)
    workflow = get_item(catalog, "workflow.one_image")
    quick = get_item(catalog, "mv.fx.quick")
    assert workflow["docs"] == quick["entrypoint"]["docs"] == "docs/recipes/one-image.md"
    assert quick["requires"]["external_process"]["mode"] == "opt-in" and quick["maturity"] == "verified"
    starter = workflow["starters"][0]
    assert starter["commands"][0] == ["uv", "sync", "--locked", "--extra", "fx"]
    assert all("--no-sync" in command for command in starter["commands"][1:])
