"""能力カタログの公開入口。

実装本体は ``_capability_catalog_impl`` に置く。任意のパッケージが未導入か、
導入済みで一部が欠けているかの区別も実装本体と共用する。テストや既存の
利用者が差し替えてきた内部フックは引き続きこの入口から使える。
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from . import _capability_catalog_impl as _impl
from . import catalog_tools, resources
from .capability_workflows import WORKFLOWS
from .evaluations import EvaluationError, apply_evaluations
from .maturity import MaturityAssessmentError, apply_assessments
from .runtime import apply_runtime

CatalogError = _impl.CatalogError
CATALOG_SCHEMA = _impl.CATALOG_SCHEMA
SEARCH_SCHEMA = _impl.SEARCH_SCHEMA
VALID_MATURITY = _impl.VALID_MATURITY
VALID_PARAMETER_STATUS = _impl.VALID_PARAMETER_STATUS
VALID_COMPONENT_STATES = _impl.VALID_COMPONENT_STATES
VALID_EFFECT_MODES = _impl.VALID_EFFECT_MODES
EXTRA_IMPORTS = _impl.EXTRA_IMPORTS
MACHINE_READABLE_PARAMETER_STATUS = _impl.MACHINE_READABLE_PARAMETER_STATUS
TOOL_RESOLUTION = _impl.TOOL_RESOLUTION
MV_OVERRIDES = _impl.MV_OVERRIDES
MV_COMMAND_OVERRIDES = _impl.MV_COMMAND_OVERRIDES
MV_RUNTIME = _impl.MV_RUNTIME
_LIBROSA_NOTE = "librosa が、使える読み取り部品を調べるために PATH の ffmpeg -version を試す場合がある。復号には使わない"
_PCM_NOTE = "soundfile で読めない音源（M4A・動画の音など）を渡したときだけ、FFmpeg で一時の WAV に直す"
_OTHER_AUDIO: _impl._Runtime = {"external_process": "opt-in", "tools": ["ffmpeg"], "external_process_note": "PCM の WAV 以外の音源を渡したときだけ、FFmpeg で復号する"}
_DECLARED: dict[tuple[str, ...], _impl._Runtime] = {
    # These entrypoints only validate/read/write local JSON, images or audio in
    # Python. Keep them explicit so complete MV routes do not inherit unknown.
    **{("workflow", action): {} for action in ("plan", "omit", "restore")},
    **{("formats", action): {} for action in ("identify", "migrate")},
    ("lyric-motion",): {},
    ("lyrics", "convert"): {},
    ("lyrics", "merge"): {},
    ("lipsync",): {},
    ("decompile",): {"external_process": "always", "tools": ["ffmpeg"],
                     "external_process_note": "動画と音声をローカルで復号する"},
    ("decompile-score",): {"external_process": "always", "tools": ["separate-python"],
                           "external_process_note": "Terpsichore と Daedalus をローカルで起動する"},
    ("decompile-recast",): {"external_process": "always", "tools": ["separate-python", "ffmpeg"],
                            "external_process_note": "Terpsichore、Daedalus、Aether と FFmpeg をローカルで起動する"},
    ("mouth-track",): {"external_process": "always", "tools": ["ffmpeg"],
                       "external_process_note": "ローカルで動画を復号する"},
    ("mora-draft",): _OTHER_AUDIO,
    ("cue-editor",): _OTHER_AUDIO,
    ("features",): {},
    **{("archive", action): {} for action in ("plan", "pack", "list", "restore", "verify")},
    **{("archive", action): {"network": "opt-in",
                            "network_note": "Google Drive の同期フォルダーへの明示的な書き出し、または --live での照会"}
       for action in ("bind", "send", "check-drive", "release")},
    ("archive", "upload"): {"network": "always", "network_note": "--allow-send を付けたときだけ、指定した Drive のフォルダーへ API で送る"},
    ("archive", "fetch"): {"network": "always", "network_note": "指定した Drive のフォルダーから API で読む"},
    **{("archive", action): {"external_process": "always", "tools": ["configured-crypt-program"],
                             "external_process_note": "--crypt の設定に書いた暗号化のプログラムを起動する"} for action in ("seal", "unseal")},
    ("song-history",): {},
    **{("story", action): {} for action in (
        "propose", "review", "history", "diff", "restore", "export", "analyze", "plan",
        "revise", "check", "record", "draft", "prepare", "compile", "compare", "replan",
    )},
    ("story", "evidence"): {"external_process": "always", "tools": ["ffmpeg"],
                            "external_process_note": "参照動画の検査区間をローカルで復号する"},
    **{(name,): {} for name in ("apply-edits", "confirm-assets", "import-alignment", "status",
                                "update-lyrics", "validate")},
    ("export-brief",): {},
    ("import-storyboard",): {},
    ("rebase-storyboard",): {},
    ("update-lyrics",): {},
    ("import-assets",): {},
    ("fx", "timeline", "plan"): {},
    **{("gate", action): {} for action in ("timeline", "demo", "preflight")},
    **{("gate", action): {"external_process": "opt-in", "tools": ["ffmpeg"], "external_process_note": _PCM_NOTE}
       for action in ("lines", "voice", "notes", "repeat")},
    **{("fx", action): {} for action in ("accept", "demo", "guides", "masks", "points")},
    ("fx", "timeline", "demo"): {"external_process": "always", "tools": ["ffmpeg"],
                                 "external_process_note": "つなぎの見本に使う合成動画を書き出す"},
    **{("dance", action): {} for action in ("accept", "plan", "revisions")},
    **{("export", action): {} for action in ("remotion-props", "subtitles")},
    ("handoff", "check"): {},
    ("demo",): {"external_process": "always", "tools": ["ffmpeg"],
                "external_process_note": "合成素材の音源を正規化してprojectを初期化する"},
    ("cue-movie",): {"external_process": "always", "tools": ["ffmpeg"],
                     "external_process_note": "ローカルで背景と台本を重ねて試写を書き出し、映像と音声を確認する"},
    ("song-clip",): {"external_process": "always", "tools": ["ffmpeg"], "external_process_note": "ローカルで前の試写の背景を読み、指定した区間を書き出す"},
    ("workbench",): {"network": "environment-dependent", "external_process": "always", "tools": ["browser", "loopback", "ffmpeg"],
                     "network_note": "待ち受けるのは 127.0.0.1 だけで、外へ送る命令は画面に出さない。画面から layer render を動かし、管理ブラウザーが未取得のときだけ取得し得る",
                     "external_process_note": "既定のブラウザーを開き（--no-open で省略）、選んだ命令と短い試写を子プロセスで動かす"},
    ("song",): {"external_process": "always", "tools": ["ffmpeg"],
                "external_process_note": "ローカルで音源を正規化し、動画の書き出しと再検査をする"},
    ("render",): {"network": "environment-dependent", "external_process": "always",
                  "tools": ["node", "remotion", "remotion-ffmpeg", "browser", "ffmpeg"],
                  "network_note": "Chrome Headless Shellが未取得でORPHEUS_BROWSERも未指定の初回はRemotionがブラウザーを取得し得る",
                  "external_process_note": "Node/Remotionで描画し、FFmpegで動画と音声を検証する"},
    ("preview",): {"network": "environment-dependent", "external_process": "always",
                   "tools": ["node", "remotion", "remotion-ffmpeg", "browser", "ffmpeg"],
                   "network_note": "管理ブラウザーが未取得でORPHEUS_BROWSERも未指定の初回はRemotionがブラウザーを取得し得る",
                   "external_process_note": "--studioではRemotion Studioとbrowser、通常previewでは描画とFFmpegの検証を使う"},
    ("resume",): {"network": "environment-dependent", "external_process": "opt-in",
                  "tools": ["node", "remotion", "remotion-ffmpeg", "browser", "ffmpeg"],
                  "network_note": "再描画が必要で管理ブラウザーが未取得の場合はRemotionがブラウザーを取得し得る",
                  "external_process_note": "必要入力が揃い、同一renderのcacheが無いか無効な場合に描画と検証を再開する。--from separation / alignment では、前に使った設定の外部adapterも起動する"},
    ("run-adapter",): {"network": "recipe-defined", "external_process": "always",
                       "tools": ["configured-adapter", "ffmpeg"],
                       "network_note": "argvで指定した同期器・分離器の実装と設定次第。未キャッシュ重みを取得する実装もあり得る",
                       "external_process_note": "外部adapterを起動し、separationでは出力音声をFFmpegで確認する"},
    ("workflow", "check"): {"external_process": "opt-in", "tools": ["ffmpeg"],
                            "external_process_note": "gate設定など動画検査の材料を渡した場合にFFmpegを使う"},
    **{("audio", action): {} for action in ("keys", "drive", "compare")},
    ("analyze",): {"external_process": "environment-dependent", "external_process_note": _LIBROSA_NOTE},
    **{("audio", action): {"external_process": "environment-dependent", "external_process_note": f"{_LIBROSA_NOTE}。{_PCM_NOTE}"}
       for action in ("grid", "hits")},
    ("audio", "beats"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("audio", "structure"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("audio", "wav"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("audio", "features"): {"external_process": "always", "tools": ["ffmpeg"],
                            "external_process_note": "音源をFFmpegで復号して各コマの値を測る"},
    ("audio", "end"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("audio", "lows"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("dance", "demo"): {"external_process": "always", "tools": ["ffmpeg"],
                         "external_process_note": "合成の人物動画を書き出す"},
    ("inspect", "demo"): {"external_process": "always", "tools": ["ffmpeg"],
                           "external_process_note": "既知の異常を入れた合成動画を書き出す"},
    ("gate", "check"): {"external_process": "opt-in", "tools": ["ffmpeg"],
                         "external_process_note": "gate設定にvideo・master・flash・tailなど動画検査の材料がある場合に起動する"},
    ("gate", "tail"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("gate", "final"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("sheet",): {"external_process": "opt-in", "tools": ["ffmpeg"],
                 "external_process_note": "動画入力または並べた動画の出力でFFmpegを使う"},
    ("deliver", "join"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "review-copy"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "split"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "kit"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("deliver", "kit-check"): {"external_process": "always", "tools": ["ffmpeg"]},
    ("layer", "render"): {"network": "environment-dependent", "external_process": "always",
                          "tools": ["node", "remotion", "browser"],
                          "network_note": "管理ブラウザーが未取得でORPHEUS_BROWSERも未指定の初回はRemotionがブラウザーを取得し得る"},
}
MV_RUNTIME.update(_DECLARED)
for _path in (("render",), ("preview",), ("resume",), ("layer", "render")):
    MV_RUNTIME[_path]["tools"] = [*MV_RUNTIME[_path]["tools"], "loopback"]
MODEL3D_OVERRIDES = _impl.MODEL3D_OVERRIDES
MODEL3D_OVERRIDES["check.eyes"].update(network_mode="never", external_process_mode="never")
for _name in ("model.eye_rig", "model.eye_keys", "vrm.look_at", "render.eye_sheet"):
    MODEL3D_OVERRIDES[_name].update(network_mode="never", external_process_mode="always")
MODEL3D_OVERRIDES.setdefault("blender.run_script", {
    "tools": ["blender"], "network_mode": "recipe-defined", "external_process_mode": "always",
    "network_note": "指定したBlender Python scriptと有効化するadd-onの実装次第",
    "external_process_note": "指定したBlenderをbackgroundまたは対話モードで毎回起動する",
})
MODEL3D_OVERRIDES.setdefault("render.assemble", {
    "tools": ["ffmpeg"],
    "tool_requirements": [{
        "name": "ffmpeg", "resolution": "parameter-or-context-or-bundled-or-path",
        "parameter": "ffmpeg", "context_tool": "ffmpeg", "required_on_path": False,
        "bundled_by": "imageio-ffmpeg",
    }],
    "network_mode": "never", "external_process_mode": "always",
    "external_process_note": "PNG連番と任意の音声をH.264/AACへまとめ、出力をFFmpegで読み戻す",
})
importlib = _impl.importlib
importlib_util = _impl.importlib_util

# テスト・拡張で使ってきた補助関数も互換のため公開する。
_normal = _impl._normal
_json_value = _impl._json_value
_effect = _impl._effect
_tool_requirement = _impl._tool_requirement
_requirements = _impl._requirements
_mode = _impl._mode
_argument = _impl._argument
_schema = _impl._schema
_walk_parser = _impl._walk_parser
_mv_extras = _impl._mv_extras
_availability_for_extras = _impl._availability_for_extras
_placeholder = _impl._placeholder
_workflow_availability = _impl._workflow_availability
_workflow_parameter_readiness = _impl._workflow_parameter_readiness
_parameter_statuses = _impl._parameter_statuses
_ngrams = _impl._ngrams
_score = _impl._score

_ORIGINAL_MV_CAPABILITIES = _impl._mv_capabilities


_component_failure = _impl._component_failure


def _unknown_effects(item, *, domain):
    """明示metadataの無い実行可能な項目を、副作用なしと推測せずunknownにする。"""
    requires = item["requires"]
    if not requires["tools"] and requires["network"]["mode"] == "never":
        requires["network"] = {"mode": "unknown", "note": f"この{domain}は通信可否のmetadataをまだ公開していません"}
    if not requires["tools"] and requires["external_process"]["mode"] == "never":
        requires["external_process"] = {"mode": "unknown", "note": f"この{domain}は外部process起動のmetadataをまだ公開していません"}


def _mv_capabilities():
    component, capabilities = _ORIGINAL_MV_CAPABILITIES()
    for item in capabilities:
        if item["kind"] == "command-group":
            continue
        path = tuple(item["entrypoint"]["argv"][1:])
        if path not in MV_RUNTIME:
            _unknown_effects(item, domain="command")
    return component, capabilities


def _declared(mapping, *keys):
    return any(key in mapping for key in keys)


def _model3d_capabilities() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """model3d登録表を1回読み、効果ごとの明示宣言だけを確定値として扱う。"""
    component = {"available": False, "state": "missing", "reason": None, "operations": 0}
    try:
        ops = importlib.import_module("model3d.ops")
        descriptions = ops.describe()
    except Exception as error:
        state, reason = _component_failure(error, {"model3d", "model3d.ops"})
        component.update(state=state, reason=reason)
        return component, []
    capabilities = [{
        "id": "model3d.run", "kind": "command", "domain": "model3d", "maturity": "experimental",
        "summary": "RecipeGraphを依存順に実行し、生成物・観測・未解決・再利用元をRunRecordへ残す。",
        "aliases": ["3Dレシピ", "3Dモデルを加工", "VRM", "Blender"], "tags": ["recipe", "run"],
        "entrypoint": {"argv": ["model3d", "run", "RECIPE"], "docs": "docs/model3d.md"},
        "inputs": ["recipe"], "outputs": ["RunRecord", "工程ごとの生成物"],
        "parameters": {"status": "schema", "schema": {"$ref": "tools/model3d/src/model3d/schemas/recipe.schema.json"}},
        "requires": _requirements(["model3d"], ["recipe-defined"], network="recipe-defined",
                                  external_process="recipe-defined",
                                  network_note="recipe内のexternal.runなど、選んだ操作と設定次第",
                                  external_process_note="recipe内の操作がBlenderや任意CLIを起動する場合がある"),
        "availability": {"available": True, "reason": None},
    }]
    if callable(getattr(ops, "plan_recipe", None)):
        capabilities.append({
            "id": "model3d.plan", "kind": "command", "domain": "model3d", "maturity": "experimental",
            "summary": "3D レシピを実行せず、工程の順番、外部プログラムや通信の条件と設定の不備を確認する。",
            "aliases": ["3Dレシピの実行前確認", "3Dレシピを実行せず確認", "3Dの処理順", "3Dレシピの外部プログラム",
                        "3Dレシピの通信", "3Dレシピの外部プログラムと通信条件", "レシピで起動する外部プログラム",
                        "レシピの実行順", "レシピを実行する前に", "3Dレシピの設定", "レシピの事前確認", "model3d dry run"],
            "tags": ["recipe", "plan"],
            "entrypoint": {"argv": ["model3d", "plan", "RECIPE"], "docs": "docs/model3d.md"},
            "inputs": ["recipe"], "outputs": ["工程順と実行条件、引数の確認結果"],
            "parameters": {"status": "schema", "schema": {"$ref": "tools/model3d/src/model3d/schemas/recipe.schema.json"}},
            "requires": _requirements(["model3d"], [], network="never", external_process="never"),
            "availability": {"available": True, "reason": None},
        })
    for raw in descriptions:
        name = raw["operation"]
        metadata = raw.get("capability") if isinstance(raw.get("capability"), dict) else {}
        override = MODEL3D_OVERRIDES.get(name, {})
        parameters = (metadata.get("parameters") if isinstance(metadata.get("parameters"), dict)
                      else {"status": "undocumented", "schema": None})
        tools = list(metadata.get("tools") or override.get("tools") or [])
        network_declared = _declared(metadata, "network", "network_mode") or _declared(override, "network", "network_mode")
        external_declared = (_declared(metadata, "external_process", "external_process_mode", "tools")
                             or _declared(override, "external_process", "external_process_mode", "tools"))
        network_value = metadata.get("network_mode", metadata.get("network", override.get("network_mode", override.get("network"))))
        external_value = metadata.get("external_process_mode", metadata.get("external_process",
                                      override.get("external_process_mode", override.get("external_process"))))
        network = _mode(network_value) if network_declared else "unknown"
        if _declared(metadata, "external_process", "external_process_mode") or _declared(override, "external_process", "external_process_mode"):
            external = _mode(external_value)
        elif external_declared and tools:
            external = "always"
        else:
            external = "unknown"
        requirements = _requirements(["model3d"], tools, network=network, external_process=external,
                                     network_note=metadata.get("network_note") or override.get("network_note"),
                                     external_process_note=metadata.get("external_process_note") or override.get("external_process_note"))
        declared_tools = metadata.get("tool_requirements") or override.get("tool_requirements")
        if declared_tools is not None:
            requirements["tool_requirements"] = resources.clone_json(declared_tools)
        capabilities.append({
            "id": f"model3d.{name}", "kind": "operation", "domain": "model3d",
            "maturity": metadata.get("maturity", "experimental"),
            "summary": override.get("summary") or metadata.get("summary") or raw.get("summary") or name,
            "aliases": list(dict.fromkeys([*(metadata.get("aliases") or []), *(override.get("aliases") or [])])),
            "tags": list(dict.fromkeys([name.split(".", 1)[0], *(metadata.get("tags") or [])])),
            "entrypoint": {"argv": ["model3d", "run", "RECIPE"], "recipe_operation": name,
                           "docs": metadata.get("docs", "docs/model3d.md")},
            "inputs": list(raw.get("inputs") or []), "outputs": list(raw.get("outputs") or []), "parameters": parameters,
            "requires": requirements,
            "cacheable": bool(raw.get("cacheable", True)), "selectable": list(raw.get("selectable") or []),
            "availability": {"available": True, "reason": None},
        })
    component.update(available=True, state="available", reason=None, operations=len(descriptions))
    return component, capabilities


def _installed_starters(workflow):
    """配布版では同梱しない例や uv プロジェクトの代わりに、導入済みの CLI を使う。"""
    if workflow["id"] == "workflow.lyric_mv_fx":
        return [{
            "id": "starter.synthetic_song", "kind": "synthetic-demo",
            "summary": "合成音と風景で歌詞付き動画を作り、ブラウザーで歌詞の時刻を確認する。",
            "commands": [["orpheus-mv", "song", "PROJECT_DIR", "--demo", "--size", "640x360"]],
            "docs": "docs/song.md", "assets": "generated-synthetic",
            "expected_outputs": ["PROJECT_DIR/master.mp4", "PROJECT_DIR/review.html",
                                 "PROJECT_DIR/sheet.jpg", "PROJECT_DIR/checks/workflow_report.json"],
            "limitations": ["fx extra が必要", "歌声を含まない", "作品としての採用は人が決める"],
        }]
    result = []
    for starter in workflow["starters"]:
        commands = []
        for args in starter["commands"]:
            if any(arg.startswith("examples/") for arg in args):
                break  # リポジトリだけにある 3D レシピなどを配布版から案内しない
            if args[:2] == ["uv", "sync"]:
                continue
            if len(args) < 4 or args[:3] != ["uv", "run", "--no-sync"] or args[3] not in {"mv", "model3d"}:
                break  # ソースが必要な手順の一部だけを出さない
            commands.append(["orpheus-mv" if args[3] == "mv" else "model3d", *args[4:]])
        else:
            if commands:
                result.append({**starter, "commands": commands})
    return result


def build_catalog(*, runtime: bool = True) -> dict[str, Any]:
    """現在の登録表からカタログを組み立てる。private実装のglobal関数は差し替えない。"""
    mv_component, capabilities = _mv_capabilities()
    model3d_component, model3d = _model3d_capabilities()
    capabilities.extend(model3d)
    tool_components, tools = catalog_tools.capabilities()
    capabilities.extend(tools)
    components = {"mv": mv_component, "model3d": model3d_component, **tool_components}
    by_id = {item["id"]: item for item in capabilities}
    for workflow in WORKFLOWS:
        for step in workflow["steps"]:
            if step["capability"] not in by_id:
                prefix = step["capability"].split(".", 1)[0]
                component_name = prefix if prefix in components else "mv"
                item = _placeholder(step["capability"], component_name, components[component_name])
                capabilities.append(item)
                by_id[item["id"]] = item
    capabilities.sort(key=lambda item: item["id"])
    workflows: list[dict[str, Any]] = []
    for raw in WORKFLOWS:
        item = resources.clone_json(dict(raw))
        item["availability"] = _workflow_availability(item, by_id)
        if not resources.SOURCE_TREE:
            item["starters"] = _installed_starters(item) if item["availability"]["available"] else []
        elif any(s["id"] == "starter.gpu_rehearsal" for s in raw["starters"]):
            # The local rehearsal is only distributed in the source tree.
            item["aliases"] = [
                *raw["aliases"], "GPUジョブ管理", "GPUの仕事", "外部GPU", "GPUの起動承認", "GPUの模擬実行",
                "GPUに渡すファイル", "GPUで使うファイル", "予算と荷造り", "GPUの荷造り",
            ]
        item["parameter_readiness"] = _workflow_parameter_readiness(item, by_id)
        workflows.append(item)
    workflows.sort(key=lambda item: item["id"])
    try:
        apply_assessments(capabilities, workflows)
    except MaturityAssessmentError as error:
        raise CatalogError("INVALID_MATURITY_ASSESSMENTS", str(error), errors=error.errors) from error
    try:
        apply_evaluations(capabilities, workflows)
    except EvaluationError as error:
        raise CatalogError("INVALID_EVALUATIONS", str(error), errors=error.errors) from error
    counts = Counter(item["parameters"]["status"] for item in capabilities)
    catalog = {"schema_version": CATALOG_SCHEMA, "components": components,
            "coverage": {"capabilities": len(capabilities), "workflows": len(workflows),
                         "parameters": {key: counts.get(key, 0) for key in sorted(VALID_PARAMETER_STATUS)},
                         "machine_readable_parameters": sum(counts.get(key, 0) for key in MACHINE_READABLE_PARAMETER_STATUS)},
            "capabilities": capabilities, "workflows": workflows}
    if runtime:
        apply_runtime(catalog)
    return catalog


def validate_catalog(catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    return _impl.validate_catalog(catalog if catalog is not None else build_catalog())


filter_items = _impl.filter_items
get_item = _impl.get_item
search_catalog = _impl.search_catalog
_search_catalog = _impl._search_catalog

__all__ = [
    "CatalogError", "CATALOG_SCHEMA", "SEARCH_SCHEMA", "VALID_MATURITY",
    "VALID_PARAMETER_STATUS", "VALID_COMPONENT_STATES", "VALID_EFFECT_MODES",
    "MACHINE_READABLE_PARAMETER_STATUS", "TOOL_RESOLUTION",
    "MV_OVERRIDES", "MV_COMMAND_OVERRIDES", "MV_RUNTIME", "MODEL3D_OVERRIDES", "build_catalog",
    "validate_catalog", "filter_items", "get_item", "search_catalog",
]
