"""登録済みの操作。工程は `execute(operation, inputs, parameters, context)` の形で呼ばれ、生成物・観測値・未解決事項を返す。"""
import copy
import importlib
from dataclasses import dataclass, field

from ..io import ToolError

OPERATIONS = {}
MODULES = ("mesh_ops", "collision_ops", "check_ops", "section_ops", "external_ops", "blender_ops", "generate_ops", "texture_ops",
           "motion_ops", "look_ops", "render_ops", "plan_ops", "assemble_ops", "title_ops", "vrm_ops", "cloth_ops", "model_ops",
           "face_ops", "checkpoint_ops", "video_ops", "show_ops", "animation_ops", "arm_ops", "hand_turn_ops", "eye_ops", "amount_ops", "match_ops",
           "character_review_ops", "event_ops", "finish_ops", "composite_ops", "contact_ops", "scene_ops", "correspondence_ops",
           "export_ops", "mouth_ops", "vrm_spring_ops",
           "texture_view_ops", "prepare_ops", "multiview_ops", "s3d_intake_ops", "rebuild_ops", "sheet_ops")


@dataclass
class StepResult:
    """操作の結果。生成物は outputs に宣言したファイル（実行器が存在とハッシュを確かめる）。"""
    observations: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    review: bool = False


@dataclass
class Operation:
    name: str
    function: object
    outputs: tuple
    summary: str
    inputs: tuple = ()
    cacheable: bool = True   # False: 隠れた入力（実行ファイル・設定が参照する素材）を知らないので毎回実行する
    selectable: tuple = ()   # 工程の select（役割の面領域だけを対象にする）を受け付ける入力
    capability: dict = field(default_factory=dict, repr=False, compare=False)  # AI向け目録。実行契約の正典にはしない


def _clone_json(value):
    t = type(value)
    if t is dict:
        return {k: _clone_json(v) for k, v in value.items()}
    if t is list:
        return [_clone_json(v) for v in value]
    if t in (str, int, float, bool) or value is None:
        return value
    if t is tuple:
        return tuple(_clone_json(v) for v in value)
    return copy.deepcopy(value)


def register(name, *, outputs=(), inputs=(), summary="", cacheable=True, selectable=(), capability=None):
    """操作を登録する。

    capability は目的検索用の補助情報（aliases / tags / maturity / docs / tools /
    parameters）で、操作の実行契約を置き換えない。値を持たない既存操作の
    describe() 出力は変えない。
    """
    if capability is not None and not isinstance(capability, dict):
        raise TypeError("capability は辞書か None にしてください")

    def wrap(function):
        OPERATIONS[name] = Operation(name, function, tuple(outputs), summary, tuple(inputs), cacheable, tuple(selectable),
                                     _clone_json(capability) if capability else {})
        return function
    return wrap


_LOADED = False


def load_all():
    global _LOADED
    if not _LOADED:
        for module in MODULES:
            importlib.import_module(f"{__name__}.{module}")
        _LOADED = True
    return OPERATIONS


def get(name):
    load_all()
    if name not in OPERATIONS:
        raise ToolError(f"知らない操作です: {name}（使える操作: {', '.join(sorted(OPERATIONS))}）")
    return OPERATIONS[name]


def plan_recipe(path):
    """実行器を動かさず工程と設定を確認する。"""
    from ..planning import plan_recipe as build_plan
    return build_plan(path)


def describe(name=None, *, brief=False):
    """既定は従来どおり詳細の配列。短縮時は操作名から説明への表だけを作る。"""
    operations = load_all()
    if name is None:
        names = sorted(operations)
    elif name in operations:
        names = [name]
    else:
        group = name.removesuffix(".")
        names = sorted(key for key in operations if key.partition(".")[0] == group)
        if not names:
            raise ToolError(f"操作名または分類が見つかりません。model3d ops --brief で一覧を確認してください（指定 {name!r}）")
    if brief:
        from .brief import SUMMARIES

        return {key: SUMMARIES.get(key, operations[key].summary) for key in names}
    rows = []
    for key in names:
        op = operations[key]
        row = {"operation": op.name, "inputs": list(op.inputs), "outputs": list(op.outputs), "summary": op.summary,
               "cacheable": op.cacheable, "selectable": list(op.selectable)}
        if op.capability:
            row["capability"] = _clone_json(op.capability)
        rows.append(row)
    return rows


def selected(context, name, parameters=None, operation=""):
    """工程の select で入力 name に選んだ面領域（{"role", "faces", "vertices", …}）。select が無ければ None。
    パラメーターの selection（頂点番号）と同時には使わせない（どちらが正か曖昧になる）。"""
    chosen = (getattr(context, "selections", None) or {}).get(name)
    if chosen is not None and parameters is not None and (parameters.get("selection") is not None or parameters.get("use_selection")):
        raise ToolError(f"{operation}: パラメーターの selection / use_selection と工程の select（面領域）は同時に使えません")
    return chosen


def require(inputs, names, operation):
    missing = [n for n in names if n not in inputs]
    if missing:
        raise ToolError(f"{operation} に入力 {', '.join(missing)} が要ります")


def number(parameters, key, default=None, minimum=None, exclusive=False, integer=False):
    value = parameters.get(key, default)
    if value is None:
        raise ToolError(f"パラメーター {key} が要ります")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"パラメーター {key} は数にしてください: {value!r}")
    if integer and not isinstance(value, int):
        raise ToolError(f"パラメーター {key} は整数にしてください: {value!r}")
    if minimum is not None and ((value <= minimum) if exclusive else (value < minimum)):
        raise ToolError(f"パラメーター {key} は {minimum} {'より大きく' if exclusive else '以上に'}してください: {value!r}")
    return value
