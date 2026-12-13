"""骨の通り道と撮影時のカメラから、手の返しの確認箇所を拾う。"""
from .. import contracts
from ..io import ToolError, atomic_json
from . import StepResult, execution, register, require
from .parameter_schema import COUNT, FLAG, NAME, NONNEGATIVE, array, obj, parameters

_HAND = obj(
    {
        "elbow": {**NAME, "description": "肘の点名"},
        "wrist": {**NAME, "description": "手首の点名"},
        "index_base": {**NAME, "description": "人差し指の付け根の点名"},
        "little_base": {**NAME, "description": "小指の付け根の点名"},
        "forward": {**NAME, "description": "手首から見た手の長軸上の点名。省くと両付け根の中点"},
    },
    required=("elbow", "wrist", "index_base", "little_base"),
)
PARAMETERS = obj(
    {
        "hands": obj({"left": _HAND, "right": _HAND}, minProperties=1, description="本人から見た左右。片手でもよい"),
        "edge_deg": {**NONNEGATIVE, "exclusiveMaximum": 90, "default": 10,
                     "description": "手のひらを真横から見る向きの両側を何度まで側面とするか"},
        "cuts": array(COUNT, uniqueItems=True, description="別のカットの先頭となる出力コマ T。境をまたいだ返しを数えない"),
        "gaps": {"type": "object", "propertyNames": NAME, "additionalProperties": array(NAME, 2, uniqueItems=True),
                 "description": "指先などの間隔も測る場合の、名前ごとの点名の対"},
        "report_only": {**FLAG, "default": False, "description": "測るだけで工程を要確認にしない"},
    },
    required=("hands",),
)


@register("check.hand_turn", inputs=("path", "cameras"), outputs=("report",),
          capability={**execution.LOCAL, "docs": "docs/model3d-hand-turn.md",
                      "aliases": ["手の返し", "手首の返し", "手の表裏", "手のひらの向き", "掌と甲", "指先の間隔", "palm facing"],
                      **parameters(PARAMETERS)},
          summary="手首の曲がりと、カメラに手のひら・手の甲のどちらが向くかを調べる。骨の通り道とカメラを動きのコマで照合し、"
                  "表裏が切り替わる区間と指先などの点間距離を報告する。見た目の合否は決めない。")
def check_hand_turn(inputs, parameters, outputs, context):
    from jsonschema import Draft202012Validator

    from ..hand_turn import measure

    require(inputs, ("path", "cameras"), "check.hand_turn")
    if "report" not in outputs:
        raise ToolError("check.hand_turn には outputs の report が要ります")
    error = next(Draft202012Validator(PARAMETERS).iter_errors(parameters), None)
    if error:
        raise ToolError(f"check.hand_turn の設定 {error.json_path}: {error.message[:240]}")
    report = measure(contracts.load("bone-path", inputs["path"]), contracts.load("cameras", inputs["cameras"]), parameters)
    atomic_json(outputs["report"], report)
    summary = {key: report[key] for key in ("schema_version", "frames", "hands", "pass", "reason")}
    review = not parameters.get("report_only")
    return StepResult(observations=[summary], review=review, unresolved=[report["reason"]] if review else [])
