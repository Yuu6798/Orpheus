"""三角形を水平に切り、斜めと横から見る形の変化を測る。"""
import math
from pathlib import Path

from ..io import ToolError, atomic_json
from . import StepResult, execution, register, require
from .parameter_schema import FLAG, NUMBER, array, obj, parameters

ANGLES = [-90, -45, 0, 45, 90]
PARAMETERS = obj({
    "heights_mm": array(NUMBER, minItems=1, maxItems=64, uniqueItems=True,
                        description="高さ Z（mm）。指定順で比較する"),
    "x_mm": array(NUMBER, minItems=1, maxItems=64, uniqueItems=True, default=[0],
                  description="顔の手前の面を測る X（mm）。中央と左右の頬を別々に指定する"),
    "angles_deg": array({**NUMBER, "minimum": -90, "maximum": 90}, minItems=1, maxItems=32,
                        uniqueItems=True, default=ANGLES, description="正面を0度、鼻先が画面右を向く真横を+90度とする"),
    "report_only": {**FLAG, "default": False, "description": "数値を記録し、工程を要確認にしない"},
}, required=("heights_mm",))


@register("check.face_sections", inputs=("before", "after"), outputs=("report", "sheet"),
          capability={**execution.LOCAL,
                      "aliases": ["斜め顔", "横顔", "顔の輪郭", "頬骨", "顎の丸み", "顔の断面", "鼻先の奥行き",
                                  "斜めの顔", "横顔のモデリング", "face profile"],
                      **parameters(PARAMETERS)},
          summary="斜め顔・横顔の造形を調べる。修正前後の顔メッシュを同じ高さで切り、鼻先・頬・顎の奥行きの差と"
                  "各角度で正投影した左右の端を測る。断面を重ねた確認図も作れる。")
def face_sections(inputs, parameters, outputs, context):
    from jsonschema import Draft202012Validator

    from ..face_sections import measure
    require(inputs, ("before", "after"), "check.face_sections")
    if "report" not in outputs:
        raise ToolError("check.face_sections には report の出力が要ります")
    if "sheet" in outputs and Path(outputs["sheet"]).suffix.lower() != ".png":
        raise ToolError("check.face_sections の sheet は .png にしてください")
    error = next(Draft202012Validator(PARAMETERS).iter_errors(parameters), None)
    if error:
        raise ToolError(f"check.face_sections の設定 {error.json_path}: {error.message[:200]}")
    heights = parameters["heights_mm"]
    samples = parameters.get("x_mm", [0])
    angles = parameters.get("angles_deg", ANGLES)
    try:
        valid = all(math.isfinite(x) for x in (*heights, *samples, *angles))
    except OverflowError:
        valid = False
    if not valid:
        raise ToolError("check.face_sections の位置と角度は有限な数で指定してください")
    if "sheet" in outputs and len(samples) > 10:
        raise ToolError("断面図を作るときの x_mm は10か所以内です。数が多いときは report だけを指定してください")
    report = measure(inputs["before"], inputs["after"], heights, samples, angles, outputs.get("sheet"))
    atomic_json(outputs["report"], report)
    review = not parameters.get("report_only")
    summary = {k: report[k] for k in ("schema_version", "missing_pairs", "pass", "reason")}
    summary["heights"] = len(heights)
    return StepResult(observations=[summary], review=review, unresolved=[report["reason"]] if review else [])
