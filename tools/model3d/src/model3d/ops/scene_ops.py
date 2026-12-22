"""何人ものキャラの .blend を 1 つの場面に集める工程（docs/model3d/setup.md の「何人も同じ場面に置く」）。"""
import math
from pathlib import Path

from ..io import ToolError, atomic_json, read_json
from . import StepResult, execution, number, register
from .parameter_schema import EXTENSIONS, NAME, NUMBER, POSITIVE, TEXT, VECTOR, array, obj, parameters

SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "scene_gather.py"
CHARACTER = obj({"input": NAME, "name": {**TEXT, "pattern": "^[^:]+$"}, "armature": NAME, "location": VECTOR, "turn_deg": NUMBER, "scale": POSITIVE},
                ("input",))
PARAMETERS = obj({**EXTENSIONS, "characters": array(CHARACTER, minItems=1)}, ("characters",))
STAGE = "stage"


def _characters(value, inputs):
    if not isinstance(value, list) or not value:
        raise ToolError("scene.gather には characters（集めるキャラの並び）が要ります")
    out = []
    for k, row in enumerate(value):
        where = f"scene.gather の characters[{k}]"
        if not isinstance(row, dict) or set(row) - {"input", "name", "armature", "location", "turn_deg", "scale"}:
            raise ToolError(f"{where} は input・name・armature・location・turn_deg・scale の表にしてください: {row!r}")
        if row.get("input") not in inputs or row["input"] == STAGE:
            raise ToolError(f"{where} の input は入力の名前（{STAGE} のほか）にしてください: {row.get('input')!r}（ある入力: {sorted(inputs)}）")
        name = row.get("name", row["input"])
        if not isinstance(name, str) or not name or ":" in name:
            raise ToolError(f"{where} の name は「:」の無い名前にしてください: {name!r}")
        if "armature" in row and (not isinstance(row["armature"], str) or not row["armature"]):
            raise ToolError(f"{where} の armature はアーマチュアの名前にしてください: {row['armature']!r}")
        location = row.get("location", [0, 0, 0])
        if (not isinstance(location, list) or len(location) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in location)):
            raise ToolError(f"{where} の location は [x, y, z]（m）にしてください: {location!r}")
        out.append({"blend": str(inputs[row["input"]]), "name": name, "armature": row.get("armature", ""), "location": location,
                    "turn_deg": float(number(row, "turn_deg", 0)), "scale": float(number(row, "scale", 1, minimum=0, exclusive=True))})
    names = [row["name"] for row in out]
    if len(set(names)) != len(names):
        raise ToolError(f"scene.gather の characters の name が重なっています: {names}")
    return out


@register("scene.gather", outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(PARAMETERS)},
          summary="キャラごとの .blend（VRM の動き付きなど。入力の名前は自由）を、1 つの場面の .blend に集める（Blender の中で）。"
                  "characters ごとに input・name・置き場所（location・turn_deg・scale）を決める。物の名前の頭に「名前:」を付け、アーマチュアは"
                  "その名前にするので、後の工程は armature で 1 人を選べる。入力 stage があればそれを土台に（光・カメラ・床はそこから）、"
                  "無ければ最初のキャラの .blend を土台にする。骨の動きのキーは変えない。fps が違うと止まる。Blender が要り、再利用しない（毎回実行）")
def gather(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    unknown = set(parameters) - set(PARAMETERS["properties"])
    if unknown:
        raise ToolError(f"scene.gather の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(PARAMETERS['properties'])}）")
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"scene.gather には outputs の {', '.join(missing)} が要ります")
    characters = _characters(parameters.get("characters"), inputs)
    unused = set(inputs) - {STAGE} - {row["input"] for row in parameters["characters"]}
    if unused:
        raise ToolError(f"scene.gather の入力 {sorted(unused)} が characters で使われていません")
    blender = _blender(parameters, context, "scene.gather")
    addons, extensions = blender_addons(parameters, context, default=())
    settings_path = Path(context.step_dir) / "gather_settings.json"
    atomic_json(settings_path, {"stage": str(inputs[STAGE]) if STAGE in inputs else None, "characters": characters})
    record = launcher.run_blender(blender, SCRIPT, None, ["--settings", str(settings_path), "--out", outputs["blend"], "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    return StepResult(observations=[{"kind": "scene_gather", "seconds": record["seconds"], "blender_version": record["blender_version"],
                                     "frames": report["frames"], "fps": report["fps"],
                                     "characters": [{key: row[key] for key in ("name", "armature", "bones", "source")} for row in report["characters"]]}])
