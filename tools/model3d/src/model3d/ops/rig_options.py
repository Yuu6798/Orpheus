"""アーマチュアの指定（armature）と骨の名前の対応表（bone_map）を、Blender の台本の引数にする（blender_adapter/rig_names.py が読む）。"""
from pathlib import Path

from ..io import ToolError, atomic_json
from .parameter_schema import NAME

KEYS = {"armature", "bone_map"}
SCHEMA = {
    "armature": {**NAME, "description": "動かすアーマチュアの名前。省くとファイルの最初の 1 つ。"},
    "bone_map": {"type": "object", "minProperties": 1, "additionalProperties": NAME,
                 "description": "Mixamo の骨の名前（前置きなし。Hips など）→ リグの骨の名前。書いていない骨は bone_prefix + 名前で探す。"},
}


def arguments(parameters, context, operation):
    """付けた指定だけを引数の並びにする（どちらも無ければ空）。"""
    out = []
    if "armature" in parameters:
        if not isinstance(parameters["armature"], str) or not parameters["armature"]:
            raise ToolError(f"{operation} の armature はアーマチュアの名前にしてください: {parameters['armature']!r}")
        out += ["--armature", parameters["armature"]]
    if "bone_map" in parameters:
        table = parameters["bone_map"]
        if (not isinstance(table, dict) or not table or not all(isinstance(v, str) and v for v in table.values())
                or len(set(table.values())) != len(table)):
            raise ToolError(f"{operation} の bone_map は、Mixamo の骨の名前 → リグの骨の名前（重ならない）の表にしてください: {table!r}")
        path = Path(context.step_dir) / "bone_map.json"
        atomic_json(path, table)
        out += ["--bone-map", str(path)]
    return out
