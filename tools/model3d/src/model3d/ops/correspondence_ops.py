"""別の形のメッシュどうしの対応を作り、ウェイト・UV・形の動きを移す工程（docs/model3d/mesh.md の「別の形のメッシュへ移す」）。"""
import math

from ..io import ToolError, atomic_json, read_json
from . import StepResult, execution, number, register, require
from .parameter_schema import NAME, NAMES, NONNEGATIVE, UNIT, VECTOR, array, nullable, obj, parameters

ALIGN = ("none", "bounds", "similarity", "affine")
ROLE = obj({"name": NAME, "source": NAMES, "target": NAMES, "align": {"enum": list(ALIGN)}}, ("name",))
LANDMARK = obj({"source": VECTOR, "target": VECTOR, "role": NAME}, ("source", "target"))
BUILD = obj({"roles": nullable(array(ROLE, minItems=1)), "landmarks": array(LANDMARK), "align": {"enum": list(ALIGN), "default": "none"},
             "max_distance": nullable(NONNEGATIVE), "max_normal_deg": {**NONNEGATIVE, "maximum": 180, "default": 90},
             "max_ambiguity": {**UNIT, "default": 0.9}})
APPLY = obj({"max_ambiguity": {**UNIT, "default": 1}, "bones_per_vertex": {"type": "integer", "minimum": 1, "default": 4}, "allow_missing": {"type": "boolean"},
             "donor_side": nullable({"enum": ["source", "target"]})})


def _known(parameters, schema, operation):
    unknown = set(parameters) - set(schema["properties"])
    if unknown:
        raise ToolError(f"{operation} の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(schema['properties'])}）")


def _point(value, where):
    if not isinstance(value, list) or len(value) != 3 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
        raise ToolError(f"{where} は [x, y, z] にしてください: {value!r}")
    return [float(v) for v in value]


def _roles(value):
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ToolError(f"mesh.correspond の roles は {{name, source, target}} の並びにしてください: {value!r}")
    for k, role in enumerate(value):
        if not isinstance(role, dict) or set(role) - {"name", "source", "target", "align"} or not isinstance(role.get("name"), str) or not role["name"]:
            raise ToolError(f"mesh.correspond の roles[{k}] は name（要る）・source・target（部品の名前の並び）・align の表にしてください: {role!r}")
        for side in ("source", "target"):
            names = role.get(side)
            if side in role and (not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names)):
                raise ToolError(f"mesh.correspond の roles[{k}].{side} は部品の名前の並びにしてください: {names!r}")
        if role.get("align", "none") not in ALIGN:
            raise ToolError(f"mesh.correspond の roles[{k}].align は {', '.join(ALIGN)} から選んでください: {role['align']!r}")
    return value


@register("mesh.correspond", inputs=("source", "target"), outputs=("map", "report"),
          capability={**execution.LOCAL, **parameters(BUILD)},
          summary="面の割り方や形が違う 2 つのメッシュの対応（CorrespondenceMap）を作る。source の頂点ごとに、同じ役割（roles。省くと同じ名前の "
                  "parts）の target の面の上でいちばん近い位置を、向きの合う面から探す。landmarks（同じ所を指す点の組）や bounds で、役割ごとに重ねてから探す。"
                  "近いだけの対応は作らない（役割か目印が要る）。別の面とまぎらわしい頂点・対応の無い頂点は要確認にする")
def correspond(inputs, parameters, outputs, context):
    from .. import correspondence
    from ..mesh import Mesh
    require(inputs, ("source", "target"), "mesh.correspond")
    _known(parameters, BUILD, "mesh.correspond")
    if "map" not in outputs:
        raise ToolError("mesh.correspond には outputs の map（.json）が要ります")
    landmarks = parameters.get("landmarks", [])
    if not isinstance(landmarks, list) or not all(isinstance(m, dict) and {"source", "target"} <= set(m) <= {"source", "target", "role"} for m in landmarks):
        raise ToolError(f"mesh.correspond の landmarks は {{source: [x,y,z], target: [x,y,z], role}} の並びにしてください: {landmarks!r}")
    landmarks = [{**m, **{side: _point(m[side], f"landmarks[{k}].{side}") for side in ("source", "target")}} for k, m in enumerate(landmarks)]
    roles = _roles(parameters.get("roles"))
    stray = sorted({m["role"] for m in landmarks if m.get("role")} - {role["name"] for role in roles or []}) if roles else []
    if stray:
        raise ToolError(f"landmarks の role が roles にありません: {stray}")
    angle = float(number(parameters, "max_normal_deg", 90, minimum=0))
    limit = float(number(parameters, "max_ambiguity", 0.9, minimum=0))
    if angle > 180 or limit > 1:
        raise ToolError(f"max_normal_deg は 180 以下、max_ambiguity は 1 以下にしてください: {angle}, {limit}")
    distance = None if parameters.get("max_distance") is None else float(number(parameters, "max_distance", minimum=0))
    source, target = Mesh.load(inputs["source"]), Mesh.load(inputs["target"])
    data = correspondence.build(source, target, roles, landmarks, parameters.get("align", "none"), distance, angle, source.name or "source", target.name or "target")
    atomic_json(outputs["map"], data)
    unclear = [p["source_vertex"] for p in data["points"] if p["ambiguity"] > limit]
    lengths = sorted(p["distance"] for p in data["points"])
    summary = {"schema_version": "model3d-correspondence-report/0.1", "units": source.units, "points": len(data["points"]),
               "unmatched_vertices": len(data["x_unmatched_vertices"]), "unmatched": data["unmatched"], "ambiguous_vertices": unclear[:200],
               "ambiguous": len(unclear), "distance": {"median": lengths[len(lengths) // 2], "max": lengths[-1]}, "alignment": data["x_alignment"]}
    if "report" in outputs:
        atomic_json(outputs["report"], summary)
    unresolved = ([f"対応の無い頂点が {summary['unmatched_vertices']} 個"] if summary["unmatched_vertices"] else [])
    unresolved += [f"別の面とまぎらわしい頂点が {len(unclear)} 個（曖昧さ > {limit:g}）"] if unclear else []
    unresolved += [f"相手の面が無い役割: {names}" for names in data["unmatched"].values() if names]
    keys = ("points", "unmatched_vertices", "ambiguous", "distance", "unmatched")
    return StepResult(observations=[{"kind": "correspondence", **{key: summary[key] for key in keys}}], unresolved=unresolved, review=bool(unresolved))


@register("mesh.transfer", inputs=("map", "donor", "receiver", "rig", "shape"), outputs=("rig", "mesh", "shape", "report"),
          capability={**execution.LOCAL, **parameters(APPLY)},
          summary="mesh.correspond の対応（map）で、donor の値を receiver の頂点へ移す。rig（model3d-rig。donor に結び付いたウェイト）→ outputs の rig、"
                  "donor の uv → outputs の mesh、donor と同じ並びで形を変えた shape の動き（表情・補正の形）→ outputs の shape。"
                  "receiver は対応の source の側にするのがよい（どの頂点も値を 1 つ読む）。値の届かない頂点は決めずに要確認にする")
def transfer(inputs, parameters, outputs, context):
    from .. import correspondence
    from ..mesh import Mesh
    require(inputs, ("map", "donor", "receiver"), "mesh.transfer")
    _known(parameters, APPLY, "mesh.transfer")
    if not {"rig", "mesh", "shape"} & set(outputs):
        raise ToolError("mesh.transfer には outputs の rig（ウェイト）・mesh（uv）・shape（形の動き）のどれかが要ります")
    for name in ("rig", "shape"):
        if name in outputs and inputs.get(name) is None:
            raise ToolError(f"mesh.transfer の outputs の {name} には、入力 {name} が要ります")
    ambiguity = float(number(parameters, "max_ambiguity", 1, minimum=0))
    bones = number(parameters, "bones_per_vertex", 4, minimum=1, integer=True)
    donor, receiver, mapping = Mesh.load(inputs["donor"]), Mesh.load(inputs["receiver"]), read_json(inputs["map"])
    table = correspondence.Transfer(mapping, donor, receiver, ambiguity, parameters.get("donor_side"))
    report = {"schema_version": "model3d-transfer/0.1", "direction": table.direction, "vertices": receiver.vertex_count, "missing": {}}

    def missing(name, known):
        report["missing"][name] = {"count": int((~known).sum()), "vertices": (~known).nonzero()[0][:200].tolist()}
    results = {}
    if "rig" in outputs:
        results["rig"], known = correspondence.transfer_weights(read_json(inputs["rig"]), table, donor, receiver, bones)
        missing("rig", known)
    if "mesh" in outputs:
        if donor.uv is None:
            raise ToolError("donor に uv がありません（outputs の mesh は uv を移したメッシュ）")
        uv, known = table.values(donor.uv)
        if not known.all() and receiver.uv is not None:
            uv[~known] = receiver.uv[~known]
        results["mesh"] = receiver.copy()
        results["mesh"].uv = uv
        missing("mesh", known)
    if "shape" in outputs:
        results["shape"], known = correspondence.transfer_shape(Mesh.load(inputs["shape"]), table, mapping, donor, receiver)
        missing("shape", known)
    for name, value in results.items():
        if name == "rig":
            atomic_json(outputs[name], value)
        else:
            value.save(outputs[name])
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    unresolved = [f"{name}: 値の届かない頂点が {row['count']} 個" for name, row in report["missing"].items() if row["count"]]
    review = bool(unresolved) and parameters.get("allow_missing") is not True
    return StepResult(observations=[{"kind": "mesh_transfer", "direction": table.direction, "vertices": receiver.vertex_count,
                                     "missing": {name: row["count"] for name, row in report["missing"].items()}}], unresolved=unresolved if review else [], review=review)
