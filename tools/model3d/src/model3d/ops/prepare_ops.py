"""生成した 1 枚のメッシュを、動かして塗れる形にする下ごしらえ: つながりごとの部品分け・面の作り直し・uv・骨と自動のウェイト。

部品分け以外は Blender の標準の機能（Smart UV Project・Remesh・Decimate・QuadriFlow・自動のウェイト）に任せる。どれも形だけで決まり、
目・服・指のような意味は見分けない（docs/model3d/mesh.md・character.md）。
"""
import math
from pathlib import Path

from ..io import ToolError, atomic_json, atomic_npz, read_json
from . import StepResult, execution, number, register, require
from .parameter_schema import (
    BLENDER,
    COUNT,
    FLAG,
    NAME,
    NONNEGATIVE,
    POSITIVE,
    TEXT,
    UNIT,
    VECTOR,
    array,
    fields,
    obj,
    parameters,
)

SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "mesh_tools.py"
SPLIT = obj({"join_distance": {**NONNEGATIVE, "default": 0}, "min_faces": {**COUNT, "default": 1}, "prefix": {**NAME, "default": "island"},
             "names": array(fields({"name": NAME, "at": VECTOR}), minItems=1), "expected": COUNT})
UNWRAP = obj({**BLENDER, "angle_deg": {**POSITIVE, "maximum": 89, "default": 66}, "margin": {**UNIT, "default": .002},
              "area_weight": {**UNIT, "default": 0}, "check_size": {**COUNT, "minimum": 16, "maximum": 8192, "default": 1024}})
_ONLY = {"voxel": "voxel", "decimate": "ratio", "quads": "target_faces"}
REMESH = obj({**BLENDER, "method": {"enum": list(_ONLY)}, "voxel": POSITIVE, "ratio": {**POSITIVE, "exclusiveMaximum": 1}, "target_faces": {**COUNT, "minimum": 8}},
             ("method",), oneOf=[{"required": [key], "properties": {"method": {"const": method}}, "not": {"anyOf": [{"required": [k]} for k in _ONLY.values() if k != key]}}
                                 for method, key in _ONLY.items()])
BONE = obj({"name": NAME, "parent": {"anyOf": [NAME, {"type": "null"}]}, "head": VECTOR, "tail": VECTOR}, ("name", "head", "tail"))
AUTO_RIG = obj({**BLENDER, "landmarks": {"type": "object", "additionalProperties": VECTOR, "minProperties": 1}, "estimate": FLAG, "mirror": {**FLAG, "default": True},
                "bones": array(BONE, minItems=1), "prefix": {**TEXT, "default": "mixamorig:"}, "bones_per_vertex": {**COUNT, "default": 4},
                "fill_unweighted": {**FLAG, "default": True}, "weld": {**NONNEGATIVE, "default": 1e-6}})


def _known(parameters, schema, operation, outputs, needed):
    unknown = set(parameters) - set(schema["properties"])
    if unknown:
        raise ToolError(f"{operation} の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(schema['properties'])}）")
    missing = [name for name in needed if name not in outputs]
    if missing:
        raise ToolError(f"{operation} には outputs の {', '.join(missing)} が要ります")


def _flag(parameters, key, default):
    value = parameters.get(key, default)
    if not isinstance(value, bool):
        raise ToolError(f"{key} は true か false にしてください: {value!r}")
    return value


def _point(value, where):
    if not isinstance(value, list) or len(value) != 3 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
        raise ToolError(f"{where} は [x, y, z] の有限の数にしてください: {value!r}")
    return [float(v) for v in value]


def _in_blender(operation, parameters, context, settings, points, faces, extra=()):
    """メッシュを Blender の台本に渡して、返った配列と実行の記録を読む。"""
    import numpy as np

    from ..blender_adapter import launcher
    from .motion_ops import _blender, _timeout
    folder = Path(context.step_dir)
    blender = _blender(parameters, context, operation)
    starts = np.cumsum([0, *(len(face) for face in faces)])[:-1]
    atomic_npz(folder / "tools_in.npz", co=np.asarray(points), loops=np.array([i for face in faces for i in face], np.int32), starts=starts.astype(np.int32))
    atomic_json(folder / "tools_settings.json", settings)
    record = launcher.run_blender(blender, SCRIPT, None, ["--mesh", str(folder / "tools_in.npz"), "--settings", str(folder / "tools_settings.json"),
                                                          "--out", str(folder / "tools_out.npz"), *extra], log=folder / "blender.log", timeout=_timeout(parameters))
    with np.load(folder / "tools_out.npz", allow_pickle=False) as data:
        return {name: data[name] for name in data.files}, record


def split_islands(mesh, join_distance=0.0):
    """面のつながりごとの、面の番号の並び（面の多い順、同じなら小さい番号の順）。join_distance 以内の頂点は、つながっているとみなす。"""
    import numpy as np

    from ..mesh import Mesh, face_components, weld
    if join_distance > 0:                                 # 離れた頂点どうしを仮に結ぶ。面が消えないよう、番号だけを使う
        mapping = np.asarray(weld(Mesh(mesh.vertices, [], units=mesh.units), join_distance)[1]["vertex_mapping"]["old_to_new"])
        parent = list(range(int(mapping.max()) + 1))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for face in mesh.faces:
            for i in face[1:]:
                a, b = find(mapping[face[0]]), find(mapping[i])
                parent[max(a, b)] = min(a, b)
        groups = {}
        for k, face in enumerate(mesh.faces):
            groups.setdefault(find(mapping[face[0]]), []).append(k)
        islands = list(groups.values())
    else:
        islands = [sorted(int(i) for i in island) for island in face_components(mesh)]
    return sorted(islands, key=lambda faces: (-len(faces), faces[0]))


@register("mesh.split_parts", inputs=("mesh",), outputs=("mesh", "report"), capability={**execution.LOCAL, **parameters(SPLIT)},
          summary="1 つのメッシュを、面のつながりごとの部品（parts）に分ける。join_distance 以内に離れた頂点は、つながっているとみなす（uv の継ぎ目など）。"
                  "min_faces より小さい島はまとめて 1 つの部品にする。names（名前と、その部品の近くの点）で名前を付け、残りは大きい順に番号の名前。"
                  "つながった 1 枚の中の目・服・肌は分けられない。expected（部品の数）と違えば要確認")
def split_parts(inputs, parameters, outputs, context):
    import numpy as np

    from .. import correspondence
    from ..mesh import Mesh
    require(inputs, ("mesh",), "mesh.split_parts")
    _known(parameters, SPLIT, "mesh.split_parts", outputs, ("mesh",))
    join, least = float(number(parameters, "join_distance", 0, minimum=0)), number(parameters, "min_faces", 1, minimum=1, integer=True)
    prefix = parameters.get("prefix", "island")
    if not isinstance(prefix, str) or not prefix:
        raise ToolError(f"prefix は空でない文字列にしてください: {prefix!r}")
    expected = number(parameters, "expected", minimum=1, integer=True) if "expected" in parameters else None
    names = []
    for k, row in enumerate(parameters.get("names", [])):
        if not isinstance(row, dict) or set(row) != {"name", "at"} or not isinstance(row["name"], str) or not row["name"]:
            raise ToolError(f"names[{k}] は {{\"name\", \"at\": [x, y, z]}} にしてください: {row!r}")
        names.append((row["name"], _point(row["at"], f"names[{k}].at")))
    if len({name for name, _ in names}) != len(names):
        raise ToolError("names の name が重なっています")
    mesh = Mesh.load(inputs["mesh"])
    if not mesh.faces:
        raise ToolError("面がありません")
    islands = split_islands(mesh, join)
    large, small = [island for island in islands if len(island) >= least], [face for island in islands if len(island) < least for face in island]
    label = {}
    if names and large:
        triangles, owner = mesh.triangles()
        island_of = np.full(mesh.face_count, -1)
        for k, island in enumerate(large):
            island_of[island] = k
        usable = island_of[owner] >= 0
        nearest, _, distance = correspondence.nearest_on_surface(np.array([at for _, at in names]), mesh.vertices[triangles[usable]])
        for (name, _), k, _ in zip(names, island_of[owner[usable]][nearest].tolist(), distance.tolist(), strict=True):
            if k in label:
                raise ToolError(f"names の {label[k]!r} と {name!r} が同じ部品を指しています（つながった 1 枚は分けられません）")
            label[k] = name
    parts, rows = {}, []
    for k, island in enumerate(large):
        name = label.get(k, f"{prefix}_{k:03d}")
        if name in parts:
            raise ToolError(f"部品の名前 {name!r} が重なります（prefix か names を変えてください）")
        parts[name] = island
        corners = mesh.vertices[sorted({i for f in island for i in mesh.faces[f]})]
        rows.append({"name": name, "faces": len(island), "vertices": len(corners), "min": corners.min(0).tolist(), "max": corners.max(0).tolist()})
    if small:
        name = f"{prefix}_small"
        if name in parts:
            raise ToolError(f"部品の名前 {name!r} が、小さい島をまとめた部品と重なります（prefix か names を変えてください）")
        parts[name] = sorted(small)
    replaced, mesh.parts = sorted(mesh.parts), parts
    mesh.save(outputs["mesh"])
    report = {"schema_version": "model3d-split-parts/0.1", "islands": len(islands), "parts": rows, "small_islands": len(islands) - len(large), "small_faces": len(small),
              "join_distance": join, "min_faces": least, "replaced_parts": replaced, "units": mesh.units}
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    unresolved = [f"部品が {len(large)} 個です（expected {expected}）。つながり方か join_distance を確かめてください"] if expected not in (None, len(large)) else []
    return StepResult(observations=[{"kind": "split_parts", "islands": len(islands), "parts": len(large), "small_islands": len(islands) - len(large)}],
                      unresolved=unresolved, review=bool(unresolved))


def _per_vertex(mesh, name):
    """頂点の数と同じ長さの、頂点ごとの値の並び（x_vertex_colors・x_normals）。無ければ None。"""
    values = mesh.extra.get(name)
    return values if isinstance(values, list) and len(values) == mesh.vertex_count else None


def with_corner_uv(mesh, corner_uv):
    """面の角ごとの uv を持つ、頂点を継ぎ目で分けたメッシュと、新しい頂点 → 元の頂点の番号。"""
    import numpy as np

    from ..mesh import Mesh
    flat = np.array([i for face in mesh.faces for i in face])
    keys = np.c_[flat, np.round(corner_uv * 1e7).astype(np.int64)]
    _, first, new = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    new = new.reshape(-1)
    source, faces, at = flat[first], [], 0
    for face in mesh.faces:
        faces.append(new[at:at + len(face)].tolist())
        at += len(face)
    extra = dict(mesh.extra)
    for name in ("x_normals", "x_vertex_colors"):
        values = _per_vertex(mesh, name)
        if values is not None:
            extra[name] = [values[i] for i in source.tolist()]
    selection = None if mesh.selection is None else np.flatnonzero(np.isin(source, mesh.selection)).tolist()
    out = Mesh(mesh.vertices[source], faces, corner_uv[first], mesh.name, mesh.units, mesh.axes, mesh.parts, selection, extra)
    return out, source


def uv_layout(mesh, size):
    """uv の島の数・絵を使う割合・重なり（size 四方の画素で、2 枚以上の三角形が覆う割合）。"""
    import numpy as np

    from .. import texture
    from ..mesh import Mesh
    triangles, _ = mesh.triangles()
    _, x, y, bary = texture.rasterize(mesh.uv[triangles] * size, size, size)
    inner = bary.min(axis=1) > 1e-6                       # 隣の三角形と共有する辺の上の画素は、重なりに数えない
    used, count = np.unique((y * size + x)[inner], return_counts=True)
    inside = bool((mesh.uv >= -1e-6).all() and (mesh.uv <= 1 + 1e-6).all())
    return {"islands": Mesh(mesh.vertices, mesh.faces).components(), "coverage": round(len(used) / size ** 2, 4),
            "overlap": round(float((count > 1).sum()) / max(len(used), 1), 5), "inside_unit_square": inside}


@register("mesh.unwrap", inputs=("mesh", "rig"), outputs=("mesh", "rig", "mapping", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(UNWRAP)},
          summary="メッシュに uv を作る（Blender の Smart UV Project。面の向きが angle_deg より変わる所で島を分け、重ならないよう並べる）。"
                  "継ぎ目の頂点は分かれるので、対応（mapping）と、rig があれば移したウェイトも出す。島の数・絵を使う割合・重なりを測って報告する。"
                  "継ぎ目の位置は形だけで決まり、顔や柄を避けない。Blender が要り、再利用しない（毎回実行）")
def unwrap(inputs, parameters, outputs, context):
    import numpy as np

    from .. import checks, contracts
    from ..mesh import Mesh
    require(inputs, ("mesh",), "mesh.unwrap")
    _known(parameters, UNWRAP, "mesh.unwrap", outputs, ("mesh",))
    if ("rig" in outputs) != ("rig" in inputs):
        raise ToolError("mesh.unwrap の rig は、入力と outputs の両方に書いてください")
    angle, margin = float(number(parameters, "angle_deg", 66, minimum=0, exclusive=True)), float(number(parameters, "margin", .002, minimum=0))
    share, size = float(number(parameters, "area_weight", 0, minimum=0)), number(parameters, "check_size", 1024, minimum=16, integer=True)
    if angle > 89 or margin > 1 or share > 1 or size > 8192:
        raise ToolError("angle_deg は 89 以下、margin と area_weight は 1 以下、check_size は 8192 以下にしてください")
    mesh = Mesh.load(inputs["mesh"])
    rig = read_json(inputs["rig"]) if "rig" in inputs else None
    if rig is not None:
        contracts.validate("rig", rig)
        state = checks.structure(rig, mesh=mesh)
        if not state["pass"]:
            raise ToolError("rig がメッシュと整合しません: " + "; ".join(state["failures"]))
    data, record = _in_blender("mesh.unwrap", parameters, context, {"task": "unwrap", "angle_deg": angle, "margin": margin, "area_weight": share}, mesh.vertices, mesh.faces)
    out, source = with_corner_uv(mesh, data["uv"])
    out.save(outputs["mesh"])
    if rig is not None:
        groups = {}
        for name, pairs in rig["weights"]["groups"].items():
            weight = np.zeros(mesh.vertex_count)
            for vertex, value in pairs:
                weight[vertex] += value
            groups[name] = [[i, float(weight[s])] for i, s in enumerate(source.tolist()) if weight[s] > 0]
        rig["weights"] = {**rig["weights"], "vertex_count": out.vertex_count, "topology_sha256": out.topology_hash(), "groups": groups}
        atomic_json(outputs["rig"], rig)
    if "mapping" in outputs:
        atomic_json(outputs["mapping"], {"schema_version": "model3d-vertex-split/0.1", "source_vertex_count": mesh.vertex_count, "target_vertex_count": out.vertex_count,
                                         "source_topology_sha256": mesh.topology_hash(), "target_topology_sha256": out.topology_hash(), "new_to_old": source.tolist()})
    layout, stretch = uv_layout(out, size), checks.uv_stretch(out, size, size)
    report = {"schema_version": "model3d-unwrap/0.1", "blender": record["blender_version"], "vertices": [mesh.vertex_count, out.vertex_count], **layout, "stretch": stretch,
              "settings": {"angle_deg": angle, "margin": margin, "area_weight": share, "check_size": size}}
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    unresolved = []
    if layout["overlap"] > .002 or not layout["inside_unit_square"]:
        unresolved.append(f"uv が重なっているか、絵の外に出ています（重なり {layout['overlap']:.2%}）")
    return StepResult(observations=[{"kind": "unwrap", "seconds": record["seconds"], "blender_version": record["blender_version"], "vertices": report["vertices"], **layout,
                                     "stretch": stretch["ratio_percentiles"]}], unresolved=unresolved, review=bool(unresolved))


@register("mesh.remesh", inputs=("mesh",), outputs=("mesh", "report"), cacheable=False, capability={**execution.BLENDER, **parameters(REMESH)},
          summary="メッシュの面を作り直す（Blender の標準の機能）。method: voxel（voxel の大きさの升目で包み直し、穴や重なりの無い閉じた面にする）・"
                  "decimate（面を ratio の割合に間引く）・quads（QuadriFlow で、およそ target_faces 枚の四角形にする。閉じたメッシュが要る）。"
                  "元の面からの離れ（最大・95 百分位）を両方向で測る。頂点色は、元の面のいちばん近い所から写す。uv・部品・ウェイトは"
                  "消えるので、mesh.correspond と mesh.transfer で移す。関節に沿った面の流れは作らない。Blender が要り、再利用しない（毎回実行）")
def remesh(inputs, parameters, outputs, context):
    import numpy as np

    from ..correspondence import nearest_on_surface
    from ..mesh import Mesh
    require(inputs, ("mesh",), "mesh.remesh")
    _known(parameters, REMESH, "mesh.remesh", outputs, ("mesh",))
    method = parameters.get("method")
    if method not in _ONLY:
        raise ToolError(f"mesh.remesh の method は {', '.join(_ONLY)} から選んでください: {method!r}")
    if set(_ONLY.values()) & set(parameters) != {_ONLY[method]}:
        raise ToolError(f"mesh.remesh の {method} には {_ONLY[method]} だけを渡してください")
    settings = {"task": "remesh", "method": method, "voxel": None, "ratio": None, "target_faces": None}
    settings[_ONLY[method]] = number(parameters, _ONLY[method], minimum=8 if method == "quads" else 0, exclusive=method != "quads", integer=method == "quads")
    if method == "decimate" and settings["ratio"] >= 1:
        raise ToolError(f"ratio は 1 未満にしてください: {settings['ratio']}")
    mesh = Mesh.load(inputs["mesh"])
    if method == "voxel" and np.prod(np.ptp(mesh.vertices, axis=0) / settings["voxel"] + 1) > 4e8:
        raise ToolError("voxel が細かすぎます（升目が 4 億を超えます）。大きくしてください")
    if method == "quads" and not mesh.edge_report()["closed"]:
        raise ToolError("quads には閉じたメッシュが要ります。先に method: voxel で包み直すか、mesh.fill_holes で穴をふさいでください")
    # QuadriFlow は 0.0001 より短い辺を長さ 0 とみなして断るので、いちばん長い幅を 100 にして渡し、戻す
    size = 100 / max(float(np.ptp(mesh.vertices, axis=0).max()), 1e-9) if method == "quads" else 1.0
    data, record = _in_blender("mesh.remesh", parameters, context, settings, mesh.vertices * size, mesh.faces)
    ends = [*data["starts"][1:].tolist(), len(data["loops"])]
    out = Mesh(data["co"] / size, [data["loops"][a:b].tolist() for a, b in zip(data["starts"].tolist(), ends, strict=True)], None, mesh.name, mesh.units, mesh.axes)
    colors = _per_vertex(mesh, "x_vertex_colors")
    if colors is not None:
        triangles, _ = mesh.triangles()
        near, where, _ = nearest_on_surface(out.vertices, mesh.vertices[triangles])
        out.extra["x_vertex_colors"] = np.einsum("nk,nkc->nc", where, np.asarray(colors, dtype=float)[triangles[near]]).tolist()
    out.save(outputs["mesh"])

    def away(points, surface):
        pick = points if len(points) <= 4000 else points[np.linspace(0, len(points) - 1, 4000).astype(int)]
        distance = nearest_on_surface(pick, surface.triangle_points())[2]
        return {"max": float(distance.max()), "p95": float(np.percentile(distance, 95))}
    edges = out.edge_report()
    report = {"schema_version": "model3d-remesh/0.1", "blender": record["blender_version"], "method": method, _ONLY[method]: settings[_ONLY[method]],
              "faces": [mesh.face_count, out.face_count], "vertices": [mesh.vertex_count, out.vertex_count], "closed": edges["closed"], "components": [mesh.components(), out.components()],
              "volume": [mesh.signed_volume(), out.signed_volume()], "new_to_old_distance": away(out.vertices, mesh), "old_to_new_distance": away(mesh.vertices, out),
              "dropped": [name for name, there in (("uv", mesh.uv is not None), ("parts", bool(mesh.parts)), ("selection", mesh.selection is not None),
                                                    ("normals", _per_vertex(mesh, "x_normals") is not None)) if there],
              "vertex_colors": "nearest_surface" if colors is not None else None, "units": mesh.units}
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    unresolved = [] if method == "decimate" or edges["closed"] else ["作り直した面が閉じていません"]
    if out.components() < mesh.components() and method != "decimate":
        unresolved.append(f"離れていた部品がくっついたか消えました（{mesh.components()} → {out.components()}）")
    return StepResult(observations=[{"kind": "remesh", "seconds": record["seconds"], "blender_version": record["blender_version"],
                                     **{key: report[key] for key in ("method", "faces", "closed", "components", "new_to_old_distance", "old_to_new_distance")}}],
                      unresolved=unresolved, review=bool(unresolved))


@register("model.auto_rig", inputs=("mesh",), outputs=("rig", "blend", "report"), cacheable=False, capability={**execution.BLENDER, **parameters(AUTO_RIG)},
          summary="メッシュに骨と自動のウェイトを付ける（Blender の自動のウェイト）。骨は landmarks（関節の目印。右は左から補える）から作る人の形の 22 本"
                  "（Mixamo 式の名前）か、bones で名指しした骨。estimate: true は、腕を広げて立った人の形の目印を断面から見積もる（渡した landmarks が勝つ）。"
                  "ウェイトの付かなかった頂点は、近い頂点から写して数を報告する。見積もりも自動のウェイトも推定なので、いつも要確認。"
                  "Blender が要り、再利用しない（毎回実行）")
def auto_rig(inputs, parameters, outputs, context):
    import numpy as np

    from .. import autorig, contracts
    from ..mesh import DEFAULT_AXES, Mesh, weld
    require(inputs, ("mesh",), "model.auto_rig")
    _known(parameters, AUTO_RIG, "model.auto_rig", outputs, ("rig", "report"))
    guess, mirror, fill = _flag(parameters, "estimate", False), _flag(parameters, "mirror", True), _flag(parameters, "fill_unweighted", True)
    limit, join = number(parameters, "bones_per_vertex", 4, minimum=1, integer=True), float(number(parameters, "weld", 1e-6, minimum=0))
    prefix, rows, marks = parameters.get("prefix", "mixamorig:"), parameters.get("bones"), parameters.get("landmarks", {})
    if not isinstance(prefix, str):
        raise ToolError(f"prefix は文字列にしてください: {prefix!r}")
    if (rows is not None) == (guess or bool(marks)):
        raise ToolError("model.auto_rig には、landmarks（か estimate: true）と bones の、どちらか一方を渡してください")
    mesh = Mesh.load(inputs["mesh"])
    estimated = []
    if rows is None:
        if mesh.axes != DEFAULT_AXES:
            raise ToolError(f"目印は軸の約束 {DEFAULT_AXES} で決めます（mesh: {mesh.axes}）。mesh.transform の to_axes でそろえてください")
        if not isinstance(marks, dict):
            raise ToolError(f"landmarks は {{目印の名前: [x, y, z]}} にしてください: {marks!r}")
        points = {name: _point(value, f"landmarks.{name}") for name, value in marks.items()}
        if guess:
            found = autorig.estimate(mesh.vertices, mesh.triangles()[0])
            given = {name[:-2] for name in points if name[-2:] in ("_l", "_r")}
            estimated = sorted(name for name in found if name not in points and name[:-2] not in given)
            points = {**{name: found[name] for name in estimated}, **points}
        points = autorig.completed(points, mirror)
        bones = autorig.humanoid(points, prefix)
    else:
        points, bones = None, []
        for k, row in enumerate(rows):
            if not isinstance(row, dict) or set(row) - {"name", "parent", "head", "tail"} or not isinstance(row.get("name"), str) or not row["name"]:
                raise ToolError(f"bones[{k}] は {{\"name\", \"parent\", \"head\", \"tail\"}} にしてください: {row!r}")
            bones.append({"name": row["name"], "parent": row.get("parent"), "head": _point(row.get("head"), f"bones[{k}].head"), "tail": _point(row.get("tail"), f"bones[{k}].tail")})
        names = [bone["name"] for bone in bones]
        if len(set(names)) != len(names) or any(bone["parent"] is not None and bone["parent"] not in names[:k] for k, bone in enumerate(bones)):
            raise ToolError("bones の名前が重なっているか、親が自分より前にありません")
    # uv の継ぎ目の二重の頂点は熱の広がりを切るので、同じ位置の頂点を仮に結んで計算し、元の番号へ戻す
    joined, done = weld(Mesh(mesh.vertices, mesh.faces, units=mesh.units), join) if join > 0 else (mesh, None)
    old_to_new = np.asarray(done["vertex_mapping"]["old_to_new"]) if done else np.arange(mesh.vertex_count)
    data, record = _in_blender("model.auto_rig", parameters, context, {"task": "weights", "bones": bones, "name": mesh.name or "body"}, joined.vertices, joined.faces)
    solved, bare = autorig.spread(data["weights"], joined.vertices, limit, fill)
    weights = solved[old_to_new]
    names = [bone["name"] for bone in bones]
    rig = {"schema_version": "model3d-rig/0.1", "bones": bones, "weights": {"vertex_count": mesh.vertex_count, "topology_sha256": mesh.topology_hash(), "groups": {
        name: [[int(i), float(weights[i, k])] for i in np.flatnonzero(weights[:, k] > 0)] for k, name in enumerate(names)}}}
    contracts.validate("rig", rig)
    if bare == joined.vertex_count:
        raise ToolError("自動のウェイトがどの頂点にも付きませんでした（骨がメッシュの外にあるか、面の向きがそろっていません。mesh.remesh の voxel で包み直すと付くことがあります）")
    atomic_json(outputs["rig"], rig)
    if "blend" in outputs:
        _write_blend(context, parameters, mesh, bones, weights, outputs["blend"])
    idle = [name for k, name in enumerate(names) if not (weights[:, k] > 0).any()]
    report = {"schema_version": "model3d-auto-rig/0.1", "blender": record["blender_version"], "bones": len(bones), "vertices": mesh.vertex_count, "solved_vertices": joined.vertex_count,
              "unweighted_vertices": bare, "filled": bool(fill and bare), "bones_without_vertices": idle, "estimated_landmarks": estimated,
              "not_in_blend": ["vertex_colors"] if "blend" in outputs and _per_vertex(mesh, "x_vertex_colors") is not None else [],
              "landmarks": None if points is None else {name: point.tolist() for name, point in points.items()}}
    atomic_json(outputs["report"], report)
    unresolved = ["骨の位置とウェイトは推定です。曲げた姿勢で、わき・股・指・髪や服を見て確かめてください"]
    if estimated:
        unresolved.append(f"見積もった目印: {estimated}（絵の上で位置を確かめてください）")
    if bare:
        unresolved.append(f"自動のウェイトが付かなかった頂点が {bare} 個あります（{'近い頂点から写した' if fill else 'ウェイトが無いまま'}）")
    if report["not_in_blend"]:
        unresolved.append("頂点色は .blend に入れていません（mesh には残っています。texture の工程で絵にしてから塗る）")
    if idle:
        unresolved.append(f"頂点が 1 つも付かない骨: {idle}")
    return StepResult(observations=[{"kind": "auto_rig", "seconds": record["seconds"], "blender_version": record["blender_version"], "bones": len(bones),
                                     "unweighted_vertices": bare, "estimated_landmarks": len(estimated)}], unresolved=unresolved, review=True)


def _write_blend(context, parameters, mesh, bones, weights, path):
    """骨・ウェイト・uv・部品を持つ .blend を書く。"""
    folder = Path(context.step_dir)
    atomic_npz(folder / "final_weights.npz", weights=weights, **({} if mesh.uv is None else {"uv": mesh.uv}))
    _in_blender("model.auto_rig", parameters, context, {"task": "blend", "bones": bones, "name": mesh.name or "body", "weights": str(folder / "final_weights.npz"),
                                                        "parts": mesh.parts, "scale": {"m": 1.0, "cm": .01, "mm": .001}[mesh.units]},
                mesh.vertices, mesh.faces, ("--out-blend", str(path)))
