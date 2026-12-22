"""何枚かの視点の絵から初期モデルを作る操作。生成器は別プロセス（backends/）。"""
import math
from pathlib import Path

from ..adapters import process
from ..io import ToolError, atomic_json, read_json
from . import StepResult, number, register, starter_parameters
from .generate_ops import _config

_ONE = starter_parameters.INITIAL_MODEL
_SCHEMA = _ONE["parameters"]["schema"]
INITIAL_MODEL_VIEWS = {**_ONE, "parameters": {**_ONE["parameters"], "schema": {**_SCHEMA, "properties": {
    **_SCHEMA["properties"],
    "azimuths": {"type": "object", "additionalProperties": {"type": "number"},
                 "description": "入力の名前ごとの向き（度）。0 が正面、正でカメラがキャラの左へ。"},
    "min_overlap": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.85, "description": "輪郭の一致がこれより低い視点を知らせる。"},
}}}}


def view_angles(names, given):
    """入力の名前ごとの向き。front・left・back・right は決まった向き、ほかは azimuths で渡す。"""
    from ..multiview import AZIMUTHS
    given = {} if given is None else given
    if not isinstance(given, dict) or set(given) - set(names):
        raise ToolError(f"azimuths は {{入力の名前: 度}} にしてください（入力: {sorted(names)}）: {given!r}")
    out = {}
    for name in names:
        value = given.get(name, AZIMUTHS.get(name))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ToolError(f"視点 {name} の向きを azimuths に度で書いてください（決まっているのは {', '.join(AZIMUTHS)}）")
        out[name] = float(value) % 360
    if len(set(out.values())) != len(out):
        raise ToolError(f"同じ向きの視点が重なっています: {out}")
    if 0.0 not in out.values() or len(out) < 2:
        raise ToolError("正面（azimuth 0）を含む 2 枚以上の視点が要ります")
    return out


def _views(inputs, azimuths, ratio, step_dir):
    """絵をそろえて views/ に書き、生成器に渡す views.json と、記録に残す行を作る。"""
    from .. import generate, multiview
    squares, layout = multiview.prepare({name: generate.load_rgba(inputs[name]) for name in azimuths}, ratio)
    rows = []
    for name, pixels in squares.items():
        path = generate.save_rgba(pixels, step_dir / "views" / f"{name}.png")
        rows.append({"name": name, "azimuth": azimuths[name], "path": str(path.resolve()), "input": generate.fileref(inputs[name]),
                     "prepared": generate.fileref(path), **layout["views"][name]})
    rows.sort(key=lambda row: row["azimuth"])
    manifest = step_dir / "views" / "views.json"
    atomic_json(manifest, {"schema_version": "model3d-views/0.1", "side": layout["side"], "foreground_height": layout["foreground_height"],
                           "views": [{key: row[key] for key in ("name", "azimuth", "path")} for row in rows]})
    return squares, layout, rows, manifest


@register("generate.initial_model_views", capability=INITIAL_MODEL_VIEWS, outputs=("mesh", "record"), cacheable=False,
          summary="正面・横・背面などの何枚かの絵（入力の名前が視点。front・left・back・right、ほかは azimuths）から初期モデルを作る: "
                  "前景の高さをそろえ、kind: multi_view の別プロセスの生成器（backend の設定）に渡し、検査して記録する。向かい合う絵の輪郭の食い違いと、"
                  "できた形の輪郭と入力の輪郭の一致を測る。常に needs_review")
def initial_model_views(inputs, parameters, outputs, context):
    from .. import generate, multiview
    from ..mesh import DEFAULT_AXES, Mesh, transform
    unknown = set(parameters) - set(INITIAL_MODEL_VIEWS["parameters"]["schema"]["properties"])
    if unknown:
        raise ToolError(f"generate.initial_model_views の知らないパラメーター: {sorted(unknown)}")
    for name in ("mesh", "record"):
        if name not in outputs:
            raise ToolError(f"outputs に {name} を宣言してください")
    azimuths = view_angles(sorted(inputs), parameters.get("azimuths"))
    config = _config(parameters, context)
    if config.get("kind") != "multi_view":
        raise ToolError(f"generate.initial_model_views の生成器の kind は multi_view にしてください: {config.get('kind')!r}")
    ratio = float(number(parameters, "foreground_ratio", generate.DEFAULT_FOREGROUND_RATIO, minimum=0, exclusive=True))
    least = float(number(parameters, "min_overlap", .85, minimum=0))
    if ratio > 1 or least > 1:
        raise ToolError("foreground_ratio と min_overlap は 1 以下にしてください")
    settings = {"foreground_ratio": ratio, "resolution": number(parameters, "resolution", 128, minimum=8, integer=True),
                "density_threshold": float(number(parameters, "density_threshold", 25.0)), "seed": number(parameters, "seed", 20261103, integer=True)}
    step_dir = Path(context.step_dir)
    out_dir, log = step_dir / "backend", step_dir / "backend.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    squares, layout, rows, manifest = _views(inputs, azimuths, ratio, step_dir)
    record = process.run(config, {"views": str(manifest), "out_dir": str(out_dir), "resolution": str(settings["resolution"]),
                                  "threshold": repr(settings["density_threshold"]), "seed": str(settings["seed"]), "work": str(step_dir)},
                         log=log, cwd=parameters.get("cwd"), timeout=parameters.get("timeout"))
    obj = out_dir / config["outputs"]["obj"]
    if not obj.is_file():
        raise ToolError(f"生成器が宣言した OBJ を書いていません: {obj}（ログ: {log}）")
    mesh = Mesh.load(obj)
    if not mesh.faces:
        raise ToolError(f"生成器の OBJ に面がありません: {obj}")
    if config.get("axes"):
        mesh.axes = dict(config["axes"])
        mesh = transform(mesh, to_axes=DEFAULT_AXES)
    mesh.name, mesh.units = str(parameters.get("name") or f"initial_{config['tool']}"), parameters.get("units", "m")
    mesh.extra["x_scale_calibrated"] = False      # 生成器の座標のまま。実寸は別の工程で合わせる
    mesh.validate()
    mesh.save(outputs["mesh"])
    checks, pairs = generate.inspect_mesh(mesh), multiview.opposite(squares, azimuths)
    matches = multiview.compare(mesh, squares, azimuths, layout)
    produced = {"mesh": generate.fileref(outputs["mesh"]), "obj": generate.fileref(obj)}
    for key in ("glb", "result"):
        name = config["outputs"].get(key)
        if name and (out_dir / name).is_file():
            produced[key] = generate.fileref(out_dir / name)
    result = read_json(out_dir / config["outputs"]["result"]) if "result" in produced else None
    backend = {**generate.backend_identity(config, record), "result": result if isinstance(result, dict) else None}
    atomic_json(outputs["record"], {
        "schema_version": "model3d-initial-model-views/0.1", "views": rows, "side": layout["side"], "backend": backend, "parameters": settings,
        "outputs": produced, "checks": checks, "opposite_views": pairs, "silhouettes": matches, "review": "needs_review",
        "single_view_only": False, "notes": [generate.REVIEW_NOTE]})
    unresolved = [generate.REVIEW_NOTE]
    unresolved += [f"向かい合う絵 {' と '.join(pair['views'])} の輪郭が合いません（一致 {pair['overlap']:.2f}。姿勢か描き方が違う）"
                   for pair in pairs if pair["overlap"] < least]
    for row in matches:
        if row["overlap"] < least:
            flipped = "。左右を裏返すと合うので、左右か向きの取り違え" if row["mirrored"] else ""
            unresolved.append(f"視点 {row['view']} の輪郭が、できた形と合いません（一致 {row['overlap']:.2f}{flipped}）")
    observation = {"kind": "initial_model_views", "backend": {k: backend[k] for k in ("tool", "version", "kind")}, "views": [row["name"] for row in rows],
                   "vertices": checks["vertices"], "triangles": checks["triangles"], "closed": checks["closed"],
                   "silhouettes": {row["view"]: row["overlap"] for row in matches}, "seconds": record.get("seconds")}
    return StepResult(observations=[observation], unresolved=unresolved, review=True)
