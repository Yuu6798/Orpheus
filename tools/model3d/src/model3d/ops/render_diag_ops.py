"""render.box_room（1 枚背景からの箱部屋構築）と render.part_colors（貫通診断用の部位色分け描画）。"""
import itertools
import math
from pathlib import Path
from typing import Any

from ..io import ToolError, atomic_json, sha256
from . import StepResult, execution, number, register, render_parameters, require
from .parameter_schema import parameters
from .render_common import _flag, _name, _names, _pair, _render_settings, _section
from .render_passes_ops import ANTIALIASING

BOX_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "box_room.py"
BOX_PARAMETERS = {"blender", "focal_px", "center_px", "camera_height", "scale", "origin_px", "wall_px", "floor", "wall", "shell",
                  "collection", "armature", "timeout"}



def _box_settings(parameters, image_size):
    """render.box_room のパラメーターを確かめる（絵の中の仮の部屋の置き方。docs/model3d.md の「箱の部屋」）。image_size は絵の（幅, 高さ）。"""
    from ..blender_adapter import box_room
    missing = [k for k in ("focal_px", "center_px", "camera_height", "origin_px", "wall_px") if k not in parameters]
    if missing:
        raise ToolError(f"render.box_room にはパラメーター {', '.join(missing)} が要ります")
    s = {"focal_px": float(number(parameters, "focal_px", minimum=0, exclusive=True)),
         "center_px": _pair(parameters["center_px"], "center_px"),
         "camera_height": float(number(parameters, "camera_height", minimum=0, exclusive=True)),
         "origin_px": _pair(parameters["origin_px"], "origin_px"), "wall_px": float(number(parameters, "wall_px"))}
    if "scale" in parameters:
        s["scale"] = float(number(parameters, "scale", minimum=0, exclusive=True))
    floor = _section(parameters, "floor", {"rows", "x"})
    f = {}
    if "rows" in floor:
        rows = floor["rows"]
        if (not isinstance(rows, list) or len(rows) != 3 or not all(isinstance(v, int) and not isinstance(v, bool) for v in rows)
                or rows[2] < 1 or rows[1] - rows[0] < 2 * rows[2]):
            raise ToolError(f"floor.rows は [最初の行, 終わりの行（含まない）, きざみ]（整数。段が 2 つ以上）にしてください: {rows!r}")
        f["rows"] = rows
    if "x" in floor:
        xs = floor["x"]
        if (not isinstance(xs, list) or len(xs) < 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in xs)
                or any(b <= a for a, b in itertools.pairwise(xs))):
            raise ToolError(f"floor.x は床の列の x（2 つ以上、小さい順）にしてください: {xs!r}")
        f["x"] = [float(v) for v in xs]
    s["floor"] = f
    wall = _section(parameters, "wall", {"x", "top"})
    w = {}
    if "x" in wall:
        w["x"] = _pair(wall["x"], "wall.x")
        if w["x"][0] >= w["x"][1]:
            raise ToolError(f"wall.x は [左の端, 右の端]（左 < 右）にしてください: {wall['x']!r}")
    if "top" in wall:
        w["top"] = float(number(wall, "top"))
        if w["top"] >= s["camera_height"]:
            raise ToolError("wall.top（壁の上の端の y。下が正）は camera_height（床）より小さくしてください")
    s["wall"] = w
    if "shell" in parameters:
        shell = parameters["shell"]
        if shell is None:
            s["shell"] = None
        else:
            shell = _section(parameters, "shell", {"location", "size", "color"})
            sh = {}
            for key in ("location", "size", "color"):
                if key in shell:
                    value = shell[key]
                    if not isinstance(value, list) or len(value) != 3 or not all(
                            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
                        raise ToolError(f"shell.{key} は数 3 つにしてください: {value!r}")
                    if key != "location" and any(v < 0 or (key == "size" and v == 0) for v in value):
                        raise ToolError(f"shell.{key} は {'0 より大きい' if key == 'size' else '0 以上の'}数にしてください: {value!r}")
                    sh[key] = [float(v) for v in value]
            s["shell"] = sh
    if "collection" in parameters:
        s["collection"] = _name(parameters["collection"], "collection")
    if parameters.get("armature") is not None:
        s["armature"] = _name(parameters["armature"], "armature")
    problem = box_room.room_problem(box_room.merged(s), image_size)
    if problem:
        raise ToolError(f"render.box_room: {problem}")
    return s


@register("render.box_room", inputs=("blend", "image"), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(render_parameters.BOX_ROOM)},
          summary="1 枚の背景の絵（image）を、基準のカメラ（焦点距離・主点・床からの高さ）から床と奥の壁に投影して張った「箱の部屋」を"
                  "キャラの .blend（blend）に足す（Blender の中で）。基準のカメラから見ると絵と同じ画になり、カメラが動くと床と壁が"
                  "ずれて奥行きが出る。踊り手の立つ所（絵の画素）が世界の原点、scale 倍が m。絵の届かない向きは暗い箱（shell）で囲う。"
                  "物体は collection（既定 model3d_room）に入れ、render.passes の room.collection で描く。絵は .blend に詰め込む。"
                  "Blender は外部の実行ファイルなので再利用しない（毎回実行）")
def box_room(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from ..io import read_json
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend", "image"), "render.box_room")
    unknown = set(parameters) - BOX_PARAMETERS
    if unknown:
        raise ToolError(f"render.box_room の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(BOX_PARAMETERS)}）")
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"render.box_room には outputs の {', '.join(missing)} が要ります")
    from PIL import Image
    try:
        with Image.open(inputs["image"]) as picture:
            image_size = picture.size
    except OSError as error:
        raise ToolError(f"render.box_room: 背景の絵を読めません: {inputs['image']}（{error}）") from error
    settings = _box_settings(parameters, image_size)
    blender = _blender(parameters, context, "render.box_room")
    settings_path = Path(context.step_dir) / "box_room_settings.json"
    atomic_json(settings_path, settings)
    args = ["--blend", inputs["blend"], "--image", inputs["image"], "--settings", str(settings_path),
            "--out-blend", outputs["blend"], "--report", outputs["report"]]
    run = launcher.run_blender(blender, BOX_SCRIPT, None, args, log=Path(context.step_dir) / "blender.log",
                               timeout=_timeout(parameters))
    report = read_json(outputs["report"])
    observation = {"kind": "box_room", "exit_code": run["exit_code"], "seconds": run["seconds"],
                   "blender_version": run["blender_version"], "collection": report.get("collection"), "objects": report.get("objects"),
                   "scene": report.get("scene"), "vertices": report.get("vertices"), "faces": report.get("faces"),
                   "wall_depth": report.get("wall_depth"),
                   "camera_m": report.get("camera_m")}
    return StepResult(observations=[observation])


PART_PARAMETERS = {"blender", "addons", "blender_extensions", "frames", "poses", "bone_meshes", "bone_colors", "bone_default", "object_colors",
                   "default_color", "show", "hide", "resolution", "format", "quality", "antialiasing", "cavity", "world", "camera",
                   "armature", "timeout"}
PART_CAMERA_KEYS = {"yaw", "height", "center", "lens", "target"}
PART_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "part_colors.py"


def _color(value, where):
    """シーンの線形の色 [r, g, b]（0 以上の数）。"""
    if not (isinstance(value, list) and len(value) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in value)):
        raise ToolError(f"{where} は色 [r, g, b]（シーンの線形の値。0 以上の数）にしてください: {value!r}")
    return [float(v) for v in value]


def _part_camera_settings(parameters):
    camera = _section(parameters, "camera", PART_CAMERA_KEYS)
    c = {}
    for key in ("height", "lens"):
        if key in camera:
            c[key] = float(number(camera, key, minimum=0, exclusive=True))
    for key in ("yaw", "center"):
        if key in camera:
            c[key] = float(number(camera, key))
    if "target" in camera:
        target = camera["target"]
        if not (isinstance(target, list) and len(target) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in target)):
            raise ToolError(f"camera.target は狙う点 [x, y]（m）にしてください: {target!r}")
        c["target"] = [float(v) for v in target]
    return c


def _part_settings(parameters):
    """render.part_colors のパラメーターを確かめ、台本の settings にする（省いた値は台本の既定。長さは m）。"""
    from .pose_parameters import named_poses

    s: dict[str, Any]
    if "poses" in parameters:
        poses = named_poses(parameters)
        s = {"poses": poses, "frames": list(range(1, len(poses) + 1))}
    else:
        frames = parameters.get("frames")
        if (not isinstance(frames, list) or not frames
                or not all(isinstance(f, (int, float)) and not isinstance(f, bool) and math.isfinite(f) for f in frames)):
            raise ToolError(f"frames は描く動きのコマ（数。小数は前後のコマの間の時刻）の並びにしてください: {frames!r}")
        s = {"frames": frames}
    for key in ("bone_meshes", "show", "hide"):
        if key in parameters:
            s[key] = _names(parameters[key], key)
    if set(s.get("show", [])) & set(s.get("hide", [])):
        raise ToolError(f"show と hide に同じ物体があります: {sorted(set(s['show']) & set(s['hide']))}")
    if "bone_colors" in parameters:
        pairs = parameters["bone_colors"]
        if not isinstance(pairs, list) or not all(isinstance(p, list) and len(p) == 2 and isinstance(p[0], str) and p[0] for p in pairs):
            raise ToolError(f"bone_colors は [頂点グループの名前の頭, [r, g, b]] の並びにしてください: {pairs!r}")
        s["bone_colors"] = [[p[0], _color(p[1], f"bone_colors[{n}]")] for n, p in enumerate(pairs)]
    if s.get("bone_meshes") and not s.get("bone_colors"):
        raise ToolError("bone_meshes を挙げるときは、bone_colors（頂点グループの名前の頭と色）も書いてください")
    if "object_colors" in parameters:
        colors = parameters["object_colors"]
        if not isinstance(colors, dict) or not all(isinstance(k, str) and k for k in colors):
            raise ToolError(f"object_colors は {{物体の名前: [r, g, b]}} にしてください: {colors!r}")
        s["object_colors"] = {k: _color(v, f"object_colors.{k}") for k, v in colors.items()}
    for key in ("bone_default", "default_color", "world"):
        if key in parameters:
            s[key] = _color(parameters[key], key)
    if "resolution" in parameters:
        s["resolution"] = _render_settings({"resolution": parameters["resolution"]})["resolution"]
    if "format" in parameters:
        if parameters["format"] not in ("png", "jpeg"):
            raise ToolError(f"format は png か jpeg にしてください: {parameters['format']!r}")
        s["format"] = parameters["format"]
    if "quality" in parameters:
        quality = number(parameters, "quality", minimum=1, integer=True)
        if quality > 100:
            raise ToolError(f"quality は 1〜100 にしてください: {quality}")
        s["quality"] = quality
    if "antialiasing" in parameters:
        if parameters["antialiasing"] not in ANTIALIASING:
            raise ToolError(f"antialiasing は {', '.join(ANTIALIASING)} のどれかにしてください: {parameters['antialiasing']!r}")
        s["antialiasing"] = parameters["antialiasing"]
    if "cavity" in parameters:
        s["cavity"] = _flag(parameters, "cavity")
    if parameters.get("armature") is not None:
        s["armature"] = _name(parameters["armature"], "armature")
    s["camera"] = _part_camera_settings(parameters)
    return s


@register("render.part_colors", inputs=("blend",), outputs=("frames", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(render_parameters.PART_COLORS)},
          summary="部位を色分けして描く診断の絵（Blender の簡易描画）: bone_meshes のメッシュは頂点ごとにいちばん重みの大きい頂点グループの"
                  "名前の頭（bone_colors）で、ほかのメッシュは物体ごとに 1 色（object_colors）。show で描画から隠した物（布の身代わり・"
                  "当たり判定の写し）も描き、hide の物は描かない。カメラは狙う点の方位 yaw から水平に。コマ（frames。小数も）か静止姿勢（poses）ごとに "
                  "f<T>.jpg（png も）。何が何を通り抜けているかを目で見分ける（内側に入った頂点の数では、脚がまるごと布を通り抜ける"
                  "失敗を拾えない）。.blend は変えない。frames は描いた絵の一覧（model3d-frames/0.1）。Blender が要り、再利用しない")
def render_part_colors(inputs, parameters, outputs, context):
    from .. import contracts
    from ..blender_adapter import launcher
    from ..blender_adapter import part_colors as script
    from ..io import read_json
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "render.part_colors")
    unknown = set(parameters) - PART_PARAMETERS
    if unknown:
        raise ToolError(f"render.part_colors の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(PART_PARAMETERS)}）")
    missing = [name for name in ("frames", "report") if name not in outputs]
    if missing:
        raise ToolError(f"render.part_colors には outputs の {', '.join(missing)} が要ります")
    settings = _part_settings(parameters)
    merged = script.merged(settings)
    blender = _blender(parameters, context, "render.part_colors")
    addons, extensions = blender_addons(parameters, context)
    frames_dir = Path(context.step_dir) / "frames"          # 工程のフォルダの中（実行ごとに新しい）
    frames_dir.mkdir(parents=True, exist_ok=True)
    settings_path = Path(context.step_dir) / "part_colors_settings.json"
    atomic_json(settings_path, settings)
    run = launcher.run_blender(blender, PART_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                            "--frames-dir", str(frames_dir), "--report", outputs["report"]],
                               log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons,
                               extensions=extensions)
    report = read_json(outputs["report"])
    frames, absent = [], []
    for item in report["frames"]:
        file = frames_dir / item["file"]
        if not file.is_file():
            absent.append(item["T"])
            continue
        frames.append({"T": item["T"], "f": item["f"], "file": item["file"], "sha256": sha256(file), "bytes": file.stat().st_size})
    if absent:
        raise ToolError(f"render.part_colors: 描いたはずの絵がありません（T {absent}）")
    manifest = contracts.validate("frames", {"schema_version": "model3d-frames/0.1", "directory": str(frames_dir.resolve()),
                                             "fps": report["fps"], "resolution": merged["resolution"], "frames": frames,
                                             "missing": []})
    atomic_json(outputs["frames"], manifest)
    observation = {"kind": "part_colors", "exit_code": run["exit_code"], "seconds": run["seconds"],
                   "blender_version": run["blender_version"], "addons": run.get("addons"), "frames": len(frames),
                   "drawn": len(report.get("drawn") or []), "camera": report.get("camera")}
    return StepResult(observations=[observation])
