"""衣装を布で動かす工程（docs/model3d.md の「衣装を布で動かす」）。どれも Blender の中で動かす。Blender は外部の実行ファイルなので
再利用しない（毎回実行）。

- cloth.skirt_proxy: 裾を身代わりの筒の布で動かす（細かい裾は筒に貼り付けて付いて行かせる）。
- cloth.smooth: 布の動きを骨から見た座標で時間方向にならし、頂点の動きのファイル（.pc2）に置き換える。
- cloth.pushout: 衣装が体に入った分を、骨盤と太ももの閉じた筒の外へ、層ごとの距離で押し出す補正（Shrinkwrap）を付ける。
- cloth.lining_gap: 重なった布の裏地を、表から決まった距離まで内側へ離す（形を書き換える。モデル用）。
- cloth.follow: 上に重なる布を、下の布の表面と同じ動きにする（骨の重みを、すぐ下の布の重みで置きかえる）。
- cloth.smooth_weights: 揺れものの骨の重みを、裾などのメッシュの辺に沿ってならす。
- check.cloth_over: 上に重なる布が、下の布の内側へ入っているコマを数える。
- cloth.patch_lining: 布の内側から見て裏地の色でなく見える所に、裏地の色の当て布（面）を足す。
- check.cloth_layers: 重なった布の順番が入れ替わっているコマを数える。
"""
import math
from pathlib import Path

from ..io import ToolError, atomic_json, read_json
from . import StepResult, cloth_parameters, execution, number, register, require
from .parameter_schema import parameters

SKIRT_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "skirt_proxy.py"
SKIRT_PARAMETERS = {"blender", "addons", "blender_extensions", "timeout", "armature", "skirt", "body", "hips_bone", "leg_groups",
                    "end", "bake", "more_skirts"}
# 数の設定: 名前 → (最小, 最小を含まないか, 整数か)
SKIRT_NUMBERS = {
    "columns": (8, False, True), "rows": (3, False, True), "close_gap": (0, False, True), "min_strip": (0, False, True),
    "inner_percentile": (0, False, False), "clearance_top": (0, False, False), "clearance": (0, False, False),
    "collider_min_island": (1, False, True), "collider_min_leg_vertices": (1, False, True), "collider_ratio": (0, True, False),
    "collider_cut_below": (None, False, False), "collider_outer": (0, False, False), "collider_inner": (0, False, False),
    "friction": (0, False, False), "distance_min": (0, False, False), "quality": (1, False, True),
    "collision_quality": (1, False, True), "mass": (0, True, False), "air_damping": (0, False, False), "gravity": (None, False, False),
    "tension": (0, False, False), "compression": (0, False, False), "shear": (0, False, False), "bending": (0, False, False),
    "tension_damping": (0, False, False), "compression_damping": (0, False, False), "shear_damping": (0, False, False),
    "bending_damping": (0, False, False), "pin_rows": (1, False, True), "pin_rows_front": (1, False, True),
    "hem_cut_z": (0, False, False), "goal_below_pin": (0, False, False), "goal_hem": (0, False, False), "goal_curve": (0, False, False),
    "pin_stiffness": (0, False, False), "smooth_iterations": (0, False, True), "smooth_factor": (0, False, False),
    "bind_falloff": (0, True, False), "preroll": (1, False, True), "hold": (0, False, True), "floor_offset": (0, False, False),
    "floor_friction": (0, False, False), "pushout_after": (0, False, False),
}
SKIRT_FLAGS = ("extend_slit", "self_collision")
FLOORS = ("collide", "clamp", "none")


def _names(value, key):
    if not isinstance(value, list) or not value or not all(isinstance(n, str) and n for n in value) or len(set(value)) != len(value):
        raise ToolError(f"{key} は名前（空でない・重ならない文字列）の並びにしてください: {value!r}")
    return value


def _name(parameters, key, operation):
    value = parameters.get(key)
    if not isinstance(value, str) or not value:
        raise ToolError(f"{operation} にはパラメーター {key}（名前）が要ります: {value!r}")
    return value


def skirt_settings(parameters):
    """cloth.skirt_proxy のパラメーターを確かめ、台本の settings にする（省いた値は台本の既定）。"""
    from ..blender_adapter import skirt_proxy
    allowed = SKIRT_PARAMETERS | set(SKIRT_NUMBERS) | set(SKIRT_FLAGS) | {"front_zone_deg", "extra_cuts_deg", "floor"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ToolError(f"cloth.skirt_proxy の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    s = {key: _name(parameters, key, "cloth.skirt_proxy") for key in ("skirt", "body", "hips_bone")}
    if s["skirt"] == s["body"]:
        raise ToolError("skirt と body は別のメッシュにしてください")
    if "more_skirts" in parameters:
        s["more_skirts"] = _names(parameters["more_skirts"], "more_skirts")
        if {s["skirt"], s["body"]} & set(s["more_skirts"]):
            raise ToolError("more_skirts には skirt・body とは別のメッシュを挙げてください")
    s["leg_groups"] = _names(parameters.get("leg_groups"), "leg_groups")
    if parameters.get("armature") is not None:
        s["armature"] = _name(parameters, "armature", "cloth.skirt_proxy")
    for key, (minimum, exclusive, integer) in SKIRT_NUMBERS.items():
        if key in parameters:
            value = number(parameters, key, minimum=minimum, exclusive=exclusive, integer=integer)
            s[key] = value
    for key in ("inner_percentile", "collider_ratio", "smooth_factor"):
        limit = 100 if key == "inner_percentile" else 1
        if s.get(key, 0) > limit:
            raise ToolError(f"{key} は {limit} 以下にしてください: {s[key]!r}")
    for key in SKIRT_FLAGS + ("bake",):
        if key in parameters:
            if not isinstance(parameters[key], bool):
                raise ToolError(f"{key} は true か false にしてください: {parameters[key]!r}")
            s[key] = parameters[key]
    if "floor" in parameters:
        if parameters["floor"] not in FLOORS:
            raise ToolError(f"floor は {', '.join(FLOORS)} のどれかにしてください: {parameters['floor']!r}")
        s["floor"] = parameters["floor"]
    if "front_zone_deg" in parameters:
        zone = parameters["front_zone_deg"]
        if not (isinstance(zone, list) and len(zone) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 360 for v in zone) and zone[0] < zone[1]):
            raise ToolError(f"front_zone_deg は前側の向きの範囲 [から, まで]（度。0〜360、から < まで）にしてください: {zone!r}")
        s["front_zone_deg"] = zone
    if "extra_cuts_deg" in parameters:
        cuts = parameters["extra_cuts_deg"]
        if not isinstance(cuts, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in cuts):
            raise ToolError(f"extra_cuts_deg は切り込みの向き（度）の並びにしてください: {cuts!r}")
        s["extra_cuts_deg"] = cuts
    if "end" in parameters:
        s["end"] = number(parameters, "end", minimum=0, integer=True)
    merged = skirt_proxy.merged(s)
    if merged["pin_rows"] >= merged["rows"] or merged["pin_rows_front"] >= merged["rows"]:
        raise ToolError(f"pin_rows・pin_rows_front は rows（{merged['rows']}）より小さくしてください")
    if merged["close_gap"] >= merged["columns"] or merged["min_strip"] >= merged["columns"]:
        raise ToolError(f"close_gap・min_strip は columns（{merged['columns']}）より小さくしてください")
    return s


@register("cloth.skirt_proxy", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.skirt(SKIRT_NUMBERS, SKIRT_FLAGS, FLOORS))},
          summary="脚に当たる裾（skirt）を、裾の内側の面をなぞった目の粗い筒（身代わり）の布の計算で動かし、細かい裾は Surface Deform で"
                  "筒に貼り付けて付いて行かせる（Blender の中で）。more_skirts の裾（裏地・段）も同じ筒に付ける。当たりの相手は体（body）から脚の頂点グループ（leg_groups）の頂点を持つ"
                  "大きな島だけを取り出して面を減らしたもの。切れ目の延長（extend_slit）・追加の切り込み・丈の切り落とし（hem_cut_z）・"
                  "初期姿勢からの助走（preroll・hold。骨の動きのキーを前に足す）・床。腰の骨（hips_bone）に付ける。元のファイルは変えない。"
                  "既定の値は 2 作目の VRM のダンスで決めた値")
def skirt_proxy(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "cloth.skirt_proxy")
    settings = skirt_settings(parameters)
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"cloth.skirt_proxy には outputs の {', '.join(missing)} が要ります")
    blender = _blender(parameters, context, "cloth.skirt_proxy")
    addons, extensions = blender_addons(parameters, context)
    settings_path = Path(context.step_dir) / "skirt_settings.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, SKIRT_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                                "--out-blend", outputs["blend"], "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons,
                                  extensions=extensions)
    report = read_json(outputs["report"])
    observation = {"kind": "skirt_proxy", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"], "addons": record.get("addons"),
                   **{key: report.get(key) for key in ("proxy_verts", "proxy_faces", "collider_islands", "hem_cut", "slit_extended",
                                                       "skirt_verts_pushed_out_at_rest", "frames", "baked")},
                   **({"more_skirts": report["more_skirts"]} if report.get("more_skirts") else {})}
    unresolved = [] if report.get("baked") or settings.get("bake") is False else ["布の計算を焼けませんでした"]
    return StepResult(observations=[observation], unresolved=unresolved, review=bool(unresolved))


SMOOTH_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "cloth_smooth.py"
SMOOTH_PARAMETERS = {"blender", "addons", "blender_extensions", "timeout", "armature", "proxy", "detail", "bone", "bone_prefix",
                     "sigma", "detail_sigma", "median"}


@register("cloth.smooth", inputs=("blend",), outputs=("blend", "report", "proxy_cache", "cache"), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.SMOOTH)},
          summary="布の計算を焼いた筒（proxy。既定 skirt_proxy）の動きを、骨（bone）から見た座標で時間方向にならし（1 コマだけの飛びを"
                  "median コマの中央値で消してから σ sigma コマのガウス）、頂点の動きのファイル（proxy_cache の .pc2）に置き換える（Blender の"
                  "中で）。detail（細かい裾）も、ならした筒に付いて行く動きを σ detail_sigma でならして cache に置き換える。ファイルは "
                  ".blend と同じフォルダに書き、.blend からの相対パスで読む。ならす前後のずれを報告に出す。元のファイルは変えない")
def cloth_smooth(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _bone_prefix, _timeout
    require(inputs, ("blend",), "cloth.smooth")
    unknown = set(parameters) - SMOOTH_PARAMETERS
    if unknown:
        raise ToolError(f"cloth.smooth の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(SMOOTH_PARAMETERS)}）")
    bone = parameters.get("bone", "Hips")
    if not isinstance(bone, str) or not bone:
        raise ToolError(f"bone は骨の名前（bone_prefix の後ろ）にしてください: {bone!r}")
    settings = {"proxy": parameters.get("proxy", "skirt_proxy"), "bone": _bone_prefix(parameters) + bone,
                "sigma": float(number(parameters, "sigma", 1.2, minimum=0, exclusive=True)),
                "detail_sigma": float(number(parameters, "detail_sigma", 0.8, minimum=0)),
                "median": number(parameters, "median", 3, minimum=1, integer=True)}
    if not isinstance(settings["proxy"], str) or not settings["proxy"]:
        raise ToolError(f"proxy は布の筒のメッシュの名前にしてください: {settings['proxy']!r}")
    if settings["median"] % 2 == 0:
        raise ToolError(f"median は奇数のコマ数にしてください（前後に同じだけ見る）: {settings['median']}")
    if parameters.get("armature") is not None:
        settings["armature"] = _name(parameters, "armature", "cloth.smooth")
    detail = settings["detail_sigma"] > 0
    if detail:
        settings["detail"] = _name(parameters, "detail", "cloth.smooth（detail_sigma > 0 のとき）")
        if settings["detail"] == settings["proxy"]:
            raise ToolError("detail と proxy は別のメッシュにしてください")
    elif parameters.get("detail") is not None:
        raise ToolError("detail を挙げるときは detail_sigma を 0 より大きくしてください")
    required = ["blend", "report", "proxy_cache"] + (["cache"] if detail else [])
    missing = [name for name in required if name not in outputs]
    if missing:
        raise ToolError(f"cloth.smooth には outputs の {', '.join(missing)} が要ります")
    if not detail and "cache" in outputs:
        raise ToolError("outputs の cache（細かい裾の .pc2）は detail_sigma > 0 のときだけ書けます")
    for name in ("proxy_cache", "cache"):
        if name in outputs and Path(outputs[name]).suffix.lower() != ".pc2":
            raise ToolError(f"outputs の {name} は .pc2 のファイルにしてください: {Path(outputs[name]).name}")
        if name in outputs and Path(outputs[name]).resolve().parent != Path(outputs["blend"]).resolve().parent:
            raise ToolError(f"outputs の {name} は blend と同じフォルダに置いてください（.blend からの相対パスで読む）")
    blender = _blender(parameters, context, "cloth.smooth")
    addons, extensions = blender_addons(parameters, context)
    settings_path = Path(context.step_dir) / "smooth_settings.json"
    atomic_json(settings_path, settings)
    args = ["--blend", inputs["blend"], "--settings", str(settings_path), "--out-blend", outputs["blend"], "--report", outputs["report"],
            "--proxy-cache", outputs["proxy_cache"]]
    if detail:
        args += ["--cache", outputs["cache"]]
    record = launcher.run_blender(blender, SMOOTH_SCRIPT, None, args, log=Path(context.step_dir) / "blender.log",
                                  timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    observation = {"kind": "cloth_smooth", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"], "addons": record.get("addons"), "frames": report.get("frames"),
                   **{part: {key: report[part].get(key) for key in ("object", "verts", "jitter_mm_before", "jitter_mm_after", "moved_mm")}
                      for part in ("proxy", "detail") if part in report}}
    return StepResult(observations=[observation])


PUSHOUT_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "cloth_pushout.py"
# 数の設定: 名前 → (最小, 最小を含まないか)。長さは m。既定は台本の既定（blender_adapter/cloth_pushout.py の DEFAULTS）
PUSHOUT_NUMBERS = {"layer_gap": (0.0, True), "patch_inset": (0.0, False), "attached_depth": (0.0, False), "lining_gap": (0.0, False)}
PUSHOUT_NAMES = ("patch_group", "proxy_prefix", "group", "modifier", "axis_bone")


def _cloth_list(value):
    """cloths（[{"mesh", "offsets"}]。offsets は押し出す距離（m）の [外] か [内, 外]）を確かめる。"""
    if not isinstance(value, list) or not value:
        raise ToolError(f"cloths は [{{\"mesh\": 布のメッシュ, \"offsets\": [内, 外]（m）か [外]}}, …] にしてください: {value!r}")
    checked = []
    for k, item in enumerate(value):
        if not isinstance(item, dict) or set(item) - {"mesh", "offsets"}:
            raise ToolError(f"cloths[{k}] は {{\"mesh\", \"offsets\"}} にしてください: {item!r}")
        mesh = _name(item, "mesh", "cloth.pushout")
        offsets = item.get("offsets")
        if (not isinstance(offsets, list) or len(offsets) not in (1, 2)
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in offsets)):
            raise ToolError(f"cloths[{k}].offsets は押し出す距離（m。0 より大きい）の [外] か [内, 外] にしてください: {offsets!r}")
        if len(offsets) == 2 and offsets[0] > offsets[1]:
            raise ToolError(f"cloths[{k}].offsets の [内, 外] は 内 ≤ 外 にしてください: {offsets!r}")
        checked.append({"mesh": mesh, "offsets": [float(v) for v in offsets]})
    meshes = [item["mesh"] for item in checked]
    if len(set(meshes)) != len(meshes):
        raise ToolError(f"cloths の mesh が重なっています: {meshes}")
    return checked


def pushout_settings(parameters, lining_only=False):
    """cloth.pushout（lining_only なら cloth.lining_gap）のパラメーターを確かめ、台本の settings にする。"""
    operation = "cloth.lining_gap" if lining_only else "cloth.pushout"
    allowed = {"blender", "addons", "blender_extensions", "timeout", "armature", "cloths", "axis_bone", "layer_gap", "patch_group"}
    if lining_only:
        allowed |= {"lining_gap"}
    else:
        allowed |= {"body", "pelvis", "thighs", "report_bones", "patch_inset", "attached_depth", "proxy_prefix", "group", "modifier"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ToolError(f"{operation} の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    settings = {"cloths": _cloth_list(parameters.get("cloths")), "axis_bone": _name(parameters, "axis_bone", operation)}
    if parameters.get("armature") is not None:
        settings["armature"] = _name(parameters, "armature", operation)
    for key, (minimum, exclusive) in PUSHOUT_NUMBERS.items():
        if key in parameters and key in allowed:
            value = parameters[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (value <= minimum if exclusive else value < minimum):
                raise ToolError(f"{key} は {minimum} {'より大きい' if exclusive else '以上の'}数（m）にしてください: {value!r}")
            settings[key] = float(value)
    for key in PUSHOUT_NAMES:
        if key in parameters and key in allowed and key != "axis_bone":
            settings[key] = _name(parameters, key, operation)
    if lining_only:
        if not settings.get("lining_gap"):
            raise ToolError("cloth.lining_gap には lining_gap（裏地を表から離す距離、m。0 より大きい）が要ります")
        if not any(len(item["offsets"]) == 2 for item in settings["cloths"]):
            raise ToolError("cloth.lining_gap の cloths には、層に分ける布（offsets が [内, 外]）を 1 つ以上入れてください")
        settings["only_lining_gap"] = True
        return settings
    settings["body"] = _name(parameters, "body", operation)
    pelvis = parameters.get("pelvis")
    if not isinstance(pelvis, dict) or set(pelvis) - {"bones", "centre", "follow"}:
        raise ToolError(f"pelvis は {{\"bones\": 骨盤の輪に入れる骨, \"centre\": 真ん中の骨（腰）, \"follow\": 輪を動かす骨の並び（下から）}} "
                        f"にしてください: {pelvis!r}")
    settings["pelvis"] = {"bones": _names(pelvis.get("bones"), "pelvis.bones"), "centre": _name(pelvis, "centre", operation),
                          "follow": _names(pelvis.get("follow"), "pelvis.follow")}
    if settings["pelvis"]["centre"] not in settings["pelvis"]["bones"]:
        raise ToolError("pelvis.centre（腰の骨）を pelvis.bones に入れてください（股の高さは、腰がいちばん重い真ん中の頂点で決める）")
    thighs = parameters.get("thighs")
    if not isinstance(thighs, list) or not thighs:
        raise ToolError(f"thighs は [{{\"name\", \"upper\", \"lower\", \"bones\"}}, …]（太ももの筒）にしてください: {thighs!r}")
    checked = []
    for k, thigh in enumerate(thighs):
        if not isinstance(thigh, dict) or set(thigh) - {"name", "upper", "lower", "bones"}:
            raise ToolError(f"thighs[{k}] は {{\"name\", \"upper\", \"lower\", \"bones\"}} にしてください: {thigh!r}")
        checked.append({"name": _name(thigh, "name", operation), "upper": _name(thigh, "upper", operation),
                        "lower": _name(thigh, "lower", operation), "bones": _names(thigh.get("bones"), f"thighs[{k}].bones")})
    if len({t["name"] for t in checked}) != len(checked):
        raise ToolError("thighs の name が重なっています")
    settings["thighs"] = checked
    if parameters.get("report_bones") is not None:
        settings["report_bones"] = _names(parameters["report_bones"], "report_bones")
    return settings


def _run_pushout(inputs, parameters, outputs, context, settings, operation):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), operation)
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"{operation} には outputs の {', '.join(missing)} が要ります")
    blender = _blender(parameters, context, operation)
    addons, extensions = blender_addons(parameters, context)
    settings_path = Path(context.step_dir) / f"{operation.split('.')[-1]}_settings.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, PUSHOUT_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                                 "--out-blend", outputs["blend"], "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons,
                                  extensions=extensions)
    return record, read_json(outputs["report"])


@register("cloth.pushout", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.PUSHOUT)},
          summary="衣装（裾・腰の垂れなど）が体に入った分を、体の外へ押し出す補正（Shrinkwrap の Outside）を付ける（Blender の中で）: 当たりの"
                  "相手は、初期姿勢の体を輪切りにして作った、骨盤と左右の太ももの閉じた筒（16 方向の太さ。両端を丸める。骨で動き、描かない）。"
                  "offsets を [内, 外] にした布は、同じメッシュの重なり（表・ひだ・裏地・当て布）を層に分け、層ごとの距離へ押し出す。初期姿勢で"
                  "筒にもぐっている頂点（付け根）は動かさない。筒から離れた点の内外の判定と、体が筒からはみ出す量を報告する。元のファイルは変えない")
def cloth_pushout(inputs, parameters, outputs, context):
    settings = pushout_settings(parameters)
    record, report = _run_pushout(inputs, parameters, outputs, context, settings, "cloth.pushout")
    tubes = report.get("tubes") or {}
    observation = {"kind": "cloth_pushout", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"], "targets": report.get("targets"),
                   "objects": {name: value.get("layers") for name, value in (report.get("objects") or {}).items() if isinstance(value, dict)},
                   "sign_wrong_points": {name: value.get("sign_wrong_points") for name, value in tubes.items() if "sign_wrong_points" in value}}
    unresolved = [f"{name}: 筒から離れた点の内外の判定が {value['sign_wrong_points']} 点外れました（遠くの頂点を吸い寄せうる）"
                  for name, value in tubes.items() if value.get("sign_wrong_points")]
    return StepResult(observations=[observation], unresolved=unresolved, review=bool(unresolved))


@register("cloth.lining_gap", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.LINING_GAP)},
          summary="重なった布の裏地（いちばん内の層）が表から lining_gap（m）より近い所を、見えない内側（縦の軸の向き）へ寄せて、その距離まで"
                  "離す（Blender の中で。形を書き換える。モデルの .blend 用。当たりも押し出しの補正も付けない）。層の分け方は cloth.pushout と同じ"
                  "（offsets を [内, 外] にした布だけ）。元のファイルは変えない")
def cloth_lining_gap(inputs, parameters, outputs, context):
    settings = pushout_settings(parameters, lining_only=True)
    record, report = _run_pushout(inputs, parameters, outputs, context, settings, "cloth.lining_gap")
    observation = {"kind": "cloth_lining_gap", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"], "objects": report.get("objects")}
    return StepResult(observations=[observation])


FOLLOW_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "cloth_follow.py"
WEIGHTS_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "cloth_smooth_weights.py"
OVER_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "cloth_over.py"


def _positive(parameters, key, default, integer=False, exclusive=True):
    value = parameters.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or (integer and not isinstance(value, int)) or (value <= 0 if exclusive else value < 0)):
        raise ToolError(f"{key} は {'0 より大きい' if exclusive else '0 以上の'}{'整数' if integer else '数'}にしてください: {value!r}")
    return value


@register("cloth.follow", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.FOLLOW)},
          summary="上に重なる布（follower。腰の垂れなど）を、下の布（leader。裾など）の表面と同じ動きにする（Blender の中で）: 初期姿勢で、"
                  "上の布の頂点ごとに、下の布のいちばん外の面の頂点を k 個さがし、その骨の重みを距離で混ぜた値で、上の布の骨の重みを置きかえる"
                  "（上の布自身の揺れものの骨は使わなくなる）。include_groups / exclude_groups で追従させる頂点を選べる。"
                  "1 頂点の骨は max_influences 本まで。踊りの .blend にもモデルの .blend にも使える。"
                  "元のファイルは変えない")
def cloth_follow(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "cloth.follow")
    allowed = {"blender", "addons", "blender_extensions", "timeout", "armature", "follower", "leader", "axis_bone", "k", "max_influences",
               "layer_gap", "include_groups", "exclude_groups"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ToolError(f"cloth.follow の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    settings = {key: _name(parameters, key, "cloth.follow") for key in ("follower", "leader", "axis_bone")}
    if settings["follower"] == settings["leader"]:
        raise ToolError("follower と leader は別のメッシュにしてください")
    if parameters.get("armature") is not None:
        settings["armature"] = _name(parameters, "armature", "cloth.follow")
    settings.update({"k": _positive(parameters, "k", 6, integer=True), "max_influences": _positive(parameters, "max_influences", 4, integer=True),
                     "layer_gap": float(_positive(parameters, "layer_gap", 0.015))})
    for key in ("include_groups", "exclude_groups"):
        if key in parameters:
            settings[key] = _names(parameters[key], key)
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"cloth.follow には outputs の {', '.join(missing)} が要ります")
    blender = _blender(parameters, context, "cloth.follow")
    addons, extensions = blender_addons(parameters, context)
    settings_path = Path(context.step_dir) / "follow_settings.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, FOLLOW_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                                "--out-blend", outputs["blend"], "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons,
                                  extensions=extensions)
    report = read_json(outputs["report"])
    observation = {"kind": "cloth_follow", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"],
                   **{key: report.get(key) for key in ("follower", "leader", "reweighted", "leader_outer_verts", "farthest_neighbour_mm",
                                                        "verts_cut_to_max_influences", "largest_weight_share_cut")}}
    observation.update({key: report[key] for key in ("follower_selected_verts", "follower_excluded_verts") if key in report})
    return StepResult(observations=[observation])


@register("cloth.smooth_weights", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          summary="裾などの揺れものの骨の重みを、メッシュの辺に沿ってならす（Blender の中で）。groups で揺れものの変形骨を指定する。"
                  "腰など範囲外の骨の重みを増やさず、対象頂点の骨を 4 本までにして合計を 1 にする。元のファイルは変えない",
          capability={"aliases": ["裾 割れ ウェイト 平滑化", "SpringBone Laplacian skin weights"],
                      **execution.BLENDER, **parameters(cloth_parameters.SMOOTH_WEIGHTS)})
def cloth_smooth_weights(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout

    operation = "cloth.smooth_weights"
    require(inputs, ("blend",), operation)
    allowed = {"blender", "addons", "blender_extensions", "timeout", "armature", "mesh", "groups", "iterations", "alpha"}
    if unknown := set(parameters) - allowed:
        raise ToolError(f"{operation} の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    settings = {
        "mesh": _name(parameters, "mesh", operation),
        "groups": _names(parameters.get("groups"), "groups"),
        "iterations": _positive(parameters, "iterations", 16, integer=True),
        "alpha": float(_positive(parameters, "alpha", 0.5)),
    }
    if settings["alpha"] > 1:
        raise ToolError(f"alpha は 1 以下にしてください: {settings['alpha']!r}")
    if "armature" in parameters:
        settings["armature"] = _name(parameters, "armature", operation)
    if missing := [name for name in ("blend", "report") if name not in outputs]:
        raise ToolError(f"{operation} には outputs の {', '.join(missing)} が要ります")
    blender = _blender(parameters, context, operation)
    addons, extensions = blender_addons(parameters, context)
    settings_path = Path(context.step_dir) / "smooth_weights_settings.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, WEIGHTS_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                                 "--out-blend", outputs["blend"], "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons,
                                  extensions=extensions)
    report = read_json(outputs["report"])
    observation = {"kind": "cloth_smooth_weights", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"],
                   **{key: report[key] for key in ("mesh", "target_vertices", "changed_vertices", "trimmed_vertices", "max_influences_after")}}
    return StepResult(observations=[observation])


def over_summary(raw, min_verts=3, max_frames=None, max_mean_verts=None):
    """check.cloth_over の測った値（コマごとの入り込んだ頂点の数）の要約と合否（しきい値を渡したときだけ）。数え方は台本と同じ。"""
    import numpy as np
    rows = raw["rows"]
    verts = np.array([row["verts"] for row in rows]) if rows else np.zeros(0)
    bad = [row for row in rows if row["verts"] >= min_verts]
    runs = []
    for row in bad:
        if runs and row["frame"] - runs[-1][1] <= 1:
            runs[-1][1] = row["frame"]
            runs[-1][2] = max(runs[-1][2], row["verts"])
            runs[-1][3] = max(runs[-1][3], row["max_mm"])
        else:
            runs.append([row["frame"], row["frame"], row["verts"], row["max_mm"]])
    mean = float(verts.mean()) if len(verts) else 0.0     # 合否は丸める前の値で比べる（表示は小数 1 桁。台本と同じ）
    report = {"check": "cloth_over", "over": raw.get("over"), "under": raw.get("under"), "frames_checked": len(rows),
              "over_verts": raw.get("over_verts"), "ignored_at_rest": raw.get("ignored_at_rest"),
              "rest_caches_off": raw.get("rest_caches_off", []), "modifiers_synced": raw.get("modifiers_synced", []), "frames_inside": len(bad),
              "frames_inside_10_verts_or_more": int((verts >= 10).sum()), "frames_inside_30_verts_or_more": int((verts >= 30).sum()),
              "max_verts": int(verts.max()) if len(verts) else 0, "max_depth_mm": max((row["max_mm"] for row in rows), default=0.0),
              "mean_verts_per_frame": round(mean, 1),
              "runs": [{"frames": [a, b], "max_verts": n, "max_mm": d} for a, b, n, d in runs],
              "thresholds": {k: v for k, v in (("max_frames", max_frames), ("max_mean_verts", max_mean_verts)) if v is not None}}
    if max_frames is None and max_mean_verts is None:
        report.update({"pass": None, "reason": "しきい値が無いので測っただけ（report_only で測るだけにできる）", "failures": []})
        return report
    failures = []
    if max_frames is not None and len(bad) > max_frames:
        failures.append(f"上の布が下の布の内側に {min_verts} 頂点以上入ったコマが {len(bad)}（しきい値 {max_frames}）")
    if max_mean_verts is not None and mean > max_mean_verts:
        failures.append(f"下の布の内側にある頂点が 1 コマ平均 {mean:.4g}（しきい値 {max_mean_verts}）")
    report.update({"pass": not failures, "failures": failures})
    return report


@register("check.cloth_over", inputs=("blend",), outputs=("report",), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.CLOTH_OVER)},
          summary="上に重なる布（over。腰の垂れなど）が、下の布（under。裾など）の内側へ入っているコマを数える（Blender の中で。.blend は変えない）:"
                  "コマごとに、上の布の頂点から縦の軸（axis_bone）の外向きに depth まで線を伸ばし、下の布の面（当て布は数えない）に当たれば"
                  "入り込み（初期姿勢で内側の頂点は除く）。入り込んだ頂点の数の 1 コマ平均・最大・コマの数と区間。max_frames・max_mean_verts を"
                  "渡したときだけ合否を出す。好みは判定しない")
def check_cloth_over(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .check_ops import _finish
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "check.cloth_over")
    allowed = {"blender", "addons", "blender_extensions", "timeout", "armature", "over", "under", "axis_bone", "patch_group", "depth", "tol",
               "frames", "min_verts", "max_frames", "max_mean_verts", "strict", "report_only"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ToolError(f"check.cloth_over の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    settings = {key: _name(parameters, key, "check.cloth_over") for key in ("over", "under", "axis_bone")}
    if settings["over"] == settings["under"]:
        raise ToolError("over と under は別のメッシュにしてください")
    if parameters.get("armature") is not None:
        settings["armature"] = _name(parameters, "armature", "check.cloth_over")
    if parameters.get("patch_group") is not None:
        settings["patch_group"] = _name(parameters, "patch_group", "check.cloth_over")
    settings.update({"depth": float(_positive(parameters, "depth", 0.06)), "tol": float(_positive(parameters, "tol", 0.001, exclusive=False))})
    span = parameters.get("frames")
    if span is not None:
        if (not isinstance(span, list) or len(span) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in span)
                or span[0] > span[1]):
            raise ToolError(f"frames は [最初のコマ, 最後のコマ]（整数、最初 ≤ 最後）にしてください: {span!r}")
        settings["frames"] = span
    min_verts = _positive(parameters, "min_verts", 3, integer=True)
    max_frames = None if parameters.get("max_frames") is None else _positive(parameters, "max_frames", 0, integer=True, exclusive=False)
    max_mean = None if parameters.get("max_mean_verts") is None else float(_positive(parameters, "max_mean_verts", 0, exclusive=False))
    blender = _blender(parameters, context, "check.cloth_over")
    addons, extensions = blender_addons(parameters, context)
    step_dir = Path(context.step_dir)
    settings_path, raw_path = step_dir / "cloth_over_settings.json", step_dir / "cloth_over_raw.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, OVER_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                              "--report", str(raw_path)],
                                  log=step_dir / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = over_summary(read_json(raw_path), min_verts, max_frames, max_mean)
    report.update({"blend": str(inputs["blend"]), "blender_version": record["blender_version"], "raw": str(raw_path)})
    return _finish(report, outputs, parameters, "布の重なりの検査")


PATCH_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "cloth_patch.py"
LAYER_CHECK_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "cloth_layer_check.py"


def _lining_color(value):
    """lining_color（{"channel": "r"|"g"|"b", "min": 0〜1, "ratio": 0〜1}）を確かめる。"""
    if not isinstance(value, dict) or set(value) != {"channel", "min", "ratio"} or value["channel"] not in ("r", "g", "b"):
        raise ToolError(f"lining_color は {{\"channel\": \"r\"|\"g\"|\"b\", \"min\": 値, \"ratio\": 割合}}（裏地の色の決め方）にしてください: {value!r}")
    for key in ("min", "ratio"):
        v = value[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise ToolError(f"lining_color.{key} は 0〜1 の数にしてください: {v!r}")
    return {"channel": value["channel"], "min": float(value["min"]), "ratio": float(value["ratio"])}


@register("cloth.patch_lining", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.PATCH_LINING)},
          summary="布（裾など）の内側から見て、裏地の色（lining_color）でなく見える面のすぐ内側に、裏地の色の当て布（面）を足す（Blender の中で）:"
                  "布の内側の何か所かから見えて、色の絵を読むと裏地の色でない点が min_dark 以上ある面を選び、頂点を内側へ offset 寄せた面を張る"
                  "（骨の重みは元の頂点と同じ。uv は裏地の色の 1 点。色の絵と材質は変えない）。外（cover_reach 以内で布にも cover_objects にも"
                  "隠れない）から見えてしまう面は張らない。当て布の頂点に頂点グループ group（既定 lining_patch）。元のファイルは変えない")
def cloth_patch_lining(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "cloth.patch_lining")
    allowed = {"blender", "addons", "blender_extensions", "timeout", "armature", "object", "axis_bone", "lining_color", "image", "offset",
               "min_dark", "samples", "view_spread", "keep_outside_visible", "cover_reach", "cover_objects", "group"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ToolError(f"cloth.patch_lining の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    settings = {key: _name(parameters, key, "cloth.patch_lining") for key in ("object", "axis_bone")}
    settings["lining_color"] = _lining_color(parameters.get("lining_color"))
    for key in ("armature", "image", "group"):
        if parameters.get(key) is not None:
            settings[key] = _name(parameters, key, "cloth.patch_lining")
    settings.update({"offset": float(_positive(parameters, "offset", 0.002)), "cover_reach": float(_positive(parameters, "cover_reach", 0.25)),
                     "view_spread": float(_positive(parameters, "view_spread", 0.4, exclusive=False)),
                     "samples": _positive(parameters, "samples", 30, integer=True)})
    min_dark = parameters.get("min_dark", 0.10)
    if isinstance(min_dark, bool) or not isinstance(min_dark, (int, float)) or not 0 < min_dark <= 1:
        raise ToolError(f"min_dark は 0 より大きく 1 以下の割合にしてください: {min_dark!r}")
    settings["min_dark"] = float(min_dark)
    keep = parameters.get("keep_outside_visible", False)
    if not isinstance(keep, bool):
        raise ToolError(f"keep_outside_visible は true か false にしてください: {keep!r}")
    settings["keep_outside_visible"] = keep
    covers = parameters.get("cover_objects", [])
    settings["cover_objects"] = _names(covers, "cover_objects") if covers else []
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"cloth.patch_lining には outputs の {', '.join(missing)} が要ります")
    blender = _blender(parameters, context, "cloth.patch_lining")
    addons, extensions = blender_addons(parameters, context)
    settings_path = Path(context.step_dir) / "patch_lining_settings.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, PATCH_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                               "--out-blend", outputs["blend"], "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons,
                                  extensions=extensions)
    report = read_json(outputs["report"])
    observation = {"kind": "cloth_patch_lining", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"],
                   **{key: report.get(key) for key in ("object", "faces_added", "verts_added", "dropped_because_seen_from_outside", "lining_colour")}}
    return StepResult(observations=[observation])


def layers_summary(raw, min_verts=3, max_frames=None):
    """check.cloth_layers の測った値（コマごとの入れ替わった頂点の数）の要約と合否（max_frames を渡したときだけ）。数え方は台本と同じ。"""
    rows = raw["rows"]
    bad = [row for row in rows if row["total"][0] >= min_verts]
    runs = []
    for row in bad:
        if runs and row["frame"] - runs[-1][1] <= 1:
            runs[-1][1] = row["frame"]
            runs[-1][2] = max(runs[-1][2], row["total"][0])
            runs[-1][3] = max(runs[-1][3], row["total"][1])
        else:
            runs.append([row["frame"], row["frame"], row["total"][0], row["total"][1]])
    report = {"check": "cloth_layers", "objects": raw.get("objects"), "patches": raw.get("patches"), "without": raw.get("without"),
              "rest_caches_off": raw.get("rest_caches_off", []), "modifiers_synced": raw.get("modifiers_synced", []),
              "patch_verts": raw.get("patch_verts"), "frames_checked": len(rows), "frames_swapped": len(bad),
              "max_swapped_verts": max((row["total"][0] for row in rows), default=0), "max_poke_mm": max((row["total"][1] for row in rows), default=0.0),
              "layers_rest": raw.get("layers_rest"), "layers_rest_unlayered": raw.get("layers_rest_unlayered"), "pairs_checked": raw.get("pairs_checked"),
              "checked_gap_mm_p10_p50_p90": raw.get("checked_gap_mm_p10_p50_p90"), "innermost_gap_mm_p10_p50_p90": raw.get("innermost_gap_mm_p10_p50_p90"),
              "runs": [{"frames": [a, b], "max_verts": n, "max_poke_mm": d} for a, b, n, d in runs],
              "thresholds": {} if max_frames is None else {"max_frames": max_frames}}
    if max_frames is None:
        report.update({"pass": None, "reason": "しきい値が無いので測っただけ（report_only で測るだけにできる）", "failures": []})
    else:
        failures = [] if len(bad) <= max_frames else [f"布の層の順番が入れ替わったコマが {len(bad)}（しきい値 {max_frames}）"]
        report.update({"pass": not failures, "failures": failures})
    return report


@register("check.cloth_layers", inputs=("blend",), outputs=("report",), cacheable=False,
          capability={**execution.BLENDER, **parameters(cloth_parameters.CLOTH_LAYERS)},
          summary="重なった布（裾の表と裏地、その上の垂れなど）の順番が入れ替わっているコマを数える（Blender の中で。.blend は変えない）: 初期姿勢で"
                  "縦の軸から各頂点へ水平に引いた線で、すぐ外の層の面と面の中の位置を覚え、コマごとに頂点がその面の外向きの側へ tol より出ていれば"
                  "入れ替わり。いちばん内の層だけ（only_innermost）・メッシュの組（pair_from・pair_to）・当て布だけ（patches: only）・補正を外して"
                  "（without）も数えられる。max_frames を渡したときだけ合否を出す。好みは判定しない")
def check_cloth_layers(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .check_ops import _finish
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "check.cloth_layers")
    allowed = {"blender", "addons", "blender_extensions", "timeout", "armature", "objects", "axis_bone", "tol", "without", "max_gap",
               "only_innermost", "pair_from", "pair_to", "patch_group", "patches", "rest_unlayered", "body", "frames", "min_verts", "max_frames",
               "strict", "report_only"}
    unknown = set(parameters) - allowed
    if unknown:
        raise ToolError(f"check.cloth_layers の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    settings = {"objects": _names(parameters.get("objects"), "objects"), "axis_bone": _name(parameters, "axis_bone", "check.cloth_layers"),
                "tol": float(_positive(parameters, "tol", 0.0005, exclusive=False)), "max_gap": float(_positive(parameters, "max_gap", 0.015))}
    for key in ("armature", "without", "pair_from", "pair_to", "patch_group", "body"):
        if parameters.get(key) is not None:
            settings[key] = _name(parameters, key, "check.cloth_layers")
    for key in ("pair_from", "pair_to"):
        if settings.get(key) and settings[key] not in settings["objects"]:
            raise ToolError(f"{key}（{settings[key]}）は objects のメッシュにしてください")
    only = parameters.get("only_innermost", False)
    if not isinstance(only, bool):
        raise ToolError(f"only_innermost は true か false にしてください: {only!r}")
    settings["only_innermost"] = only
    patches = parameters.get("patches", "ignore")
    if patches not in ("ignore", "only"):
        raise ToolError(f"patches は ignore か only にしてください: {patches!r}")
    settings["patches"] = patches
    if "rest_unlayered" in parameters:                   # 体までの距離で、層を数えなかった頂点を層 0 に入れるか（既定。台本と同じ）、別に出すか
        if parameters["rest_unlayered"] not in ("layer0", "separate"):
            raise ToolError(f"rest_unlayered は layer0（層を数えなかった頂点を層 0 に入れる。既定）か separate（別に出す）にしてください: "
                            f"{parameters['rest_unlayered']!r}")
        settings["rest_unlayered"] = parameters["rest_unlayered"]
    span = parameters.get("frames")
    if span is not None:
        if (not isinstance(span, list) or len(span) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in span)
                or span[0] > span[1]):
            raise ToolError(f"frames は [最初のコマ, 最後のコマ]（整数、最初 ≤ 最後）にしてください: {span!r}")
        settings["frames"] = span
    min_verts = _positive(parameters, "min_verts", 3, integer=True)
    max_frames = None if parameters.get("max_frames") is None else _positive(parameters, "max_frames", 0, integer=True, exclusive=False)
    blender = _blender(parameters, context, "check.cloth_layers")
    addons, extensions = blender_addons(parameters, context)
    step_dir = Path(context.step_dir)
    settings_path, raw_path = step_dir / "cloth_layers_settings.json", step_dir / "cloth_layers_raw.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, LAYER_CHECK_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                                     "--report", str(raw_path)],
                                  log=step_dir / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = layers_summary(read_json(raw_path), min_verts, max_frames)
    report.update({"blend": str(inputs["blend"]), "blender_version": record["blender_version"], "raw": str(raw_path)})
    return _finish(report, outputs, parameters, "布の層の順番の検査")
