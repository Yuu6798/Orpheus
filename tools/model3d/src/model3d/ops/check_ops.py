"""検査の操作。合否は report に残し、不合格は needs_review（strict なら失敗、report_only なら測るだけ）にする。
未実施（材料が無い）は合格にしない: needs_review に残し、strict なら失敗にする。"""
import math

from ..io import ToolError, atomic_json, read_json
from . import StepResult, check_parameters, execution, number, register, require, selected, starter_parameters
from .parameter_schema import parameters


def _finish(report, outputs, parameters, label):
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    passed = report.get("pass")
    if parameters.get("report_only"):   # 測るだけ（補正前の値を残すなど）。合否は report に残り、工程の状態は変えない
        return StepResult(observations=[report])
    if passed is None:
        if parameters.get("strict"):   # 未実施は合格ではない。strict なら止める
            raise ToolError(f"{label}: 未実施（{report.get('reason')}）は strict では不合格です")
        return StepResult(observations=[report], unresolved=[f"{label}: 未実施（{report.get('reason')}）"], review=True)
    if passed:
        return StepResult(observations=[report])
    failures = report.get("failures") or [f"{label}: 不合格"]
    if parameters.get("strict"):
        raise ToolError(f"{label} が不合格です: " + "; ".join(str(f) for f in failures))
    return StepResult(observations=[report], unresolved=[f"{label}: {f}" for f in failures], review=True)


def view_point_settings(parameters):
    from .face_ops import COMMON, _name, _real, _refuse_unknown

    _refuse_unknown(parameters, COMMON | {"objects", "rays", "keys", "modifiers"}, "check.view_point")
    objects = parameters.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ToolError("objects は調べるメッシュの名前の並びにしてください")
    objects = [_name(name, "objects") for name in objects]
    if len(set(objects)) != len(objects):
        raise ToolError("objects に重なった名前があります")
    rays = parameters.get("rays")
    if not isinstance(rays, list) or not rays:
        raise ToolError("rays は空でない配列にしてください")
    normalized = []
    for index, ray in enumerate(rays):
        if not isinstance(ray, dict):
            raise ToolError(f"rays[{index}] は設定オブジェクトにしてください")
        _refuse_unknown(ray, {"origin", "direction"}, f"rays[{index}]")
        vectors = {}
        for name in ("origin", "direction"):
            value = ray.get(name)
            if not isinstance(value, list) or len(value) != 3:
                raise ToolError(f"rays[{index}].{name} は [x, y, z] にしてください")
            vectors[name] = [_real(component, f"rays[{index}].{name}") for component in value]
        largest = max(abs(v) for v in vectors["direction"])
        if largest == 0.0:
            raise ToolError(f"rays[{index}].direction をゼロにできません")
        scaled = [component / largest for component in vectors["direction"]]
        length = math.hypot(*scaled)
        vectors["direction"] = [component / length for component in scaled]
        normalized.append(vectors)
    keys = parameters.get("keys", {})
    if not isinstance(keys, dict):
        raise ToolError("keys は物体名ごとの形状キーと値にしてください")
    checked_keys = {}
    for name, values in keys.items():
        if name not in objects or not isinstance(values, dict):
            raise ToolError(f"keys.{name} は調べる物体の形状キーと値にしてください")
        checked_keys[name] = {_name(key, f"keys.{name}"): _real(value, f"keys.{name}.{key}", -10, maximum=10)
                              for key, value in values.items()}
    modifiers = parameters.get("modifiers", True)
    if not isinstance(modifiers, bool):
        raise ToolError("modifiers は true / false にしてください")
    return {"objects": objects, "rays": normalized, "keys": checked_keys, "modifiers": modifiers}


@register("check.view_point", inputs=("blend",), outputs=("report",), cacheable=False,
          summary="指定したワールド座標から飛ばした光線とメッシュの交点を手前から並べ、面・材質・島の頂点数・UV と画像の色を調べる。"
                  "Blender が必要で、入力の .blend を保存しない",
          capability={"aliases": ["点の奥にある面と材質を調べる", "部品の見え隠れを光線で調べる", "mesh ray layers"],
                      "tools": ["blender"], "network_mode": "never", "external_process_mode": "always",
                      **parameters(check_parameters.VIEW_POINT)})
def view_point(inputs, parameters, outputs, context):
    from pathlib import Path

    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout

    operation = "check.view_point"
    require(inputs, ("blend",), operation)
    settings = view_point_settings(parameters)
    if "report" not in outputs:
        raise ToolError(f"{operation} には outputs の report が要ります")
    script = Path(__file__).resolve().parents[1] / "blender_adapter" / "view_point.py"
    step_dir = Path(context.step_dir)
    settings_path = step_dir / "view_point_settings.json"
    atomic_json(settings_path, settings)
    blender = _blender(parameters, context, operation)
    addons, extensions = blender_addons(parameters, context)
    record = launcher.run_blender(blender, script, None, ["--blend", inputs["blend"], "--settings", settings_path,
                                                         "--report", outputs["report"]],
                                  log=step_dir / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    return StepResult(observations=[{"kind": "view_point", "intersections": [len(ray["hits"]) for ray in report["rays"]],
                                     "blender_version": record["blender_version"]}])


def face_occlusion_settings(parameters, cameras):
    from .arm_ops import COMMON, _armature, _frames, _name, _names, _real, _refuse_unknown

    operation = "check.face_occlusion"
    _refuse_unknown(parameters, COMMON | {"landmarks", "occluders", "frames", "camera", "margin_m", "report_only"},
                    operation)
    camera = _name(parameters["camera"], "camera") if "camera" in parameters else None
    if cameras is not None and camera is not None:
        raise ToolError("camera と入力 cameras はどちらか一方だけを指定してください")
    landmarks = parameters.get("landmarks")
    if not isinstance(landmarks, dict) or not landmarks:
        raise ToolError("landmarks は顔の目印の名前と設定の辞書にしてください")
    settings_landmarks = {}
    for name, marker in landmarks.items():
        label = f"landmarks.{_name(name, 'landmarks')}"
        if not isinstance(marker, dict):
            raise ToolError(f"{label} は bone と offset の設定にしてください")
        _refuse_unknown(marker, {"bone", "offset"}, label)
        offset = marker.get("offset", [0, 0, 0])
        if not isinstance(offset, list) or len(offset) != 3:
            raise ToolError(f"{label}.offset は [x, y, z] にしてください")
        settings_landmarks[name] = {"bone": _name(marker.get("bone"), f"{label}.bone"),
                                    "offset": [_real(value, f"{label}.offset") for value in offset]}
    if not isinstance(parameters.get("report_only", False), bool):
        raise ToolError("report_only は true / false にしてください")
    if cameras is not None:
        ids = set()
        for row in cameras["frames"]:
            T = row["T"]
            if T in ids:
                raise ToolError(f"cameras の T が重なっています: {T}")
            ids.add(T)
            for value in [row.get("f", T), row["focal_px"], *row["principal_px"],
                          *(value for column in row["matrix"] for value in column)]:
                _real(value, f"cameras T={T}")
        if "clip_m" in cameras:
            near, far = [_real(value, "cameras.clip_m") for value in cameras["clip_m"]]
            if near >= far:
                raise ToolError("cameras.clip_m は近い境界から遠い境界の順にしてください")
    return {"armature": _armature(parameters), "camera": camera, "cameras": cameras, "frames": _frames(parameters),
            "landmarks": settings_landmarks, "occluders": _names(parameters.get("occluders"), "occluders"),
            "margin_m": _real(parameters.get("margin_m", 0.001), "margin_m", 0)}


@register("check.face_occlusion", inputs=("blend", "cameras"), outputs=("report",), cacheable=False,
          summary="本番カメラから動く顔の目印へ光線を飛ばし、指定した袖や腕のメッシュに遮られるコマを記録する。"
                  "cameras を使うとカットごとのカメラで検査できる。Blender が要り、入力の .blend は保存しない",
          capability={"aliases": ["袖で顔が隠れるコマを調べる", "顔の遮蔽", "face occlusion"],
                      "tools": ["blender"], "network_mode": "never", "external_process_mode": "always",
                      **parameters(check_parameters.FACE_OCCLUSION)})
def check_face_occlusion(inputs, parameters, outputs, context):
    from pathlib import Path

    from .. import contracts
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout

    operation = "check.face_occlusion"
    require(inputs, ("blend",), operation)
    if "report" not in outputs:
        raise ToolError(f"{operation} には outputs の report が要ります")
    cameras = contracts.load("cameras", inputs["cameras"]) if "cameras" in inputs else None
    settings = face_occlusion_settings(parameters, cameras)
    script = Path(__file__).resolve().parents[1] / "blender_adapter" / "face_occlusion.py"
    step_dir = Path(context.step_dir)
    settings_path = step_dir / "face_occlusion_settings.json"
    atomic_json(settings_path, settings)
    addons, extensions = blender_addons(parameters, context)
    record = launcher.run_blender(_blender(parameters, context, operation), script, None,
                                  ["--blend", inputs["blend"], "--settings", settings_path, "--report", outputs["report"]],
                                  log=step_dir / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    checked = sum(count["clear"] + count["occluded"] for count in report["counts"].values())
    observation = {"kind": "face_occlusion", "blender_version": record["blender_version"], "frames": len(report["frames"]),
                   "occluded_frames": len(report["occluded_T"]), "tested_landmarks": checked}
    unresolved = []
    if not parameters.get("report_only"):
        if not checked:
            unresolved.append("check.face_occlusion: カメラの画面内で検査できた目印がありません")
        if report["occluded_T"]:
            unresolved.append(f"check.face_occlusion: 顔の目印を遮る面が {len(report['occluded_T'])} コマにあります")
    return StepResult(observations=[observation], unresolved=unresolved, review=bool(unresolved))


@register("check.structure", capability=starter_parameters.STRUCTURE,
          inputs=("rig",), outputs=("report",),
          summary="骨・ウェイトを検査し、任意の入力 mesh と頂点数・topology を照合する。required_bone_roles は preset か配列")
def check_structure(inputs, parameters, outputs, context):
    require(inputs, ("rig",), "check.structure")
    from .. import checks, contracts, semantic
    from ..mesh import Mesh
    rig = contracts.validate("rig", read_json(inputs["rig"]), inputs["rig"])
    required = parameters.get("required_bone_roles")
    if required == "preset":
        if context.preset is None:
            raise ToolError("required_bone_roles: preset には preset が要ります")
        required = context.preset["required_roles"].get("bones", [])
    elif required == "humanoid":
        required = list(semantic.HUMANOID_REQUIRED_BONES)
    mesh = Mesh.load(inputs["mesh"]) if "mesh" in inputs else None
    report = checks.structure(rig, context.semantic_map, required, parameters.get("tolerance", 1e-3), mesh=mesh)
    result = _finish(report, outputs, parameters, "構造の検査")
    if required and context.semantic_map is not None:
        unconfirmed = {v["role"] for v in context.semantic_map["bones"].values() if v["state"] == "unconfirmed"}
        for role in sorted(set(required) & unconfirmed):
            result.unresolved.append(f"構造の検査: 必須骨の役割 {role} の対応が未確認です")
            result.review = True
    return result


def _surface_rules(parameters):
    """check.penetration の exclude（見ない部位）と intended（意図した接触の宣言）を確かめる。"""
    def names(value, where):
        if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
            raise ToolError(f"check.penetration の {where} は部位の名前の並びにしてください: {value!r}")
        return value
    exclude = parameters.get("exclude", {})
    if not isinstance(exclude, dict) or set(exclude) - {"mesh", "collider"}:
        raise ToolError(f"check.penetration の exclude は {{\"mesh\", \"collider\"}} にしてください: {exclude!r}")
    exclude = {side: names(value, f"exclude.{side}") for side, value in exclude.items()}
    intended = parameters.get("intended", [])
    if not isinstance(intended, list):
        raise ToolError(f"check.penetration の intended は宣言の並びにしてください: {intended!r}")
    rules = []
    for n, rule in enumerate(intended):
        if (not isinstance(rule, dict) or set(rule) - {"name", "mesh", "collider", "max_depth", "kinds"} or not isinstance(rule.get("name"), str)
                or not rule["name"]):
            raise ToolError(f"check.penetration の intended[{n}] は {{\"name\", \"mesh\", \"collider\", \"max_depth\"・\"kinds\"（任意）}} にしてください: {rule!r}")
        entry = {"name": rule["name"], **{side: names(rule.get(side), f"intended[{n}].{side}") for side in ("mesh", "collider")}}
        if "max_depth" in rule:
            entry["max_depth"] = float(number(rule, "max_depth", minimum=0))
        if "kinds" in rule:
            entry["kinds"] = names(rule["kinds"], f"intended[{n}].kinds")
            if set(entry["kinds"]) - {"cross", "contained"}:
                raise ToolError(f"check.penetration の intended[{n}].kinds は cross・contained から選んでください: {rule['kinds']!r}")
        rules.append(entry)
    if len({rule["name"] for rule in rules}) != len(rules):
        raise ToolError("check.penetration の intended の name が重なっています")
    return exclude, rules


@register("check.penetration", capability=starter_parameters.PENETRATION,
          inputs=("mesh", "collider"), outputs=("report",), selectable=("mesh",),
          summary="mesh の頂点（select で役割の面の頂点だけ）が閉じた collider の中にないことを検査する。内外の判定の候補の三角形は、"
                  "光線の向きに垂直な面の格子で絞る（search: grid。all で総当たり。答えは同じ）。既定（method: vertices）は中に"
                  "入った頂点を数えるだけなので、脚がまるごと布を通り抜ける失敗は拾えない。method: surfaces（both で両方）は、面どうしの"
                  "突き抜けを調べる（collider は開いていてよい。exclude で見ない部位、intended で意図した接触を名前つきで宣言）")
def check_penetration(inputs, parameters, outputs, context):
    from .. import checks
    from ..mesh import Mesh
    require(inputs, ("mesh", "collider"), "check.penetration")
    chosen = selected(context, "mesh", parameters, "check.penetration")
    search = parameters.get("search", "grid")
    if search not in ("grid", "all"):
        raise ToolError(f"check.penetration の search は grid か all にしてください: {search!r}")
    method = parameters.get("method", "vertices")
    if method not in ("vertices", "surfaces", "both"):
        raise ToolError(f"check.penetration の method は vertices・surfaces・both のどれかにしてください: {method!r}")
    given = sorted({"tolerance", "exclude", "intended"} & set(parameters))
    if given and method == "vertices":
        raise ToolError(f"check.penetration の {', '.join(given)} は、method を surfaces か both にしたときだけ使います")
    mesh, collider = Mesh.load(inputs["mesh"]), Mesh.load(inputs["collider"])
    failures = []
    if method == "surfaces":
        report = {"check": "penetration", "pass": True, "topology_sha256": mesh.topology_hash(),
                  "collider_topology_sha256": collider.topology_hash()}
    else:
        report = checks.penetration(mesh, collider, parameters.get("directions"), vertices=chosen["vertices"] if chosen else None, search=search)
        if report["inside"]:
            failures.append(f"{report['inside']} 頂点が中にあります（最大の深さ {report['max_depth']:.4g}）")
    if method != "vertices":
        exclude, intended = _surface_rules(parameters)
        found = checks.surface_penetration(mesh, collider, number(parameters, "tolerance", 1e-6, minimum=0), exclude, intended,
                                           set(chosen["faces"]) if chosen else None)
        report.update({"method": method, "surfaces": found, "pass": found["pass"] if report["pass"] else False})
        if found["face_pairs"] or found["sunk_points"]:
            failures.append(f"{found['face_pairs']} 組の面が突き抜け、{found['sunk_points']} 点が相手の中にあります"
                            f"（最大の深さ {found['max_depth']:.4g}）")
        for side in ("mesh", "collider"):
            whole = sum(row["inner"] == side for row in found["contained"])
            if whole:
                failures.append(f"{side} の側の、つながった部分 {whole} 個がまるごと相手の中にあります")
        if found["containment"] == "not_checked":
            report["reason"] = f"開いた面に囲まれた部分 {found['not_checked']['count']} か所は、中に入っているかを調べられません"
        elif found.get("depth_not_measured"):
            report["reason"] = f"どちらも開いた面なので、沈んだ深さを測れない宣言があります: {found['depth_not_measured']}"
    if failures:
        report["failures"] = failures
    return _finish(report, outputs, parameters, "貫通の検査")


@register("check.continuity", inputs=("track",), outputs=("report",),
          capability={**execution.LOCAL, **parameters(check_parameters.CONTINUITY)},
          summary="コマごとの点の列で、前のコマからの移動が max_jump を超えないことを検査する")
def check_continuity(inputs, parameters, outputs, context):
    require(inputs, ("track",), "check.continuity")
    from .. import checks
    from . import number
    report = checks.continuity(read_json(inputs["track"]), number(parameters, "max_jump", minimum=0, exclusive=True))
    if report.get("jumps"):
        report["failures"] = [f"コマ {j['frame']}（t={j['t']}）で {j['max_move']:.4g} 動いています" for j in report["jumps"]]
    return _finish(report, outputs, parameters, "連続性の検査")


_JITTER_BASE = {"objects", "bone", "bone_prefix", "armature", "frames", "jump_mm", "toggle", "toggle_types", "top", "space",
                "blender", "addons", "blender_extensions", "timeout", "strict", "report_only"}
JITTER_SCRIPT = __import__("pathlib").Path(__file__).resolve().parents[1] / "blender_adapter" / "jitter_sample.py"


def _jitter_frames(inputs, parameters):
    """測るコマの並び [[T, f], …] と出どころ。入力 track（小数のコマも）か、パラメーター frames（[最初, 最後] の整数）。
    どちらも無ければ None（Blender の中でシーンの全コマ）。"""
    span = parameters.get("frames")
    if inputs.get("track") is not None:
        if span is not None:
            raise ToolError("check.jitter: 入力 track とパラメーター frames は一緒に使えません（コマの並びはどちらか 1 つで決める）")
        from .render_ops import _track
        track = _track(inputs["track"])
        f = [float(fr["f"]) for fr in track["frames"]]
        steps = [b - a for a, b in zip(f, f[1:])]
        # 前後のコマの中間と比べるので、動きのコマは等間隔に増えること（plan.retime の並びの丸めの揺れ 1e-13 ほどは許す）
        if steps and (min(steps) <= 0 or max(steps) - min(steps) > 1e-6 * max(1.0, abs(steps[0]))):
            raise ToolError("check.jitter: track の動きのコマ f は、等間隔に増える並びにしてください（前後のコマの中間と比べるため）")
        return [[int(fr["T"]), fr["f"]] for fr in track["frames"]], "track"
    if span is None:
        return None, "scene"
    if (not isinstance(span, list) or len(span) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in span)
            or span[0] > span[1]):
        raise ToolError(f"frames は [最初のコマ, 最後のコマ]（整数、最初 ≤ 最後）にしてください: {span!r}")
    return [[k + 1, f] for k, f in enumerate(range(span[0], span[1] + 1))], "range"


@register("check.jitter", inputs=("blend", "track"), outputs=("report",), cacheable=False,
          capability={**execution.BLENDER, **parameters(check_parameters.JITTER)},
          summary="布などのメッシュ（objects）のちらつきを測る: コマごとに頂点を骨（bone）から見た座標で読み（Blender の中で）、"
                  "前後のコマの中間からのずれ（2 階差分の半分）の平均・99 百分位・最大と、jump_mm（既定 4）を超えた割合、ずれの大きい"
                  "コマと頂点を出す。体の動きそのものは骨から見ると動かないので、布の震えや 1 コマだけの跳びが残る。コマは入力 track "
                  "（小数のコマも）か frames（[最初, 最後]）、無ければシーンの全コマ。toggle で変形を 1 つずつ切って測り直し、どの変形が"
                  "ちらつきを作るかを見分ける。しきい値（max_mean_mm など）を渡したときだけ合否を出す。好みは判定しない。"
                  "Blender は外部の実行ファイルなので再利用しない")
def check_jitter(inputs, parameters, outputs, context):
    from pathlib import Path

    from .. import checks
    from ..blender_adapter import launcher
    from ..blender_adapter.jitter_sample import SPACES, TOGGLE_TYPES
    from ..io import read_json
    from . import number
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _bone_prefix, _timeout
    require(inputs, ("blend",), "check.jitter")
    jitter_parameters = _JITTER_BASE | set(checks.JITTER_THRESHOLDS)
    unknown = set(parameters) - jitter_parameters
    if unknown:
        raise ToolError(f"check.jitter の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(jitter_parameters)}）")
    objects = parameters.get("objects")
    if (not isinstance(objects, list) or not objects or not all(isinstance(o, str) and o for o in objects)
            or len(set(objects)) != len(objects)):
        raise ToolError(f"objects は測るメッシュの名前（空でない・重ならない文字列）の並びにしてください: {objects!r}")
    bone = parameters.get("bone", "Hips")
    if not isinstance(bone, str) or not bone:
        raise ToolError(f"bone は骨の名前（bone_prefix の後ろ）にしてください: {bone!r}")
    armature = parameters.get("armature")
    if armature is not None and (not isinstance(armature, str) or not armature):
        raise ToolError(f"armature はアーマチュアの名前にしてください: {armature!r}")
    toggle = parameters.get("toggle", False)
    if not isinstance(toggle, bool):
        raise ToolError(f"toggle は true か false にしてください: {toggle!r}")
    space = parameters.get("space", "bone")
    if space not in SPACES:
        raise ToolError(f"space は {' か '.join(SPACES)} にしてください（bone: 骨の行列をそのまま逆に。rigid: 回転と位置だけ）: {space!r}")
    kinds = parameters.get("toggle_types", list(TOGGLE_TYPES))
    if not isinstance(kinds, list) or not kinds or not all(isinstance(k, str) and k for k in kinds):
        raise ToolError(f"toggle_types はモディファイアの種類（例 \"CLOTH\"）の並びにしてください: {kinds!r}")
    frames, source = _jitter_frames(inputs, parameters)
    if frames is not None and len(frames) < 3:
        raise ToolError(f"check.jitter には 3 コマ以上が要ります（前後のコマの中間と比べるため）: {len(frames)} コマ")
    thresholds = {key: number(parameters, key, minimum=0) for key in checks.JITTER_THRESHOLDS if parameters.get(key) is not None}
    jump = number(parameters, "jump_mm", 4.0, minimum=0, exclusive=True)
    settings = {"objects": objects, "bone": _bone_prefix(parameters) + bone, "armature": armature, "frames": frames,
                "frames_source": source, "jump_m": jump / 1000, "toggle": toggle, "toggle_types": kinds,
                "top": number(parameters, "top", 8, minimum=1, integer=True), "space": space}
    blender = _blender(parameters, context, "check.jitter")
    addons, extensions = blender_addons(parameters, context)
    step_dir = Path(context.step_dir)
    settings_path, raw_path = step_dir / "jitter_settings.json", step_dir / "jitter_raw.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, JITTER_SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path),
                                                                  "--report", str(raw_path)],
                                  log=step_dir / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = checks.jitter_verdict(read_json(raw_path), thresholds)
    report.update(blend=str(inputs["blend"]), blender_version=record["blender_version"])
    result = _finish(report, outputs, parameters, "ちらつきの検査")
    warnings = report.get("warnings") or []
    if warnings and not parameters.get("report_only"):   # 骨の大きさで長さが変わっているなど、数の読み方に要る注意
        if parameters.get("strict"):
            raise ToolError("ちらつきの検査: " + "; ".join(warnings))
        result.unresolved.extend(f"ちらつきの検査: {w}" for w in warnings)
        result.review = True
    return result


_MOTION_BASE = {"fps", "bend_min_deg", "contact_height", "skate_speed", "floor_tolerance", "frames", "top",
                "strict", "report_only"}


@register("check.motion", inputs=("points",), outputs=("report",),
          capability={**execution.LOCAL, **parameters(check_parameters.MOTION)},
          summary="motion.prepare_keypoints の points（npz）の動きを数で測る: 膝とつま先の食い違い・接地中の足の滑り・"
                  "床へのめり込み・1 コマの移動・骨の長さのぶれ。しきい値（max_swivel_deg など）を渡したときだけ合否を出す。好みは判定しない")
def check_motion(inputs, parameters, outputs, context):
    require(inputs, ("points",), "check.motion")
    import numpy as np

    from .. import checks
    from . import number
    motion_parameters = _MOTION_BASE | set(checks.MOTION_THRESHOLDS)
    unknown = set(parameters) - motion_parameters
    if unknown:
        raise ToolError(f"check.motion の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(motion_parameters)}）")
    try:
        with np.load(inputs["points"], allow_pickle=False) as data:
            points = data["points"]
            stance = data["stance"] if "stance" in data.files else None
    except (OSError, KeyError, ValueError) as error:
        raise ToolError(f"points の npz を読めません（points が要ります）: {error}") from error
    frames = parameters.get("frames")
    if frames is not None:
        if not (isinstance(frames, list) and len(frames) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in frames)):
            raise ToolError(f"frames は [開始, 終了) の整数 2 つにしてください: {frames!r}")
        frames = tuple(frames)
    thresholds = {key: number(parameters, key, minimum=0) for key in checks.MOTION_THRESHOLDS if parameters.get(key) is not None}
    report = checks.motion(points, stance, fps=number(parameters, "fps", 30.0, minimum=0, exclusive=True),
                           bend_min_deg=number(parameters, "bend_min_deg", 25.0, minimum=0),
                           contact_height=number(parameters, "contact_height", 0.03, minimum=0, exclusive=True),
                           skate_speed=number(parameters, "skate_speed", 0.2, minimum=0, exclusive=True),
                           floor_tolerance=number(parameters, "floor_tolerance", 0.005, minimum=0),
                           thresholds=thresholds, frames=frames, top=number(parameters, "top", 8, minimum=1, integer=True))
    return _finish(report, outputs, parameters, "動きの検査")


UV_STRETCH_PARAMETERS = {"texture_size", "threshold", "max_over", "max_degenerate", "strict", "report_only"}


@register("check.uv_stretch", inputs=("mesh", "texture"), outputs=("report",),
          capability={**execution.LOCAL, **parameters(check_parameters.UV_STRETCH)},
          summary="uv の伸び（三角形の、テクスチャの画素での周長 / 3D の周長を中央値で割った値）を測る: 百分位・threshold（既定 8）を"
                  "超える三角形の数・3D で潰れた三角形の数・三角形の uv の幅（画素）。テクスチャの大きさは入力 texture の画像か、"
                  "パラメーター texture_size（[幅, 高さ] か 1 つの数）。しきい値（max_over・max_degenerate）を渡したときだけ合否を出す")
def check_uv_stretch(inputs, parameters, outputs, context):
    from .. import checks
    from ..mesh import Mesh
    from . import number
    require(inputs, ("mesh",), "check.uv_stretch")
    unknown = set(parameters) - UV_STRETCH_PARAMETERS
    if unknown:
        raise ToolError(f"check.uv_stretch の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(UV_STRETCH_PARAMETERS)}）")
    size = parameters.get("texture_size")
    if inputs.get("texture") is not None:
        if size is not None:
            raise ToolError("texture と texture_size は一緒に使えません（大きさはどちらか 1 つで決める）")
        from PIL import Image
        with Image.open(inputs["texture"]) as image:
            width, height = image.size
    elif size is None:
        raise ToolError("check.uv_stretch には、テクスチャの大きさ（入力 texture か、パラメーター texture_size）が要ります")
    else:
        values = size if isinstance(size, list) else [size, size]
        if (len(values) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values)):
            raise ToolError(f"texture_size は [幅, 高さ] か 1 つの正の整数にしてください: {size!r}")
        width, height = values
    threshold = number(parameters, "threshold", 8.0, minimum=0, exclusive=True)
    thresholds = {key: number(parameters, key, minimum=0) for key in checks.UV_STRETCH_THRESHOLDS if parameters.get(key) is not None}
    report = checks.uv_stretch(Mesh.load(inputs["mesh"]), width, height, threshold, thresholds)
    return _finish(report, outputs, parameters, "uv の伸びの検査")


_FRAMES_BASE = {"left_dir", "right_dir", "range", "top", "amplify", "view_frame", "strict", "report_only", "zone"}


def frame_zone(value):
    """check.frames の zone（数える範囲の内・外を分けて数える）を確かめる。"""
    import math
    if not isinstance(value, dict):
        raise ToolError(f"zone は {{\"boxes\": [[x0, y0, x1, y1], …], \"threshold\": 数, \"metres_per_pixel\": 数}} にしてください: {value!r}")
    unknown = set(value) - {"boxes", "threshold", "metres_per_pixel"}
    if unknown:
        raise ToolError(f"zone の知らないキー: {sorted(unknown)}（使えるのは boxes・threshold・metres_per_pixel）")
    boxes = value.get("boxes")
    if not isinstance(boxes, list) or not boxes:
        raise ToolError(f"zone.boxes は数える範囲の枠 [x0, y0, x1, y1]（画素。右と下は含まない）の並びにしてください: {boxes!r}")
    for k, box in enumerate(boxes):
        if (not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, int) and not isinstance(v, bool) for v in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            raise ToolError(f"zone.boxes[{k}] は [x0, y0, x1, y1]（整数、x0 < x1、y0 < y1）にしてください: {box!r}")
    checked = {"boxes": boxes, "threshold": 0}
    for key, required_positive in (("threshold", False), ("metres_per_pixel", True)):
        if value.get(key) is None:
            continue
        v = value[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or (required_positive and v == 0):
            raise ToolError(f"zone.{key} は {'正' if required_positive else '0 以上'}の数にしてください: {v!r}")
        checked[key] = v
    return checked


def frame_sides(inputs, parameters, recipe_dir):
    """左右のコマの並び: 入力 left / right（描いたコマの一覧）か、パラメーター left_dir / right_dir（コマのフォルダ）。range で T を絞る。"""
    from pathlib import Path

    from .. import checks
    from ..io import resolve_path
    sides, sources = {}, {}
    for side in ("left", "right"):
        given, folder = inputs.get(side), parameters.get(f"{side}_dir")
        if (given is None) == (folder is None):
            raise ToolError(f"{side} は、入力 {side}（描いたコマの一覧 model3d-frames/0.1）か、パラメーター {side}_dir（コマのフォルダ）の"
                            "どちらか 1 つにしてください")
        source = Path(given) if given is not None else resolve_path(recipe_dir, folder)
        if folder is not None and not source.is_dir():
            raise ToolError(f"{side}_dir のフォルダがありません: {source}")
        sides[side], sources[side] = checks.frame_files(source), str(source)
    span = parameters.get("range")
    if span is not None:
        if (not isinstance(span, list) or len(span) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in span)
                or span[0] > span[1]):
            raise ToolError(f"range は [最初の T, 最後の T]（1 以上の整数、最初 ≤ 最後）にしてください: {span!r}")
        sides = {side: {T: path for T, path in files.items() if span[0] <= T <= span[1]} for side, files in sides.items()}
    if not sides["left"]:
        raise ToolError(f"左にコマがありません（f<T>.png）: {sources['left']}")
    return sides, sources


@register("check.frames", inputs=("left", "right"), outputs=("report", "view"), cacheable=False,
          capability={**execution.LOCAL, **parameters(check_parameters.FRAMES)},
          summary="2 つのコマの並び（描いたコマの一覧か、コマのフォルダ）を、同じ T どうしで画素で比べる: 同じコマの数・違う画素の数・"
                  "いちばん大きい値の差・色の差の平均・透けの違い・差の大きさごとの画素の数・違いの大きいコマ。片方にしか無いコマと大きさの"
                  "違うコマも並べる。view で [左 | 右 | 差 × amplify] の PNG。zone（数える範囲の枠と差のしきい）で、変わった画素を"
                  "範囲の内と外に分けて数える（外が 0 でなければはみ出し。枠は mm でも）。しきい値（コマごとの max_differing_pixels・"
                  "max_channel_diff・max_mean_abs・max_outside_pixels）を渡したときだけ合否を出す。コマは隠れた入力なので再利用しない")
def check_frames(inputs, parameters, outputs, context):
    from .. import checks
    from . import number
    frames_parameters = _FRAMES_BASE | set(checks.FRAME_THRESHOLDS)
    unknown = set(parameters) - frames_parameters
    if unknown:
        raise ToolError(f"check.frames の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(frames_parameters)}）")
    sides, sources = frame_sides(inputs, parameters, context.recipe_dir)
    thresholds = {key: number(parameters, key, minimum=0) for key in checks.FRAME_THRESHOLDS if parameters.get(key) is not None}
    top = number(parameters, "top", 5, minimum=1, integer=True)
    amplify = number(parameters, "amplify", 8, minimum=0, exclusive=True)
    zone = frame_zone(parameters["zone"]) if parameters.get("zone") is not None else None
    if "max_outside_pixels" in thresholds and zone is None:
        raise ToolError("max_outside_pixels（数える範囲の外の数の上限）は zone と一緒に使ってください")
    report = checks.compare_frames(sides["left"], sides["right"], thresholds, top, zone=zone)
    report.update(left=sources["left"], right=sources["right"])
    if "view" in outputs:
        T = parameters.get("view_frame")
        if T is None:
            T = report["worst_frames"][0]["T"] if report["worst_frames"] else None
        if T is None or T not in sides["left"] or T not in sides["right"]:
            raise ToolError(f"view に並べるコマがありません（view_frame {T!r} が左右の両方に無い）")
        report["view"] = {"T": T, **checks.frame_view(sides["left"][T], sides["right"][T], outputs["view"], amplify)}
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    summary = {k: v for k, v in report.items() if k != "rows"}
    return _finish(summary, {k: v for k, v in outputs.items() if k != "report"}, parameters, "コマの比べ")


DRAWN_MARK_PARAMETERS = {"window", "reference_rule", "mark_rule", "close", "close_halo", "search_margin", "change_threshold", "allowed_margin",
                         "metres_per_pixel", "max_centre_shift_px", "max_top_shift_px", "max_outside_pixels", "strict", "report_only"}


def drawn_mark_settings(parameters):
    """check.drawn_mark のパラメーターを確かめて、color_marks.mark_shift の設定にする。"""
    import math

    from .. import color_marks
    from . import number
    unknown = set(parameters) - DRAWN_MARK_PARAMETERS
    if unknown:
        raise ToolError(f"check.drawn_mark の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(DRAWN_MARK_PARAMETERS)}）")

    def rule(value, where):
        if not isinstance(value, dict) or value.get("red_minus_green_above") is None:
            raise ToolError(f"{where} は印の色の決まり {{\"red_minus_green_above\": 数, \"red_above\": 数, \"green_below\": 数}} にしてください"
                            f"（既定は無い）: {value!r}")
        unknown_keys = set(value) - set(color_marks.RULE_KEYS)
        if unknown_keys:
            raise ToolError(f"{where} の知らないキー: {sorted(unknown_keys)}")
        for key, v in value.items():
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
                raise ToolError(f"{where}.{key} は有限の数にしてください: {v!r}")
        return value

    def margins(value, where):
        if (not isinstance(value, list) or len(value) != 4
                or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value)):
            raise ToolError(f"{where} は、もとの印の枠から広げる [左, 上, 右, 下]（0 以上の整数の画素）にしてください: {value!r}")
        return value

    window = parameters.get("window")
    if (not isinstance(window, list) or len(window) != 4 or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in window)
            or window[0] >= window[2] or window[1] >= window[3]):
        raise ToolError(f"window はもとの印を探す範囲 [x0, y0, x1, y1]（0 以上の整数の画素、x0 < x1、y0 < y1）にしてください: {window!r}")
    reference_rule = rule(parameters.get("reference_rule"), "reference_rule")
    settings = {"window": window, "reference_rule": reference_rule,
                "mark_rule": rule(parameters["mark_rule"], "mark_rule") if parameters.get("mark_rule") is not None else reference_rule,
                "close": number(parameters, "close", 5, minimum=1, integer=True),
                "search_margin": margins(parameters.get("search_margin", [0, 0, 0, 0]), "search_margin"),
                "change_threshold": number(parameters, "change_threshold", 0, minimum=0)}
    if "close_halo" in parameters:
        if not isinstance(parameters["close_halo"], bool):
            raise ToolError(f"close_halo は true か false にしてください: {parameters['close_halo']!r}")
        settings["close_halo"] = parameters["close_halo"]
    if parameters.get("allowed_margin") is not None:
        settings["allowed_margin"] = margins(parameters["allowed_margin"], "allowed_margin")
    if parameters.get("metres_per_pixel") is not None:
        settings["metres_per_pixel"] = number(parameters, "metres_per_pixel", minimum=0, exclusive=True)
    if parameters.get("max_outside_pixels") is not None and "allowed_margin" not in settings:
        raise ToolError("max_outside_pixels（許す枠の外で変わった画素の上限）は allowed_margin と一緒に使ってください")
    return settings


@register("check.drawn_mark", inputs=("reference", "image"), outputs=("report",),
          capability={**execution.LOCAL, **parameters(check_parameters.DRAWN_MARK)},
          summary="描いた印（口など）のずれを、目で読まずに色で測る（Blender なし）: もとの絵の window の中の印の色（reference_rule）の"
                  "いちばん大きいかたまりと、描いた絵のそのまわり（もとの印の枠を search_margin 広げた枠。端を含む）の印の色（mark_rule）の"
                  "かたまりの、左右の端・中心・真ん中の"
                  "列の上の縁を比べ、中心の横のずれ・上の縁の縦のずれ・幅の比を出す（metres_per_pixel があれば mm も）。2 枚の差が"
                  "change_threshold より大きい画素の数と枠、allowed_margin の外で変わった画素の数（0 のはず）。しきい値（max_centre_shift_px・"
                  "max_top_shift_px・max_outside_pixels）を渡したときだけ合否を出す。好みは判定しない")
def check_drawn_mark(inputs, parameters, outputs, context):
    import numpy as np
    from PIL import Image

    from .. import color_marks
    from . import number
    require(inputs, ("reference", "image"), "check.drawn_mark")
    settings = drawn_mark_settings(parameters)
    pictures = {}
    for side in ("reference", "image"):
        with Image.open(inputs[side]) as picture:
            pictures[side] = np.asarray(picture.convert("RGB"), dtype=np.float64)
    if pictures["reference"].shape != pictures["image"].shape:
        raise ToolError(f"reference と image の大きさが違います: {pictures['reference'].shape[1::-1]} と {pictures['image'].shape[1::-1]}")
    height, width = pictures["reference"].shape[:2]
    if settings["window"][2] > width or settings["window"][3] > height:
        raise ToolError(f"window {settings['window']} が、絵（{width}×{height}）の外にはみ出しています")
    try:
        report = color_marks.mark_shift(pictures["reference"], pictures["image"], settings)
    except ValueError as error:
        raise ToolError(str(error)) from error
    report = {"check": "drawn_mark", "status": "done", "reference": str(inputs["reference"]), "image": str(inputs["image"]), **report,
              "settings": settings}
    thresholds = {key: number(parameters, key, minimum=0) for key in ("max_centre_shift_px", "max_top_shift_px", "max_outside_pixels")
                  if parameters.get(key) is not None}
    if not thresholds:
        report.update({"pass": None, "reason": "しきい値が無いので測っただけ（report_only で測るだけにできる）", "failures": []})
    else:
        failures = []
        if report["drawn"] is None:
            failures.append("描いた絵に、印の色のかたまりがありません")
        else:
            if "max_centre_shift_px" in thresholds and abs(report["centre_dx_px"]) > thresholds["max_centre_shift_px"]:
                failures.append(f"中心の横のずれ {report['centre_dx_px']:g} 画素が {thresholds['max_centre_shift_px']:g} を超えます")
            if "max_top_shift_px" in thresholds and abs(report["top_dy_px"]) > thresholds["max_top_shift_px"]:
                failures.append(f"上の縁の縦のずれ {report['top_dy_px']:g} 画素が {thresholds['max_top_shift_px']:g} を超えます")
        if "max_outside_pixels" in thresholds and report["changed_outside"] > thresholds["max_outside_pixels"]:
            failures.append(f"許す枠の外で変わった画素が {report['changed_outside']}（上限 {thresholds['max_outside_pixels']:g}）")
        report.update({"pass": not failures, "failures": failures})
    return _finish(report, outputs, parameters, "描いた印の検査")


BLEND_MATCH_PARAMETERS = {"frames", "pose_frames", "evaluate", "attributes", "samples", "objects", "armature", "tolerance",
                          "mute_pose_constraints", "evaluated_distances", "blender", "timeout", "strict", "report_only"}
SNAPSHOT_SCRIPT = __import__("pathlib").Path(__file__).resolve().parents[1] / "blender_adapter" / "snapshot_blend.py"


def _int_list(value, key):
    if not isinstance(value, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        raise ToolError(f"{key} はコマの番号（整数）の並びにしてください: {value!r}")
    return value


@register("check.blend_match", inputs=("left", "right"), outputs=("report",), cacheable=False,
          capability={**execution.BLENDER, **parameters(check_parameters.BLEND_MATCH)},
          summary="2 つの .blend を比べる: 物体の有無・シーン・メッシュごとの頂点（物体の中の座標）・面のつなぎ・uv・属性・置き場所、"
                  "骨の名前・静止・姿勢（pose_frames。all は全部のコマ）、evaluate なら frames の変形した世界の形（sha256 と等間隔の頂点）。"
                  "mute_pose_constraints で左右を指定して骨の拘束を外し、evaluated_distances で全頂点の距離を測れる。"
                  "Blender で中身を書き出し、numpy で比べる。全部が同じかを exact に、違いの大きさを max_* に出す。tolerance（coordinate・"
                  "matrix・value）を渡せばその中かで、渡さなければ全部が同じかで合否を出す。Blender は外部の実行ファイルなので再利用しない")
def check_blend_match(inputs, parameters, outputs, context):
    from pathlib import Path

    from .. import blend_snapshot
    from ..blender_adapter import launcher
    from . import number
    from .motion_ops import _blender, _timeout
    require(inputs, ("left", "right"), "check.blend_match")
    unknown = set(parameters) - BLEND_MATCH_PARAMETERS
    if unknown:
        raise ToolError(f"check.blend_match の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(BLEND_MATCH_PARAMETERS)}）")
    frames = _int_list(parameters.get("frames", []), "frames")
    pose_frames = parameters.get("pose_frames")
    if pose_frames is not None and pose_frames != "all":
        pose_frames = _int_list(pose_frames, "pose_frames")
    evaluate = parameters.get("evaluate", False)
    if not isinstance(evaluate, bool):
        raise ToolError(f"evaluate は true か false にしてください: {evaluate!r}")
    if evaluate and not frames:
        raise ToolError("evaluate には、変形した形を測るコマ frames が要ります")
    muted = parameters.get("mute_pose_constraints", [])
    if (not isinstance(muted, list) or any(side not in ("left", "right") for side in muted)
            or len(muted) != len(set(muted))):
        raise ToolError("mute_pose_constraints は left、right の重複しない並びにしてください")
    distances = parameters.get("evaluated_distances", False)
    if not isinstance(distances, bool):
        raise ToolError("evaluated_distances は true か false にしてください")
    if (muted or distances) and not evaluate:
        raise ToolError("mute_pose_constraints と evaluated_distances を使うには evaluate: true が要ります")
    attributes = parameters.get("attributes", "all")
    if attributes != "all" and (not isinstance(attributes, list) or not all(isinstance(a, str) for a in attributes)):
        raise ToolError(f"attributes は属性の名前の並びか \"all\" にしてください: {attributes!r}")
    objects = parameters.get("objects")
    if objects is not None and (not isinstance(objects, list) or not all(isinstance(o, str) for o in objects)):
        raise ToolError(f"objects はメッシュの名前の並びにしてください: {objects!r}")
    armature = parameters.get("armature")
    if armature is not None and (not isinstance(armature, str) or not armature):
        raise ToolError(f"armature はアーマチュアの名前にしてください: {armature!r}")
    tolerance = blend_snapshot.check_tolerance(parameters.get("tolerance"))
    samples = number(parameters, "samples", 512, minimum=1, integer=True)
    blender = _blender(parameters, context, "check.blend_match")
    settings = {"frames": frames, "pose_frames": pose_frames, "evaluate": evaluate, "attributes": attributes, "samples": samples,
                "objects": objects, "armature": armature}
    if muted:
        settings["mute_pose_constraints"] = muted
    if distances:
        settings["evaluated_distances"] = True
    settings_path = Path(context.step_dir) / "snapshot_settings.json"
    atomic_json(settings_path, settings)
    snapshots, records = {}, {}
    for side in ("left", "right"):
        npz, meta = blend_snapshot.snapshot_paths(context.step_dir, side)
        args = ["--blend", inputs[side], "--out", str(npz), "--meta", str(meta), "--settings", str(settings_path)]
        if side in muted:
            args.append("--mute-pose-constraints")
        records[side] = launcher.run_blender(blender, SNAPSHOT_SCRIPT, None,
                                             args,
                                             log=Path(context.step_dir) / f"blender_{side}.log", timeout=_timeout(parameters))
        snapshots[side] = blend_snapshot.load(npz, meta)
    report = blend_snapshot.compare(snapshots["left"], snapshots["right"], tolerance, requested=objects,
                                    requested_attributes=attributes if isinstance(attributes, list) else None)
    report.update(left=str(inputs["left"]), right=str(inputs["right"]), frames=frames, settings=settings,
                  blender_version=records["left"]["blender_version"])
    if muted:
        report["muted_pose_constraint_count"] = {side: snapshots[side][0]["muted_pose_constraint_count"] for side in muted}
    summary = {k: v for k, v in report.items() if k not in ("objects", "evaluated_meshes", "pose_frames")}
    summary["objects"] = len(report["objects"])
    summary["evaluated_meshes"] = len(report["evaluated_meshes"])
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    return _finish(summary, {k: v for k, v in outputs.items() if k != "report"}, parameters, ".blend の比べ")


COLORS_PARAMETERS = {"left", "right", "spots", "crop", "ffmpeg", "timeout"}
COLOR_ITEM_KEYS = {"path", "video", "at", "name", "spots", "crop"}


def _color_box(value, where):
    if (not isinstance(value, list) or len(value) != 4
            or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value)):
        raise ToolError(f"check.colors の {where} は [x0, y0, x1, y1]（0 以上の整数の画素）にしてください: {value!r}")
    return value


def _color_spots(value, where):
    if not isinstance(value, list):
        raise ToolError(f"check.colors の {where} は決めた所の並び [{{\"name\", \"x\", \"y\", \"r\"}}, …] にしてください: {value!r}")
    out, names = [], set()
    for k, s in enumerate(value):
        if not isinstance(s, dict) or set(s) != {"name", "x", "y", "r"}:
            raise ToolError(f"check.colors の {where}[{k}] は {{\"name\", \"x\", \"y\", \"r\"}} にしてください: {s!r}")
        if not isinstance(s["name"], str) or not s["name"] or s["name"] in names:
            raise ToolError(f"check.colors の {where}[{k}].name は、空でない・重ならない名前にしてください: {s['name']!r}")
        if not all(isinstance(s[key], int) and not isinstance(s[key], bool) and s[key] >= 0 for key in ("x", "y", "r")):
            raise ToolError(f"check.colors の {where}[{k}] の x・y・r は 0 以上の整数（画素）にしてください: {s!r}")
        names.add(s["name"])
        out.append(dict(s))
    return out


def _color_items(value, side, parameters, recipe_dir):
    """left / right の絵の並び: 文字列（絵のパス）か {path | video と at, name, spots, crop}。"""
    from pathlib import Path

    from ..io import resolve_path
    if value is None:
        return []
    if not isinstance(value, list):
        raise ToolError(f"check.colors の {side} は絵の並びにしてください: {value!r}")
    shared = _color_spots(parameters.get("spots", []), "spots")
    box = _color_box(parameters["crop"], "crop") if parameters.get("crop") is not None else None
    items, names = [], set()
    for k, raw in enumerate(value):
        where = f"{side}[{k}]"
        item = {"path": raw} if isinstance(raw, str) else raw
        if not isinstance(item, dict) or set(item) - COLOR_ITEM_KEYS:
            raise ToolError(f"check.colors の {where} は絵のパスか {{path か video と at, name, spots, crop}} にしてください: {raw!r}")
        if ("path" in item) == ("video" in item):
            raise ToolError(f"check.colors の {where} は path（絵）か video（動画）と at（秒）のどちらか 1 つにしてください: {raw!r}")
        if "video" in item:
            at = item.get("at")
            if isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at) or not at >= 0:
                raise ToolError(f"check.colors の {where}.at は動画の時刻（0 以上の秒）にしてください: {at!r}")
            source = resolve_path(recipe_dir, item["video"])
            name = item.get("name") or f"{Path(source).name}@{float(at):g}s"
        else:
            if "at" in item:
                raise ToolError(f"check.colors の {where}.at は video といっしょに書いてください")
            source = resolve_path(recipe_dir, item["path"])
            name = item.get("name") or Path(source).name
        if not Path(source).is_file():
            raise ToolError(f"check.colors の {where} のファイルがありません: {source}")
        if not isinstance(name, str) or not name or name in names:
            raise ToolError(f"check.colors の {where} の名前が空か、ほかと重なります: {name!r}（name で分けてください）")
        names.add(name)
        spots = shared + _color_spots(item.get("spots", []), f"{where}.spots")
        if len({s["name"] for s in spots}) != len(spots):
            raise ToolError(f"check.colors の {where}.spots の名前が spots と重なります")
        items.append({"name": name, "source": str(source), "video": "video" in item, "at": float(item["at"]) if "video" in item else None,
                      "spots": spots, "crop": _color_box(item["crop"], f"{where}.crop") if item.get("crop") is not None else box})
    return items


@register("check.colors", outputs=("report",), cacheable=False,
          capability={**execution.COLORS, **parameters(check_parameters.COLORS)},
          summary="色の数を、絵の組で比べる: 参考の絵（left）とこちらの絵（right。どちらも絵のパスか、動画 video と時刻 at 秒のコマ）の、"
                  "明るさ（0.2126 R + 0.7152 G + 0.0722 B。表示の値）の平均・5 %・50 %・95 %、R・G・B の平均、緑÷赤・青÷赤、彩度の平均"
                  "（OpenCV の 8 ビットの HSV の S と同じ計算）、決めた所（spots。中心と半径の正方形）の色の平均・いちばん大きい値・白飛びの"
                  "割合を測り、組ごとの平均と、その差（こちら − 参考）を出す。時刻の違う止め絵の組（参考の動画と、こちらの見本）を同じ物差しで"
                  "見るため。合否は出さない（数だけ）。並べて見るのは mv sheet --with。絵と動画は隠れた入力なので再利用しない")
def check_colors(inputs, parameters, outputs, context):
    from .. import color_stats
    from . import number
    unknown = set(parameters) - COLORS_PARAMETERS
    if unknown:
        raise ToolError(f"check.colors の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(COLORS_PARAMETERS)}）")
    sides = {side: _color_items(parameters.get(side), side, parameters, context.recipe_dir) for side in ("left", "right")}
    if not sides["left"] and not sides["right"]:
        raise ToolError("check.colors には left（参考の絵）か right（こちらの絵）が要ります")
    frames = {}
    videos = sorted({item["source"] for items in sides.values() for item in items if item["video"]})
    if videos:
        from ..video_frames import decode, video_info
        from .assemble_ops import find_ffmpeg
        ffmpeg = find_ffmpeg(parameters, context)
        timeout = number(parameters, "timeout", 600, minimum=0, exclusive=True)
        for video in videos:
            width, height, matrix, in_range = video_info(ffmpeg, video)
            times, end = color_stats.video_frame_times(ffmpeg, video, timeout)
            wanted = {item["at"]: color_stats.frame_at(times, end, item["at"]) for items in sides.values() for item in items
                      if item["video"] and item["source"] == video}
            late = sorted(at for at, index in wanted.items() if index is None)
            if late:
                raise ToolError(f"check.colors: 動画 {video} の時刻 {late} 秒は、動画の終わり（{float(end):.3f} 秒）より後ろです")
            try:
                got = decode(ffmpeg, video, sorted(set(wanted.values())), (width, height), timeout=timeout, matrix=matrix,
                             in_range=in_range)
            except ToolError as error:
                raise ToolError(f"check.colors: 動画 {video} の時刻 {sorted(wanted)} 秒のコマを取り出せません（動画より後ろの時刻か、"
                                f"読めない動画）: {error}") from error
            for at, index in wanted.items():
                if index not in got:
                    raise ToolError(f"check.colors: 動画 {video} の {at:g} 秒（コマ {index}）を取り出せません（動画より後ろ）")
                frames[(video, at)] = (got[index], index, float(times[index]))
    report = {"schema_version": "model3d-color-stats/0.1", "left": [], "right": []}
    for side, items in sides.items():
        for item in items:
            if item["video"]:
                rgb, index, shown = frames[(item["source"], item["at"])]
                row = color_stats.measure(rgb, item)
                row.update(video=item["source"], at=item["at"], index=index, frame_time=shown)
            else:
                row = color_stats.measure(color_stats.load(item["source"]), item)
                row["path"] = item["source"]
            report[side].append(row)
    report["average"] = {side: color_stats.average(report[side]) for side in ("left", "right")}
    report["difference"] = color_stats.compare(report["average"]["left"], report["average"]["right"])
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    summary = {"kind": "color_stats", "left": len(report["left"]), "right": len(report["right"]),
               "average": report["average"], "difference": report["difference"]}
    return StepResult(observations=[summary])
