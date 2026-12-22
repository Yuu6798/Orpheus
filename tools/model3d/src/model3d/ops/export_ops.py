"""キャラや物を、ほかのアプリで読める GLB に書き出す工程（docs/model3d/setup.md の「GLB に書き出す」）。"""
from pathlib import Path

from ..io import ToolError, atomic_json, read_json
from . import StepResult, execution, number, register, require
from .parameter_schema import EXTENSIONS, FLAG, INDEX, INTEGER, NAMES, NONNEGATIVE, array, nullable, obj, parameters

SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "glb_export.py"
PARAMETERS = obj({**EXTENSIONS, "armatures": NAMES, "objects": NAMES, "animation": FLAG, "frames": nullable(array(INTEGER, 2)), "morphs": FLAG,
                  "apply_modifiers": FLAG, "jpeg_quality": {**INTEGER, "minimum": 1, "maximum": 100}, "samples": {**INDEX, "default": 3},
                  "tolerance_mm": {**NONNEGATIVE, "default": 1}})


def summary_of(document, blob):
    """GLB の中身の数と、番号・重みの壊れ。"""
    from .. import vrm
    failures = []
    skins, animations = document.get("skins") or [], document.get("animations") or []
    weights = vrm._weight_list(document, blob, failures)
    lengths = []
    for k, animation in enumerate(animations):
        for sampler in animation.get("samplers") or []:
            times, why = vrm._accessor(document, blob, sampler.get("input"), f"animation {k}", failures)
            if why is None and len(times):
                lengths.append(float(times.max()))
    return {"nodes": len(document.get("nodes") or []), "meshes": [m.get("name") for m in document.get("meshes") or []],
            "materials": len(document.get("materials") or []), "images": len(document.get("images") or []),
            "skins": [len(skin.get("joints") or []) for skin in skins], "weights": weights, "morphs": vrm.morph_targets(document),
            "animations": [{"name": a.get("name"), "channels": len(a.get("channels") or [])} for a in animations],
            "seconds": round(max(lengths), 4) if lengths else None}, failures


@register("model.export_glb", inputs=("blend",), outputs=("glb", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(PARAMETERS)},
          summary=".blend のキャラや物を、骨・動き・表情の形ごと GLB（glTF 2.0）に書き出す（Blender の中で）。armatures・objects で選ぶ（省くと全部）。"
                  "動きは 1 コマごとの値にして 1 つにまとめ、frames で範囲を選べる。書いた GLB を空のファイルに読み直し、選んだコマの形を元と比べて、"
                  "tolerance_mm（既定 1）を超えれば要確認にする。移らないもの（Principled でない材質・当てていないモディファイア・5 本目からの骨）も報告する。"
                  "VRM の設定は入らない（vrm.export を使う）。Blender が要り、再利用しない（毎回実行）")
def export_glb(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from ..glb import read_glb
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "model.export_glb")
    unknown = set(parameters) - set(PARAMETERS["properties"])
    if unknown:
        raise ToolError(f"model.export_glb の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(PARAMETERS['properties'])}）")
    missing = [name for name in ("glb", "report") if name not in outputs]
    if missing:
        raise ToolError(f"model.export_glb には outputs の {', '.join(missing)} が要ります")
    if Path(outputs["glb"]).suffix.lower() != ".glb":
        raise ToolError(f"outputs の glb は .glb のファイルにしてください: {Path(outputs['glb']).name}")
    settings = {"samples": number(parameters, "samples", 3, minimum=0, integer=True)}
    for key in ("armatures", "objects"):
        if key in parameters:
            names = parameters[key]
            if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
                raise ToolError(f"model.export_glb の {key} は名前（空でない・重ならない文字列）の並びにしてください: {names!r}")
            settings[key] = names
    for key in ("animation", "morphs", "apply_modifiers"):
        if key in parameters:
            if not isinstance(parameters[key], bool):
                raise ToolError(f"model.export_glb の {key} は true か false にしてください: {parameters[key]!r}")
            settings[key] = parameters[key]
    frames = parameters.get("frames")
    if frames is not None:
        if not isinstance(frames, list) or len(frames) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in frames) or frames[0] > frames[1]:
            raise ToolError(f"model.export_glb の frames は [最初のコマ, 最後のコマ]（整数、最初 ≤ 最後）にしてください: {frames!r}")
        settings["frames"] = frames
    if "jpeg_quality" in parameters:
        settings["jpeg_quality"] = number(parameters, "jpeg_quality", minimum=1, integer=True)
        if settings["jpeg_quality"] > 100:
            raise ToolError(f"model.export_glb の jpeg_quality は 1〜100 にしてください: {settings['jpeg_quality']}")
    tolerance = float(number(parameters, "tolerance_mm", 1, minimum=0))
    blender = _blender(parameters, context, "model.export_glb")
    addons, extensions = blender_addons(parameters, context)
    settings_path = Path(context.step_dir) / "glb_settings.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path), "--out-glb", outputs["glb"],
                                                          "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    contents, failures = summary_of(*read_glb(Path(outputs["glb"]).read_bytes()))
    if failures:
        raise ToolError(f"書き出した GLB が壊れています: {failures[:5]}")
    report.update({"contents": contents, "bytes": Path(outputs["glb"]).stat().st_size, "tolerance_mm": tolerance})
    atomic_json(outputs["report"], report)
    unresolved = []
    rows = (report.get("round_trip") or {}).get("meshes") or []
    gone = [row["mesh"] for row in rows if row.get("missing")]
    worst = max((value for row in rows for value in row.get("max_mm") or []), default=None)
    if gone:
        unresolved.append(f"読み直した GLB に無いメッシュ: {gone}")
    if worst is not None and worst > tolerance:
        unresolved.append(f"読み直した形が元と最大 {worst:g} mm 違います（許容 {tolerance:g} mm）")
    if report.get("materials_not_carried"):
        unresolved.append(f"Principled BSDF でない材質は見た目が移りません: {report['materials_not_carried']}")
    if report.get("modifiers_not_applied"):
        unresolved.append(f"骨のほかのモディファイアは当てていません: {report['modifiers_not_applied']}")
    return StepResult(observations=[{"kind": "glb_export", "exit_code": record["exit_code"], "seconds": record["seconds"], "bytes": report["bytes"],
                                     "blender_version": record["blender_version"], "meshes": len(report["meshes"]), "joints": contents["skins"],
                                     "animations": len(contents["animations"]), "animation_seconds": contents["seconds"],
                                     "round_trip_max_mm": worst, "over_four_bones": sum(report.get("over_four_bones", {}).values())}],
                      unresolved=unresolved, review=bool(unresolved))
