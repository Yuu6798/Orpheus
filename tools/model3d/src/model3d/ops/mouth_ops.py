"""歌の発音の時刻から作った口形の重みを、3D のキャラの口の動きにする工程（docs/model3d/expression.md の「歌に合わせて口を動かす」）。"""
from pathlib import Path

from ..io import ToolError, atomic_json, read_json
from . import StepResult, execution, number, register, require
from .parameter_schema import (
    EXTENSIONS,
    FLAG,
    INTEGER,
    NAME,
    NAMES,
    NUMBER,
    POSITIVE,
    UNIT,
    nullable,
    obj,
    parameters,
)

SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "lipsync_keys.py"
MOUTHS = "AIUEOM"
SHAPES = obj({mouth: {"type": "object", "additionalProperties": UNIT, "minProperties": 1} for mouth in MOUTHS}, minProperties=1)
PARAMETERS = obj({**EXTENSIONS, "fps": POSITIVE, "start_frame": INTEGER, "offset_seconds": NUMBER, "gain": {**POSITIVE, "maximum": 1, "default": 1},
                  "armature": NAME, "shapes": nullable(SHAPES), "objects": NAMES, "replace": FLAG}, ("fps",))


def mouth_samples(data, where="weights"):
    """mv lipsync の weights.json を確かめて、(fps, 口形ごとの重みの列 (コマ, 6)) を返す。"""
    import numpy as np

    if not isinstance(data, dict) or not isinstance(data.get("frames"), list) or not data["frames"]:
        raise ToolError(f"{where} は mv lipsync の weights.json（{{\"fps\", \"frames\"}}）にしてください")
    fps = number(data, "fps", minimum=0, exclusive=True)
    out = np.zeros((len(data["frames"]), len(MOUTHS)))
    for i, frame in enumerate(data["frames"]):
        if not isinstance(frame, dict) or set(frame) != set(MOUTHS):
            raise ToolError(f"{where} の frames[{i}] は {', '.join(MOUTHS)} の重みにしてください: {frame!r}")
        for j, mouth in enumerate(MOUTHS):
            value = frame[mouth]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:      # NaN も落とす（隣の音と重なると 1 を少し超える）
                raise ToolError(f"{where} の frames[{i}].{mouth} は 0 以上の重みにしてください: {value!r}")
            out[i, j] = value
    return float(fps), out


def resampled(samples, fps, scene_fps, offset=0.0, gain=1.0):
    """シーンのコマごとの重み。offset（秒）だけ後ろへずらす（前のコマは閉じた口）。合計が 1 を超えるコマは割り、gain を母音だけに掛ける。"""
    import numpy as np

    last = (len(samples) - 1) / fps + offset
    if last < 0:
        raise ToolError(f"offset_seconds {offset:g} では、口形がシーンの始まりより前に終わります")
    seconds = np.arange(int(np.floor(last * scene_fps + 1e-9)) + 1) / scene_fps
    source = np.arange(len(samples)) / fps + offset
    out = np.stack([np.interp(seconds, source, column, left=0.0) for column in samples.T], axis=1)
    out[:, :5] *= gain
    return out / np.maximum(out.sum(1, keepdims=True), 1.0)


@register("motion.lipsync", inputs=("blend", "weights"), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(PARAMETERS)},
          summary="mv lipsync の weights.json（歌の発音の時刻から作った口形の重み）を、3D のキャラの口の形状キーの動きにする（Blender の中で）。"
                  "VRM の表情 aa・ih・ou・ee・oh の割り当てを使う。VRM でない物は shapes（口形 → 形状キーと重み）で名指しする。fps はシーンのコマ数/秒で、"
                  ".blend と違えば止める。全部のコマの値を読み直して確かめる。もう動きのある形状キーは replace: true のときだけ置き換える。"
                  "音を聴いて合わせる所は人が確かめるので、いつも要確認。Blender が要り、再利用しない（毎回実行）")
def lipsync(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    from .vrm_ops import VRM_ADDON
    require(inputs, ("blend", "weights"), "motion.lipsync")
    unknown = set(parameters) - set(PARAMETERS["properties"])
    if unknown:
        raise ToolError(f"motion.lipsync の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(PARAMETERS['properties'])}）")
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"motion.lipsync には outputs の {', '.join(missing)} が要ります")
    if "fps" not in parameters:
        raise ToolError("motion.lipsync には fps（シーンの 1 秒あたりのコマ数）が要ります")
    fps, gain = float(number(parameters, "fps", minimum=0, exclusive=True)), float(number(parameters, "gain", 1, minimum=0, exclusive=True))
    if gain > 1:
        raise ToolError(f"motion.lipsync の gain は 0 より大きく 1 以下にしてください: {gain:g}")
    offset, start = float(number(parameters, "offset_seconds", 0)), number(parameters, "start_frame", 1, integer=True)
    source_fps, samples = mouth_samples(read_json(inputs["weights"]))
    values = resampled(samples, source_fps, fps, offset, gain)
    settings = {"values": {mouth: values[:, j].round(6).tolist() for j, mouth in enumerate(MOUTHS)}, "start_frame": start, "fps": fps}
    if "armature" in parameters:
        if not isinstance(parameters["armature"], str) or not parameters["armature"]:
            raise ToolError(f"motion.lipsync の armature は名前にしてください: {parameters['armature']!r}")
        settings["armature"] = parameters["armature"]
    if "replace" in parameters:
        if not isinstance(parameters["replace"], bool):
            raise ToolError(f"motion.lipsync の replace は true か false にしてください: {parameters['replace']!r}")
        settings["replace"] = parameters["replace"]
    shapes = parameters.get("shapes")
    if shapes is not None:
        if not isinstance(shapes, dict) or not shapes or not set(shapes) <= set(MOUTHS):
            raise ToolError(f"motion.lipsync の shapes は {{口形（{', '.join(MOUTHS)}）: {{形状キー: 重み}}}} にしてください: {shapes!r}")
        for mouth, keys in shapes.items():
            if not isinstance(keys, dict) or not keys or not all(isinstance(k, str) and k for k in keys):
                raise ToolError(f"motion.lipsync の shapes.{mouth} は {{形状キー: 重み}} にしてください: {keys!r}")
            for key in keys:
                if not 0 <= number(keys, key) <= 1:
                    raise ToolError(f"motion.lipsync の shapes.{mouth}.{key} は 0〜1 にしてください: {keys[key]!r}")
        settings["shapes"] = shapes
    if "objects" in parameters:
        names = parameters["objects"]
        if shapes is None or not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
            raise ToolError(f"motion.lipsync の objects は、shapes といっしょに、物の名前の並びで渡してください: {names!r}")
        settings["objects"] = names
    blender = _blender(parameters, context, "motion.lipsync")
    addons, extensions = blender_addons(parameters, context, default=(VRM_ADDON,) if shapes is None else ())
    settings_path = Path(context.step_dir) / "lipsync_settings.json"
    atomic_json(settings_path, settings)
    record = launcher.run_blender(blender, SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path), "--out-blend", outputs["blend"],
                                                          "--report", outputs["report"]],
                                  log=Path(context.step_dir) / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    if report["max_error"] > 1e-4:
        raise ToolError(f"形状キーの値が計算と違います（最大 {report['max_error']:g}）。ほかの仕組みが同じ形状キーを動かしていないか確かめてください")
    unresolved = ["口の開き方と時刻が歌に合っているかは、音と一緒に見て確かめてください"]
    if report.get("unbound_expressions"):
        unresolved.append(f"割り当ての無い口の表情: {report['unbound_expressions']}（その母音では口が動きません）")
    begin = report["scene_frames"][0]
    if start != begin:
        unresolved.append(f"歌の 0 秒の口形をコマ {start} に置きましたが、シーンはコマ {begin} から始まります。音をシーンの始めに合わせて書き出すと、"
                          f"口が {abs(start - begin) / fps:.3g} 秒{'遅れ' if start > begin else '早まり'}ます（合わせるなら start_frame を {begin} に）")
    if report["frames"][1] > report["scene_frames"][1]:
        unresolved.append(f"口の動き（{report['frames']}）が、シーンの終わり（{report['scene_frames'][1]}）より長く続きます")
    return StepResult(observations=[{"kind": "lipsync", "exit_code": record["exit_code"], "seconds": record["seconds"], "blender_version": record["blender_version"],
                                     "frames": report["frames"], "keys": len(report["keys"]), "max_error": report["max_error"],
                                     "source_fps": source_fps, "fps": fps}], unresolved=unresolved, review=True)
