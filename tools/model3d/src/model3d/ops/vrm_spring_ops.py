"""揺れものの設定を、複製した VRM のキャラへ書き残す工程（vrm.write_springs）。動きに焼くのは vrm_ops の vrm.bake_springs。"""
from pathlib import Path

from ..io import ToolError, atomic_json, read_json
from . import StepResult, execution, number, register, require, vrm_parameters
from .blender_ops import blender_addons
from .motion_ops import _blender, _timeout
from .parameter_schema import parameters
from .vrm_ops import VRM_ADDON, _check

SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "vrm_write_springs.py"
PARAMETERS = {"blender", "addons", "blender_extensions", "armature", "timeout", "release_walls", "plane_fallback", "compare", "settle_s",
              "rate", "cuts"}
VRM_TOLERANCE = 1e-4       # 書き出した VRM との比べ（m か、設定の値）
SAME_M = 1e-5              # 近似が無いのに、揺れた骨の位置がこれより違えば止める


def _choice(parameters, key, choices):
    value = parameters.get(key, choices[0])
    if value not in choices:
        raise ToolError(f"vrm.write_springs の {key} は {'・'.join(choices)} のどれかにしてください: {value!r}")
    return value


def _check_vrm(path, expected):
    """書き出した VRM が、書くつもりだった設定と同じか（違えば止める）。→ (最大の差, VRM の検査の不合格)"""
    from .. import vrm, vrm_springs
    from ..blender_adapter.vrm_write_springs import difference
    problems, largest = difference(expected, vrm_springs.read(path))
    if problems or max(largest.values()) > VRM_TOLERANCE:
        raise ToolError(f"書き出した VRM の揺れものの設定が、書いたものと違います: {'; '.join(problems) or largest}")
    failures = vrm.inspect_file(path)["failures"]
    return {key: round(value, 9) for key, value in largest.items()}, [f"VRM の検査: {failure}" for failure in failures]


def _notes(report):
    """近似で残ったずれの、要確認の文。"""
    notes = [f"姿勢で変わる壁 {wall['springs']} を {wall['mode']} の大きさに固定しました（半径の差は最大 {wall['largest_radius_gap_m']} m）"
             for wall in report["approximated_walls"]]
    simulation = report.get("simulation")
    if notes and simulation:
        notes.append(f"揺れた骨の位置の差は最大 {simulation['largest_m']} m（コマ {simulation['at_frame']}、{simulation['at_bone']}）、"
                     f"平均 {simulation['mean_m']} m")
    elif notes:
        notes.append("近似したときの揺れの違いは測っていません（compare: false）")
    return notes


def _arguments(inputs, parameters, outputs, step_dir, armature):
    """パラメーターを確かめ、台本の引数にする。"""
    from ..blender_adapter import vrm_write_springs
    walls = _choice(parameters, "release_walls", ("refuse", "base", "released"))
    fallback = _choice(parameters, "plane_fallback", ("none", "sphere"))
    compare = parameters.get("compare", True)
    if not isinstance(compare, bool):
        raise ToolError(f"vrm.write_springs の compare は true か false にしてください: {compare!r}")
    cuts = parameters.get("cuts", [])
    if not isinstance(cuts, list) or any(type(cut) is not int or cut < 1 for cut in cuts) or len(set(cuts)) != len(cuts):
        raise ToolError(f"cuts は切り替えのコマ（1 以上の整数で、重ならない）の並びにしてください: {cuts!r}")
    try:
        vrm_write_springs.check_writable(read_json(inputs["overrides"]), walls)
    except ValueError as error:
        raise ToolError(f"vrm.write_springs の overrides: {error}") from error
    args = ["--blend", inputs["blend"], "--overrides", inputs["overrides"], "--out-blend", outputs["blend"], "--report", outputs["report"],
            "--release-walls", walls, "--plane-fallback", fallback, "--work", step_dir,
            "--settle", repr(float(number(parameters, "settle_s", 2.0, minimum=0))),
            "--rate", repr(float(number(parameters, "rate", 60.0, minimum=0, exclusive=True)))]
    args += (["--compare"] if compare else []) + (["--cuts", ",".join(map(str, sorted(cuts)))] if cuts else [])
    return args + (["--out-vrm", outputs["vrm"]] if "vrm" in outputs else []) + (["--armature", armature] if armature else [])


@register("vrm.write_springs", inputs=("blend", "overrides"), outputs=("blend", "report", "vrm"), cacheable=False,
          capability={**execution.BLENDER, "aliases": ["揺れものの当たりを VRM に入れる", "仮の壁を VRM へ書き戻す", "spring collider write back"],
                      **parameters(vrm_parameters.WRITE_SPRINGS)},
          summary="vrm.bake_springs の overrides（揺れものの硬さ・重力、足した当たり）を、複製の .blend の VRM の設定へ書き残す（Blender の中で）。"
                  "当たりは球・カプセルと、拡張の平面・内側。開き直して読み比べ、焼いた結果が元の .blend と overrides から焼いたものと同じかを"
                  "全コマで比べる（compare: false で省く）。VRM で表せない姿勢で変わる壁（_release_walls）は止め、release_walls を選んだときだけ"
                  "決まった大きさに近似して、ずれを数字で残し要確認にする。outputs の vrm を挙げると VRM 1.0 を書き出し、中の設定も比べる。"
                  "元のファイルは変えない")
def write_springs(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    operation = "vrm.write_springs"
    require(inputs, ("blend", "overrides"), operation)
    armature = _check(parameters, PARAMETERS, outputs, ("blend", "report"), operation)
    step_dir = Path(context.step_dir)
    args = _arguments(inputs, parameters, outputs, step_dir, armature)
    addons, extensions = blender_addons(parameters, context, default=(VRM_ADDON,))
    record = launcher.run_blender(_blender(parameters, context, operation), SCRIPT, None, args, log=step_dir / "blender.log",
                                  timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    notes, simulation = _notes(report), report.get("simulation")
    if simulation and not report["approximated_walls"] and simulation["largest_m"] > SAME_M:
        raise ToolError(f"書いた複製から焼いた揺れが、元の .blend と overrides から焼いたものと違います: {simulation}")
    if "vrm" in outputs:
        report["vrm_read_back"], failures = _check_vrm(outputs["vrm"], report.pop("expected"))
        notes += failures
        if not report["object_at_origin"]:
            notes.append("アーマチュアの物体に移動か回転が残ったまま VRM を書き出しました（骨の基本の姿勢が、そのぶん動いています）")
        atomic_json(outputs["report"], report)
    observation = {"kind": "vrm_write_springs", "blender_version": record["blender_version"], "seconds": record["seconds"],
                   **{key: report.get(key) for key in ("armature", "colliders", "collider_groups", "extended_colliders", "plane_fallback",
                                                       "approximated_walls", "read_back", "vrm_read_back", "simulation")}}
    return StepResult(observations=[observation], unresolved=notes, review=bool(notes))
