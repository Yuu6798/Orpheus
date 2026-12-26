"""Colab での SAM 3D Body の抽出の、手前の動画の検査（motion.preflight_s3d）と、受け取った点の検査（motion.check_s3d）。"""
from pathlib import Path

from ..io import ToolError, atomic_json, read_json, sha256
from . import StepResult, execution, number, register, require
from .parameter_schema import parameters as schema

_COMMON = {"count": {"type": "integer", "minimum": 1, "default": 12, "description": "確認の絵に並べるコマの数（両端を含む等間隔）。"},
           "ffmpeg": {"type": "string"}, "timeout": {"type": "number", "exclusiveMinimum": 0, "default": 600}}
PREFLIGHT = {**_COMMON, "box_mode": {"enum": ["plain_background", "full_image"], "default": "plain_background", "description": "ノートブックの box_mode。"}}
CHECK = {**_COMMON, "max_step": {"type": "number", "exclusiveMinimum": 0, "default": 0.5, "description": "腰の真ん中が 1 コマで動いてよい距離（m）。"},
         "max_reprojection_px": {"type": "number", "exclusiveMinimum": 0, "description": "3D の点を投影した位置と 2D の点の差の中央値の上限。省くと測るだけ。"}}


def _settings(operation, given, allowed):
    unknown = set(given) - set(allowed)
    if unknown:
        raise ToolError(f"{operation} の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    return number(given, "count", 12, minimum=1, integer=True), float(number(given, "timeout", 600, minimum=0, exclusive=True))


def _picks(frames, count):
    import numpy as np

    return sorted({round(float(v)) for v in np.linspace(0, frames - 1, min(count, frames))})


def _colour_frames(ffmpeg, video, picks, timeout):
    from ..video_frames import decode, video_info
    width, height, matrix, in_range = video_info(ffmpeg, video)
    return decode(ffmpeg, video, picks, (width, height), timeout, matrix, in_range)


def _shown(numbers, limit=10):
    return f"{numbers[:limit]}{' ほか' if len(numbers) > limit else ''}（{len(numbers)} コマ）"


@register("motion.preflight_s3d", inputs=("video",), outputs=("report", "sheet"), cacheable=False, capability={**execution.VIDEO, **schema(PREFLIGHT)},
          summary="motion.extract_s3d_colab のノートブックへ渡す前に、手元で動画を検査する: 最後まで復号できるか、フレームレートが固定か、途中の切り替わり、"
                  "背景の動き、ノートブックと同じ取り方の人物の枠（取れないコマ・前景が 2 つに分かれるコマ・画面の端で切れるコマ）。枠は等間隔の count コマ（既定 12）だけを調べる。sheet に枠を重ねた絵")
def preflight_s3d(inputs, parameters, outputs, context):
    from .. import s3d_intake as s3d
    from .assemble_ops import find_ffmpeg
    operation = "motion.preflight_s3d"
    require(inputs, ("video",), operation)
    count, timeout = _settings(operation, parameters, PREFLIGHT)
    mode = parameters.get("box_mode", "plain_background")
    if mode not in PREFLIGHT["box_mode"]["enum"]:
        raise ToolError(f"{operation} の box_mode は {PREFLIGHT['box_mode']['enum']} のどれかにしてください: {mode!r}")
    ffmpeg, video = find_ffmpeg(parameters, context), inputs["video"]
    gray, times = s3d.scan(ffmpeg, video, timeout=timeout)
    clock, picks = s3d.timing(times), _picks(len(times), count)
    cuts, border = s3d.cuts(gray), s3d.border_shift(gray, picks)
    frames = _colour_frames(ffmpeg, video, picks, timeout)
    size = next(iter(frames.values())).shape[1::-1]
    rows = [{"frame": index, **s3d.examine(frames[index])} for index in picks] if mode == "plain_background" else []
    unresolved, part = [], f"（調べたのは等間隔の {len(rows)} コマだけ。全 {len(times)} コマ）" if len(rows) < len(times) else ""
    if not clock["constant"]:
        unresolved.append(f"フレームレートが固定ではありません（間隔 {clock['gap_range']} 秒）。固定にそろえてから渡す")
    if cuts:
        unresolved.append(f"場面の切り替わりがありそうなコマ: {_shown(cuts)}。区間ごとに分ける")
    if border > 12:
        unresolved.append(f"画面のふちの明るさが {border:.0f}/255 変わります。カメラか背景が動いている")
    lost, split, cut_off = ([row["frame"] for row in rows if row["box"] is None], [row["frame"] for row in rows if row["second_share"] >= .25],
                            [row["frame"] for row in rows if row["touches"]])
    if lost:
        unresolved.append(f"背景から人物の枠を取れないコマ: {_shown(lost)}{part}。ノートブックは画面全体を枠にする")
    if split:
        unresolved.append(f"前景が大きく 2 つに分かれるコマ: {_shown(split)}{part}。人が 2 人いるか、道具・影が入っている")
    if cut_off:
        unresolved.append(f"前景が画面の端に触れるコマ: {_shown(cut_off)}{part}。体が切れているか、背景が無地でない")
    report = {"check": "s3d_preflight", "video_sha256": sha256(video), "size": list(size), **clock, "cuts": cuts, "border_shift": border, "box_mode": mode,
              "box_frames": {"checked": len(rows), "total": len(times)}, "sampled": rows, "unresolved": unresolved}
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    if "sheet" in outputs:
        s3d.draw(frames, {row["frame"]: row["box"] for row in rows}).save(outputs["sheet"])
    return StepResult(observations=[{"kind": "s3d_preflight", **{k: report[k] for k in ("frames", "fps", "constant", "border_shift")}, "cuts": len(cuts),
                                     "box_frames_checked": len(rows), "no_box": len(lost), "split": len(split), "touches_edge": len(cut_off)}], unresolved=unresolved, review=bool(unresolved))


@register("motion.check_s3d", outputs=("report", "sheet"), cacheable=False, capability={**execution.VIDEO, **schema(CHECK)},
          summary="Colab の SAM 3D Body で作った keypoints.npz を受け取ったときの検査: 形・コマ・時刻、source（source.json）と video を渡せば元の動画との対応、"
                  "無効なコマ・画面全体の枠・腰の跳び・左右の入れ替わり・枠の外の点・体の大きさの揺れ。sheet に、点を動画へ重ねた絵（video が要る）")
def check_s3d(inputs, parameters, outputs, context):
    from .. import s3d_intake as s3d
    operation = "motion.check_s3d"
    unknown = set(inputs) - {"keypoints", "source", "video"}
    if unknown:
        raise ToolError(f"{operation} の知らない入力: {sorted(unknown)}（使えるのは keypoints・source・video）")
    require(inputs, ("keypoints",), operation)
    count, timeout = _settings(operation, parameters, CHECK)
    max_step = float(number(parameters, "max_step", .5, minimum=0, exclusive=True))
    limit = parameters.get("max_reprojection_px")
    limit = None if limit is None else float(number(parameters, "max_reprojection_px", 0, minimum=0, exclusive=True))
    if "sheet" in outputs and "video" not in inputs:
        raise ToolError(f"{operation} の sheet には、入力 video が要ります")
    arrays = s3d.load(inputs["keypoints"])
    problems, frames = s3d.structure(arrays)
    broken = bool(problems)
    if "source" in inputs:
        problems += s3d.provenance(read_json(inputs["source"]), sha256(inputs["video"]) if "video" in inputs else None, Path(inputs["keypoints"]).parent.name,
                                   None if broken else arrays)
    measured, unresolved = {}, []
    if not broken:
        measured = s3d.measure(arrays, max_step)
        for key, text in (("root_jumps", f"腰が 1 コマで {max_step} m を超えて動くコマ"), ("left_right_swaps", "左右が入れ替わったように見えるコマ"),
                          ("outside_box_frames", "点の 1 割を超えて枠の外に出るコマ")):
            if measured.get(key):
                unresolved.append(f"{text}: {_shown(measured[key])}")
        if measured["invalid_frames"]:
            unresolved.append(f"無効と記録されたコマ: {measured['invalid_frames']} コマ")
        if measured["full_image_box_frames"]:
            unresolved.append(f"画面全体を枠にしたコマ: {measured['full_image_box_frames']} / {frames} コマ")
        low, high = measured["body_scale_range"]
        if low < .8 or high > 1.25:
            unresolved.append(f"体の大きさが中央値の {low:.2f}〜{high:.2f} 倍に揺れます")
        gap = measured.get("reprojection_px")
        if limit is not None and gap and gap["median"] > limit:
            unresolved.append(f"3D の点を投影した位置が 2D の点と {gap['median']:.0f} 画素ずれます（中央値。上限 {limit:g}）")
    if "video" in inputs and not broken:
        from .assemble_ops import find_ffmpeg
        ffmpeg = find_ffmpeg(parameters, context)
        clock = s3d.timing(s3d.scan(ffmpeg, inputs["video"], timeout=timeout)[1])
        if clock["frames"] != frames or abs(clock["fps"] - float(arrays["fps"])) > .01 * clock["fps"]:
            problems.append(f"動画（{clock['frames']} コマ・{clock['fps']} fps）と点（{frames} コマ・{float(arrays['fps']):g} fps）が合いません")
        elif "sheet" in outputs:
            if "pred_keypoints_2d" not in arrays:
                raise ToolError(f"{operation} の sheet には、npz の pred_keypoints_2d が要ります")
            picks = _picks(frames, count)
            s3d.draw(_colour_frames(ffmpeg, inputs["video"], picks, timeout), dict(enumerate(arrays["bbox"])) if "bbox" in arrays else {},
                     arrays["pred_keypoints_2d"]).save(outputs["sheet"])
    report = {"check": "s3d_keypoints", "pass": not problems, "problems": problems, "keypoints_sha256": sha256(inputs["keypoints"]), "arrays": sorted(arrays),
              "measured": measured, "unresolved": unresolved}
    if "report" in outputs:
        atomic_json(outputs["report"], report)
    if problems:
        raise ToolError(f"{operation}: 点を受け取れません: " + " / ".join(problems))
    return StepResult(observations=[{"kind": "s3d_keypoints", "pass": True, "frames": frames, "fps": float(arrays["fps"]), "findings": len(unresolved)}],
                      unresolved=unresolved, review=True)
