"""SDR の画素とタグを BT.709 に揃え、一定 fps の映像だけを作る。clips のステージ内で使う。"""
import json
import math
from pathlib import Path

from .. import media
from ..io import PipelineError, run_captured
from . import probe

SDR = ("bt709", "smpte170m", "bt470bg")
_TAGS = {"matrix": SDR, "primaries": SDR, "transfer": (*SDR, "iec61966-2-1"), "range": ("tv", "pc")}


def _input(info, options):
    """個別に読めたタグを優先。欠けている項目だけ仮定を記録して補う。"""
    if not info["pix_fmt"].startswith("yuv"):
        raise PipelineError("normalize_bt709 は SDR の YUV 動画用です。RGB や HDR は事前に変換してください")
    tags, assumed = {}, {}
    for field, allowed in _TAGS.items():
        value = info[field]
        if value in (None, "unknown", "unspecified"):
            if field == "range":
                value = "pc" if info["pix_fmt"].startswith("yuvj") else "tv"
            else:
                # 行列だけ 601 の生成動画もある。原色まで 601 と推定して色相を動かさない。
                value = options.get("assume") or ("smpte170m" if field == "matrix" else "bt709")
            assumed[field] = value
        if value not in allowed:
            raise PipelineError(f"normalize_bt709: 未対応の {field}={value} です。HDR 等は SDR に変換してください")
        tags[field] = value
    return tags, assumed


def convert(source, target, options, crf, log_path):
    """フレームの PTS を基準に間引き・複製。映像の先頭を 0 とし、速度は変えない。"""
    info = probe.inspect(source, decoded_size=True)["video"]
    tags, assumed = _input(info, options)
    fps = options["fps"]
    width, height = info["width"], info["height"]
    filters = ["setpts=PTS-STARTPTS", f"fps=fps={fps}:round=near"]
    if width % 2 or height % 2:
        filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0")
    filters += [f"colorspace=ispace={tags['matrix']}:iprimaries={tags['primaries']}:itrc={tags['transfer']}:irange={tags['range']}"
                ":all=bt709:range=tv:format=yuv420p",
                "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"]
    cmd = [media.ffmpeg(), "-hide_banner", "-nostdin", "-v", "warning", "-xerror", "-y", "-i", str(source),
           "-map", "0:v:0", "-map_metadata", "-1", "-map_chapters", "-1", "-an", "-vf", ",".join(filters),
           "-c:v", "libx264", "-crf", str(crf), "-preset", "ultrafast" if crf == 0 else "medium",
           "-x264-params", "cpu-independent=1", "-fps_mode", "cfr", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", str(target)]
    result = run_captured(cmd)
    if log_path:
        with Path(log_path).open("a", encoding="utf-8") as log:
            log.write(json.dumps(cmd, ensure_ascii=False) + "\n" + result.stderr + "\n")
    if result.returncode:
        raise PipelineError(f"normalize_bt709 に失敗しました（{source.name}）: {result.stderr[-600:]}")
    return {"input": info, "assumed": assumed, "filters": filters, "fps": fps}


def verify(target, details):
    info = details["input"]
    fps = details["fps"]
    check = probe.check_video(target, width=info["width"] + info["width"] % 2, height=info["height"] + info["height"] % 2,
                              fps=fps, audio=False, bt709=True)
    if not check["pass"] or not check["frames"]:
        raise PipelineError(f"normalize_bt709 の出力を確認できません: {check['failures'] or '映像が空です'}")
    n, rate = media.constant_frame_rate(target)
    if n != check["frames"] or not math.isclose(rate, fps, rel_tol=1e-6):
        raise PipelineError(f"normalize_bt709 のコマ時刻が {fps} fps と合いません（実測 {rate} fps）")
    return {"frames": n, "fps": rate, "video": check["video"]}
