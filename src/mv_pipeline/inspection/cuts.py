"""隣接コマの RGB 平均絶対差からハードカットの候補を出す。自動で意図したカットとは見なさない。"""
from pathlib import Path

import numpy as np

from .. import media
from ..io import PipelineError, atomic_json, read_json, same_file, sha256
from . import video

SCHEMA = "inspect-cuts/0.1"
DEFAULT_THRESHOLD = 0.16


def _shots(boundaries, frames, fps):
    starts = [0, *boundaries, frames]
    result = []
    for a, b in zip(starts, starts[1:]):
        center = (a + b) // 2
        result.append({"start_frame": a, "end_frame": b, "center_frame": center,
                       "start_s": a / fps, "end_s": b / fps, "center_s": center / fps})
    return result


def detect(path, threshold=DEFAULT_THRESHOLD, min_frames=1, *, info=None):
    """新しいショットの最初のコマを境界とする。秒は先頭の映像コマから数える。"""
    path = Path(path)
    if not path.is_file() or video.is_image(path):
        raise PipelineError(f"カット抽出には動画ファイルを指定してください: {path}")
    if isinstance(threshold, bool) or not 0 < threshold <= 1:
        raise PipelineError("--threshold は 0 より大きく 1 以下の値にしてください")
    if isinstance(min_frames, bool) or not isinstance(min_frames, int) or min_frames < 1:
        raise PipelineError("--min-frames は 1 以上の整数にしてください")
    info = info or video.describe(path)
    count, fps = media.constant_frame_rate(path)
    size = video.even_size(info["width"], info["height"], 192)
    prev = None
    seen = last = 0
    cuts = []
    for i, rgb in video.frames(path, size, info, strict=True):
        current = rgb.astype(np.int16)
        if prev is not None and i - last >= min_frames and count - i >= min_frames:
            difference = float(np.abs(current - prev).mean() / 255)
            if difference >= threshold:
                cuts.append({"frame": i, "time_s": i / fps, "difference": difference})
                last = i
        prev = current
        seen += 1
    if count != seen:
        raise PipelineError(f"映像の時刻と復号コマ数が合いません（{count} と {seen}）。一定 fps に変換してください")
    # method.size は差分検出用の縮小寸法。背景に使うのは回転後の元寸法と表示時刻から求めた fps。
    source = {"name": path.name, "sha256": sha256(path), "frames": count, "fps": fps,
              "width": info["width"], "height": info["height"],
              **{key: info.get(key) for key in ("pix_fmt", "range", "matrix", "primaries", "transfer")}}
    return {"schema_version": SCHEMA, "video": source,
            "method": {"metric": "rgb_mean_absolute_difference", "threshold": threshold,
                       "size": list(size), "min_frames": min_frames},
            "cuts": cuts, "shots": _shots([c["frame"] for c in cuts], count, fps)}


def load(report, path, *, digest=None, frames=None):
    """別の動画・異なる時刻・壊れた区間を検品にもシートにも混ぜない。"""
    raw = read_json(report, finite_floats=True)
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA or not isinstance(raw.get("video"), dict):
        raise PipelineError(f"--cuts は mv inspect cuts で作った {SCHEMA} にしてください")
    source = raw["video"]
    if source.get("sha256") != (digest or sha256(path)):
        raise PipelineError("--cuts の動画の SHA-256 が入力と違います")
    count, fps = media.constant_frame_rate(path)
    if ((frames is not None and count != frames) or source.get("frames") != count or source.get("fps") != fps
            or not isinstance(raw.get("cuts"), list)):
        raise PipelineError("--cuts のコマ数・fps・カット配列を確認してください")
    boundaries = []
    for cut in raw["cuts"]:
        if (not isinstance(cut, dict) or type(cut.get("frame")) is not int
                or not (boundaries[-1] if boundaries else 0) < cut["frame"] < count
                or cut.get("time_s") != cut["frame"] / fps):
            raise PipelineError("--cuts の境界コマと秒が不正です")
        boundaries.append(cut["frame"])
    shots = _shots(boundaries, count, fps)
    if raw.get("shots") != shots:
        raise PipelineError("--cuts のショットの範囲・中央が境界に対応しません")
    return {**raw, "shots": shots}


def summary(result, out):
    """単体で検出した場合と一覧と一緒に保存した場合で、同じ素材情報を返す。"""
    return {"json": str(out), "cuts": len(result["cuts"]), "shots": len(result["shots"]), **result["video"]}


def run(path, out=None, **options):
    if out is not None and (Path(out).suffix.lower() != ".json" or same_file(path) == same_file(out)):
        raise PipelineError("--out は入力と別の .json にしてください")
    result = detect(path, **options)
    if out is None:
        return result
    atomic_json(out, result)
    return summary(result, out)
