"""動画の切り替わりの候補を出す。自動で意図したカットとは見なさない。

- difference（既定）: 隣接コマの RGB 平均絶対差が threshold 以上の所。
- context: 前後の文脈との比・重なりの線形混合らしさ・平らな画をはさむ切り替え（cut_context.py）。
"""
import math
from pathlib import Path

import numpy as np

from .. import media
from ..io import PipelineError, atomic_json, read_json, same_file, sha256
from . import cut_context, video

SCHEMA = "inspect-cuts/0.1"
TRUTH_SCHEMA = "inspect-cuts-truth/0.1"
DEFAULT_THRESHOLD = 0.16
METHODS = ("difference", "context")
MAX_FADE_S = 2.0


def _shots(boundaries, frames, fps, times=None):
    starts = [0, *boundaries, frames]
    result = []
    for a, b in zip(starts, starts[1:]):
        center = (a + b) // 2
        result.append({"start_frame": a, "end_frame": b, "center_frame": center, "start_s": video.seconds(a, fps, times),
                       "end_s": video.seconds(b, fps, times), "center_s": video.seconds(center, fps, times)})
    return result


def _clock(path, variable):
    """(コマ数, fps, 時刻の列か None)。時刻の不均一な動画は variable のときだけ受け、fps は平均にする。"""
    if variable:
        constant, times = video.frame_times(path)
        if not constant:
            return len(times) - 1, (len(times) - 1) / times[-1], times
    return *media.constant_frame_rate(path), None


def _spaced(found, min_frames, count):
    """直前の境界・先頭・末尾から min_frames より近い候補を除く（近いものどうしは差の大きい方を残す）。"""
    kept = []
    for item in found:
        if item["frame"] < min_frames or count - item["frame"] < min_frames:
            continue
        if kept and item["frame"] - kept[-1]["frame"] < min_frames:
            if item["difference"] > kept[-1]["difference"]:
                kept[-1] = item
            continue
        kept.append(item)
    return kept


def detect(path, threshold=None, min_frames=1, *, info=None, method="difference", max_fade_s=None, variable=False):
    """新しいショットの最初のコマを境界とする。秒は先頭の映像コマから数える。"""
    path = Path(path)
    if not path.is_file() or video.is_image(path):
        raise PipelineError(f"カット抽出には動画ファイルを指定してください: {path}")
    if method not in METHODS:
        raise PipelineError(f"--method は {' か '.join(METHODS)} にしてください: {method!r}")
    if method == "context" and threshold is not None:
        raise PipelineError("--threshold は --method difference の値です（context では使いません）")
    if method == "difference" and max_fade_s is not None:
        raise PipelineError("--max-fade は --method context の値です")
    max_fade_s = MAX_FADE_S if max_fade_s is None else max_fade_s
    if isinstance(max_fade_s, bool) or not math.isfinite(max_fade_s) or not 0 < max_fade_s <= 10:
        raise PipelineError("--max-fade は 0 より大きく 10 以下の秒にしてください")
    threshold = DEFAULT_THRESHOLD if threshold is None else threshold
    if isinstance(threshold, bool) or not 0 < threshold <= 1:
        raise PipelineError("--threshold は 0 より大きく 1 以下の値にしてください")
    if isinstance(min_frames, bool) or not isinstance(min_frames, int) or min_frames < 1:
        raise PipelineError("--min-frames は 1 以上の整数にしてください")
    info = info or video.describe(path)
    count, fps, times = _clock(path, variable)
    size = video.even_size(info["width"], info["height"], 192)
    prev = None
    seen = last = 0
    cuts, thumbs = [], []
    for i, rgb in video.frames(path, size, info, strict=True):
        if method == "context":
            thumbs.append(cut_context.thumbnail(rgb))
            seen += 1
            continue
        current = rgb.astype(np.int16)
        if prev is not None and i - last >= min_frames and count - i >= min_frames:
            difference = float(np.abs(current - prev).mean() / 255)
            if difference >= threshold:
                cuts.append({"frame": i, "time_s": video.seconds(i, fps, times), "difference": difference})
                last = i
        prev = current
        seen += 1
    if count != seen:
        raise PipelineError(f"映像の時刻と復号コマ数が合いません（{count} と {seen}）。一定 fps に変換してください")
    # method.size は差分検出用の縮小寸法。背景に使うのは回転後の元寸法と表示時刻から求めた fps。
    source = {"name": path.name, "sha256": sha256(path), "frames": count, "fps": fps,
              "width": info["width"], "height": info["height"],
              **{key: info.get(key) for key in ("pix_fmt", "range", "matrix", "primaries", "transfer")},
              **({"variable_rate": True} if times else {})}
    if method == "context":
        cuts = [{"frame": c["frame"], "time_s": video.seconds(c["frame"], fps, times), **{k: v for k, v in c.items() if k != "frame"}}
                for c in _spaced(cut_context.find(thumbs, fps, max_fade_s), min_frames, count)]
        how = {"metric": "context", "size": [thumbs[0].shape[1], thumbs[0].shape[0]], "min_frames": min_frames, "max_fade_s": max_fade_s}
    else:
        how = {"metric": "rgb_mean_absolute_difference", "threshold": threshold, "size": list(size), "min_frames": min_frames}
    return {"schema_version": SCHEMA, "video": source, "method": how,
            "cuts": cuts, "shots": _shots([c["frame"] for c in cuts], count, fps, times)}


def load(report, path, *, digest=None, frames=None):
    """別の動画・異なる時刻・壊れた区間を検品にもシートにも混ぜない。"""
    raw = read_json(report, finite_floats=True)
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA or not isinstance(raw.get("video"), dict):
        raise PipelineError(f"--cuts は mv inspect cuts で作った {SCHEMA} にしてください")
    source = raw["video"]
    if source.get("sha256") != (digest or sha256(path)):
        raise PipelineError("--cuts の動画の SHA-256 が入力と違います")
    count, fps, times = _clock(path, source.get("variable_rate") is True)
    if ((frames is not None and count != frames) or source.get("frames") != count or source.get("fps") != fps
            or not isinstance(raw.get("cuts"), list)):
        raise PipelineError("--cuts のコマ数・fps・カット配列を確認してください")
    boundaries = []
    for cut in raw["cuts"]:
        if (not isinstance(cut, dict) or type(cut.get("frame")) is not int
                or not (boundaries[-1] if boundaries else 0) < cut["frame"] < count
                or cut.get("time_s") != video.seconds(cut["frame"], fps, times)):
            raise PipelineError("--cuts の境界コマと秒が不正です")
        boundaries.append(cut["frame"])
    shots = _shots(boundaries, count, fps, times)
    if raw.get("shots") != shots:
        raise PipelineError("--cuts のショットの範囲・中央が境界に対応しません")
    return {**raw, "shots": shots}


def summary(result, out):
    """単体で検出した場合と一覧と一緒に保存した場合で、同じ素材情報を返す。"""
    return {"json": str(out), "cuts": len(result["cuts"]), "shots": len(result["shots"]), **result["video"]}


def score(result, truth_path, tolerance=0):
    """正解（人の編集票か合成の正解）と照らす。候補 1 つは境界 1 つにだけ当て、種類ごとの当たり・見落としと、余った候補を数える。

    正解: {"schema_version": "inspect-cuts-truth/0.1", "boundaries": [{"frame", "frames"?: [開始, 終了), "kind"?}]}。frames は数えてよいコマ
    （重なりのある切り替えは重なっている間）。無ければ frame だけ。tolerance はどの境界も前後に広げるコマ数。"""
    raw = read_json(truth_path, finite_floats=True)
    if not isinstance(raw, dict) or raw.get("schema_version") != TRUTH_SCHEMA or not isinstance(raw.get("boundaries"), list):
        raise PipelineError(f"--truth は {TRUTH_SCHEMA} の JSON にしてください: {truth_path}")
    if isinstance(tolerance, bool) or not isinstance(tolerance, int) or tolerance < 0:
        raise PipelineError("--tolerance は 0 以上のコマ数にしてください")
    count = (raw.get("video") or {}).get("frames")
    if count is not None and count != result["video"]["frames"]:
        raise PipelineError(f"--truth のコマ数 {count} が動画の {result['video']['frames']} と違います")
    left, missed, kinds = list(result["cuts"]), [], {}
    for item in sorted(raw["boundaries"], key=lambda b: b.get("frame", 0) if isinstance(b, dict) else 0):
        window = item.get("frames") if isinstance(item, dict) else None
        if not isinstance(item, dict) or type(item.get("frame")) is not int or (window is not None and (
                not isinstance(window, list) or len(window) != 2 or not all(type(v) is int for v in window) or window[0] >= window[1])):
            raise PipelineError(f"--truth の境界は frame（整数）と、書くなら frames（[開始, 終了)）にしてください: {item!r}")
        first, last = window or (item["frame"], item["frame"] + 1)
        near = [c for c in left if first - tolerance <= c["frame"] < last + tolerance]
        row = kinds.setdefault(str(item.get("kind", "cut")), {"boundaries": 0, "found": 0})
        row["boundaries"] += 1
        if near:
            left.remove(min(near, key=lambda c: abs(c["frame"] - item["frame"])))
            row["found"] += 1
        else:
            missed.append({"frame": item["frame"], "kind": item.get("kind", "cut")})
    total, found = sum(r["boundaries"] for r in kinds.values()), sum(r["found"] for r in kinds.values())
    return {"truth": str(truth_path), "tolerance_frames": tolerance, "boundaries": total, "found": found,
            "recall": round(found / total, 4) if total else None, "by_kind": kinds, "missed": missed,
            "extra": [{k: c[k] for k in ("frame", "kind") if k in c} for c in left],
            "note": "照らした正解の範囲だけの数で、ほかの動画での精度ではない"}


def run(path, out=None, truth=None, tolerance=0, **options):
    if out is not None and (Path(out).suffix.lower() != ".json" or same_file(path) == same_file(out)
                            or truth is not None and same_file(truth) == same_file(out)):
        raise PipelineError("--out は入力と別の .json にしてください")
    result = detect(path, **options)
    scored = score(result, truth, tolerance) if truth is not None else None
    if out is None:
        return {**result, "score": scored} if scored else result
    atomic_json(out, result)
    return {**summary(result, out), **({"score": scored} if scored else {})}
