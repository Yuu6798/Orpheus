"""タイムラインの打点。時刻・座標は描画の前に解決し、既存の impact だけを呼ぶ。"""
import math

from ..dance.beats import resolve_time
from ..io import PipelineError
from .timeline import frame_count, frame_time

DURATIONS = {"ring": 0.5, "burst": 1.48, "glint": 0.7, "shake": 0.5}


def first_frame(at, start, fps):
    """開始前のコマは選ばない。部分描画も描画時と同じ浮動小数の順序で照合する。"""
    i = max(0, math.floor((at - start) * fps))
    return i + 1 if frame_time(i, fps, start) < at else i


def normalize(cues, grid, output, seconds):
    fps = output["fps"]
    count = frame_count(seconds, fps)
    result = []
    for i, raw in enumerate(cues):
        where = f"fx timeline: cues[{i}]"
        kind = raw["kind"]
        try:
            at = resolve_time(raw["at"], grid, where + ".at", fps)
            duration = float(raw.get("duration_s", DURATIONS[kind]))
        except (ValueError, OverflowError) as error:
            raise PipelineError(f"{where} の時刻・長さを確認してください") from error
        if not 0 <= at < seconds or not math.isfinite(duration) or duration <= 0:
            raise PipelineError(f"{where} の at は映像の中、duration_s は正の有限の秒にしてください")
        frame = first_frame(at, 0.0, fps)
        if frame >= count or frame_time(frame, fps) >= at + duration:
            raise PipelineError(f"{where} を描けるコマがありません。at または duration_s を確認してください")
        cue = {"kind": kind, "at": at, "duration_s": duration}
        if kind != "shake":
            x, y = raw["pos"]
            w, h = (output["width"], output["height"]) if raw.get("units") == "px" else (1, 1)
            if not (0 <= x <= w and 0 <= y <= h):
                raise PipelineError(f"{where}.pos は出力の範囲内にしてください（0..{w}, 0..{h}）")
            cue["pos"] = [x / w, y / h]
        cue["options"] = {k: raw[k] for k in ("color", "amt", "seed", "n", "amp", "hz", "punch") if k in raw}
        for key in ("seed", "n"):
            if key in cue["options"]:
                cue["options"][key] = int(cue["options"][key])
        result.append(cue)
    return result


def events(cues, start, count, fps):
    """指定秒と、指定秒以降の最初のコマ（描画区間の先頭が 0）を区別して残す。"""
    result = []
    for cue in cues:
        if cue["at"] < start:
            continue
        index = first_frame(cue["at"], start, fps)
        t = frame_time(index, fps, start)
        if index < count and t < cue["at"] + cue["duration_s"]:
            result.append({"kind": cue["kind"], "at": cue["at"], "frame": index, "time_s": t})
    return result


def apply(image, active, t):
    from . import impact

    h, w = image.shape[:2]
    for cue in active:
        at, kind, duration, options = cue["at"], cue["kind"], cue["duration_s"], cue["options"]
        if kind == "shake":
            image = impact.shake(image, t, at, duration=duration, **options)
            continue
        x, y = cue["pos"]
        pos = (x * w, y * h)
        k = w / 1920.0
        if kind == "ring":
            image = impact.ring(image, t, at, pos, k=k, duration=duration, **options)
        elif kind == "glint":
            image = impact.glint(image, *pos, t, at, k=k, duration=duration, **options)
        elif kind == "burst":
            scale = duration / DURATIONS["burst"]
            image = impact.burst(image, t, at, pos, k=k, life=(0.4 * scale, 1.4 * scale), delay=0.08 * scale, **options)
    return image
