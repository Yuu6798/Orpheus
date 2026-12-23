"""Audio records are reusable without loading librosa during story edits."""

import math
from fractions import Fraction

from ..audio import features, grid
from ..format_id import format_name
from ..fx.draft_input import _audio
from ..io import sha256
from ..validate import require
from .common import intact, integer, load, seal, write_new

SCHEMA = "story-music/0.1"


def clock(samples, rate, fps):
    """Quantize once. A signed residual is exact even when a frame spans fractional samples."""
    require(integer(fps, "fps", 1) <= 120, "fps は120以下にしてください")
    integer(samples, "samples", 1)
    integer(rate, "rate", 1)
    frames = round(Fraction(samples * fps, rate))
    require(frames, "映像の1コマに満たない音源です")
    return {
        "samples": samples,
        "rate": rate,
        "fps": fps,
        "frames": frames,
        "tail_error_samples": str(Fraction(frames * rate, fps) - samples),
    }


def beat_frame(t, fps):
    """Nearest frame to a JSON second, with the same decimal ties-to-even rule as FX."""
    value = t * fps
    # Only near a tie can parsing and multiplying a float change the rounded result.
    if abs(value % 1 - 0.5) <= 2 * math.ulp(value):
        return round(Fraction(str(t)) * fps)
    return round(value)


def beat_frames(times, timing, *, marker=beat_frame):
    """Nearest on-frame markers. Events use their containing frame instead."""
    rounded = (marker(t, timing["fps"]) for t in times)
    return sorted({frame for frame in rounded if frame < timing["frames"]})


def _beats(record, h, length):
    require(
        record.get("schema_version") == grid.SCHEMA
        and isinstance(record.get("audio"), dict)
        and record["audio"].get("sha256") == h,
        "mv audio grid の形式か音源のSHA-256が異なります",
    )
    beats = record.get("beats_s")
    require(
        isinstance(beats, list)
        and len(beats) >= 2
        and all(type(t) in (int, float) and 0 <= t < length for t in beats)
        and all(a < b for a, b in zip(beats, beats[1:])),
        "拍は音源内の昇順で指定してください",
    )
    down = record.get("downbeats")
    positions = set(beats)
    require(
        isinstance(down, list) and all(type(t) in (int, float) and t in positions for t in down)
        and all(a < b for a, b in zip(down, down[1:])),
        "小節頭の記録を確認してください。拍時刻を重複なく昇順で指定します",
    )
    return beats, down


def analyze(audio, out, fps=30, grid_path=None, bpm_min=60, bpm_max=180, *, structure=False):
    samples, rate, channels = _audio(audio)
    timing = clock(samples, rate, fps)
    require(rate >= 8000, "解析には8kHz以上のPCM WAVを指定してください")
    h = sha256(audio)
    mono, original_rate, original_channels = grid.load_mono(audio)
    require((len(mono), original_rate, original_channels) == (samples, rate, channels), "PCM WAVの尺が一致しません")
    require(10 <= bpm_min < bpm_max <= 600, "BPMの探索範囲は10以上600以下にしてください")
    record = None
    if grid_path:
        record = load(grid_path)
    elif samples / rate >= 5 * 60 / bpm_min and mono.any():
        record = grid.estimate(audio, bpm_min=bpm_min, bpm_max=bpm_max, fair_refine=True)
    beats, down = _beats(record, h, samples / rate) if record is not None else ([], [])
    high = min(10500, rate / 2)
    values = features.measure(mono, rate, fps, high_hz=(min(4000, high * 0.75), high))
    extra = {}
    if structure:
        from .structure import measure

        extra["structure"] = measure(mono, rate, fps, timing["frames"])
    require(timing["frames"] == values["frames"] and h == sha256(audio), "解析中に音源か尺が変わりました")
    data = seal(
        {
            "schema": SCHEMA,
            "audio_sha256": h,
            **timing,
            "channels": channels,
            "beat_source": "grid" if grid_path else ("estimated" if record else "unavailable"),
            "grid": record,
            "beat_frames": beat_frames(beats, timing),
            "downbeat_frames": beat_frames(down, timing),
            "onset": values["onset"],
            "rms": values["rms"],
            "high_band_hz": [min(4000, high * 0.75), high],
            **extra,
        }
    )
    validate(data)
    write_new(out, data, compact=structure)
    return {
        "analysis": str(out),
        "digest": data["digest"],
        "clock": timing,
        "beat_source": data["beat_source"],
        "bpm": record.get("bpm") if record else None,
        "beats": len(beats),
        "downbeats": len(down),
        **(
            {"sections": len(extra["structure"]["sections"]), "transitions": len(extra["structure"]["transitions"])}
            if structure
            else {}
        ),
    }


def validate(analysis):
    require(format_name(analysis) == SCHEMA and intact(analysis), "楽曲解析の形式・指紋が異なります")
    expected = clock(analysis.get("samples"), analysis.get("rate"), analysis.get("fps"))
    require(all(analysis.get(k) == v for k, v in expected.items()), "解析の時刻と原音の尺が一致しません")
    n = expected["frames"]
    for key in ("onset", "rms"):
        arr = analysis.get(key)
        require(
            isinstance(arr, list) and len(arr) == n and all(type(x) in (float, int) and 0 <= x <= 2 for x in arr),
            f"{key} の音楽特徴が不正です",
        )
    for key in ("beat_frames", "downbeat_frames"):
        arr = analysis.get(key)
        require(
            isinstance(arr, list) and all(type(x) is int and 0 <= x < n for x in arr) and arr == sorted(set(arr)),
            f"{key} が不正です",
        )
    require(set(analysis["downbeat_frames"]) <= set(analysis["beat_frames"]), "小節頭が拍に含まれていません")
    if "structure" in analysis:
        from .structure import validate as validate_structure

        validate_structure(analysis["structure"], analysis)
