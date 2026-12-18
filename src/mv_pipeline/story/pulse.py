"""Optional, separate beat proposals. Story planning never replaces an input grid in place."""

import re
from fractions import Fraction

from ..audio import grid
from ..io import sha256
from ..validate import require
from . import music, pulse_wire
from .common import intact, integer, seal

METHOD = "story-pulse/1"


def _original(d):
    music.validate(d)
    require("structure" in d, "構造を含む解析を指定してください")
    require(d.get("beat_source") in ("estimated", "unavailable"), "指定済みの拍は置き換えません")
    require(
        isinstance(d.get("audio_sha256"), str) and re.fullmatch(r"[a-f0-9]{64}", d["audio_sha256"]),
        "音源の指紋が不正です",
    )
    integer(d.get("channels"), "channels", 1)
    if d["beat_source"] == "unavailable":
        require(d.get("grid") is None and not d["beat_frames"] and not d["downbeat_frames"], "元の拍が不明です")
        return
    h = d["audio_sha256"]
    raw = d.get("grid")
    require(isinstance(raw, dict) and raw.get("estimated") is True, "推定済みのグリッドが必要です")
    beats, down = music._beats(raw, h, d["samples"] / d["rate"])
    require(
        _frames(beats, d) == d["beat_frames"] and _frames(down, d) == d["downbeat_frames"],
        "元の拍グリッドと解析が異なります",
    )


def _make(analysis, beats, phase, size, source, evidence):
    require(len(beats) >= 2 and 0 <= phase < min(size, len(beats)), "拍情報が不足しています")
    length = analysis["samples"] / analysis["rate"]
    period = (beats[-1] - beats[0]) / (len(beats) - 1)
    require(period > 0, "拍の周期が不正です")
    data = seal(
        {
            "schema_version": grid.SCHEMA,
            "estimated": True,
            "audio": {
                "sha256": analysis["audio_sha256"],
                "sample_rate": analysis["rate"],
                "channels": analysis["channels"],
                "duration_s": length,
            },
            "bpm": 60 / period,
            "period_s": period,
            "phase_s": beats[0],
            "beats_per_bar": size,
            "downbeat_phase": phase,
            "beats_s": beats,
            "downbeats": beats[phase::size],
            "fit": {
                "mode": METHOD,
                "intervals": "variable",
                "source": source,
                "analysis": analysis["digest"],
                "evidence": evidence,
            },
        }
    )
    music._beats(data, analysis["audio_sha256"], length)
    return data


def _frames(times, d):
    return sorted({round(t * d["fps"]) for t in times if round(t * d["fps"]) < d["frames"]})


def _bar_mark(times, seconds, size):
    """One known bar start may label an existing pulse. Never shift or insert a beat."""
    position = min(range(len(times)), key=lambda i: abs(times[i] - seconds))
    offset = times[position] - seconds
    adjacent = [abs(times[i] - times[position]) for i in (position - 1, position + 1) if 0 <= i < len(times)]
    if not adjacent or abs(offset) > min(0.080, 0.20 * min(adjacent)) + 1e-9:
        return None
    return position % size, {"downbeat_s": seconds, "beat_index": position, "offset_s": offset}


def local(analysis, audio, *, beats_per_bar=None, bpm_hint=None, downbeat_s=None):
    """Read the original PCM only on request. Insufficient evidence means abstention."""
    from .beat_path import track

    _original(analysis)
    h = analysis["audio_sha256"]
    require(sha256(audio) == h, "元の楽曲と一致しません")
    size = 4 if beats_per_bar is None else integer(beats_per_bar, "beats_per_bar", 2)
    require(size <= 12, "小節の拍数は2〜12です")
    require(
        bpm_hint is None or (type(bpm_hint) in (int, float) and 50 <= bpm_hint <= 220), "bpm_hint は50〜220です"
    )
    require(
        downbeat_s is None
        or (type(downbeat_s) in (int, float) and 0 <= downbeat_s < analysis["samples"] / analysis["rate"]),
        "downbeat_s は楽曲内の秒位置です",
    )
    if analysis["beat_source"] == "unavailable":
        return None
    raw = analysis["grid"]
    beats = raw["beats_s"]
    period = raw.get("period_s")
    bpm = raw.get("bpm")
    require(
        type(period) in (int, float)
        and type(bpm) in (int, float)
        and 0 < period <= 6
        and 10 <= bpm <= 600
        and abs(period * bpm - 60) < 1e-6
        and raw.get("phase_s") == beats[0]
        and all(abs(a + period - b) < 1e-6 for a, b in zip(beats, beats[1:])),
        "一定間隔の元グリッドが必要です",
    )
    if not 55 <= bpm <= 190 or len(beats) < 8 or analysis["rate"] < 8000:
        return None
    mono, rate, channels = grid.load_mono(audio)
    require(
        (len(mono), rate, channels) == (analysis["samples"], analysis["rate"], analysis["channels"])
        and sha256(audio) == h,
        "再読込した原音・尺を確認してください",
    )

    # The hint filters already assessed hypotheses, never inserts a beat or changes audio speed.
    def compatible(choices):
        return [row for row in choices if abs(row[3] / bpm_hint - 1) <= 0.1]

    found = track(mono, analysis, size, selector=compatible if bpm_hint is not None else None)
    if found is None:
        return None
    times, phase, evidence = found
    if bpm_hint is not None:
        evidence["bpm_hint"] = bpm_hint
    if downbeat_s is not None:
        marked = _bar_mark(times, downbeat_s, size)
        if marked is None:
            return None
        evidence["unmarked_phase"] = phase
        phase, cue = marked
        evidence["bar_mark"] = cue
    return _make(analysis, times, phase, size, "local", evidence)


def mondo(analysis, quote, packet, session):
    """Import beat times from the exact verified, final, local preview.

    A compact timing packet alone omits the beats. Require a separate full
    preview digest collected by the local client for the same upload.
    """
    _original(analysis)
    length = round(Fraction(analysis["samples"] * 24, analysis["rate"]))
    h = analysis["audio_sha256"]
    return received(analysis, pulse_wire.pack(quote, packet, session, h, length))


def received(analysis, row):
    _original(analysis)
    length = round(Fraction(analysis["samples"] * 24, analysis["rate"]))
    beats, phase, size, evidence = pulse_wire.unpack(row, analysis["audio_sha256"], length)
    return _make(analysis, beats, phase, size, "mondo", evidence)


def apply(analysis, record):
    """A new sealed analysis for the same audio. No edits to the supplied record."""
    _original(analysis)
    if record is None:
        return analysis
    require(isinstance(record, dict) and intact(record), "拍の候補の指紋が異なります")
    fit = record.get("fit")
    require(
        isinstance(fit, dict)
        and isinstance(fit.get("evidence"), dict)
        and fit.get("mode") == METHOD
        and fit.get("analysis") == analysis["digest"]
        and fit.get("source") in ("local", "mondo"),
        "元の解析記録と拍の候補が一致しません",
    )
    beats, down = music._beats(record, analysis["audio_sha256"], analysis["samples"] / analysis["rate"])
    size = integer(record.get("beats_per_bar"), "beats_per_bar", 2)
    phase = integer(record.get("downbeat_phase"), "downbeat_phase")
    require(size <= 12 and phase < size and down and beats[phase::size] == down, "小節頭の対応が異なります")
    expected = _make(analysis, beats, phase, size, fit["source"], fit.get("evidence"))
    require(record == expected, "拍の候補の記録が不正です")
    updated = {k: v for k, v in analysis.items() if k != "digest"}
    updated.update(
        beat_source="grid",
        grid=record,
        beat_frames=_frames(beats, analysis),
        downbeat_frames=_frames(down, analysis),
    )
    proposal = seal(updated)
    music.validate(proposal)
    return proposal
