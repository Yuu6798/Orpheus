"""Validate full local previews before sending a beat-only result."""

import re
from itertools import accumulate

from ..validate import require
from . import clock_repair, timing
from .common import digest, fields, intact, integer, seal

SCHEMA = "story-pulse-ticks/1"


def pack(quote, packet, session, h, length):
    """The session digest includes the full response. Timing alone omits the beats."""
    require(
        timing.validate(packet) == length and packet["fps"] == 24 and packet["audio_sha256"] == h,
        "検証済みの時刻記録が原音と一致しません",
    )
    require(
        isinstance(session, dict)
        and session.get("audio") == h
        and integer(session.get("runs"), "runs") == 0
        and session.get("ticks") == digest(packet),
        "実行記録と検証済みの時刻記録が一致しません",
    )
    require(not clock_repair.gaps(quote, length), "区間が欠けています")
    fingerprint = digest(quote)
    require(session.get("checked_preview", session.get("preview")) == fingerprint, "全応答の指紋が一致しません")
    if "clock_repair" in packet:
        attempts = packet["clock_repair"]["attempts"]
        require(
            attempts[-1]["preview_sha256"] == fingerprint
            and attempts[0]["preview_sha256"] == session.get("preview"),
            "再照会の最終応答を指定してください",
        )
    source = timing.compact(timing.source(quote, h))
    require(all(v == packet.get(k) for k, v in source.items() if k != "digest"), "区間と絵コンテの内容が異なります")
    detected, score = quote["detected"], quote["score"]
    size = integer(detected.get("beats_per_bar"), "beats_per_bar", 2)
    require(
        size <= 12 and integer(score.get("beats_per_bar"), "score.beats_per_bar", 2) == size, "拍子が一致しません"
    )

    def points(row):
        beats = row.get("beats")
        require(isinstance(beats, list) and len(beats) >= size, "拍の情報が不足しています")
        frames = []
        flags = []
        for beat in beats:
            require(isinstance(beat, dict) and type(beat.get("downbeat")) is bool, "小節頭の指定が不正です")
            t = beat.get("time")
            f = clock_repair.frame(t)
            require(
                abs(f / 24 - t) <= 0.000051 and f < length and (not frames or frames[-1] < f),
                "拍の時刻・前後関係が不正です",
            )
            frames.append(f)
            flags.append(beat["downbeat"])
        require(any(flags), "小節頭がありません")
        phase = flags.index(True)
        require(
            phase < size and all(v == (i % size == phase) for i, v in enumerate(flags)), "小節頭の間隔が不正です"
        )
        return frames, phase

    frames, phase = points(detected)
    require((frames, phase) == points(score), "元の拍と指定された拍が異なります")
    return seal(
        {
            "schema": SCHEMA,
            "audio": h,
            "length": length,
            "size": size,
            "phase": phase,
            "steps": [frames[0], *[b - a for a, b in zip(frames, frames[1:])]],
            "preview": fingerprint,
            "packet": packet["digest"],
        }
    )


def unpack(row, h, length):
    """Validate compact integers independently at the receiving end."""
    fields(row, "schema audio length size phase steps preview packet digest", "pulse")
    require(
        intact(row)
        and row.get("schema") == SCHEMA
        and row.get("audio") == h
        and integer(row.get("length"), "length", 1) == length,
        "受信した拍の原音・尺・指紋が異なります",
    )
    for key in ("preview", "packet"):
        require(isinstance(row.get(key), str) and re.fullmatch(r"[a-f0-9]{64}", row[key]), "拍の出典が不正です")
    size = integer(row.get("size"), "size", 2)
    phase = integer(row.get("phase"), "phase")
    steps = row.get("steps")
    require(
        size <= 12 and phase < size and isinstance(steps, list) and size <= len(steps) <= length,
        "受信した拍の件数または小節が不正です",
    )
    frames = list(accumulate(integer(f, "step", int(i > 0)) for i, f in enumerate(steps)))
    require(frames[-1] < length, "受信した拍が楽曲の終端を越えています")
    return [f / 24 for f in frames], phase, size, {"preview": row["preview"], "packet": row["packet"], "fps": 24}
