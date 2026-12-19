"""Bind local analysis to the sealed cut clock. No beat estimation or time stretching."""

import math
from bisect import bisect_left, bisect_right
from fractions import Fraction

from ..audio.hits import MAX_SHIFT_MS
from ..audio.hits import SCHEMA as HITS
from ..io import sha256
from ..validate import require
from .common import load
from .music import _beats


def _grid(music, grid_path):
    original = music.get("grid")
    grid = load(grid_path) if grid_path else original
    if grid is None:
        return None
    require(isinstance(grid, dict), "grid の形式が不正です")
    beats, down = _beats(grid, music["audio_sha256"], music["samples"] / music["rate"])
    require(all(type(t) in (int, float) for t in down) and down == sorted(set(down)), "小節頭は昇順にしてください")
    if original is not None:
        require(
            isinstance(original, dict) and beats == original.get("beats_s") and down == original.get("downbeats"),
            "絵コンテと異なる拍・小節頭です。採用した grid を指定してください",
        )
    for name, times in (("beat_frames", beats), ("downbeat_frames", down)):
        frames = sorted({round(t * music["fps"]) for t in times if round(t * music["fps"]) < music["frames"]})
        if original is not None or music[name]:
            require(music[name] == frames, f"絵コンテの {name} と一致しません")
    return grid


def _frame(t, fps):
    """Find the half-open frame interval containing t, including exact frame edges."""
    frame = math.floor(t * fps)
    if frame / fps > t:
        return frame - 1
    return frame + int((frame + 1) / fps <= t)


def bind(board, grid_path=None, hits_path=None):
    music = board["music"]
    end = music["samples"] / music["rate"]
    fps = music["fps"]
    grid_hash = sha256(grid_path) if grid_path else None
    grid = _grid(music, grid_path)
    hits_hash = sha256(hits_path) if hits_path else None
    hits = load(hits_path) if hits_path else None
    events, excluded = {}, []
    if grid is not None:
        events["beats"] = [{"t": t} for t in grid["beats_s"]]
        events["downbeats"] = [{"t": t} for t in grid["downbeats"]]
    if hits is not None:
        require(
            hits.get("schema_version") == HITS
            and isinstance(hits.get("audio"), dict)
            and hits["audio"].get("sha256") == music["audio_sha256"],
            "hits の形式か音源のSHA-256が異なります",
        )
        if hits.get("grid") is not None:
            require(
                grid_hash and isinstance(hits["grid"], dict) and hits["grid"].get("sha256") == grid_hash,
                "hits が参照したファイルを --grid で指定してください",
            )
        for kind in ("strong", "onsets"):
            values = hits.get(kind)
            require(isinstance(values, list), f"hits.{kind} は配列で指定してください")
            settings = hits.get("settings", {})
            require(
                isinstance(settings, dict) and isinstance(settings.get(kind, {}), dict), "hits.settings が不正です"
            )
            shift = settings.get(kind, {}).get("shift_ms", 0)
            require(type(shift) in (int, float) and abs(shift) <= MAX_SHIFT_MS, "hits の時刻補正を確認してください")
            last = -1
            events[kind] = []
            for row in values:
                require(
                    isinstance(row, dict)
                    and type(row.get("t")) in (float, int)
                    and last < row["t"]
                    and 0 <= row["t"] < end + max(0, shift) / 1000
                    and type(row.get("strength")) in (float, int)
                    and 0 <= row["strength"] < math.inf,
                    f"hits.{kind} の時刻（音源内・昇順）と強度を確認してください",
                )
                last = row["t"]
                if last >= end:
                    excluded.append({"kind": kind, "t": last, "reason": "shift_past_end"})
                    continue
                events[kind].append({"t": last, "strength": row["strength"]})
    require(
        (not grid_path or sha256(grid_path) == grid_hash) and (not hits_path or sha256(hits_path) == hits_hash),
        "読み取り中に grid / hits が変更されました",
    )
    # Assign by actual [start, end) seconds, not by the nearest frame. A final
    # partial audio frame belongs to the last shot, even if duration rounded down.
    starts = [s["start"] / fps for s in board["shots"]]
    for rows in events.values():
        for row in rows:
            index = bisect_right(starts, row["t"]) - 1
            shot = board["shots"][index]
            row.update(shot=shot["id"], frame=min(shot["end"] - 1, max(shot["start"], _frame(row["t"], fps))))
    return grid, {"events": events, "excluded": excluded, "grid_sha256": grid_hash, "hits_sha256": hits_hash}


def pulse_sections(board, events, fades, amount):
    """Zoom only on permitted accent beats, after the end of any overlap."""
    from .direction import limits

    require(type(amount) in (float, int) and 0 < amount <= 0.2, "--accent-pulse は 0 より大きく 0.2 以下です")
    require(events.get("beats"), "--accent-pulse には grid が必要です")
    data = board["brief"]
    music = board["music"]
    fps = music["fps"]
    eras = {p["id"]: p["era"] for p in data["panels"]}
    locks = {r["id"] for r in data.get("ranges", []) if r["kind"] in ("still", "lock")}
    eligible = {}
    for shot in board["shots"]:
        if shot["fx"] != "accent" or locks.intersection(shot["ranges"]):
            continue
        if shot["move"] == "hold" and shot.get("direction_basis") != "music":
            continue
        if "mouth" in data.get("geometry", {}).get(shot["asset"], {}):
            continue  # the linear track was fitted to the unpulsed camera
        if "director" in data:
            rules = limits(data["director"], eras[shot["panel"]], music["rms"], shot["start"], shot["end"])
            if "push_in" not in rules["allowed"]["moves"]:
                continue
        eligible[shot["id"]] = (shot["start"] + fades.get(shot["id"], 0), shot["end"])
    strong = [row["t"] for row in events.get("strong", []) if row["strength"] > 0]
    selected = []
    beats = events["beats"]
    for i, beat in enumerate(beats):
        key, t = beat["shot"], beat["t"]
        if key not in eligible:
            continue
        lo, hi = eligible[key]
        if t < lo / fps:
            continue
        if "strong" in events:
            hit = bisect_left(strong, max(lo / fps, t - 0.10))
            if hit == len(strong) or strong[hit] >= hi / fps or strong[hit] > t + 0.10:
                continue
        # FX pulse_at uses the last beat strictly before the sample.
        start = _frame(t, fps) + 1
        end = min(hi, _frame(beats[i + 1]["t"], fps) + 1) if i + 1 < len(beats) else hi
        if start < end:
            selected.append({"shot": key, "beat_s": t, "start": start, "end": end})
    return selected


def dance_job(music, grid, events):
    """Generate a whole-beat take, then identify the exact frame slice to use in the edit."""
    require(grid is not None, "--dance には一定テンポの grid が必要です")
    beats = grid["beats_s"]
    fps = music["fps"]
    bpm = grid.get("bpm")
    if bpm is None:
        bpm = 60 * (len(beats) - 1) / (beats[-1] - beats[0])
    require(type(bpm) in (int, float) and 40 <= bpm <= 220, "--dance は BPM 40〜220 に対応します")
    period = Fraction(60) / Fraction(str(bpm))
    start = Fraction(str(beats[0]))
    # Backfill to a bar start where possible. Never re-time the source audio.
    if grid["downbeats"]:
        start = Fraction(str(grid["downbeats"][0]))
        bar = grid.get("beats_per_bar", 4)
        require(type(bar) is int and 1 <= bar <= 32, "--dance の拍子を確認してください")
        phase = bisect_left(beats, grid["downbeats"][0])
        require(
            all((bisect_left(beats, t) - phase) % bar == 0 for t in grid["downbeats"]),
            "--dance の小節頭が拍子と一致しません",
        )
        start -= math.ceil(start / (period * bar)) * period * bar
    else:
        start -= math.ceil(start / period) * period
    offset = round(-start * fps)
    first = round((Fraction(str(beats[0])) - start) / period)
    drift = max(abs(float((i + first) * period * fps - offset) - t * fps) for i, t in enumerate(beats))
    require(drift <= 0.500001, "--dance では一定 BPM と拍のずれが半コマを超えます。grid を確認してください")
    stop = offset + music["frames"]
    count = math.ceil(stop / (period * fps))
    frames = round(count * period * fps)
    require(3 <= frames <= 36000, "--dance の生成尺は 3〜36000 コマにしてください")
    accents = [0.0] * count
    downbeats = set(grid["downbeats"])
    for i, t in enumerate(beats, first):
        if 0 <= i < count:
            frame = min(music["frames"] - 1, round(t * fps))
            accents[i] = min(1, max(music["onset"][frame], 0.75 if t in downbeats else 0))
    for key in ("strong", "onsets"):
        for hit in events.get(key, []):
            t = hit["t"]
            n = bisect_left(beats, t)
            i = min((j for j in (n - 1, n) if 0 <= j < len(beats)), key=lambda j: abs(beats[j] - t))
            if 0 <= first + i < count and abs(t - beats[i]) <= min(0.1, float(period) / 4):
                accents[first + i] = max(accents[first + i], min(1, hit["strength"]))
    score = {"bpm": bpm, "beats": count, "arrangement": "phrase", "accents": accents}
    job = {"schema_version": "terpsichore-job/0.3", "mode": "generate", "fps": [fps, 1], "score": score}
    return job, {"frames": frames, "take_frames": [offset, stop], "max_beat_error_frames": round(drift, 6)}
