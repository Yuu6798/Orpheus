"""Bind local analysis to the sealed cut clock. No beat estimation or time stretching."""

import math
from bisect import bisect_left, bisect_right
from fractions import Fraction

from ..audio.hits import MAX_SHIFT_MS
from ..audio.hits import SCHEMA as HITS
from ..io import PipelineError, sha256
from ..validate import require
from .common import load
from .music import _beats, beat_frame, beat_frames


def _legacy_frame(t, fps):
    return round(t * fps)


def _marker_clock(music, grid):
    """Respect sealed analyses. Both marker tracks must match one and the same clock."""
    tracks = (("beat_frames", "beats_s"), ("downbeat_frames", "downbeats"))
    for marker in (beat_frame, _legacy_frame):
        if all(
            music[name] == beat_frames(grid[times], music, marker=marker)
            for name, times in tracks if music.get("grid") is not None or music.get(name)
        ):
            return marker
    raise PipelineError("絵コンテの beat_frames / downbeat_frames と一致しません")


def _grid(music, grid_path):
    original = music.get("grid")
    grid = load(grid_path) if grid_path else original
    if grid is None:
        return None
    require(isinstance(grid, dict), "grid の形式が不正です")
    beats, down = _beats(grid, music["audio_sha256"], music["samples"] / music["rate"])
    if original is not None:
        require(
            isinstance(original, dict) and beats == original.get("beats_s") and down == original.get("downbeats"),
            "絵コンテと異なる拍・小節頭です。採用した grid を指定してください",
        )
    _marker_clock(music, grid)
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
            rules = limits(data["director"], eras[shot["panel"]], music["rms"], shot["start"], shot["end"], data.get("effects", ()))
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


_DANCE_HINT = (
    "一定テンポ・同じ拍子の区間を音源と拍表ごと切り出すか、"
    "測った拍に付いて行かせるなら --dance-tempo measured を指定するか、"
    "--dance / --dance-target を外して FX だけ作成してください"
)


_HALF_FRAME = 0.500001  # Tolerance used to reject actual drift.
_CLOCK_EPS = Fraction(1, 10**9)  # In frames, only for rounding serialized clock boundaries.


def _whole_steps(frames, step_frames):
    """An exact beat/bar must not acquire a whole extra interval from JSON float noise."""
    return math.ceil((frames - _CLOCK_EPS) / step_frames)


def _crop_frame(frames):
    half = Fraction(round(2 * frames), 2)
    return round(half if abs(frames - half) <= _CLOCK_EPS else frames)


def _meter(grid, events, notes):
    """(拍子, 小節頭の拍番号を拍子で割った余り。小節頭がなければ None)。小節頭が拍子と合わなければ止める。"""
    beats, down = grid["beats_s"], grid["downbeats"]
    bar = grid.get("beats_per_bar", 4)
    require(type(bar) is int and 1 <= bar <= 32, "--dance の拍子を確認してください")
    phase = grid.get("downbeat_phase", bisect_left(beats, down[0]) % bar if down else 0)
    require(type(phase) is int and 0 <= phase < bar, "--dance の downbeat_phase は0始まりの小節内の拍番号です")
    if not down:
        notes.append("小節頭がないため拍子の変化は未確認です")
        return bar, None

    # Sparse annotations can agree in phase without proving that the meter is constant.
    for t in down:
        index = bisect_left(beats, t)
        if index % bar != phase:
            raise PipelineError(
                f"--dance の小節頭が拍子と一致しません。{bar}拍子、downbeat_phase={phase}（0始まり）、第{index + 1}拍"
                f"（{t:.6f}秒、{events['beats'][index]['shot']}）が小節の途中です。{_DANCE_HINT}"
            )
    if len(down) < 2 or len(down) != len(range(phase, len(beats), bar)):
        notes.append("小節頭が少ないため、記録のない区間の拍子は未確認です")
    return bar, phase


def _dance_start(grid, period, fps, events, notes):
    bar, phase = _meter(grid, events, notes)
    if phase is None:
        start = Fraction(str(grid["beats_s"][0]))
        return start - _whole_steps(start * fps, period * fps) * period
    start = Fraction(str(grid["downbeats"][0]))
    return start - _whole_steps(start * fps, period * bar * fps) * period * bar


def _dance_drift(grid, events, period, fps, first, offset):
    beats = grid["beats_s"]
    # Measure the actual generated take after the integer frame crop, including its phase error.
    # One exact frame step for every beat. Divide once per observation, with no cumulative drift.
    step = period * fps
    num, den = step.numerator, step.denominator
    origin = first * num - offset * den
    errors = [abs((origin + i * num) / den - t * fps) for i, t in enumerate(beats)]
    peak = max(errors)
    if peak > _HALF_FRAME:
        bad = next(i for i, error in enumerate(errors) if error > _HALF_FRAME)
        worst = errors.index(peak)
        basis = "指定BPM" if grid.get("bpm") is not None else "両端の拍から求めた平均BPM"
        raise PipelineError(
            f"--dance では{basis}と拍のずれが半コマを超えます。最初は第{bad + 1}拍"
            f"（{beats[bad]:.6f}秒、{events['beats'][bad]['shot']}）で{errors[bad]:.6f}コマ、"
            f"最大は第{worst + 1}拍（{beats[worst]:.6f}秒）で{peak:.6f}コマです。{_DANCE_HINT}"
        )
    return peak


def _accents(music, grid, events, count, first, windows):
    """拍ごとの強さ。windows[i] は、測った拍 i がまわりの打点を受け持つ幅（秒）。"""
    beats, downbeats = grid["beats_s"], set(grid["downbeats"])
    accents = [0.0] * count
    marker = _marker_clock(music, grid)
    for i, t in enumerate(beats, first):
        if 0 <= i < count:
            frame = min(music["frames"] - 1, marker(t, music["fps"]))
            accents[i] = min(1, max(music["onset"][frame], 0.75 if t in downbeats else 0))
    for key in ("strong", "onsets"):
        for hit in events.get(key, []):
            t = hit["t"]
            n = bisect_left(beats, t)
            i = min((j for j in (n - 1, n) if 0 <= j < len(beats)), key=lambda j: abs(beats[j] - t))
            if 0 <= first + i < count and abs(t - beats[i]) <= windows[i]:
                accents[first + i] = max(accents[first + i], min(1, hit["strength"]))
    return accents


def measured_dance_job(music, grid, events, notes):
    """測った拍の秒をそのまま渡す振付のジョブ。拍のない曲の前後は、端の拍の間隔で延ばす。"""
    require(grid is not None, "--dance には拍のある grid が必要です")
    seconds, fps = grid["beats_s"], music["fps"]
    beats = [Fraction(str(t)) for t in seconds]
    require(len(beats) >= 2, "--dance-tempo measured には 2 拍以上が必要です")
    gaps = [b - a for a, b in zip(beats[:-1], beats[1:], strict=True)]
    for i, gap in enumerate(gaps):
        if not 60 / 220 - 5e-10 <= gap <= 1.5 + 5e-10:
            raise PipelineError(
                f"--dance-tempo measured は拍の間隔が 40〜220 BPM の範囲に対応します。第{i + 1}拍（{seconds[i]:.6f}秒、"
                f"{events['beats'][i]['shot']}）から次の拍までが{float(gap):.6f}秒です。拍の抜けか余りを確認してください"
            )
    if grid.get("estimated") is True:
        notes.append("推定した一定間隔の拍を渡しました。実演のテンポ変化は未確認です")
    jumps = [i + 2 for i, (a, b) in enumerate(zip(gaps[:-1], gaps[1:], strict=True)) if max(a, b) >= 1.5 * min(a, b)]
    if jumps:
        notes.append(f"拍の間隔が前後で1.5倍以上変わります。拍の抜けか余りがないか確認してください: 第{'・'.join(map(str, jumps[:5]))}拍")
    bar, phase = _meter(grid, events, notes)
    # The take starts on a bar at or before the audio. The shift is a whole number of frames.
    before = _whole_steps(beats[0] * fps, gaps[0] * fps)
    while phase is not None and (before + phase) % bar:
        before += 1
    head = beats[0] - before * gaps[0]
    offset = max(0, math.ceil(-head * fps))
    shift, stop = Fraction(offset, fps), offset + music["frames"]
    clock = [head + k * gaps[0] for k in range(before)] + beats
    times = [max(0.0, float(t + shift)) for t in clock]
    after = 0
    while round(Fraction(str(times[-1])) * fps) < stop:
        after += 1
        times.append(float(beats[-1] + after * gaps[-1] + shift))
    count, frames = len(times) - 1, round(Fraction(str(times[-1])) * fps)
    require(3 <= frames <= 36000, "--dance の生成尺は 3〜36000 コマにしてください")
    if before or after:
        notes.append(f"拍の記録がない曲の前後は、端の拍の間隔で延ばしました（前 {before} 拍・後 {after} 拍）")
    windows = [min(0.1, float(min(gaps[max(0, i - 1):i + 1])) / 4) for i in range(len(beats))]
    score = {"beat_times": times, "beats": count, "arrangement": "phrase",
             "accents": _accents(music, grid, events, count, before, windows)}
    job = {"schema_version": "terpsichore-job/0.3", "mode": "generate", "fps": [fps, 1], "score": score}
    drift = max(abs(times[before + i] * fps - offset - t * fps) for i, t in enumerate(seconds))
    return job, {"frames": frames, "take_frames": [offset, stop], "max_beat_error_frames": round(drift, 6),
                 "tempo": {"mode": "measured", "extended_beats": [before, after],
                           "bpm": [round(60 / float(max(gaps)), 3), round(60 / float(min(gaps)), 3)]}}


def dance_job(music, grid, events, notes):
    """Generate a whole-beat take, then identify the exact frame slice to use in the edit."""
    require(grid is not None, "--dance には一定テンポの grid が必要です")
    beats = grid["beats_s"]
    fps = music["fps"]
    bpm = grid.get("bpm")
    if bpm is None:
        bpm = 60 * (len(beats) - 1) / (beats[-1] - beats[0])
        # 143.99999999999997 would give the runner 163 frames instead of 162
        # at a 162.5-frame tie. Preserve explicit BPM and genuine fractional tempi.
        clean = round(bpm, 9)
        if abs(bpm - clean) <= 1e-10:
            bpm = clean
    require(type(bpm) in (int, float) and 40 <= bpm <= 220, f"--dance は BPM 40〜220 に対応します。{_DANCE_HINT}")
    if grid.get("estimated") is True:
        notes.append("推定した一定間隔の拍と照合しました。実演のテンポ変化は未確認です")
    period = Fraction(60) / Fraction(str(bpm))
    for key, ref, unit in (("period_s", float(period), "1拍の秒数"), ("phase_s", beats[0], "先頭拍の秒数")):
        if key in grid:
            value = grid[key]
            require(type(value) in (int, float) and 0 <= value < math.inf
                    and (key != "period_s" or value > 0) and ref - _HALF_FRAME / fps <= value <= ref + _HALF_FRAME / fps,
                    f"--dance の {key}（{unit}）が拍表と一致しません。{ref:.6f}秒から半コマ以内で指定してください。{_DANCE_HINT}")
    start = _dance_start(grid, period, fps, events, notes)
    offset = _crop_frame(-start * fps)
    first = round((Fraction(str(beats[0])) - start) / period)
    drift = _dance_drift(grid, events, period, fps, first, offset)
    stop = offset + music["frames"]
    count = _whole_steps(stop, period * fps)
    frames = round(count * period * fps)
    require(3 <= frames <= 36000, "--dance の生成尺は 3〜36000 コマにしてください")
    accents = _accents(music, grid, events, count, first, [min(0.1, float(period) / 4)] * len(beats))
    score = {"bpm": bpm, "beats": count, "arrangement": "phrase", "accents": accents}
    job = {"schema_version": "terpsichore-job/0.3", "mode": "generate", "fps": [fps, 1], "score": score}
    return job, {"frames": frames, "take_frames": [offset, stop], "max_beat_error_frames": round(drift, 6)}
