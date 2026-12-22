"""歌詞の「行・秒」確認表を作る。ボーカルがあれば、推定の行頭の近くで歌い出しの立ち上がりを探して実測する。

    mv gate lines LINES.lrc OUT_DIR [--vocals vocals.flac] [--window 0.8] [--offset 0.0]
        [--onset-shift-ms 0|auto] [--reference p95|peak] [--candidates N]

入力は LRC か JSON（[{"start": 秒, "line" か "text" か "display": 歌詞}, …]）。空の行（終わりの印）は飛ばす。
出力:
    lines_table.csv       試聴で確かめる表（Excel で開ける UTF-8 BOM）。確認の欄は空のまま渡す
    lines_measured.json   品質ゲートの measured_lines に渡す [{"text", "start", "estimate", "method", "ambiguous"}]

method: vocals_onset = ボーカルの立ち上がりから実測 / estimate = ボーカル無し（推定のまま）/
        not_found = 窓の中に立ち上がりが無く推定のまま。
ambiguous: 2 番目の候補との上がり幅の差が小さく、どちらの立ち上がりか決め切れない行。
行ごとの探索窓は前後の行の推定時刻との中点で切り、前の行の結果より後の候補だけを取る（短い行が続いても同じ歌い出しを 2 行に当てない）。
- --onset-shift-ms: 測った歌い出しに足す補正（ミリ秒。既定 0）。この手順は合成の声で約 20 ms 早く出る（30 ms の窓が音の手前から鳴り始める
  ため）。auto は、その場で合成の声を測って打ち消す値を使う。実際の歌での偏りは子音や息で変わるので、耳で確かめる。
- --reference: 音量の基準。声が全体の 5% より短いと、既定の 95% 点は雑音の大きさになり、行を取りこぼす。そのときは peak。
- --candidates N: 見つからない行と曖昧な行に、窓の中の他の立ち上がりを N 個まで添える（lines_measured.json の candidates と表の「候補」）。
- 入力の JSON の行に id（か lyric_id）があれば lines_measured.json に写す（gate check は、timeline にも同じ ID があれば順番でなく ID で合わせる）。
これは行頭の候補で、**確定はユーザーの試聴**。同じ音が続く行や語の途中で歌が切れない行は誤ることがある。
"""
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from ..audio import pcm
from ..io import PipelineError

HOP_S = 0.01
FRAME_S = 0.03
SPAN = 8              # 前後の平均を取るコマ数（80ms）。残響の中でも谷と山を比べられる長さ
GAP = 2               # 立ち上がりの点の前後で飛ばすコマ数
MIN_RISE_DB = 8.0     # 谷から山へこれだけ上がる点を歌い出しの候補にする（実曲の行間の谷は -20dB 前後で、無音にはならない）
LOUD_DB = -12.0       # 上がった先がこの音量以上（95% 点基準）
NEAR_PENALTY_DB = 6.0 # 窓の端の候補を、推定に近い候補よりこれだけ不利に数える
AFTER_PREVIOUS_S = 0.08  # 前の行の結果からこれだけ後の候補だけを取る
AMBIGUOUS_DB = 1.5    # 2 番目の候補との上がり幅の差がこれ未満なら ambiguous
SEPARATE_S = 0.12     # これ以上離れた点を別の候補として数える
REFERENCES = ("p95", "peak")
SHORT_VOICE_DB = 15.0 # いちばん大きいコマが 95% 点よりこれだけ上なら、声が短すぎて基準が雑音になっているおそれ
WEAK_RISE_DB, WEAK_LOUD_DB = 4.0, -24.0   # --candidates で並べる候補の下限
MAX_SHIFT_MS = 200.0


def read_lines(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        lines = []
        for row in json.loads(text):
            # Match LRC. Interior whitespace is part of the confirmed text.
            words = str(row.get("display") or row.get("line") or row.get("text") or "").strip()
            if words:
                key = row.get("lyric_id", row.get("id"))
                lines.append({"text": words, "start": float(row["start"]), **({"id": key} if isinstance(key, str) and key else {})})
        return lines
    lines = []
    for raw in text.splitlines():
        found = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", raw.strip())
        if found and found[3].strip():
            lines.append({"text": found[3].strip(), "start": int(found[1]) * 60 + float(found[2])})
    return lines


def _read_audio(path):
    """(float32 の (サンプル, ch), レート)。soundfile があればそれで、無ければ PCM の WAV を標準ライブラリで読む。どちらでも読めない形式
    （M4A など）は、FFmpeg で一時の WAV に直してから読む。"""
    with pcm.readable(path) as wav:
        soundfile = pcm._soundfile()
        if soundfile is not None:
            return soundfile.read(wav, dtype="float32", always_2d=True)
        import wave
        with wave.open(str(wav), "rb") as stream:
            channels, width, rate = stream.getnchannels(), stream.getsampwidth(), stream.getframerate()
            raw = stream.readframes(stream.getnframes())
    if width == 3:                      # 24 bit は下に 0 を 1 バイト足し、同じ大きさの 32 bit にして読む
        octets = np.zeros((len(raw) // 3, 4), np.uint8)
        octets[:, 1:] = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        raw, width = octets.tobytes(), 4
    if width not in (1, 2, 4):
        raise PipelineError(f"--vocals の WAV は 8 / 16 / 24 / 32 bit の PCM にしてください（{width * 8} bit）")
    dtype = {1: np.uint8, 2: "<i2", 4: "<i4"}[width]
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    samples = (samples - 128.0) / 128.0 if width == 1 else samples / float(2 ** (width * 8 - 1))
    return samples.reshape(-1, channels), rate


def reference_db(db, reference):
    """0 dB とする大きさ。p95 = 95 パーセンタイル（声が全体の 5% より短いと、雑音の大きさになる）、peak = いちばん大きいコマ。"""
    if reference not in REFERENCES:
        raise PipelineError(f"--reference は {' か '.join(REFERENCES)} にしてください: {reference!r}")
    return float(np.percentile(db, 95) if reference == "p95" else np.max(db))


def short_voice_note(db, reference):
    """95 パーセンタイルの基準が雑音の大きさになっていそうなときの注記（要約にだけ出す）。"""
    above = float(np.max(db) - np.percentile(db, 95))
    if reference == "p95" and above > SHORT_VOICE_DB:
        return (f"いちばん大きい所が基準（95 パーセンタイル）より {above:.0f} dB 上です。声が全体の 5% より短く、雑音を基準にしているかもしれません。"
                "--reference peak か、声のある範囲だけで比べてください")
    return None


def envelope(path, reference="p95"):
    """(dB の音量 10ms 刻み, reference の点が 0 dB)。"""
    audio, rate = _read_audio(path)
    mono = audio.mean(axis=1)
    hop, frame = int(HOP_S * rate), int(FRAME_S * rate)
    power = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])
    starts = np.arange(0, max(1, len(mono) - frame), hop)
    rms = np.sqrt((power[starts + frame] - power[starts]) / frame)
    db = 20 * np.log10(rms + 1e-7)
    return db - reference_db(db, reference)


def measured_shift_ms():
    """この手順が合成の声（正解の分かっている歌い出し。立ち上がり 10・30・60 ms）を何秒ずれて測るかの中央値を、打ち消す補正（ミリ秒）で返す。"""
    import tempfile

    from . import demo
    onsets, errors = [0.6 + 1.61 * k for k in range(8)], []
    with tempfile.TemporaryDirectory(prefix="orpheus-gate-lines-") as folder:
        for attack in (10.0, 30.0, 60.0):
            path = Path(folder) / "voice.wav"
            demo.vocals(path, onsets, 14.0, attack)
            db = envelope(path)
            found = [find_onset(db, onset - demo.LEAD_S, 0.5) for onset in onsets]
            errors += [item[0] - onset for item, onset in zip(found, onsets) if item is not None]
    if not errors:
        raise PipelineError("合成の声で歌い出しを測れません")
    return round(-float(np.median(errors)) * 1000, 1)


def _shift_s(value):
    if value == "auto":
        value = measured_shift_ms()
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not abs(value) <= MAX_SHIFT_MS:
        raise PipelineError(f"--onset-shift-ms は auto か −{MAX_SHIFT_MS:g}〜{MAX_SHIFT_MS:g} の数にしてください: {value!r}")
    return float(value) / 1000


def other_onsets(db, estimate, window, count):
    """窓の中の立ち上がりの候補を、上がり幅の大きい順に count 個まで（[{start, rise_db, weak}]）。見つからない行・曖昧な行を耳で選ぶための
    もので、前後の行の中点では切らず、しきい値も下げる（weak: ふだんのしきい値に届かない候補）。"""
    first = max(SPAN + GAP, int(math.ceil((estimate - window) / HOP_S - 1e-9)))
    last = min(len(db) - SPAN - GAP - 1, int((estimate + window) / HOP_S))
    points = []
    for i in range(first, last + 1):
        before, after = float(db[i - SPAN - GAP:i - GAP].mean()), float(db[i + GAP:i + SPAN + GAP].mean())
        if after - before >= WEAK_RISE_DB and after >= WEAK_LOUD_DB:
            points.append((after - before, i, after))
    chosen = []
    for rise, i, after in sorted(points, reverse=True):
        if len(chosen) < count and all(abs(i - k) * HOP_S >= SEPARATE_S for _, k, _ in chosen):
            chosen.append((rise, i, after))
    return [{"start": round(i * HOP_S, 2), "rise_db": round(rise, 1), "weak": bool(rise < MIN_RISE_DB or after < LOUD_DB)}
            for rise, i, after in chosen]


def find_onset(db, estimate, window, low=None, high=None):
    """推定の前後 window 秒で、谷から山への上がり幅が最も大きい点の (時刻, 上がり幅 dB, 曖昧か)。候補が無ければ None。

    low・high は探索の窓をさらに切る時刻（前後の行の中点・前の行の結果）。
    語の途中の小さな谷でも候補は出るので、上がり幅で比べ、推定から離れるほど少し不利にする。
    上がり切る途中の点を返さないよう、選んだ点から上がり始めの方へ戻す（谷の平均から MIN_RISE_DB の半分を超えた最初の点）。
    """
    start = estimate - window if low is None else max(estimate - window, low)
    stop = estimate + window if high is None else min(estimate + window, high)
    first = max(SPAN + GAP, int(math.ceil(start / HOP_S - 1e-9)))
    last = min(len(db) - SPAN - GAP - 1, int(stop / HOP_S))
    candidates = []
    for i in range(first, last + 1):
        before = db[i - SPAN - GAP:i - GAP].mean()
        after = db[i + GAP:i + SPAN + GAP].mean()
        rise = after - before
        if rise < MIN_RISE_DB or after < LOUD_DB:
            continue
        candidates.append((rise - NEAR_PENALTY_DB * abs(i * HOP_S - estimate) / window, i, before, rise))
    if not candidates:
        return None
    _, i, before, rise = max(candidates, key=lambda item: item[0])
    apart = [item[3] for item in candidates if abs(item[1] - i) * HOP_S >= SEPARATE_S]
    ambiguous = bool(apart and rise - max(apart) < AMBIGUOUS_DB)
    while i > first and db[i - 1] > before + MIN_RISE_DB / 2:
        i -= 1
    return i * HOP_S, float(rise), ambiguous


def stamp(seconds):
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes):02d}:{rest:05.2f}"


def build(lines, vocals, window, offset, onset_shift_ms=0.0, reference="p95", candidates=0, db=None):
    if isinstance(candidates, bool) or not isinstance(candidates, int) or not 0 <= candidates <= 20:
        raise PipelineError(f"--candidates は 0〜20 の整数にしてください: {candidates!r}")
    shift = _shift_s(onset_shift_ms) if vocals else 0.0
    if db is None and vocals:
        db = envelope(vocals, reference)
    rows, found = [], None
    estimates = [line["start"] + offset for line in lines]
    for number, (line, estimate) in enumerate(zip(lines, estimates), 1):
        low = None if number == 1 else (estimates[number - 2] + estimate) / 2
        high = None if number == len(lines) else (estimate + estimates[number]) / 2
        if found is not None:
            low = max(found + AFTER_PREVIOUS_S, -math.inf if low is None else low)
        onset = find_onset(db, estimate, window, low, high) if db is not None else None
        method = "estimate" if db is None else "vocals_onset" if onset is not None else "not_found"
        start, rise, ambiguous = onset if onset is not None else (estimate, None, False)
        if onset is not None:
            found = start
            start = max(0.0, start + shift)
        rows.append({"number": number, "text": line["text"], "estimate": round(estimate, 2), "start": round(start, 2),
                     "delta": round(start - estimate, 2), "rise_db": None if rise is None else round(rise, 1), "method": method,
                     "ambiguous": ambiguous, **({"id": line["id"]} if "id" in line else {})})
        if candidates and db is not None and (onset is None or ambiguous):
            rows[-1]["candidates"] = [{**item, "start": round(max(0.0, item["start"] + shift), 2)} for item in other_onsets(db, estimate, window, candidates)]
    return rows


def write(rows, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lines_table.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream)
        listed = any("candidates" in row for row in rows)
        table.writerow(["行", "歌詞", "時刻", "秒", "推定との差", "上がり幅dB", "方法", "曖昧", "確認（OK / 直す秒）", "メモ"] + ["候補"] * listed)
        for row in rows:
            table.writerow([row["number"], row["text"], stamp(row["start"]), row["start"], row["delta"], row["rise_db"], row["method"],
                            "要確認" if row["ambiguous"] else "", "", ""]
                           + [" / ".join(f"{c['start']:.2f}{'?' if c['weak'] else ''}" for c in row.get("candidates", []))] * listed)
    measured = [{"text": r["text"], "start": r["start"], "estimate": r["estimate"], "method": r["method"], "ambiguous": r["ambiguous"],
                 **{key: r[key] for key in ("id", "candidates") if key in r}} for r in rows]
    (out / "lines_measured.json").write_text(json.dumps(measured, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def make_table(lines_path, out, vocals=None, window=0.8, offset=0.0, onset_shift_ms=0.0, reference="p95", candidates=0):
    """確認表を書き、件数の要約を返す。"""
    if vocals is None and (onset_shift_ms or reference != "p95" or candidates):
        raise PipelineError("--onset-shift-ms・--reference・--candidates は --vocals と一緒に使ってください")
    if onset_shift_ms == "auto":
        onset_shift_ms = measured_shift_ms()
    db = envelope(vocals, reference) if vocals else None
    rows = build(read_lines(lines_path), vocals, window, offset, onset_shift_ms, reference, candidates, db)
    note = None if db is None else short_voice_note(db, reference)
    write(rows, out)
    counts = {m: sum(r["method"] == m for r in rows) for m in ("vocals_onset", "not_found", "estimate")}
    moved = [abs(r["delta"]) for r in rows if r["method"] == "vocals_onset"]
    return {"lines": len(rows), **counts, "ambiguous": sum(r["ambiguous"] for r in rows),
            "median_abs_delta": round(float(np.median(moved)), 3) if moved else None, "out": str(out),
            **({"onset_shift_ms": onset_shift_ms} if onset_shift_ms else {}), **({"note": note} if note else {})}
