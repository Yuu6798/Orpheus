"""変わるテンポ・変わる拍子の拍（`mv audio beats`。実験的・推定）。

    mv audio beats AUDIO|PROJECT [--bpm-min 70] [--bpm-max 180] [--meters 4] [--stiffness 60] [--downbeat-at 秒] [--out FILE] [--force]

`mv audio grid` は一定のテンポ・一定の拍子の格子を 1 つ当てはめる。録音した演奏のように揺れる曲、途中でテンポや拍子が変わる曲では合わない。
ここでは拍を 1 つずつ追い、同じ形の記録（audio-grid/0.1）で beats_s と downbeats を出す（`variable: true`。bpm・period_s は中央値で目安）。
一定のテンポの曲には grid を使う（全曲の音をまとめて使うので、1 拍ごとの揺れが無い）。

1. 音（モノ・22050 Hz）の対数スペクトルの増えた分を、低・中・高の 3 帯域で 10 ms ごとに足し、周りの平均を引いて立ち上がりの強さにする。
2. 動的計画法で、立ち上がりの強い所を通り、間隔が急に変わらない拍の並びを選ぶ。間隔は bpm-min〜bpm-max の範囲。隣り合う拍の間隔の比の
   対数の 2 乗 × stiffness を引く（大きいほどテンポが変わりにくい）。範囲が 2 倍以上あると、倍・半分のテンポと取り違えやすい（目安として
   120 BPM から離れるほど少し引くだけ）。分かっている範囲を渡すこと。
3. 拍ごとに、前後 30 ms の山の頂を放物線で求め、合成のクリックで測ったこの手順の時刻の偏りを引く。山が無い拍は動かさない。
4. 小節の頭: 拍ごとの低音の立ち上がりと和声の変化（拍の前後の音名の強さの違い）の目立ち具合を足し、meters の拍数の小節を並べて
   合計がいちばん高い割り方を選ぶ。拍数の種類を変えるたびに SWITCH を引く。meters が 1 種類なら拍子は変わらない。
   --downbeat-at を渡すと、その時刻にいちばん近い拍を必ず小節の頭にする。

どれも推定。拍ごとの support（立ち上がりの強さ。0〜1）が低い所は、前後のテンポから置いただけなので、耳で確かめる。
"""
import math
from pathlib import Path

import numpy as np

from ..io import PipelineError, sha256
from . import files
from .end import RATE, decode
from .grid import SCHEMA

HOP, N_FFT = 220.5, 1024                 # 10 ms ごと
STEP_S = HOP / RATE
BANDS_HZ = ((30, 180), (180, 2000), (2000, 10000))
WEIGHTS = (0.4, 0.3, 0.3)
MISS, PULL = 0.35, 0.15                  # 拍 1 つごとに引く点（拍を増やしすぎない）、120 BPM から 1 オクターブ離れたときに引く点
SWITCH = 4.0
SNAP_S = 0.03
PEAK_SHARE = 0.2                         # コマの中でいちばん強い成分のこの割合より弱い山は音名に数えない
SUPPORT = 0.25                           # これより弱い拍は動かさない
MAX_METERS = 4


def spectra(samples, rate=RATE, n_fft=N_FFT, hop=HOP):
    """コマごとの強さ |FFT|（ハン窓。コマ i の真ん中が i × hop）。"""
    count = int(math.floor((len(samples) - 1) / hop)) + 1
    window = np.hanning(n_fft).astype(np.float32)
    padded = np.pad(np.asarray(samples, np.float32), n_fft // 2 + 1)
    starts = np.rint(np.arange(count) * hop).astype(int) + 1
    view = np.lib.stride_tricks.sliding_window_view(padded, n_fft)
    return np.concatenate([np.abs(np.fft.rfft(view[starts[a:a + 512]] * window, axis=1)).astype(np.float32) for a in range(0, count, 512)])


def _smooth(x, half):
    total = np.cumsum(np.concatenate([[0.0], np.pad(x, half, mode="edge")]))
    return (total[2 * half + 1:] - total[:-2 * half - 1]) / (2 * half + 1)


def rises(magnitude, rate=RATE, n_fft=N_FFT):
    """3 帯域の立ち上がり (3, コマ)。それぞれ 98 パーセンタイルを 1 とする。"""
    level = np.log1p(100 * magnitude / max(float(magnitude.max()), 1e-9))
    grown = np.maximum(np.diff(level, axis=0, prepend=level[:1]), 0)
    freqs = np.fft.rfftfreq(n_fft, 1 / rate)
    out = []
    for low, high in BANDS_HZ:
        x = grown[:, (freqs >= low) & (freqs < high)].mean(axis=1).astype(np.float64)
        top = float(np.quantile(x, 0.98))
        out.append(np.minimum(x / top, 1.5) if top > 1e-6 else np.zeros_like(x))
    return np.array(out)


def pulse(bands):
    raw = np.tensordot(WEIGHTS, bands, axes=1)
    x = np.maximum(raw - _smooth(raw, 20), 0)
    x = np.convolve(x, [0.25, 0.5, 0.25], "same")
    top = float(np.quantile(x[x > 0], 0.95)) if (x > 0).any() else 0.0
    return np.minimum(x / top, 1.0) if top > 0 else x


def follow(strength, bpm_min, bpm_max, stiffness):
    """拍のコマ番号。状態は (コマ, 直前の間隔)。"""
    periods = np.arange(max(2, int(math.floor(60 / bpm_max / STEP_S))), int(math.ceil(60 / bpm_min / STEP_S)) + 1)
    n, m = len(strength), len(periods)
    reach = np.arange(-6, 7)
    ids = np.arange(m)[:, None] + reach
    prev = ids.clip(0, m - 1)
    cost = stiffness * np.log(periods[prev] / periods[:, None]) ** 2
    cost[ids != prev] = np.inf
    bias = MISS + PULL * np.log2(60 / STEP_S / periods / 120) ** 2
    score = np.zeros((n + periods[-1], m))                  # 負の番号は末尾の 0（曲の前）を指す
    back = np.empty((n, m), np.int8)
    for a in range(0, n, int(periods[0])):
        at = np.arange(a, min(a + int(periods[0]), n))
        options = score[at[:, None, None] - periods[None, :, None], prev[None]] - cost
        chosen = options.argmax(axis=2)
        score[at] = np.take_along_axis(options, chosen[:, :, None], 2)[:, :, 0] + strength[at, None] - bias
        back[at] = chosen
    tail = np.arange(max(0, n - int(periods[-1])), n)
    ends = score[tail].copy()
    ends[n - tail[:, None] > periods[None, :]] = -np.inf    # 最後の拍の次が曲の中に残る終わり方は採らない
    row, i = np.unravel_index(int(ends.argmax()), ends.shape)
    t, out = int(tail[row]), []
    while t >= 0:
        out.append(t)
        t, i = t - int(periods[i]), prev[i, back[t, i]]
    return np.array(out[::-1])


def refine(frames, strength):
    """拍のコマ番号を、近くの山の頂（小数）に合わせる。(番号, 拍ごとの立ち上がりの強さ)。"""
    reach, out, support = int(round(SNAP_S / STEP_S)), [], []
    for f in frames:
        a, b = max(0, f - reach), min(len(strength), f + reach + 1)
        p = a + int(np.argmax(strength[a:b]))
        value = float(strength[p])
        support.append(value)
        if value < SUPPORT:
            out.append(float(f))
            continue
        shift = 0.0
        if 0 < p < len(strength) - 1:
            x, y, z = strength[p - 1:p + 2]
            bend = x - 2 * y + z
            shift = float(np.clip(0.5 * (x - z) / bend, -0.5, 0.5)) if bend < 0 else 0.0
        out.append(p + shift)
    return np.array(out), np.array(support)


def click_track(times, seconds, rate=RATE):
    """雑音の立ち上がりと低い打音のクリック（時刻の偏りを測るための合成の音）。"""
    rng = np.random.default_rng(0)
    y = 0.001 * rng.standard_normal(int(seconds * rate))
    n = int(0.08 * rate)
    env = np.exp(-np.arange(n) / (0.015 * rate))
    for t in times:
        i = int(round(t * rate))
        y[i:i + n] += (0.5 * env * rng.standard_normal(n) + 0.8 * env * np.sin(2 * np.pi * 60 * np.arange(n) / rate))[:len(y) - i]
    return y.astype(np.float32)


def bias_s():
    """この手順が、合成のクリックを実際より何秒遅く出すか（負なら早い）の中央値。"""
    times = np.arange(1.0, 11.0, 0.34488)
    strength = pulse(rises(spectra(click_track(times, 12))))
    found, _ = refine(np.rint(times / STEP_S).astype(int), strength)
    return float(np.median(found * STEP_S - times))


def _chroma(samples, rate=RATE):
    """100 ms ごとの音名の強さ (コマ, 12)。音程のある音だけ（隣の周波数より高い山）を数え、そのままの大きさで返す。"""
    n_fft = 8192
    magnitude = spectra(samples, rate, n_fft, rate / 10)
    freqs = np.fft.rfftfreq(n_fft, 1 / rate)
    use = (freqs >= 80) & (freqs < 2000)
    names = np.rint(69 + 12 * np.log2(freqs[use] / 440)).astype(int) % 12
    middle = magnitude[:, 1:-1]
    peaks = np.zeros_like(magnitude)
    peaks[:, 1:-1] = np.where((middle > magnitude[:, :-2]) & (middle >= magnitude[:, 2:])
                              & (middle > PEAK_SHARE * magnitude.max(axis=1, keepdims=True)), middle, 0)
    return np.stack([peaks[:, use][:, names == k].sum(axis=1) for k in range(12)], axis=1)


def _standard(x):
    """拍ごとの目立ち具合（周り 16 拍の平均との差 ÷ 標準偏差。±3 で切る）。"""
    if len(x) < 4 or float(x.std()) < 1e-9:
        return np.zeros(len(x))
    half = min(8, (len(x) - 1) // 2)
    return np.clip((x - _smooth(x, half)) / x.std(), -3, 3)


def accents(samples, beats, bands):
    """小節の頭らしさ（拍ごと。平均はほぼ 0）。"""
    at = np.clip(np.rint(np.asarray(beats) / STEP_S).astype(int), 0, bands.shape[1] - 1)
    low = np.array([bands[0, max(0, i - 4):i + 5].sum() for i in at])
    whole = np.array([np.tensordot(WEIGHTS, bands[:, max(0, i - 4):i + 5], axes=1).sum() for i in at])
    chroma = _chroma(samples)
    change = np.zeros(len(beats))
    edges = [*beats, beats[-1] + (beats[-1] - beats[-2])]
    parts = []
    for a, b in zip(edges, edges[1:]):
        first = int(math.ceil((a + 0.05) * 10))
        rows = chroma[first:max(first + 1, int(math.ceil((b - 0.05) * 10)))]
        parts.append(rows.mean(axis=0) if len(rows) else np.zeros(12))
    sizes = np.array([np.linalg.norm(v) for v in parts])
    clear = sizes > 0.05 * sizes.max()                      # 音程のある音がほとんど無い拍では、和声の変化を見ない
    for k in range(1, len(beats)):
        if clear[k] and clear[k - 1]:
            change[k] = 1 - float(parts[k] @ parts[k - 1]) / (sizes[k] * sizes[k - 1])
    if float(change.max()) < 0.02:                          # 和声が変わらない曲では、わずかな違いを大きく見せない
        change[:] = 0
    return 0.6 * _standard(low) + 0.4 * _standard(whole) + 1.0 * _standard(change)


def bars(scores, meters, forced=None):
    """小節の頭の (拍の番号, 小節の拍数)。最初の小節は途中から始まってよい。forced はそこを必ず頭にする拍の番号。"""
    n = len(scores)
    value = np.asarray(scores, float).copy()
    if forced is not None:
        value[forced] = 1e6
    best = np.full((n, len(meters)), -np.inf)               # 拍 k が頭で、その小節が meters[j] 拍のときの、k までの合計
    back = {}
    for k in range(n):
        for j, _ in enumerate(meters):
            options = [(0.0, None)] if k < max(meters) else []
            for i, size in enumerate(meters):
                if k - size >= 0:
                    options.append((best[k - size, i] - (SWITCH if i != j else 0.0), (k - size, i)))
            top = max(options, key=lambda item: item[0])
            best[k, j], back[k, j] = top[0] + value[k], top[1]
    finals = [(best[k, j], k, j) for j, size in enumerate(meters) for k in range(max(0, n - size), n)]
    _, k, j = max(finals)
    out, state = [], (k, j)
    while state is not None:
        out.append(state)
        state = back[state]
    return [(int(k), meters[j]) for k, j in reversed(out)]


def _settings(bpm_min, bpm_max, meters, stiffness):
    for value, name in ((bpm_min, "--bpm-min"), (bpm_max, "--bpm-max"), (stiffness, "--stiffness")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise PipelineError(f"{name} は 0 より大きい有限の数にしてください: {value!r}")
    if not 30 <= bpm_min < bpm_max <= 400:
        raise PipelineError(f"--bpm-min と --bpm-max は 30 以上 400 以下で、最小 < 最大 にしてください（{bpm_min}, {bpm_max}）")
    meters = list(dict.fromkeys(meters))
    if not meters or len(meters) > MAX_METERS or any(isinstance(v, bool) or not isinstance(v, int) or not 2 <= v <= 12 for v in meters):
        raise PipelineError(f"--meters は 2〜12 の整数を {MAX_METERS} 種類までにしてください: {meters}")
    return meters


def estimate(path, bpm_min=70.0, bpm_max=180.0, meters=(4,), stiffness=60.0, downbeat_at=None):
    """拍と小節の頭の記録（audio-grid/0.1 の形）の本体。"""
    meters = _settings(bpm_min, bpm_max, meters, stiffness)
    samples = decode(path)
    duration = len(samples) / RATE
    if duration < 8 * 60 / bpm_max:
        raise PipelineError(f"音源が短すぎます（{duration:.3f} 秒。8 拍より長いこと）")
    if downbeat_at is not None and not 0 <= downbeat_at < duration:
        raise PipelineError(f"--downbeat-at は音源の中の秒にしてください: {downbeat_at}")
    bands = rises(spectra(samples))
    strength = pulse(bands)
    if not float(strength.max()) > 0:
        raise PipelineError("音の立ち上がりがありません（無音か、鳴り続ける音だけです）")
    found, support = refine(follow(strength, bpm_min, bpm_max, stiffness), strength)
    bias = bias_s()
    times = found * STEP_S - bias
    keep = (times >= 0) & (times < duration)
    keep[1:] &= np.diff(times) > 0.5 * 60 / bpm_max
    heard = np.nonzero(support >= SUPPORT)[0]               # 最初と最後の聞こえた拍の外（前後の無音）に置いた拍は捨てる
    if len(heard):
        keep[:heard[0]] = False
        keep[heard[-1] + 1:] = False
    times, support = times[keep], support[keep]
    if len(times) < max(4, min(meters)):
        raise PipelineError("拍を見つけられません。--bpm-min と --bpm-max を確かめてください")
    beats = [float(round(t, 6)) for t in times]
    forced = None if downbeat_at is None else int(np.argmin(np.abs(times - downbeat_at)))
    scores = accents(samples, beats, bands)
    layout = bars(scores, meters, forced)
    heads = [k for k, _ in layout]
    periods = np.diff(times)
    sizes = [b - a for a, b in zip(heads, heads[1:])] or [layout[0][1]]
    usual = max(meters, key=sizes.count)
    others = np.delete(scores, heads)
    return {
        "schema_version": SCHEMA, "estimated": True, "variable": True,
        "audio": {"sha256": sha256(path), "sample_rate": RATE, "channels": 1, "duration_s": duration},
        "bpm": float(60 / np.median(periods)), "period_s": float(np.median(periods)), "phase_s": beats[0],
        "beats_per_bar": usual, "downbeat_phase": heads[0] % usual,
        "beats_s": beats, "downbeats": [beats[k] for k in heads],
        "bars": [{"t": beats[k], "beat": k, "beats": (heads[i + 1] - k) if i + 1 < len(heads) else size} for i, (k, size) in enumerate(layout)],
        "support": [round(float(v), 3) for v in support],
        "tempo": [{"t": beats[k], "bpm": round(float(60 / np.median(periods[max(0, k - 2):k + 3])), 3)} for k in range(len(beats) - 1)],
        "fit": {"mode": "tracked", "intervals": "variable", "supported_beats": int((support >= SUPPORT).sum()),
                "bpm_range": [round(float(60 / np.quantile(periods, 0.95)), 3), round(float(60 / np.quantile(periods, 0.05)), 3)]},
        "downbeat": {"method": "marked" if downbeat_at is not None else "low+chord",
                     "head_mean": round(float(scores[heads].mean()), 3), "other_mean": round(float(others.mean()), 3) if len(others) else None},
        "settings": {"bpm_min": float(bpm_min), "bpm_max": float(bpm_max), "meters": meters, "stiffness": float(stiffness),
                     "downbeat_at": downbeat_at, "step_s": STEP_S, "bias_ms": round(bias * 1000, 3), "switch": SWITCH},
        "tools": {"numpy": np.__version__},
    }


def run(source, bpm_min=70.0, bpm_max=180.0, meters=(4,), stiffness=60.0, downbeat_at=None, out=None, force=False):
    """`mv audio beats`。記録を書き、要約を返す。"""
    path, recorded, default_out, inputs = files.source(source, ".beats.json")
    out = Path(out) if out else default_out
    files.refuse_inputs(out, inputs)
    record = estimate(path, bpm_min, bpm_max, meters, stiffness, downbeat_at)
    record["audio"] = {"path": recorded, **record["audio"]}
    state = files.write_json(out, record, force)
    return {"beats": str(out), "state": state, "estimated": True, "variable": True, "bpm_median": round(record["bpm"], 3),
            "bpm_range": record["fit"]["bpm_range"], "beats_found": len(record["beats_s"]),
            "weak_beats": len(record["beats_s"]) - record["fit"]["supported_beats"],
            "bars": len(record["downbeats"]), "bar_sizes": sorted({bar["beats"] for bar in record["bars"][:-1]}),
            "first_bar_s": record["downbeats"][0], "downbeat": record["downbeat"]}
