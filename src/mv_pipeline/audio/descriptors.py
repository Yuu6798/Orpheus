"""`mv audio features --extra` が足す、コマごとの値（実験的）。1 本 = コマの数だけの並び。

- flux: スペクトルの増えた分（log の強さの、前のコマからの増えた分の平均。40〜10000 Hz。98 パーセンタイルを 1 とし 1.35 で切る）。低音の
  立ち上がりだけを見る onset と違い、どの高さの立ち上がりにも反応する。平滑化はしない。測った値。
- chroma: 12 個の音名（C, C#, …, B）の強さ（いちばん強い音名を 1。ほとんど無音のコマは全部 0）。測った値だが、倍音も数える。
- f0: 声・単音の高さ（Hz。無ければ null）。f0_hz の範囲で、YIN の累積平均で正規化した差が最初に 0.15 を下回る周期を選ぶ。推定。
  分離した声や単旋律に使う（重なった音では、いちばん周期的な 1 つを出すか null になる。1 オクターブ間違えることもある）。
- vad: 音があるか（0 か 1）。底（静かな方から 10% の大きさ。いちばん大きい所の 60 dB 下より下は見ない）から 12 dB 上がったら 1、
  6 dB まで下がって 0.1 秒続いたら 0。大きさだけを見るので、声か楽器かは見分けない。分離した声に使う。推定。
"""
import math

import numpy as np

from ..io import PipelineError

NAMES = ("flux", "chroma", "f0", "vad")
F0_HZ = (65.0, 1000.0)
YIN_LIMIT, YIN_LEVEL_DB = 0.15, -50.0
VAD_ON_DB, VAD_OFF_DB, VAD_RANGE_DB, VAD_HOLD_S = 12.0, 6.0, 60.0, 0.1


def choose(text):
    """`flux,chroma` を並びにする。"""
    names = [name.strip() for name in text.split(",") if name.strip()] if isinstance(text, str) else list(text)
    unknown = [name for name in names if name not in NAMES]
    if unknown or not names:
        raise PipelineError(f"--extra は {'・'.join(NAMES)} から選んでください: {text!r}")
    return [name for name in NAMES if name in names]


def _blocks(samples, rate, fps, frames, size):
    """コマの真ん中を中心にした size 標本（(コマ, size)）を 512 コマずつ。"""
    padded = np.pad(np.asarray(samples, np.float64), size)
    starts = np.rint((np.arange(frames) + 0.5) * rate / fps).astype(int) + size - size // 2
    starts = np.minimum(starts, len(padded) - size)
    view = np.lib.stride_tricks.sliding_window_view(padded, size)
    for a in range(0, frames, 512):
        yield a, view[starts[a:a + 512]]


def flux(samples, rate, fps, frames):
    size = 1024
    freqs = np.fft.rfftfreq(size, 1 / rate)
    use = (freqs >= 40) & (freqs < 10000)
    level = np.concatenate([np.abs(np.fft.rfft(block * np.hanning(size), axis=1))[:, use] for _, block in _blocks(samples, rate, fps, frames, size)])
    top = float(level.max())
    if top <= 0:
        return [0.0] * frames
    level = np.log1p(100 * level / top)
    rise = np.maximum(np.diff(level, axis=0, prepend=level[:1]), 0).mean(axis=1)
    scale = float(np.percentile(rise, 98))
    return [0.0] * frames if scale <= 1e-9 else [round(float(v), 4) for v in np.minimum(rise / scale, 1.35)]


def chroma(samples, rate, fps, frames):
    size = 8192
    freqs = np.fft.rfftfreq(size, 1 / rate)
    use = (freqs >= 55) & (freqs < 2100)
    names = np.rint(69 + 12 * np.log2(freqs[use] / 440)).astype(int) % 12
    out = np.zeros((frames, 12))
    for a, block in _blocks(samples, rate, fps, frames, size):
        power = np.abs(np.fft.rfft(block * np.hanning(size), axis=1))[:, use] ** 2
        for k in range(12):
            out[a:a + len(block), k] = power[:, names == k].sum(axis=1)
    out = np.sqrt(out)
    peak = out.max(axis=1, keepdims=True)
    heard = peak > max(1e-9, 1e-3 * float(peak.max()))
    return [[round(float(v), 3) for v in row] for row in np.where(heard, out / np.maximum(peak, 1e-12), 0.0)]


def _yin_lag(row, shortest, longest):
    """正規化した差 row から周期（標本の数。小数）。無ければ None。"""
    below = np.nonzero(row[shortest:longest] < YIN_LIMIT)[0]
    if not len(below):
        return None
    lag = shortest + int(below[0])
    while lag + 1 < longest and row[lag + 1] < row[lag]:
        lag += 1
    a, b, c = row[lag - 1], row[lag], row[lag + 1]
    bend = a - 2 * b + c
    return lag + (float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5)) if bend > 0 else 0.0)


def f0(samples, rate, fps, frames, band):
    longest, shortest = int(math.ceil(rate / band[0])) + 1, max(2, int(math.floor(rate / band[1])))
    window = max(1024, 2 * longest)
    size, fft_n = window + longest, 1 << (2 * window + longest).bit_length()
    lags = np.arange(longest + 1)
    whole = float(np.sqrt(np.mean(np.asarray(samples, np.float64) ** 2)))
    quiet = max(whole * 10 ** (YIN_LEVEL_DB / 20), 1e-6)
    out = []
    for _, block in _blocks(samples, rate, fps, frames, size):
        spectrum = np.conj(np.fft.rfft(block[:, :window], fft_n, axis=1)) * np.fft.rfft(block, fft_n, axis=1)
        cross = np.fft.irfft(spectrum, fft_n, axis=1)[:, :longest + 1]
        energy = np.concatenate([np.zeros((len(block), 1)), np.cumsum(block ** 2, axis=1)], axis=1)
        shifted = energy[:, lags + window] - energy[:, lags]
        difference = np.maximum(shifted[:, :1] + shifted - 2 * cross, 0)
        normal = np.ones_like(difference)
        normal[:, 1:] = difference[:, 1:] * lags[1:] / np.maximum(np.cumsum(difference[:, 1:], axis=1), 1e-12)
        for row, level in zip(normal, np.sqrt(shifted[:, 0] / window)):
            lag = None if level < quiet else _yin_lag(row, shortest, longest)
            out.append(None if lag is None else round(float(rate / lag), 2))
    return out


def vad(samples, rate, fps, frames):
    size = max(int(round(rate * 0.04)), int(round(rate / fps)))
    rms = np.concatenate([np.sqrt((block ** 2).mean(axis=1)) for _, block in _blocks(samples, rate, fps, frames, size)])
    if float(rms.max()) <= 1e-6:
        return [0] * frames, None
    db = 20 * np.log10(np.maximum(rms, 1e-9) / rms.max())
    floor = max(float(np.percentile(db, 10)), -VAD_RANGE_DB)
    if floor + VAD_ON_DB > 0:                       # 静かな所が無い（ずっと鳴っている）
        return [1] * frames, floor
    out, on, last = [], False, 0
    for i, value in enumerate(db):
        if value >= floor + VAD_ON_DB or (on and value >= floor + VAD_OFF_DB):
            on, last = True, i
        elif on and (i - last) / fps > VAD_HOLD_S:
            on = False
        out.append(int(on))
    return out, floor


def measure(samples, rate, fps, frames, names, f0_hz=None):
    """({名前: 並び}, {名前: 測り方})。"""
    band = tuple(float(v) for v in (f0_hz or F0_HZ))
    if len(band) != 2 or not all(map(math.isfinite, band)) or not 30 <= band[0] < band[1] <= rate / 4:
        raise PipelineError(f"--f0-hz は 30 以上 {rate / 4:g} 以下の 低い Hz < 高い Hz にしてください: {list(band)}")
    values, method = {}, {}
    for name in choose(names):
        if name == "flux":
            values[name], method[name] = flux(samples, rate, fps, frames), {"estimated": False, "level": "log_rise_p98"}
        elif name == "chroma":
            values[name], method[name] = chroma(samples, rate, fps, frames), {"estimated": False, "level": "frame_max", "first": "C"}
        elif name == "f0":
            values[name], method[name] = f0(samples, rate, fps, frames, band), {"estimated": True, "method": "yin", "limit": YIN_LIMIT,
                                                                                "band_hz": list(band)}
        else:
            values[name], floor = vad(samples, rate, fps, frames)
            method[name] = {"estimated": True, "method": "level_over_floor", "floor_db": None if floor is None else round(floor, 2),
                            "on_db": VAD_ON_DB, "off_db": VAD_OFF_DB, "hold_s": VAD_HOLD_S}
    return values, method
