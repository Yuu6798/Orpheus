"""Conservative local acoustic proposals for a word with known reading and times."""

import math
from collections import Counter

import numpy as np

from .validate import require

MAX_SHIFT = 0.080
HOP = 0.004
NEAR = 2 * HOP + 1e-9  # Include the exact 8 ms endpoint despite binary round-off.


def _read(src, start, stop):
    """Read just the search window. Keep channels separate, including opposite phase pairs."""
    channels, width = src.getnchannels(), src.getsampwidth()
    src.setpos(start)
    raw = src.readframes(stop - start)
    require(len(raw) == (stop - start) * channels * width, "incomplete PCM WAV")
    if width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(float) - 128
    elif width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        top = octets[:, 2].view(np.int8).astype(np.int32)
        data = ((top * 256 + octets[:, 1]) * 256 + octets[:, 0]).astype(float)
    else:
        data = np.frombuffer(raw, dtype=f"<i{width}").astype(float)
    return data.reshape(-1, channels) / (1 << (8 * width - 1))


def _noise_like(energy):
    return np.exp(np.log(energy).mean(axis=1)) / energy.mean(axis=1) > 0.30


def _attacks(frames, power, level, rate, after_q):
    """Return onset strength and independent support for a lasting change."""
    before, after = power[:-4], power[4:]
    width = frames.shape[-1]
    spectra = np.abs(np.fft.rfft(frames * np.hanning(width), axis=-1))
    rise = np.maximum(0, spectra[4:] - spectra[:-4])
    flux = np.sqrt((rise**2).sum(axis=(1, 2)))
    norm = float(np.sqrt((spectra**2).sum(axis=(1, 2))).max())
    if norm <= 0:
        return np.zeros_like(before), np.zeros_like(before, dtype=bool)
    signal = np.maximum(flux / norm, np.maximum(0, after - before) / level)
    signal[after < 0.18 * level] = 0
    # Stationary broadband noise has a large positive flux even without
    # a transient. Require an energy step if both sides are noise-like.
    # Use the same band up to 8 kHz at higher sample rates. Empty upper
    # bins of a band-limited source would otherwise mask a noisy consonant.
    ceiling = round(8000 * width / rate) + 1
    energy = (spectra[:, :, :ceiling] ** 2).sum(axis=1) + 1e-15
    flat = _noise_like(energy)
    signal[flat[:-4] & flat[4:] & (after - before < 0.5 * level)] = 0
    # A transient over a sustained note can dominate spectral flux. Check
    # whether the earlier spectrum gives way or the new level persists.
    late = np.minimum(np.arange(len(signal)) + 10, len(power) - 1)
    prior, follow = spectra[:-4], spectra[late]
    lost = np.sum(np.maximum(0, prior - follow) ** 2, axis=(1, 2))
    original = np.sum(prior**2, axis=(1, 2))
    sustained = (power[late] >= 0.55 * after) & ((power[late] >= 1.75 * before) | (lost >= 0.35**2 * original))
    if not after_q:
        # If a voiced sound gives way to new broadband energy, time its
        # onset, not the following return to a vowel within 64 ms.
        narrow = energy[:, : round(4000 * width / rate) + 1]
        noisy = flat | _noise_like(narrow)
        high = energy[:, round(1250 * width / rate) :].sum(axis=1)
        fall = np.sqrt(np.sum(np.maximum(0, prior - spectra[4:]) ** 2, axis=(1, 2)))
        # A single discontinuity at the edge of silence also creates a brief
        # burst of high frequencies. Look again two hops (8 ms) later.
        second = np.minimum(np.arange(len(signal)) + 6, len(power) - 1)
        switch = (
            ~noisy[:-4]
            & noisy[4:]
            & (high[4:] > 3 * high[:-4])
            & (high[second] > 0.2 * high[4:])
            & (fall > 0.5 * norm)
            & (after > 0.16 * before)
            & (power[late] > 0.15 * level)
        )
        if switch.any():
            signal[switch] = np.maximum(signal[switch], fall[switch] / norm)
            sustained[switch] = True
            following = np.zeros_like(switch)
            for j in np.flatnonzero(switch):
                following[j + 2 : j + 17] = True
            signal[following & noisy[:-4] & ~noisy[4:]] = 0
    return signal, sustained


def _consonants(frames, power, level, rate, close, after_q):
    """Prefer the start of the consonant to the louder return of voicing."""
    before, after = power[:-4], power[4:]
    index = np.arange(len(before))
    early = power[np.maximum(index - 6, 0)]
    follow = np.minimum(index + 7, len(power) - 1)
    late = power[follow]
    width = frames.shape[-1]
    spectra = np.abs(np.fft.rfft(frames * np.hanning(width), axis=-1))
    band = spectra[:, :, : round(8000 * width / rate) + 1]
    left, right = band[:-4], band[4:]

    def rms(s):
        return np.sqrt(np.sum(s * s, axis=(1, 2)))

    scale = max(1e-9, float(rms(band).max()))
    lost = rms(np.maximum(0, left - right)) / scale
    drop = np.maximum(0, before - after) / level
    prior = np.minimum(early, before)
    # Over accompaniment the low frequencies can remain almost unchanged
    # through closure. Give disappearing vocal harmonics a second vote.
    onset = np.maximum(drop, 0.35 * drop + 0.75 * lost)
    stable = (prior >= 0.35 * level) & (after < 0.82 * prior) & (late < 0.90 * prior)
    onset[~stable] = 0
    noisy = _noise_like((band**2).sum(axis=1) + 1e-15)
    # On stationary noise a short spectral fluctuation can look like
    # the change of a fricative. Require a tonal side or an energy gap.
    if noisy.mean() > 0.80 and power.min() > 0.33 * level:
        return np.zeros_like(before), np.zeros_like(before, dtype=bool)
    if close:
        return onset, stable

    # A broad fricative may replace a vowel at comparable loudness.
    hiss = ~noisy[:-4] & ~noisy[np.maximum(index - 4, 0)] & noisy[4:] & noisy[follow]
    onset = np.maximum(onset, np.where(hiss & (early > 0.45 * level), lost, 0))
    rise = np.maximum(0, after - before) / level
    change = rms(np.maximum(0, right - left)) / scale
    sustained = (late > 0.4 * level) & (late > 0.65 * after)
    rise = np.maximum(rise, 0.6 * rise + 0.4 * change)
    if after_q:
        return np.maximum(rise, change), sustained
    # Only infer an independent release if the consonant did not start
    # earlier in the same window. Reject coincident beats and short clicks.
    rise[(early > 0.33 * level) | (before > 0.4 * level)] = 0
    for i in np.flatnonzero(onset > 0.32):
        rise[i + 1 : i + 30] = 0
    # An abrupt, sustained change of voicing with no intervening gap.
    swap = (prior > 0.45 * level) & ~noisy[:-4] & ~noisy[4:]
    swap &= (lost > 0.64) & (change > 0.64) & (late > 0.55 * level)
    later = rms(np.maximum(0, left - band[follow])) / scale
    shift = np.where(swap & (later > 0.6), np.minimum(lost, change), 0)
    evidence = np.maximum(onset, shift)
    return np.maximum(evidence, rise), (evidence >= rise) | sustained


def _voicing_returns(power, level, count):
    """Require a sustained sound after a consonant. Exclude isolated pulses and terminal fades."""
    # A 36 ms run starting 24..148 ms after the candidate. Search
    # only inside the supplied word, never in the following word.
    if len(power) < 10:
        return np.zeros(count, dtype=bool)
    steady = np.lib.stride_tricks.sliding_window_view(power, 10).min(axis=1)
    possible = np.lib.stride_tricks.sliding_window_view(np.pad(steady, (0, 48)), 32)
    return possible[10 : 10 + count].max(axis=1) >= 0.45 * level


def _peaks(src, start, end, center, radius, close, after_q, singing=False, expect_voice=True):
    """Measure a local fall into closure, or a sharp positive spectral change at release."""
    rate = src.getframerate()
    hop = round(rate * HOP)
    width = 4 * hop
    left = max(math.ceil(start * rate), round((center - radius) * rate) - 2 * width)
    right = min(math.floor(end * rate), round((center + radius) * rate) + 2 * width)
    if right - left < width * 3:
        return []
    # Additional context only confirms candidates. It must not change
    # the peak threshold, its local normalization, or the search radius.
    stop = min(math.floor(end * rate), right + 42 * hop) if singing and expect_voice else right
    data = _read(src, left, stop)
    frames = np.lib.stride_tricks.sliding_window_view(data, width, axis=0)[::hop]
    power = np.sqrt(np.mean(frames**2, axis=(1, 2)))
    context = power
    count = (right - left - width) // hop + 1
    frames, power = frames[:count], power[:count]
    level = float(power.max())
    if level < 0.001:
        return []
    # Compare windows 16 ms apart, stamped at the shared edge. A sustained
    # vowel should not produce a new boundary just because it has a high RMS.
    before, after = power[:-4], power[4:]
    if singing:
        signal, sustained = _consonants(frames, power, level, rate, close, after_q)
        if expect_voice:
            sustained &= _voicing_returns(context, level, len(signal))
    elif close:
        signal = np.maximum(0, before - after) / level
        signal[after > 0.55 * level] = 0
        # The tail of a click in silence is not closure of a sustained sound.
        early = power[np.maximum(np.arange(len(signal)) - 6, 0)]
        sustained = (early >= 0.5 * before) & (after < 0.65 * early)
    else:
        signal, sustained = _attacks(frames, power, level, rate, after_q)
    median = float(np.median(signal))
    floor = max(0.42, median + max(0.16, 4 * float(np.median(np.abs(signal - median)))))
    peaks = []
    for i in range(1, len(signal) - 1):
        if signal[i] < floor or not signal[i - 1] < signal[i] >= signal[i + 1]:
            continue
        seconds = (left + width + i * hop) / rate
        delta = abs(seconds - center)
        if delta <= radius:
            peaks.append((seconds, float(signal[i]) - 0.32 * (delta / radius) ** 2, bool(sustained[i])))
    return sorted(peaks, key=lambda e: -e[1])


def _vowel_change(src, start, end, center, radius):
    """母音から別の母音・撥音へ、声が続いたまま響き（フォルマント）が入れ替わる時刻の候補。山が 1 つに決まるときだけ返す。

    倍音の高さの揺れに引かれないよう、対数の帯にまとめて比べる。返す形は _peaks と同じ (秒, 強さ, 続くか)。
    """
    rate = src.getframerate()
    hop, width = round(rate * HOP), round(rate * 0.040)
    reach = 12                              # 48 ms 離れた窓どうしを比べる（重ならない）
    left = max(math.ceil(start * rate), round((center - radius) * rate) - width // 2 - 2 * reach * hop)
    right = min(math.floor(end * rate), round((center + radius) * rate) + width // 2 + 2 * reach * hop)
    if right - left < width + 2 * reach * hop:
        return []
    data = _read(src, left, right)
    frames = np.lib.stride_tricks.sliding_window_view(data, width, axis=0)[::hop]
    power = np.sqrt(np.mean(frames**2, axis=(1, 2)))
    if power.min() < max(0.001, 0.25 * power.max()):
        return []                           # 声の切れ目がある所は子音・休みで、母音のつながりではない
    spectra = (np.abs(np.fft.rfft(frames * np.hanning(width), axis=-1)) ** 2).sum(axis=1)
    edges = np.unique(np.round(np.geomspace(250, min(5000, 0.48 * rate), 15) * width / rate).astype(int))
    bands = np.stack([spectra[:, a:b].mean(axis=1) for a, b in zip(edges, edges[1:])], axis=1)
    bands = np.log(bands + 1e-3 * bands.max())
    bands -= bands.mean(axis=1, keepdims=True)
    apart = np.sqrt(((bands[2 * reach :] - bands[: -2 * reach]) ** 2).mean(axis=1))
    level = np.sqrt((bands**2).mean())
    signal = apart / max(level, 1e-9)
    # 48 ms 先と前で差が続く区間の中央を境とする。
    best = int(signal.argmax())
    if signal[best] < 0.55:
        return []
    near = signal >= 0.8 * signal[best]
    first = last = best
    while first > 0 and near[first - 1]:
        first -= 1
    while last + 1 < len(near) and near[last + 1]:
        last += 1
    outside = np.concatenate([signal[: max(0, first - 4)], signal[last + 5 :]])
    if first == 0 or last == len(signal) - 1 or (outside.size and outside.max() > 0.75 * signal[best]):
        return []
    seconds = (left + width / 2 + ((first + last) / 2 + reach) * hop) / rate
    if abs(seconds - center) > radius:
        return []
    return [(seconds, min(1.0, float(signal[best])) - 0.32 * ((seconds - center) / radius) ** 2, True)]


def _path(layers, step):
    """Shortest path on a word. Preserve exact endpoints and at least 45% of each equal duration."""
    previous = {layers[0][0][0]: 0.0}
    links = []
    for layer in layers[1:]:
        back, scores = {}, {}
        for time, evidence in layer:
            options = [
                (cost + 0.45 * ((time - prior) / step - 1) ** 2 - evidence, prior)
                for prior, cost in previous.items()
                if time - prior >= step * 0.45
            ]
            if options:
                scores[time], back[time] = min(options)
        previous = scores
        links.append(back)
    value = layers[-1][0][0]
    path = [value]
    for back in reversed(links):
        value = back[value]
        path.append(value)
    return list(reversed(path))


def _vowel_pairs(sounds):
    """A bare vowel after a vowel nucleus. Equal vowels do not imply equal note lengths."""
    pairs = {}
    for i, (left, right) in enumerate(zip(sounds, sounds[1:]), 1):
        if left[-1] in "aiueo" and right in ("a", "i", "u", "e", "o"):
            kind = "same" if left[-1] == right else "different"
            pairs.setdefault(kind, []).append(i)
    return pairs


class Snap:
    def __init__(self, src, *, singing=False, max_shift=MAX_SHIFT, vowels=False):
        self.src = src
        self.singing = singing
        self.vowels = vowels
        self.max_shift = max_shift
        require(0.010 <= max_shift <= 0.300, "--snap-max-ms は 10〜300 の範囲で指定してください")
        require(
            4000 <= src.getframerate() <= 384000
            and src.getnchannels() in (1, 2)
            and src.getsampwidth() in (1, 2, 3, 4)
            and src.getnframes() > 0,
            ("--singing-snap" if singing else "--acoustic-snap") + " にはモノラルかステレオの PCM WAV が必要です",
        )
        _read(src, src.getnframes() - 1, src.getnframes())
        self.counts = Counter()
        self.moves = []
        self.vowel_review = []

    def align(self, line, word, sounds, edges, interpolated):
        if len(sounds) < 2:
            return edges
        if self.singing and (pairs := _vowel_pairs(sounds)):
            self.vowel_review.append({"line": line, "word": word, **pairs})
        start, end = edges[0], edges[-1]
        step = (end - start) / len(sounds)
        radius = min(self.max_shift, 0.4 * step)
        if interpolated or end * self.src.getframerate() > self.src.getnframes() + 0.5 or step < 0.060:
            kind = "interpolated" if interpolated else "short" if step < 0.060 else "outside_audio"
            self.counts[kind] += len(sounds) - 1
            return edges
        layers = [[(start, 0.0)]]
        labels = []
        for i, center in enumerate(edges[1:-1], 1):
            sound = sounds[i]
            after_q = sounds[i - 1] == "Q"
            close = not after_q and (sound == "Q" or sound.startswith(("m", "b", "p", "M")))
            options = [(center, 0.0)]
            if not after_q and sound.lower() in ("a", "i", "u", "e", "o", "n"):
                same = sounds[i - 1][-1].lower() == sound.lower()
                found = [] if same or not self.vowels else _vowel_change(self.src, start, end, center, radius)
                if found and abs(found[0][0] - center) > NEAR and found[0][1] >= 0.28:
                    labels.append("vowel")
                    options.append((found[0][0], found[0][1] - 0.20))
                else:
                    labels.append("already_near" if found and abs(found[0][0] - center) <= NEAR else "vowel_or_n")
            else:
                peaks = _peaks(
                    self.src, start, end, center, radius, close, after_q,
                    singing=self.singing, expect_voice=sound != "Q",
                )
                if not peaks or peaks[0][1] < 0.28:
                    labels.append("weak")
                # Two hops cover alignment uncertainty in the adjacent FFT windows.
                elif abs(peaks[0][0] - center) <= NEAR:
                    labels.append("already_near")
                elif any(abs(t - peaks[0][0]) > 0.016 and score > peaks[0][1] - 0.10 for t, score, _ in peaks[1:]):
                    labels.append("ambiguous")
                elif not peaks[0][2]:
                    labels.append("transient")
                else:
                    kind = "consonant" if self.singing and not after_q else "attack"
                    labels.append("closure" if close else kind)
                    options.extend(
                        (t, score - 0.20)
                        for t, score, keep in peaks[:3]
                        if keep and score >= 0.28 and abs(t - center) > NEAR
                    )
            layers.append(options)
        path = _path([*layers, [(end, 0.0)]], step)
        for i, kind in enumerate(labels, 1):
            if path[i] != edges[i]:
                self.moves.append(
                    {
                        "line": line,
                        "word": word,
                        "boundary": i,
                        "kind": kind,
                        "from": edges[i],
                        "to": path[i],
                        "delta_ms": round(1000 * (path[i] - edges[i]), 3),
                    }
                )
            else:
                self.counts["spacing" if kind in ("closure", "attack", "consonant", "vowel") else kind] += 1
        return path

    def summary(self):
        review = {}
        if self.vowel_review:
            review["vowel_words"] = len(self.vowel_review)
            review["vowel_boundaries"] = sum(
                len(word.get(key, ())) for word in self.vowel_review for key in ("same", "different")
            )
        return {
            **({"mode": "singing"} if self.singing else {}),
            **review,
            "moved": len(self.moves),
            "retained": sum(self.counts.values()),
            "reasons": dict(self.counts),
            "max_shift_ms": round(self.max_shift * 1000),
            "hop_ms": int(HOP * 1000),
        }
