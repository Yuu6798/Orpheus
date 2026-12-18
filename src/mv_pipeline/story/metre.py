"""Beat and phrase hints for optional planning. The sealed analysis clock is never edited."""

import numpy as np


def _smooth(values, radius):
    x = np.arange(-radius, radius + 1) / (radius * 0.5)
    kernel = np.exp(-0.5 * x * x)
    return np.convolve(np.pad(values, radius, mode="edge"), kernel / kernel.sum(), "valid")


def _scale(values):
    return np.minimum(1, values / max(1e-7, np.quantile(values, 0.97)))


def _contrast(frames, bins, rate, values):
    """Distance between equal windows on both sides of an instant."""

    def at(seconds):
        size = max(1, round(seconds * rate))
        pad = np.pad(values, ((size, size), (0, 0)), mode="edge")
        sums = np.vstack((np.zeros(values.shape[1]), np.cumsum(pad, axis=0)))
        delta = (sums[2 * size :] - 2 * sums[size:-size] + sums[: -2 * size]) / size
        return _scale(np.interp(frames, bins, np.linalg.norm(delta[:-1], axis=1)))

    return at


def _attacks(bins, pos, frames, rate):
    """Rise of mid/high-band energy. This does not identify a singer or instrument."""
    size = max(1, round(0.5 * rate))
    bands = np.array([u["bands"] for u in bins])
    level = np.array([u["level_db"] for u in bins])

    def rise(values):
        sums = np.cumsum(np.r_[0.0, np.pad(values, (size, size), mode="edge")])
        delta = (sums[2 * size :] - 2 * sums[size:-size] + sums[: -2 * size])[:-1] / size
        return _scale(np.interp(frames, pos, delta.clip(min=0)))

    mid = rise(np.clip(level + 10 * np.log10(bands[:, 1].clip(min=0.0001)), -55, 0))
    high = rise(np.clip(level + 10 * np.log10(bands[:, 2].clip(min=0.0001)), -60, 0))
    return high, 0.55 * mid + 0.25 * high + 0.20 * rise(bands[:, 1])


def _follow(raw, pulse):
    """Track a slowly changing offset to an estimated beat on a circle of 16 phases."""
    period = (raw[-1] - raw[0]) / (len(raw) - 1)
    shift = np.arange(16) / 16
    positions = raw[:, None] + shift * period
    evidence = np.interp(positions, np.arange(len(pulse)), pulse)
    scores = np.zeros(16)
    distance = (shift[:, None] - shift + 0.5) % 1 - 0.5
    penalty = 25 * distance**2
    path = np.empty((len(raw), 16), dtype=np.int16)
    for i, row in enumerate(evidence):
        steps = scores[:, None] - penalty
        path[i] = steps.argmax(axis=0)
        scores = steps.max(axis=0) + row
    best = int(scores.argmax())
    phases = np.empty(len(raw))
    for i in range(len(raw) - 1, -1, -1):
        phases[i] = shift[best]
        best = path[i, best]
    beats = raw + period * np.unwrap(phases, period=1)
    if beats[0] >= period:
        beats = np.r_[np.arange(beats[0] - period, 0, -period)[::-1], beats]
    if beats[-1] + period < len(pulse):
        beats = np.r_[beats, np.arange(beats[-1] + period, len(pulse), period)]
    return np.unique(np.rint(beats[(beats >= 0) & (beats <= len(pulse) - 1)]).astype(int))


def _bar_vectors(bars, end, bins, pos):
    n = len(bars)
    values = np.array([[*r["chroma"], *r["bands"], r["centroid_hz"] / 4500, r["level_db"] / 40] for r in bins])
    times = bars[:, None] + np.arange(8) * np.diff(np.r_[bars, end])[:, None] / 8
    x = np.stack([np.interp(times, pos, f) for f in values.T], axis=2).reshape(n, -1)
    x -= x.mean(axis=0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    return x


def _returns(x):
    """Reward passages with similar following bars but different lead-ins.

    At most 256 neighbours on either side per query. Keep memory bounded even
    for long recordings. Compare all offsets with the same centred features.
    """
    n = len(x)
    result = np.empty(n)
    padded = np.pad(x, ((2, 2), (0, 0)))
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        lo, hi = max(0, start - 256), min(n, stop + 256)
        sim = padded[start : stop + 4] @ padded[lo : hi + 4].T
        hits = 0.50 * sim[2:-2, 2:-2] + 0.32 * sim[3:-1, 3:-1] + 0.18 * sim[4:, 4:]
        hits -= 0.55 * sim[1:-3, 1:-3] + 0.25 * sim[:-4, :-4]
        dist = np.abs(np.arange(start, stop)[:, None] - np.arange(lo, hi))
        hits[(dist < 4) | (dist > 256)] = 0
        result[start:stop] = np.partition(hits, -3, axis=1)[:, -3:].mean(axis=1)
    return result - result.mean()


class Metre:
    def __init__(self, music):
        n = music["frames"]
        radius = max(1, round(0.10 * music["fps"]))
        rise = np.maximum(0, np.diff(music["rms"], prepend=0))
        self.pulse = 0.68 * _scale(_smooth(music["onset"], radius)) + 0.32 * _scale(_smooth(rise, radius))
        info = music["structure"]
        bins = info["bins"]
        pos = [row["frame"] for row in bins]
        spectra = np.array(
            [[*r["bands"], r["flatness"], min(1, (65 + r["level_db"]) / 50), r["centroid_hz"] / 6000] for r in bins]
        )
        args = (np.arange(n), pos, info["steps_hz"])
        harmony = _contrast(*args, np.array([r["chroma"] for r in bins]))
        tone = _contrast(*args, spectra)
        self.harmony = 0.6 * harmony(0.5) + 0.4 * harmony(1)
        self.tone = 0.45 * tone(0.5) + 0.30 * tone(1.3) + 0.25 * tone(3)
        self.phrase = 0.40 * harmony(3) + 0.35 * tone(4) + 0.25 * harmony(1.5)
        raw = np.array(music["beat_frames"], dtype=int)
        beats, bars = raw, np.array(music["downbeat_frames"], dtype=int)
        grid = music.get("grid")
        size = grid.get("beats_per_bar", 4) if isinstance(grid, dict) else 4
        self.source = "original"
        # Manual grids, missing pulses and short fragments retain their supplied timing.
        if (
            music.get("beat_source") == "estimated"
            and type(size) is int
            and 2 <= size <= 12
            and len(raw) >= 4 * size
            and np.ptp(self.pulse) > 1e-6
        ):
            proposed = _follow(raw, self.pulse)
            if len(proposed) >= 3 * size:
                accent = 0.70 * self.pulse + self.harmony + 0.85 * self.tone + 0.60 * self.phrase
                means = [np.mean(accent[proposed[j::size]]) for j in range(size)]
                if np.ptp(means) > 1e-6:
                    beats = proposed
                    bars = beats[int(np.argmax(means)) :: size]
                    self.source = "tracked"
        self.beat = np.zeros(n)
        self.bar = np.zeros(n)
        self.pair = np.zeros(n)
        self.beat[beats] = 1
        self.bar[bars] = 1
        self.high, upper = _attacks(bins, pos, np.arange(n), info["steps_hz"])
        self.pickup = np.zeros(n)
        self.pickup[beats[:-1]] = self.bar[beats[1:]] * (0.30 + 0.70 * upper[beats[:-1]])
        self.vectors = None
        if len(bars) >= 8:
            changes = (0.45 * self.pulse + self.harmony + self.tone + 0.60 * self.phrase)[bars]
            self.vectors = _bar_vectors(bars, n, bins, pos)
            returns = _returns(self.vectors)
            signs = (-1.0) ** np.arange(len(bars))
            tendency = _smooth((changes - changes.mean() + 2 * returns) * signs, 10) * signs
            self.pair[bars] = 0.5 + 0.5 * np.tanh(5 * tendency)

    def recurrence(self, prior):
        """Compare equally named beginnings, never infer a form from the audio alone."""
        result = {}
        if self.vectors is None or len(self.vectors) < 32:
            return result
        bars = np.flatnonzero(self.bar)
        centres = np.cumsum([0, *[row["units"] for row in prior]])
        centres = centres * len(self.bar) / centres[-1]
        scale = len(self.bar) / len(prior)
        groups = {}
        for k, row in enumerate(prior):
            form = row.get("form")
            if k and form and form[0] in ("verse", "pre", "bridge", "chorus"):
                groups.setdefault(form[0], []).append(k)
        # At most 64 nearby bars per occurrence, two neighbours on either side.
        # Do not infer alternatives near a truncated end of the recording.
        x = np.pad(self.vectors, ((2, 0), (0, 0)))
        width = 16

        def region(k):
            mid = int(np.searchsorted(bars, centres[k]))
            candidates = np.arange(max(0, mid - 32), min(len(bars) - width + 1, mid + 32))
            return candidates[np.abs(bars[candidates] - centres[k]) <= 1.4 * scale]

        for keys in groups.values():
            for j, k in enumerate(keys):
                region_k = region(k)
                if not len(region_k):
                    continue
                for other in keys[j + 1 : j + 3]:
                    region_o = region(other)
                    if not len(region_o):
                        continue
                    a, b = int(region_k[0]), int(region_o[0])
                    na, nb = len(region_k), len(region_o)
                    sim = x[a : a + na + width + 1] @ x[b : b + nb + width + 1].T
                    before = (sim[:na, :nb] + sim[1 : na + 1, 1 : nb + 1]) * 0.5
                    after = np.mean([sim[d : d + na, d : d + nb] for d in range(2, 2 + width)], axis=0)
                    strength = after - 0.55 * before
                    strength[(after <= 0.42) | (region_o - region_k[:, None] <= width)] = 0
                    for index, positions, opposite, goal, values in (
                        (k, region_k, region_o, centres[other], strength),
                        (other, region_o, region_k, centres[k], strength.T),
                    ):
                        penalty = 0.18 * ((bars[opposite] - goal) / scale) ** 2
                        confidence = np.clip(((values - penalty).max(axis=1) - 0.30) / 0.25, 0.0, 1.0)
                        if np.any(confidence):
                            table = result.setdefault(index, {})
                            for f, v in zip(bars[positions], confidence, strict=True):
                                if v > 0:
                                    table[int(f)] = max(table.get(int(f), 0.0), float(v))
        return result

    def evidence(self, frame):
        return {
            "metre_source": self.source,
            "metre_beat": bool(self.beat[frame]),
            "metre_bar": bool(self.bar[frame]),
            "pair": round(float(self.pair[frame]), 5),
            "pickup": round(float(self.pickup[frame]), 5),
            "high_rise": round(float(self.high[frame]), 5),
            "phrase": round(float(self.phrase[frame]), 5),
        }
