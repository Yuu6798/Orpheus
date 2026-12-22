"""Deterministic, local musical evidence. No song-specific labels or trained weights."""

import math

from ..format_id import format_name
from ..validate import require
from .common import integer

SCHEMA = "story-structure/1"
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
CHORDS = tuple(root + quality for quality in ("", "m") for root in NOTES)
BANDS = (250, 2000)


def _spectrum(mono, rate, starts, ends):
    """Stream Hann windows in small batches. Magnitude peaks, not FFT bin counts, vote for notes."""
    import numpy as np

    n = max(64, round(rate * 0.375))
    fft_n = 1 << n.bit_length()
    w = np.hanning(n)
    freq = np.fft.rfftfreq(fft_n, 1 / rate)
    pitch = np.flatnonzero((freq >= 48) & (freq < min(2100, rate * 0.48)))
    floor = 1e-14
    for a in range(0, len(starts), 48):
        centers = (starts[a : a + 48] + ends[a : a + 48]) // 2
        frames = np.zeros((len(centers), n))
        for row, center in zip(frames, centers, strict=True):
            left = center - n // 2
            lo, hi = max(left, 0), min(left + n, len(mono))
            row[lo - left : hi - left] = mono[lo:hi]
        mag = np.abs(np.fft.rfft(frames * w, n=fft_n, axis=1))
        mag[:, 0] = 0
        energy = mag * mag
        total = energy.sum(axis=1).clip(min=floor)
        level = np.sqrt(2 * total / (fft_n * np.square(w).sum()))
        centroid = (energy * freq).sum(axis=1) / total
        low, mid = (energy[:, : np.searchsorted(freq, h)].sum(axis=1) / total for h in BANDS)
        bands = np.stack([low, mid - low, 1 - mid], axis=1).clip(0, 1)
        flat = np.exp(np.log(energy[:, 1:] + floor).mean(axis=1)) / (energy[:, 1:].mean(axis=1) + floor)
        # Quadratic interpolation of log magnitude keeps low fundamentals in tune.
        l, c, r = (mag[:, pitch + d] for d in (-1, 0, 1))
        active = (c > l) & (c >= r) & (c >= mag.max(axis=1, keepdims=True) * 0.035)
        rows, peaks = np.nonzero(active)
        chroma = np.zeros((len(centers), 12))
        if rows.size:
            u, v, z = (np.log(x[rows, peaks] + floor) for x in (l, c, r))
            shift = (0.5 * (u - z) / np.minimum(-floor, u - 2 * v + z)).clip(-0.5, 0.5)
            hz = (pitch[peaks] + shift) * rate / fft_n
            midi = 69 + 12 * np.log2(hz / 440)
            weights = c[rows, peaks] ** 0.7 * (1 - abs(midi - np.rint(midi)))
            np.add.at(chroma, (rows, np.rint(midi).astype(int) % 12), weights)
        chroma /= np.linalg.norm(chroma, axis=1, keepdims=True).clip(min=floor)
        for i in range(len(centers)):
            yield level[i], centroid[i], bands[i], flat[i], chroma[i]


def _estimate(chroma, flatness, silent):
    """The margin measures separation of templates, not a calibrated probability."""
    if silent or flatness > 0.18:
        return "N", 0.0
    scores = []
    for third in (4, 3):
        for root in range(12):
            triple = (chroma[root], chroma[(root + third) % 12], chroma[(root + 7) % 12])
            scores.append((sum(triple) / math.sqrt(3), min(triple)))
    best, second = sorted(range(24), key=lambda i: -scores[i][0])[:2]
    fit, weak = scores[best]
    margin = fit - scores[second][0]
    if weak < 0.13 or fit < 0.70 or margin < 0.055:
        return "N", 0.0
    return CHORDS[best], round(min(1.0, float(fit * 3 * margin)), 4)


def _distance(x, y):
    import numpy as np

    pitch = np.linalg.norm(x[..., :12] - y[..., :12], axis=-1) / math.sqrt(2)
    color = np.linalg.norm(x[..., 12:17] - y[..., 12:17], axis=-1) / math.sqrt(3)
    level = abs(x[..., 17] - y[..., 17])
    return (0.47 * pitch + 0.33 * color + 0.20 * level).clip(0, 1)


def _contrast(features, width):
    import numpy as np

    n = len(features)
    prefix = np.vstack([np.zeros(features.shape[1]), features.cumsum(axis=0)])
    i = np.arange(1, n)
    step = np.minimum(np.minimum(i, n - i), width)
    before = (prefix[i] - prefix[i - step]) / step[:, None]
    after = (prefix[i + step] - prefix[i]) / step[:, None]
    return np.r_[0.0, _distance(before, after) * np.sqrt(step / width)]


def _peaks(scores, minimum, spacing):
    import numpy as np

    median = np.median(scores)
    threshold = max(minimum, float(median + 1.45 * np.median(abs(scores - median))))
    candidates = [
        i
        for i in range(spacing, len(scores) - spacing + 1)
        if scores[i] >= threshold
        and scores[i] > scores[i - 1]
        and (i + 1 == len(scores) or scores[i] >= scores[i + 1])
    ]
    blocked = bytearray(len(scores))
    selected = []
    for i in sorted(candidates, key=lambda i: -scores[i]):
        if not blocked[i]:
            selected.append(i)
            blocked[i - spacing + 1 : i + spacing] = b"\1" * (spacing * 2 - 1)
    return sorted(selected)


def _sections(bins, features, rate, frames, broad):
    import numpy as np

    spacing = 4 * rate
    starts = [0, *_peaks(broad, 0.115, spacing), len(bins)]
    out = []
    signatures = []
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        item = {
            "start": bins[a]["frame"],
            "end": bins[b]["frame"] if b < len(bins) else frames,
            "strength": round(float(broad[a]), 4),
            "repeat_of": None,
            "similarity": None,
        }
        # Compare the progression through quarters, not just the average chord histogram.
        if b - a >= spacing and any(row["level_db"] > -65 for row in bins[a:b]):
            parts = np.stack([x.mean(axis=0) for x in np.array_split(features[a:b], 4)])
            matches = [
                (float(_distance(parts, sig).mean()), k)
                for k, length, sig in signatures
                if 0.72 <= (b - a) / length <= 1.38
            ]
            if matches:
                dist, k = min(matches)
                if dist <= 0.13:
                    item.update(repeat_of=k, similarity=round(1 - dist, 4))
            signatures.append((i, b - a, parts))
            if len(signatures) > 128:
                signatures.pop(0)
        out.append(item)
    return out


def measure(mono, rate, fps, frames):
    """Quarter-second descriptors indexed on the original frame clock; no guessed verse labels."""
    import numpy as np

    hz = min(4, fps)
    ticks = np.arange(((frames - 1) * hz) // fps + 1)
    frame = np.rint(ticks * fps / hz).astype(int)
    # Include a final partial interval if its start rounds down inside the track.
    nxt = round(len(frame) * fps / hz)
    if nxt < frames:
        frame = np.r_[frame, nxt]
    edges = np.r_[np.rint(frame * rate / fps).astype(int), len(mono)]
    bins, features = [], []
    for f, (level, centroid, bands, flat, chroma) in zip(
        frame, _spectrum(mono, rate, edges[:-1], edges[1:]), strict=True
    ):
        db = float(max(-120, 20 * math.log10(max(level, 1e-6))))
        silent = db < -65
        if silent:
            centroid, flat = 0, 0
            chroma[:] = 0
            bands[:] = 0
        chord, separation = _estimate(chroma, flat, silent)
        bins.append(
            {
                "frame": int(f),
                "level_db": round(db, 2),
                "chord": chord,
                "confidence": separation,
                "chroma": np.round(chroma, 3).tolist(),
                "centroid_hz": round(float(centroid), 1),
                "bands": np.round(bands, 4).tolist(),
                "flatness": round(float(flat), 4),
            }
        )
        features.append(
            [
                *(chroma if flat <= 0.18 else np.zeros(12)),
                *bands,
                min(1, math.log1p(centroid) / math.log1p(rate / 2)),
                flat,
                min(1, max(0, (db + 65) / 65)),
            ]
        )
    array = np.array(features)
    local = _contrast(array, hz)
    broad = 0.7 * _contrast(array, 4 * hz) + 0.3 * local
    transitions = [
        {"frame": bins[i]["frame"], "strength": round(float(local[i]), 4)}
        for i in _peaks(local, 0.115, max(1, hz // 2))
    ]
    return {
        "schema": SCHEMA,
        "steps_hz": hz,
        "band_edges_hz": list(BANDS),
        "bins": bins,
        "sections": _sections(bins, array, hz, frames, broad),
        "transitions": transitions,
    }


def validate(obj, timing):
    require(
        isinstance(obj, dict)
        and format_name(obj) == SCHEMA
        and obj.get("steps_hz") == min(4, timing["fps"])
        and obj.get("band_edges_hz") == list(BANDS),
        "構造解析の形式が異なります",
    )

    def unit(x):
        return type(x) in (int, float) and 0 <= x <= 1

    def rows(name, required=True):
        data = obj.get(name)
        require(isinstance(data, list) and (not required or data), f"{name} の配列を確認してください")
        prev = -1
        for row in data:
            require(
                isinstance(row, dict) and prev < integer(row.get("frame"), name) < timing["frames"],
                f"{name} 時刻不正",
            )
            prev = row["frame"]
            yield row

    for i, row in enumerate(rows("bins")):
        require(
            row["frame"] == round(i * timing["fps"] / obj["steps_hz"])
            and row.get("chord") in (*CHORDS, "N")
            and unit(row.get("confidence"))
            and unit(row.get("flatness"))
            and type(row.get("centroid_hz")) in (int, float)
            and 0 <= row["centroid_hz"] <= timing["rate"] / 2
            and type(row.get("level_db")) in (int, float)
            and -120 <= row["level_db"] <= 6,
            "和声・音色の値が不正です",
        )
        for k, n in (("chroma", 12), ("bands", 3)):
            require(isinstance(row.get(k), list) and len(row[k]) == n and all(map(unit, row[k])), f"{k} が不正です")
    require(round(len(obj["bins"]) * timing["fps"] / obj["steps_hz"]) >= timing["frames"], "構造解析が途中までです")
    starts = {r["frame"] for r in obj["bins"]}
    for row in rows("transitions", False):
        require(row["frame"] in starts and unit(row.get("strength")), "変化の記録が不正です")
    require(isinstance(obj.get("sections"), list), "構造区間の配列を確認してください")
    left = 0
    for i, s in enumerate(obj["sections"]):
        require(
            isinstance(s, dict)
            and s.get("start") == left
            and left in starts
            and integer(s.get("end"), "end") > left
            and unit(s.get("strength")),
            "構造区間の並びが不正です",
        )
        if s.get("repeat_of") is not None:
            require(integer(s["repeat_of"], "repeat_of") < i and unit(s.get("similarity")), "反復候補が不正です")
        left = s["end"]
    require(left == timing["frames"], "構造区間の終端が異なります")


def similar_passages(analysis, beats=16, limit=3):
    """Independent beat-aligned similarity hints. Never label a section from this secondary view."""
    import numpy as np

    integer(beats, "beats", 4)
    integer(limit, "limit", 1)
    require("structure" in analysis, "構造解析が必要です")
    ticks = analysis["beat_frames"]
    if len(ticks) < 2 * beats + 1:
        return []
    bins = analysis["structure"]["bins"]
    frames = np.array([r["frame"] for r in bins])
    values = np.array(
        [
            [
                *r["chroma"],
                *r["bands"],
                r["flatness"],
                r["centroid_hz"] / analysis["rate"],
                max(0, (r["level_db"] + 65) / 65),
            ]
            for r in bins
        ]
    )
    # Compare the first and second half of each beat. Uniform or unpitched beds
    # cannot provide sufficient evidence for a repeated melodic passage.
    midpoints = np.array([a + (b - a) * part for a, b in zip(ticks, ticks[1:]) for part in (0.25, 0.75)])
    samples = np.stack([np.interp(midpoints, frames, values[:, d]) for d in range(values.shape[1])], axis=1)
    windows = []
    for j in range(0, len(ticks) - beats, max(1, beats // 4)):
        block = samples[2 * j : 2 * (j + beats)]
        if (
            np.mean(np.linalg.norm(block[:, :12], axis=1)) < 0.35
            or np.linalg.norm(np.std(block[:, :12], axis=0)) < 0.22
        ):
            continue
        windows.append((j, block))
    # At most 256 earlier windows per query. Compare true ordering with rotated controls.
    candidates = []
    for index, (j, block) in enumerate(windows):
        earlier = [(i, a) for i, a in windows[max(0, index - 256) : index] if i + beats <= j]
        if not earlier:
            continue
        distances = _distance(np.stack([a for _, a in earlier]), block).mean(axis=1)
        best = int(distances.argmin())
        i, other = earlier[best]
        distance = float(distances[best])
        if distance > 0.27:
            continue
        rotated = np.stack([np.roll(block, shift, axis=0) for shift in range(2, 2 * beats, 2)])
        baseline = float(np.median(_distance(rotated, other).mean(axis=1)))
        if baseline - distance >= 0.035:
            candidates.append((distance - baseline, distance, i, j, baseline))
    used, result = [], []
    for delta, distance, i, j, baseline in sorted(candidates):
        if any(abs(k - t) < beats for t in used for k in (i, j)):
            continue
        result.append(
            {
                "first": [ticks[i], ticks[i + beats]],
                "second": [ticks[j], ticks[j + beats]],
                "beats": beats,
                "distance": round(distance, 5),
                "shift_median": round(baseline, 5),
                "advantage": round(-delta, 5),
                "status": "candidate",
            }
        )
        used.extend((i, j))
        if len(result) >= limit:
            break
    return result
