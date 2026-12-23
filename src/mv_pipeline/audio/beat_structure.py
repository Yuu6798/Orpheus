"""曲の構造の候補（`mv analyze PROJECT --structure`）。区切り・調・和音・小節の頭を推定し、work/structure.json に書く。

値はどれも推定で、確認済みの情報ではない。サビ・A メロなどの意味は付けず、似た区間に同じ文字（A・B…）を付けるだけにする。
`mv audio structure`（拍を使わず、和音・音色の変わり目を細かく拾う）とは別の測り方で、拍ごとの特徴の自己相似から大きな区切りを探す。
analysis.json（contracts/ の形式）には入れない。人が確かめた区切りは、下書きの work/sections.edits.json を直して `mv apply-edits` で入れる。

- 拍ごとの和音の特徴（クロマ）と音色（MFCC）から、拍どうしの似かたの表を作る。
- 区切り: 前後 KERNEL 拍どうしは似ていて、前と後ろは似ていない所（Foote の novelty）の山。区間は最低 MIN_BEATS 拍。
- 同じ文字: 区間の平均の特徴の似かたが SAME 以上の、いちばん似ている前の区間と同じ文字にする。
- 調: 曲全体のクロマと 24 の調の型（Krumhansl）の相関。1 位と 2 位の差も出す（平行調・属調とは差が小さくなりやすい）。
- 和音: 拍ごとに 24 の三和音の型でいちばん近いもの。続く同じ和音は 1 つにまとめる。
- 小節の頭: 4 拍子と仮定し、和音の変わり目が最も集まる拍の位置。決め手の強さ（margin）を添える。
"""
import math

import numpy as np

SCHEMA = "beat-structure/0.1"
RATE, HOP = 22050, 512
KERNEL, MIN_BEATS, SAME, METER = 16, 8, 0.9, 4
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def _unit(rows):
    size = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, size, out=np.zeros_like(rows), where=size > 1e-9)


def _novelty(features):
    """拍ごとの、前後の入れ替わりの大きさ（0 以上）。"""
    half = min(KERNEL, max(2, len(features) // 4))
    similar = features @ features.T
    taper = np.exp(-0.5 * (np.arange(-half + .5, half) / (half / 2)) ** 2)
    sign = np.sign(np.arange(-half + .5, half))
    kernel = np.outer(sign * taper, sign * taper)
    padded = np.pad(similar, half, mode="edge")
    out = np.array([np.sum(padded[i:i + 2 * half, i:i + 2 * half] * kernel) for i in range(len(features))])
    return np.maximum(out, 0) / np.abs(kernel).sum()


def boundaries(features):
    """[(拍の番号, 強さ)]。強い順に、近すぎるものを除いて選び、時刻の順に返す。"""
    curve = _novelty(features)
    if not len(curve) or curve.max() <= 1e-6:
        return []
    floor = max(float(curve.mean() + 0.5 * curve.std()), 0.02)
    peaks = [i for i in range(1, len(curve) - 1) if curve[i] >= curve[i - 1] and curve[i] > curve[i + 1] and curve[i] >= floor]
    chosen: list[int] = []
    for i in sorted(peaks, key=lambda i: -curve[i]):
        if all(abs(i - j) >= MIN_BEATS for j in [0, len(curve), *chosen]):
            chosen.append(i)
    return [(i, float(curve[i])) for i in sorted(chosen)]


def _letter(number):
    return (_letter(number // 26 - 1) if number >= 26 else "") + chr(65 + number % 26)


def group(means):
    """区間の平均の特徴から、似た区間に同じ文字。"""
    letters: list[str] = []
    for i, row in enumerate(means):
        scores = [float(row @ other) for other in means[:i]]
        best = int(np.argmax(scores)) if scores else -1
        letters.append(letters[best] if scores and scores[best] >= SAME else _letter(len(set(letters))))
    return letters


def key(chroma):
    total = chroma.sum(axis=0)
    if total.std() < 1e-9:
        return None
    scores = sorted(((float(np.corrcoef(total, np.roll(profile, tonic))[0, 1]), f"{NAMES[tonic]} {mode}")
                     for mode, profile in (("major", MAJOR), ("minor", MINOR)) for tonic in range(12)), reverse=True)
    return {"name": scores[0][1], "correlation": round(scores[0][0], 4), "second": scores[1][1],
            "margin": round(scores[0][0] - scores[1][0], 4)}


def chords(chroma, edges):
    """拍ごとの三和音。音の無い拍は None。"""
    shapes = [(0, 4, 7), (0, 3, 7)]
    templates = np.array([[float((note - tonic) % 12 in shape) for note in range(12)] for shape in shapes for tonic in range(12)])
    names = [NAMES[tonic] + suffix for suffix in ("", "m") for tonic in range(12)]
    scores = _unit(chroma) @ _unit(templates).T
    labels = [names[int(row.argmax())] if row.max() > 0 else None for row in scores]
    rows: list[dict] = []
    for i, label in enumerate(labels):
        if rows and rows[-1]["name"] == label:
            rows[-1]["end_s"] = float(edges[i + 1])
            rows[-1]["_scores"].append(float(scores[i].max()))
        else:
            rows.append({"start_s": float(edges[i]), "end_s": float(edges[i + 1]), "name": label, "_scores": [float(scores[i].max())]})
    for row in rows:
        row["score"] = round(float(np.mean(row.pop("_scores"))), 4)
    return rows, labels


def downbeats(labels, beats):
    """4 拍子と仮定した小節の頭（phase は最初の拍を 0 とした位置）。和音が変わらない曲では決められないので None。"""
    changes = [i for i in range(1, len(labels)) if labels[i] and labels[i - 1] and labels[i] != labels[i - 1]]
    if len(changes) < METER:
        return None
    share = np.bincount([i % METER for i in changes], minlength=METER) / len(changes)
    phase = int(share.argmax())
    return {"assumed_meter": METER, "phase": phase, "margin": round(float(share[phase] - np.sort(share)[-2]), 4),
            "times_s": [float(t) for t in beats[phase::METER]]}


def analyze(path, beats, duration):
    """音源と拍の時刻から、構造の候補。拍が少ない（または無い）曲は 0.5 秒刻みで区切りだけを見る。"""
    import librosa

    y, _ = librosa.load(path, sr=RATE, mono=True)
    has_beats = len(beats) >= 2 * MIN_BEATS
    grid = [t for t in beats if 0 < t < duration] if has_beats else list(np.arange(0.5, duration, 0.5))
    edges = [0.0, *grid, duration]
    result = {"schema_version": SCHEMA, "estimated": True, "unit": "beat" if has_beats else "0.5s", "sections": [], "key": None,
              "chords": [], "downbeats": None,
              "note": "すべて推定です。文字は似た区間をまとめただけで、サビなどの意味ではありません。"}
    if len(y) < RATE or np.abs(y).max() < 1e-6:
        return result
    chroma = librosa.feature.chroma_cqt(y=y, sr=RATE, hop_length=HOP).T
    timbre = librosa.feature.mfcc(y=y, sr=RATE, hop_length=HOP, n_mfcc=13).T[:, 1:]
    power = librosa.feature.rms(y=y, hop_length=HOP)[0] ** 2
    count = min(len(chroma), len(timbre), len(power))
    frames = np.minimum(np.round(np.array(edges) * RATE / HOP).astype(int), count)

    def pooled(rows):
        return np.array([rows[a:max(a + 1, b)].mean(axis=0) if a < count else rows[count - 1] for a, b in zip(frames[:-1], frames[1:])])

    chroma, timbre, power = pooled(chroma[:count]), pooled(timbre[:count]), pooled(power[:count])
    timbre = (timbre - timbre.mean(axis=0)) / (timbre.std(axis=0) + 1e-6)
    features = np.hstack([_unit(chroma), _unit(timbre)]) / math.sqrt(2)
    found = boundaries(features)
    starts = [0, *(i for i, _ in found), len(features)]
    letters = group(_unit(np.array([features[a:b].mean(axis=0) for a, b in zip(starts[:-1], starts[1:])])))
    strength = [None, *(round(value, 4) for _, value in found)]
    for n, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        lengths = np.diff(edges[a:b + 1])
        level = float(np.average(power[a:b], weights=lengths))
        result["sections"].append({"id": f"section-{n + 1:03d}", "start_s": float(edges[a]), "end_s": float(edges[b]), "label": letters[n],
                                   "boundary_strength": strength[n], "rms_dbfs": round(10 * math.log10(level), 2) if level > 0 else None})
    result["key"] = key(chroma)
    if has_beats:
        result["chords"], labels = chords(chroma, edges)
        # 曲の頭から最初の拍までは拍ではない。小節の頭の候補にも、位置の数え始めにも入れない
        first = 0 if beats[0] <= 0 else 1
        result["downbeats"] = downbeats(labels[first:], edges[first:-1])
    return result
