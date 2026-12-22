"""Seventh chords, inversions, key changes and section names, always as estimates.

Works on the bins and sections of story-structure/1, so the cut clock is not measured twice.
The key record has the same fields as audio-structure/0.1. A person's label replaces an estimate;
the estimate stays beside it. The numbers rank alternatives. They are not probabilities.
"""

import math
from fractions import Fraction

import numpy as np

from ..io import sha256
from ..validate import require
from . import music, structure
from .common import fields, load, seal, text, write_new

SCHEMA = "story-harmony/0.1"
NOTES = structure.NOTES
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
QUALITIES = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "dim": (0, 3, 6),
}
OVERTONE = 0.45  # weight of each next partial in a chord template
SILENT_DB, NOISY = -65, 0.18
NAMES = ("Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Interlude", "Outro")
KEY_SPAN_S, KEY_MINIMUM_S = 8.0, 8.0


def _templates():
    """Each played note also sounds at its octave, twelfth, double octave and seventeenth."""
    names, rows = [], []
    for quality, notes in QUALITIES.items():
        for root in range(12):
            row = np.zeros(12)
            for note in notes:
                for partial, step in enumerate((0, 12, 19, 24, 28)):
                    row[(root + note + step) % 12] += OVERTONE**partial
            names.append((root, quality))
            rows.append(row / np.linalg.norm(row))
    return names, np.array(rows)


def _segments(path):
    edges = [0, *(np.flatnonzero(np.diff(path)) + 1).tolist(), len(path)]
    return list(zip(edges, edges[1:]))


def _smooth(scores, penalty):
    """Best path that pays a fixed penalty for every change of state."""
    count, states = scores.shape
    total = scores[0].copy()
    back = np.zeros((count, states), int)
    for i in range(1, count):
        best = int(total.argmax())
        stay = total >= total[best] - penalty
        back[i] = np.where(stay, np.arange(states), best)
        total = np.where(stay, total, total[best] - penalty) + scores[i]
    path = np.empty(count, int)
    path[-1] = int(total.argmax())
    for i in range(count - 1, 0, -1):
        path[i - 1] = back[i][path[i]]
    return path


def _bass(mono, rate, centres):
    """Pitch class of the lowest strong partial per bin (-1 when unclear). Longer windows than the chord bins."""
    size = max(64, round(rate * 0.75))
    length = 1 << (size.bit_length() + 1)
    window = np.hanning(size)
    freq = np.fft.rfftfreq(length, 1 / rate)
    band = np.flatnonzero((freq >= 38) & (freq <= min(330, rate * 0.45)))
    result = np.full(len(centres), -1)
    if len(band) < 3:
        return result
    for row, centre in enumerate(centres):
        left = centre - size // 2
        lo, hi = max(left, 0), min(left + size, len(mono))
        frame = np.zeros(size)
        frame[lo - left : hi - left] = mono[lo:hi]
        magnitude = np.abs(np.fft.rfft(frame * window, n=length))
        middle, before, after = magnitude[band], magnitude[band - 1], magnitude[band + 1]
        peaks = np.flatnonzero((middle > before) & (middle >= after) & (middle >= 0.4 * middle.max()))
        if not len(peaks) or middle.max() < 0.05 * magnitude.max() or middle.max() < 1e-6:
            continue
        k = peaks[0]
        a, b, c = (math.log(v[k] + 1e-14) for v in (before, middle, after))
        shift = 0.5 * (a - c) / min(-1e-14, a - 2 * b + c)
        midi = 69 + 12 * math.log2((band[k] + max(-0.5, min(0.5, shift))) * rate / length / 440)
        if abs(midi - round(midi)) <= 0.35:
            result[row] = round(midi) % 12
    return result


def chords(chroma, clear, bass, frames, total):
    """続く同じ和音をまとめる。7 度は三和音より型が合うときだけ、転回形は低い音が揃うときだけ書く。"""
    names, templates = _templates()
    scores = chroma @ templates.T
    states = np.hstack([scores, np.full((len(scores), 1), 0.72)])
    states[~clear] = [0.0] * len(names) + [1.0]
    path = _smooth(states, 0.18)
    rows = []
    for a, b in _segments(path):
        row = {"start": int(frames[a]), "end": int(frames[b]) if b < len(frames) else total}
        if path[a] == len(names):
            rows.append({**row, "name": "N"})
            continue
        root, quality = names[path[a]]
        mean = scores[a:b].mean(axis=0)
        others = [mean[i] for i, name in enumerate(names) if name != (root, quality)]
        low = [int(v) for v in bass[a:b] if v >= 0]
        slash = max(sorted(set(low)), key=low.count) if low else None
        share = low.count(slash) / (b - a) if slash is not None else 0.0
        name, notes = NOTES[root] + quality, [(root + n) % 12 for n in QUALITIES[quality]]
        inversion = None
        if slash is not None and slash != root and share >= 0.6 and slash in notes:
            inversion = notes.index(slash)
            name += "/" + NOTES[slash]
        rows.append(
            {
                **row,
                "name": name,
                "root": NOTES[root],
                "quality": quality or "maj",
                "bass": NOTES[slash] if slash is not None and share >= 0.6 else None,
                "inversion": inversion,
                "score": round(float(mean[path[a]]), 4),
                "margin": round(float(mean[path[a]] - max(others)), 4),
            }
        )
    return rows


def _key_scores(chroma):
    profiles = np.array([np.roll(p, r) for p in (MAJOR, MINOR) for r in range(12)])
    profiles = profiles - profiles.mean(axis=1, keepdims=True)
    centred = chroma - chroma.mean(axis=-1, keepdims=True)
    size = np.linalg.norm(centred, axis=-1, keepdims=True) * np.linalg.norm(profiles, axis=1)
    return np.divide(centred @ profiles.T, size, out=np.zeros_like(size), where=size > 1e-9)


def key(chroma):
    """audio-structure/0.1 と同じ欄。平行調や 5 度の調とは差が小さい。"""
    chroma = np.asarray(chroma, float)
    if chroma.sum() <= 1e-6 or chroma.std() < 1e-6:
        return None
    scores = _key_scores(chroma[None])[0]
    first, second = np.argsort(-scores, kind="stable")[:2]

    def named(index):
        return {"key": NOTES[index % 12], "mode": ("major", "minor")[index // 12], "score": round(float(scores[index]), 4)}

    return {**named(first), "margin": round(float(scores[first] - scores[second]), 4), "second": named(second)}


def _relation(a, b):
    """調の移り方。relative は同じ音を使う長調と短調なので、転調とは限らない。"""
    step = (b % 12 - a % 12) % 12
    if a // 12 != b // 12:
        return "relative" if step == (9 if a < 12 else 3) else "parallel" if step == 0 else "other"
    return f"{step if step <= 6 else step - 12:+d}"


def keys(chroma, clear, frames, total, hz):
    """(調の続く範囲, 転調の候補)。前後 KEY_SPAN_S 秒の平均で比べ、短い範囲には分けない。"""
    if not clear.any():
        return [], []
    half = max(1, round(KEY_SPAN_S * hz / 2))
    weight = np.vstack([np.zeros(12), (chroma * clear[:, None]).cumsum(axis=0)])
    index = np.arange(len(chroma))
    pooled = weight[np.minimum(index + half, len(chroma))] - weight[np.maximum(index - half, 0)]
    scores = _key_scores(pooled)
    path = _smooth(scores, 1.5)
    while True:
        parts = _segments(path)
        short = [p for p in parts if p[1] - p[0] < KEY_MINIMUM_S * hz]
        if len(parts) == 1 or not short:
            break
        # Give a short stretch to the neighbour that explains it better.
        a, b = min(short, key=lambda p: p[1] - p[0])
        near = [path[a - 1]] * (a > 0) + [path[min(b, len(path) - 1)]] * (b < len(path))
        path[a:b] = max(near, key=lambda state: scores[a:b, state].sum())
    rows, changes = [], []
    for n, (a, b) in enumerate(parts):
        found = key(chroma[a:b][clear[a:b]].mean(axis=0)) if clear[a:b].any() else None
        state = path[a]
        rows.append(
            {
                "start": int(frames[a]),
                "end": int(frames[b]) if b < len(frames) else total,
                "key": NOTES[state % 12],
                "mode": ("major", "minor")[state // 12],
                "margin": found["margin"] if found and (found["key"], found["mode"]) == (NOTES[state % 12], ("major", "minor")[state // 12]) else 0.0,
            }
        )
        if n:
            old = path[a - 1]
            gain = float(scores[a : min(b, a + 2 * half), state].mean() - scores[a : min(b, a + 2 * half), old].mean())
            changes.append({"frame": int(frames[a]), "from": n - 1, "to": n, "relation": _relation(int(old), int(state)),
                            "strength": round(max(0.0, min(1.0, gain)), 4)})
    return rows, changes


def _overlap(a, b, rows, fps):
    return sum(max(0.0, min(b, r["end_s"] * fps) - max(a, r["start_s"] * fps)) for r in rows)


def _covered(part, rows, name, fps):
    """名前の付いた範囲が区間に占める割合。重なった範囲を二重に数えない。"""
    a, b = part["start"], part["end"]
    spans = sorted((max(a, r["start_s"] * fps), min(b, r["end_s"] * fps)) for r in rows if name is None or name in (r.get("section"), r.get("name")))
    done, total = a, 0.0
    for start, end in spans:
        total += max(0.0, end - max(start, done))
        done = max(done, end)
    return total / (b - a)


def _human(sections, labels, lines, fps):
    """人が書いた範囲の名前。区間に十分に重なるものだけ。labels は歌詞の section より優先する。"""
    result = {}
    # Lyric lines leave gaps between words, so a sung section is covered less than a labelled range.
    for source, rows, field, least in (("lyrics", lines, "section", 0.25), ("labels", labels, "name", 0.5)):
        for index, part in enumerate(sections):
            totals = {name: _covered(part, rows, name, fps) for name in dict.fromkeys(r[field] for r in rows if r.get(field))}
            best = max(totals, key=lambda k: totals[k], default=None)
            share = totals[best] if best is not None else 0
            if share >= least:
                result[index] = {"name": best, "source": source, "overlap": round(share, 4)}
    return result


def unplaced(sections, result, labels, lines, fps):
    """人が書いたのに、どの区間の名前にも使わなかったもの。推定の切れ目と合わない指定を黙って落とさない。"""
    lost = []
    for source, rows, field in (("lyrics", lines or (), "section"), ("labels", labels, "name")):
        for row in rows:
            name = row.get(field)
            touching = [r for s, r in zip(sections, result, strict=True) if _overlap(s["start"], s["end"], [row], fps) > 0]
            if name and not any(r["source"] != "estimated" and r["name"] == name for r in touching):
                lost.append({"source": source, "name": name, "start_s": row["start_s"], "end_s": row["end_s"]})
    return lost


def name_sections(sections, bins, fps, lines=None, labels=()):
    """反復・音量・位置・歌の有無だけから名前の候補を付ける。決め手が無い区間は None。

    lines の None は歌の有無が分からないこと、空の一覧は歌が無いこと。
    """
    family = []
    for index, part in enumerate(sections):
        family.append(family[part["repeat_of"]] if part.get("repeat_of") is not None else index)
    levels = [
        float(np.mean([max(r["level_db"], -80) for r in bins if s["start"] <= r["frame"] < s["end"]] or [-80])) for s in sections
    ]
    spread = max(levels) - min(levels) if levels else 0
    loud = [(v - min(levels)) / spread if spread > 1 else 0.5 for v in levels]
    sung = [_covered(s, lines, None, fps) for s in sections] if lines is not None else None
    count = {f: family.count(f) for f in set(family)}
    strength = {f: float(np.mean([loud[i] for i in range(len(family)) if family[i] == f])) for f in count}
    last, total = len(sections) - 1, sections[-1]["end"] if sections else 0

    def chorus_score(f):
        if sung is not None and max(sung[i] for i in range(len(family)) if family[i] == f) < 0.15:
            return -1.0
        return strength[f] + 0.25 * min(2, count[f] - 1)

    ranked = sorted(count, key=lambda f: (-chorus_score(f), f))
    chorus = None
    gap = 0.0
    if len(ranked) > 1 and count[ranked[0]] > 1:
        gap = chorus_score(ranked[0]) - chorus_score(ranked[1])
        chorus = ranked[0] if gap >= 0.1 else None
    letters = {f: _letter(n) for n, f in enumerate(dict.fromkeys(family))}
    human = _human(sections, labels, lines or (), fps)
    first_chorus = family.index(chorus) if chorus is not None else None
    result = []
    for i, part in enumerate(sections):
        f, name, basis, sure = family[i], None, [], 0.0
        silent = sung is not None and sung[i] < 0.1
        if f == chorus:
            name, basis, sure = "Chorus", ["repeated", "loud"], 0.35 + min(0.35, gap)
        elif i == 0 and last > 0 and (silent if sung is not None else loud[i] < 0.5 and count[f] == 1):
            name, basis, sure = "Intro", ["first", "no_vocals" if silent else "quiet"], 0.7 if silent else 0.4
        elif i == last and last > 0 and (silent if sung is not None else loud[i] < 0.5 and count[f] == 1):
            name, basis, sure = "Outro", ["last", "no_vocals" if silent else "quiet"], 0.7 if silent else 0.4
        elif silent:
            name, basis, sure = "Interlude", ["no_vocals"], 0.5
        elif count[f] > 1 and chorus is not None:
            name, basis, sure = "Verse", ["repeated", "quieter_than_chorus"], 0.45
        elif first_chorus is not None and i < first_chorus:
            name, basis, sure = "Verse", ["before_first_chorus"], 0.3
        elif first_chorus is not None and count[f] == 1 and part["start"] > total * 0.5 and chorus in family[i + 1 :]:
            name, basis, sure = "Bridge", ["single", "between_choruses"], 0.4
        estimate = {"name": name, "confidence": round(min(sure, 0.7 if sung is not None else 0.6), 2), "basis": basis}
        row = {"index": i, "start": part["start"], "end": part["end"], "letter": letters[f], "level_db": round(levels[i], 2)}
        if sung is not None:
            row["vocal_share"] = round(min(1.0, sung[i]), 4)
        chosen = human.get(i)
        result.append({**row, "name": chosen["name"] if chosen else name, "source": chosen["source"] if chosen else "estimated",
                       "estimate": estimate, **({"overlap": chosen["overlap"]} if chosen else {})})
    return result


def _letter(number):
    return (_letter(number // 26 - 1) if number >= 26 else "") + chr(65 + number % 26)


def _rows(path, field, name, seconds):
    if path is None:
        return None
    data = load(path)
    rows = data.get(field)
    require(isinstance(rows, list), f"{path}: {field} の配列が必要です")
    result = []
    for index, row in enumerate(rows):
        label = f"{field}[{index}]"
        require(isinstance(row, dict), f"{label}: オブジェクトが必要です")
        if field == "labels":
            fields(row, "start_s end_s name", label)
            require(len(text(row.get("name"), label + ".name")) <= 80, f"{label}.name は 80 文字までです")
        start, end = row.get("start_s"), row.get("end_s")
        require(
            type(start) in (int, float) and type(end) in (int, float) and 0 <= start < end <= seconds + 0.01,
            f"{label}: start_s と end_s は曲の範囲内の秒です",
        )
        value = row.get(name)
        require(value is None or isinstance(value, str) and value.strip(), f"{label}.{name} は空でない文字列です")
        result.append({"start_s": float(start), "end_s": float(end), name: value})
    return result


def analyze(audio, analysis_path, out, *, lyrics=None, labels=None):
    """story analyze の記録に、和音・調・区間名の候補を別ファイルで添える。元の記録は変えない。"""
    from ..audio import grid

    record = load(analysis_path)
    music.validate(record)
    require(sha256(audio) == record["audio_sha256"], "解析した原音のSHA-256が異なります")
    mono, rate, _ = grid.load_mono(audio)
    fps, total = record["fps"], record["frames"]
    seconds = float(Fraction(record["samples"], record["rate"]))
    measured = record.get("structure") or structure.measure(mono, rate, fps, total)
    lines, named = _rows(lyrics, "lines", "section", seconds), _rows(labels, "labels", "name", seconds)
    named = named or []
    bins = measured["bins"]
    frames = np.array([r["frame"] for r in bins])
    edges = np.r_[np.rint(frames * rate / fps).astype(int), len(mono)]
    chroma = np.array([r["chroma"] for r in bins], float)
    clear = np.array([r["level_db"] >= SILENT_DB and r["flatness"] <= NOISY and any(r["chroma"]) for r in bins])
    bass = _bass(mono, rate, (edges[:-1] + edges[1:]) // 2)
    areas, changes = keys(chroma, clear, frames, total, measured["steps_hz"])
    parts = name_sections(measured["sections"], bins, fps, lines, named)
    lost = unplaced(measured["sections"], parts, named, lines, fps)
    data = {
        "schema": SCHEMA,
        "estimated": True,
        "audio_sha256": record["audio_sha256"],
        "analysis": record["digest"],
        "fps": fps,
        "frames": total,
        "key": key(chroma[clear].mean(axis=0)) if clear.any() else None,
        "keys": areas,
        "key_changes": changes,
        "chords": chords(chroma, clear, bass, frames, total),
        "sections": parts,
        "unplaced_names": lost,
        "note": "すべて音からの推定です。name は source が labels / lyrics のときだけ人の指定で、数値は確率ではありません。",
    }
    write_new(out, seal(data))
    used = [r for r in data["chords"] if r["name"] != "N"]
    return {
        "harmony": str(out),
        "estimated": True,
        "key": data["key"],
        "key_changes": len(changes),
        "chords": len(used),
        "sevenths": sum("7" in r["quality"] for r in used),
        "inversions": sum(r["inversion"] is not None for r in used),
        "sections": [{k: r[k] for k in ("start", "end", "letter", "name", "source")} for r in data["sections"]],
        "unplaced_names": lost,
    }
