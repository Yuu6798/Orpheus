"""語時刻と読みから、試聴して直すためのモーラ列を作る。音声や漢字から読みを推定しない。"""
import math
import sys
import unicodedata
from itertools import accumulate

from .lipsync import LipSync

_KANA = dict(zip(
    "あいうえおかきくけこがぎぐげごさしすせそざじずぜぞたちつてとだぢづでど"
    "なにぬねのはひふへほばびぶべぼぱぴぷぺぽまみむめもやゆよらりるれろわをんっゔ",
    """a i u e o ka ki ku ke ko ga gi gu ge go sa shi su se so za ji zu ze zo
       ta chi tsu te to da ji zu de do na ni nu ne no ha hi fu he ho ba bi bu be bo
       pa pi pu pe po ma mi mu me mo ya yu yo ra ri ru re ro wa wo n Q vu""".split(),
    strict=True))
_PAIRS = {base + small: prefix + vowel
          for base, prefix in zip("きぎしじちにひびぴみり", "ky gy sh j ch ny hy by py my ry".split(), strict=True)
          for small, vowel in zip("ゃゅょ", "auo")}
_PAIRS.update({"ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "しぇ": "she",
               "じぇ": "je", "ちぇ": "che", "てぃ": "ti", "でぃ": "di", "うぃ": "wi",
               "うぇ": "we", "うぉ": "wo", "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo"})


def _reading(word):
    """An explicit array is one romaji token per mora. Otherwise accept only unambiguous kana."""
    value = word.get("reading", word["text"])
    if value is None:
        return None
    if isinstance(value, list):
        # Use the same syllable vocabulary as the renderer.
        LipSync([[token, i, i + 1] for i, token in enumerate(value)])
        return value
    if not isinstance(value, str):
        raise ValueError("reading must be kana or a list of romaji syllables")
    if not value.strip() and "reading" in word:
        return None
    kana = "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c
                   for c in unicodedata.normalize("NFKC", value)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))
    sounds = []
    i = 0
    while i < len(kana):
        pair = _PAIRS.get(kana[i:i + 2])
        if pair:
            sounds.append(pair)
            i += 2
            continue
        char = kana[i]
        if char == "ー" and sounds and sounds[-1] not in ("Q", "n"):
            sounds.append(sounds[-1][-1])
        elif char in _KANA:
            sounds.append(_KANA[char])
        else:
            return None
        i += 1
    return sounds


def valid_time(value):
    return type(value) in (int, float) and 0 <= value <= 1e12 and math.isfinite(value)


def _compact(text):
    """Ignore spacing when matching a lyric line to its word tokens."""
    return "".join(ch for ch in text if not ch.isspace())


def _silent_token(word):
    """Space-only tokens are rests. They do not need a reading or a positive duration."""
    reading = word.get("reading", word["text"])
    if isinstance(reading, list):
        return not reading
    if reading is None:
        return not _compact(word["text"])
    return isinstance(reading, str) and not _compact(reading) and not _compact(word["text"])


def _weighted_edges(weights, count, start, end):
    """Apportion an existing word interval by relative note lengths."""
    if (not isinstance(weights, list) or len(weights) != count
            or not all(type(v) in (float, int) and 0 < v <= sys.float_info.max for v in weights)):
        raise ValueError("mora_weights needs one finite positive number per mora")
    scale = max(weights)
    sums = list(accumulate(v / scale for v in weights))
    edges = [start, *(start + (end - start) * (v / sums[-1]) for v in sums[:-1]), end]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("mora_weights would collapse a mora at this time resolution")
    return edges


def draft(lines, *, snap=None):
    """Return editable rows and issues. A missing word must never turn into a silent gap."""
    if not isinstance(lines, list) or not lines:
        raise ValueError("expected a non-empty lines array from --words-output")
    review, issues, timing = [], [], []
    previous_end = 0.0
    inferred_ends = 0
    weighted = 0
    for i, row in enumerate(lines, 1):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            raise ValueError(f"line {i}: expected a text field")
        item = dict(row)
        review.append(item)
        item.pop("suggestion", None)
        notes = []

        def flag(code, j=None, *, blocking=True):
            issues.append({"line": i, "word": j, "code": code, "blocking": blocking})

        if "mora" in row:
            # A checked line can replace a bad split, or a line without any word times.
            notes = row["mora"]
            try:
                LipSync(notes)
            except ValueError as exc:
                raise ValueError(f"line {i}: {exc}") from exc
            if not notes:
                flag("missing_mora")
        elif not row.get("words"):
            flag("missing_words")
        else:
            words = row["words"]
            if not isinstance(words, list) or not all(
                    isinstance(w, dict) and isinstance(w.get("text"), str) for w in words):
                raise ValueError(f"line {i}: invalid words")
            if _compact("".join(w["text"] for w in words)) != _compact(row["text"]):
                flag("text_mismatch")
            interpolated = row.get("interpolated_words", [])
            if not isinstance(interpolated, list):
                raise ValueError(f"line {i}: invalid interpolated_words")
            item["words"] = [dict(w) for w in words]
            for j, word in enumerate(item["words"], 1):
                start = word.get("t")
                next_t = words[j].get("t") if j < len(words) else row.get("end")
                end = word.get("end", next_t)
                if _silent_token(word):
                    # Keep the token in review, but do not invent mora or block on a rest.
                    continue
                if j - 1 in interpolated:
                    flag("interpolated", j, blocking=False)
                if "end" not in word:
                    inferred_ends += 1
                try:
                    sounds = _reading(word)
                except ValueError as exc:
                    raise ValueError(f"line {i}, word {j}: {exc}") from exc
                if sounds is None:
                    flag("missing_reading", j)
                    word.setdefault("reading", None)
                if not (valid_time(start) and valid_time(end)):
                    flag("missing_time", j)
                elif start >= end:
                    flag("zero_duration" if start == end else "reversed", j)
                elif sounds:
                    if notes and start < notes[-1][2]:
                        flag("overlap", j)
                    if "mora_weights" in word:
                        try:
                            edges = _weighted_edges(word["mora_weights"], len(sounds), start, end)
                        except ValueError as exc:
                            raise ValueError(f"line {i}, word {j}: {exc}") from exc
                        weighted += 1
                        if any(b - a > 2 for a, b in zip(edges, edges[1:])):
                            flag("long_hold", j, blocking=False)
                        if snap is not None and len(sounds) > 1:
                            snap.counts["mora_weights"] += len(sounds) - 1
                    else:
                        step = (end - start) / len(sounds)
                        if step > 2:
                            flag("long_hold", j, blocking=False)
                        edges = [start + k * step for k in range(len(sounds))] + [end]
                        if snap is not None:
                            edges = snap.align(i, j, sounds, edges, j - 1 in interpolated or
                                               ("end" not in word and j in interpolated))
                    notes.extend([[s, edges[k], edges[k + 1]] for k, s in enumerate(sounds)])
            item["suggestion"] = notes
        if notes:
            if notes[0][1] < previous_end:
                flag("line_overlap")
            previous_end = notes[-1][2]
        timing.append({"text": row["text"], "mora": notes})
    flat = [note for row in timing for note in row["mora"]]
    if not flat and not any(issue["blocking"] for issue in issues):
        issues.append({"line": None, "word": None, "code": "no_sounds", "blocking": True})
    if any(issue["blocking"] for issue in issues):
        timing = None
    else:
        LipSync(flat)
    issues.sort(key=lambda issue: not issue["blocking"])
    return {"review_status": "unreviewed", "inferred_ends": inferred_ends,
            **({"weighted_words": weighted} if weighted else {}),
            "issues": issues, "lines": review}, timing
