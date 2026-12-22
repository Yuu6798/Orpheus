"""Optional offline Japanese reading lattice. No downloaded data or writes at runtime."""

import math
import re
from collections import ChainMap, Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from importlib import import_module

from ..io import PipelineError
from .spelling import _STOP, KANA, KANJI, item

_CHUNKS = re.compile(r"[一-龯々ぁ-ゖァ-ヶー]+")
_TRANSLATE = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_CONTENT = ("名詞,一般", "名詞,サ変", "名詞,形容動詞", "名詞,副詞可能", "動詞,自立", "形容詞,自立", "副詞,一般")
_MAX = 12


@lru_cache(maxsize=1)
def _resources():
    try:
        sysdic = import_module("janome.sysdic")
        freq = import_module("wordfreq").get_frequency_dict("ja")
    except ImportError as exc:
        raise PipelineError(
            "拡張候補には japanese extra が必要です。uv run --extra japanese mv story kanji … --extended"
        ) from exc
    return sysdic.entries(), sysdic.connections, freq


def _merge(words, needed, direct, reverse, readings, common, freq):
    """利用者の辞書を足す。文脈 ID の無い語は、同じ品詞で最も多い ID を使う。"""
    boost = {}
    for word, left, right, cost, pos, base, form, reading in words.rows:
        if word not in needed and reading not in needed:
            continue
        usual = common.get(pos) or common["名詞,一般,*,*"]
        row = (word, usual[0] if left is None else left, usual[1] if right is None else right, cost, pos, base, form)
        if word in needed:
            direct[word].append(row)
            readings[word].add(reading)
        if reading in needed and len(reading) > 1 and KANJI.search(word) and KANA.fullmatch(reading):
            reverse[reading].append(row)
            boost[word] = max(freq.get(word, 0), 1e-6)
    return ChainMap(boost, freq)


def _index(texts, words=None, limit=_MAX):
    """Index only spans present in this review, not the entire reverse dictionary."""
    dictionary, connections, freq = _resources()
    needed = set()
    for line in texts:
        for word in _CHUNKS.findall(line):
            for i in range(len(word)):
                needed.update(word[i:j] for j in range(i + 1, min(i + limit, len(word)) + 1))
    direct, reverse = defaultdict(list), defaultdict(list)
    readings = defaultdict(set)
    seen = Counter()
    for w, left, right, cost, pos, _, form, base, kana, _ in dictionary.values():
        if words is not None:
            seen[pos, left, right] += 1
        if w in needed:
            direct[w].append((w, left, right, cost, pos, base, form))
            if kana != "*":
                readings[w].add(kana.translate(_TRANSLATE))
        if len(kana) < 2 or not pos.startswith(_CONTENT) or not KANJI.search(w):
            continue
        reading = kana.translate(_TRANSLATE)
        if reading in needed and KANA.fullmatch(reading):
            reverse[reading].append((w, left, right, cost, pos, base, form))
    if words is not None:
        common = {}
        for (pos, left, right), _ in seen.most_common():
            common.setdefault(pos, (left, right))
        freq = _merge(words, needed, direct, reverse, readings, common, freq)
    return direct, reverse, readings, connections, freq


def _path(s, direct, reverse, connect, freq, limit=_MAX):
    """Lowest-cost segmentation over literal and kana-to-kanji edges."""
    states = [{} for _ in range(len(s) + 1)]
    states[0][0] = (0, None)
    for i in range(len(s)):
        transitions = {}
        for j in range(i + 1, min(i + limit, len(s)) + 1):
            part = s[i:j]
            options = [(a, False) for a in direct.get(part, ())]
            if part in reverse:
                options.extend((a, True) for a in reverse[part])
            if j == i + 1:
                options.append(((part, 0, 0, 13250, "unknown", "", "*"), False))
            for entry, replaced in options:
                word, left, right, cost, pos, base, _ = entry
                if left not in transitions:
                    transitions[left] = min(
                        ((v + connect[prior][left], p) for prior, (v, p) in states[i].items()),
                        key=lambda row: row[0],
                    )
                v, parent = transitions[left]
                v += cost
                if replaced:
                    # Avoid rare homophones splitting a longer, common reading.
                    frequency = max(freq.get(word, 0), freq.get(base, 0))
                    v += 500 if frequency >= 1e-6 else 1200 if frequency >= 1e-8 else 3800
                    if (
                        len(part) >= 4
                        and frequency >= 1e-7
                        and len(KANJI.findall(word)) >= 2
                        and (not i or s[i - 1] in "のはがとをにもでへや")
                    ):
                        # A compound reading should not become a short noun plus a stray particle.
                        v -= 1800
                    if pos.startswith("名詞") and re.match(r"れる|せる|ました|ます|ない|たい|ずに", s[j:]):
                        v += 4200
                if right not in states[j] or v < states[j][right][0]:
                    states[j][right] = (v, (i, j, entry, replaced, parent))
    _, node = min(((v + connect[r][0], p) for r, (v, p) in states[-1].items()), key=lambda row: row[0])
    found = []
    while node:
        i, j, entry, replaced, node = node
        found.append((i, j, entry, replaced))
    return found[::-1]


def _conflict(chunk, start, end, tokens):
    """Retain common grammatical readings if a homophone would break them up."""
    word, before, after = chunk[start:end], chunk[:start], chunk[end:]
    if word == "そば" and after.startswith(("に", "で", "から", "まで")):
        return True
    if word == "はね" and not after and before.endswith(("に", "で", "と", "から", "の", "まで")):
        return True
    if word == "くれ" and not before.endswith(("日が", "陽が", "年が", "日は")):
        return True
    if word == "しれ" and before.endswith("かも"):
        return True
    for lo, hi, other, _ in tokens:
        if not start <= lo < hi <= end:
            continue
        pos = other[4]
        if (lo, hi) == (start, end):
            if pos.startswith("名詞,代名詞") and not before.endswith("の"):
                return True
            if pos.startswith(("接続詞", "助詞", "助動詞", "連体詞")) and not after.startswith(("を", "が", "の")):
                return True
        elif hi == end and len(word) <= 4:
            if pos.startswith("助動詞") and word.endswith("たい"):
                # 身体がいたい vs ここにいたい
                if word != "いたい" or not before.endswith(("が", "は", "も")):
                    return True
            if (
                pos.startswith("助詞")
                and other[0] in ("ね", "か", "は")
                and not after.startswith(("を", "が", "の"))
                and not (len(word) == 2 and after)
                and any(
                    a == start and b == lo and v[4].startswith(("副詞", "助詞", "助動詞", "名詞,代名詞"))
                    for a, b, v, _ in tokens
                )
            ):
                return True
    return False


def _safe(chunk, lo, hi, direct):
    word = chunk[lo:hi]
    if word == "いま" and chunk[hi:].startswith(("さら", "まで", "すぐ", "すこし")):
        return False
    if word == "そう" and chunk[hi:].startswith(("だ", "な", "に")):
        return False
    if word == "たま" and chunk[hi:].startswith("に"):
        return False
    if _STOP.fullmatch(word) or word in (
        "いる",
        "ある",
        "ない",
        "でき",
        "いい",
        "なっ",
        "あと",
        "する",
        "かけ",
        "こと",
        "もの",
        "ため",
        "よう",
        "せい",
        "わけ",
        "まま",
        "つもり",
        "ほど",
        "いまさら",
    ):
        return False
    if word == "ひと" and hi < len(chunk) and KANJI.match(chunk[hi]):
        return False
    # Never steal okurigana from a preceding kanji word to form a new reading.
    for i in range(max(0, lo - 4), lo):
        if KANJI.match(chunk[i]) and any(chunk[i:j] in direct for j in range(lo + 1, min(len(chunk), hi) + 1)):
            return False
    return True


def _candidates(chunk, offset, resources, known, listed=frozenset(), limit=_MAX):
    direct, reverse, _, connect, freq = resources
    path = _path(chunk, direct, reverse, connect, freq, limit)
    literal = _path(chunk, direct, {}, connect, freq, limit)
    for n, (i, j, entry, converted) in enumerate(path):
        word = chunk[i:j]
        if not converted and (
            word not in reverse
            or not (
                entry[4].startswith(_CONTENT)
                or entry[4].startswith("副詞")
                and len(word) >= 3
                or entry[4].startswith("名詞,非自立")
                and i > 0
                and chunk[i - 1] == "の"
            )
            or len(word) < 3
            and entry[4].startswith("副詞")
        ):
            continue
        if not _safe(chunk, i, j, direct) or _conflict(chunk, i, j, literal):
            continue
        left = path[n - 1][2][2] if n else 0
        right = path[n + 1][2][1] if n + 1 < len(path) else 0
        costs = {}
        common = set()
        for w, l, r, c, pos, base, form in reverse[word]:
            # A homophone noun cannot carry the verb's okurigana or inflection.
            if entry[4].startswith(("動詞", "形容詞")) and entry[6] not in ("*", "基本形"):
                if pos.split(",")[0] != entry[4].split(",")[0] or form != entry[6]:
                    continue
            if entry[4].startswith("名詞") and form not in ("*", "基本形"):
                # A nominalised verb can preserve additional okurigana in a noun.
                if form != "連用形" or w[0] != entry[0][0] or w[-1] != entry[0][-1]:
                    continue
            if entry[6] == "連用タ接続" and entry[2] != r:
                continue
            # Suppress rare dictionary-only spellings and nonstandard inflections in secondary choices.
            if w in known or w in listed or freq.get(base, 0) >= 1e-8:
                common.add(w)
            weight = max(freq.get(w, 0), freq.get(base, 0) * 0.4)
            language = c + connect[left][l] + connect[r][right]
            # Word frequency is a ranking hint, never an acceptance probability.
            score = language - 3000 * math.log10(max(1, weight * 1e9)) - (4800 if w in known else 0)
            costs[w] = min(costs.get(w, math.inf), score)
        if not costs:
            continue
        ranked = sorted(costs, key=lambda word: costs[word])
        top = ranked[0]
        ranked = [w for w in ranked if w == top or (w in common and costs[w] - costs[top] <= 9000)]
        if not converted and top not in known and top not in listed:
            minimum = 1e-7
            # Inflected hiragana forms often outnumber any individual spelling.
            if not entry[4].startswith(("動詞,自立", "形容詞,自立")):
                minimum = max(minimum, (0.7 if i and chunk[i - 1] == "の" else 1.5) * freq.get(word, 0))
            elif entry[6] not in ("基本形", "仮定形"):
                minimum = max(minimum, freq.get(word, 0))
            if freq.get(top, 0) <= minimum:
                continue
        if top not in known and top not in common and len(word) < 3:
            continue
        reason = "同じ原稿の表記と読みが一致" if top in known else "辞書の読み・前後の品詞接続・日本語の使用頻度"
        if top in listed and top not in known:
            reason = "利用者の辞書の読み"
        row = item(offset + i, word, word, ranked, reason, "kana", basis="extended", priority=2)
        suffix = re.match(r"ない|たい|ます|ました|れる|られる|て|た|で|だ|ず", chunk[j:])
        if suffix and entry[4].startswith(("動詞", "形容詞")):
            row["suffix"] = suffix[0]
        yield row


def _reference(actual, ref, yomi, limit=_MAX):
    """A different lyric is not evidence of a spelling change. Require a shared reading."""
    diffs = SequenceMatcher(None, actual, ref, autojunk=False).get_opcodes()
    for op, left, end, a, b in diffs:
        if op != "replace":
            continue
        # Match complete dictionary words even when common okurigana split a compound.
        spans = []
        for start in range(max(0, left - 5), left + 1):
            ref_start = a - (left - start)
            if ref_start < 0 or actual[start:left] != ref[ref_start:a]:
                continue
            for stop in range(end, min(len(actual), start + limit) + 1):
                other_end = len(ref) - (len(actual) - stop)
                if other_end >= b:
                    spans.append((start, stop, ref_start, other_end))
                if b + stop - end <= len(ref) and ref[b : b + stop - end] == actual[end:stop]:
                    spans.append((start, stop, ref_start, b + stop - end))
        for start, stop, ref_start, other_end in sorted(set(spans), key=lambda t: (t[0] - t[1], t)):
            source = actual[start:stop]
            dest = ref[ref_start:other_end]
            if not KANJI.search(dest) or not _CHUNKS.fullmatch(dest) or not _CHUNKS.fullmatch(source):
                continue
            readings = {source} if KANA.fullmatch(source) else yomi.get(source, set())
            common = readings.intersection(yomi.get(dest, ()))
            if len(common) == 1:
                yield item(
                    start,
                    source,
                    next(iter(common)),
                    [dest],
                    "照合原稿の同じ行と読みが一致",
                    "reference",
                    basis="reference",
                    priority=9,
                )
                break


def analyze(lines, table, reference, extended, *, words=None, limit=_MAX):
    texts = [x["text"] for x in lines]
    reference = reference or {}
    yomi = defaultdict(set)
    for reading, forms in table.items():
        for w in forms:
            yomi[w].add(reading)
    lib = None
    known = set()
    if extended:
        lib = _index([*texts, *reference.values()], words, limit)
        for w, values in lib[2].items():
            yomi[w].update(values)
        for s in texts:
            for chunk in _CHUNKS.findall(s):
                for i in range(len(chunk)):
                    known.update(
                        chunk[i:j] for j in range(i + 1, min(i + limit, len(chunk)) + 1) if KANJI.search(chunk[i:j])
                    )
    found = defaultdict(list)
    for line in lines:
        key, s = line["id"], line["text"]
        if key in reference:
            found[key].extend(_reference(s, reference[key], yomi, limit))
        if lib:
            for chunk in _CHUNKS.finditer(s):
                found[key].extend(_candidates(chunk[0], chunk.start(), lib, known, words.names if words else frozenset(), limit))
    return found
