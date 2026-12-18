"""Match explicit form labels to contiguous runs of timed lyrics, without fuzzy matching."""

import re
import unicodedata
from collections import Counter
from itertools import groupby

_LABELS = (
    ("verse", r"verse|aメロ|[av](?=\d)"),
    ("pre", r"pre(?:chorus)?|プレコーラス|bメロ|(?:pc|b)(?=\d)"),
    ("chorus", r"chorus|サビ|リフレイン|c(?=\d)"),
    ("final", r"(?:last|final)chorus|ラスサビ|大サビ|fc"),
    ("bridge", r"bridge|ブリッジ|cメロ|br"),
)


def _label(s):
    value = re.sub(r"[\s\-]+", "", unicodedata.normalize("NFKC", s).casefold())
    for name, pattern in _LABELS:
        if match := re.fullmatch(rf"(?:{pattern})([0-9]*)", value):
            return name, match[1]
    return None


def _parts(panel):
    line = re.search(r"(?im)^(?:楽節|曲構成|Form)[ \t　：:]+(.+)$", panel["intent"])
    if not line:
        return []
    return [_label(part) for part in re.split(r"[/／・,、+＋→]", line[1])]


def match(data, frames):
    """A unique first term may guide a start. Reject both sides of any inversion."""
    labels = [_parts(p) for p in data["panels"]]
    used = Counter(key for parts in labels for key in parts if key)
    lines = data["lyrics"]
    groups = [
        (key, next(group)[0])
        for key, group in groupby(enumerate(lines), lambda pair: _label(pair[1].get("section", "")))
        if key
    ]
    counts = Counter(key for key, _ in groups)
    offsets = dict(groups)
    pairs = [
        (i, n, offsets[key])
        for i, parts in enumerate(labels)
        for n, key in enumerate(parts)
        if key and used[key] == counts[key] == 1
    ]
    # Check the order of all terms, including those inside the same panel.
    result = {}
    high = -1
    low = [len(lines)]
    for _, _, j in reversed(pairs):
        low.append(min(j, low[-1]))
    for i, n, j in pairs:
        low.pop()
        if i and not n and high < j < low[-1]:
            result[i] = {
                "line": lines[j]["id"],
                "section": lines[j]["section"],
                "frame": int(frames[j]),
            }
        high = max(high, j)
    return result
