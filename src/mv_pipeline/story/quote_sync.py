"""Map selected lyric spans back to exact, unambiguous quotes in scene directions."""

from collections import Counter

from ..validate import require
from .lyric_evidence import QUOTED, normalize


def _once(text, fragment):
    start = text.find(fragment)
    return start >= 0 and text.find(fragment, start + 1) < 0


def _offsets(text, word, changes):
    """All replacements intersecting the quotation must be completely inside it."""
    if not _once(text, word) or not _once(normalize(text), normalize(word)):
        return None
    start = text.index(word)
    end = start + len(word)
    proposal = word
    for lo, hi, choice in sorted(changes, reverse=True):
        if hi <= start or lo >= end:
            continue
        if lo < start or hi > end:
            return None
        proposal = proposal[: lo - start] + choice + proposal[hi - start :]
    return proposal if proposal != word else None


def preview(before, after, lines, result, changes):
    """Only a disappearing link can be restored. New links and ambiguity need review."""
    updates = []
    skipped = []
    original = {r["id"]: r["text"] for r in lines}
    revised = {r["id"]: r["text"] for r in result}
    for old, new in zip(before, after, strict=True):
        if old == new:
            continue
        panel, quote = old["panel"], old["quote"]
        replacement = None
        if len(old["lines"]) == 1 and not new["lines"] and isinstance(panel, str) and panel:
            key = old["lines"][0]
            replacement = _offsets(original[key], quote, changes.get(key, []))
        if not replacement:
            skipped.append({**old, "reason": "変更範囲または引用元を一意に対応付けられません"})
            continue
        fragment = normalize(replacement)
        linked = [k for k, text in revised.items() if fragment in normalize(text)]
        if (
            len(fragment) < (3 if fragment.isascii() else 2)
            or len(normalize(quote)) < (3 if normalize(quote).isascii() else 2)
            or linked != [key]
            or not _once(revised[key], replacement)
            or not _once(normalize(revised[key]), fragment)
            or any(c in replacement for c in '「」『』“”"\r\n')
            or any(
                other is not old
                and (
                    key in other["lines"]
                    and other["panel"] != panel
                    or normalize(other["quote"]) in (normalize(quote), fragment)
                )
                for other in before
            )
        ):
            skipped.append({**old, "reason": "新旧の引用が短すぎるか、行・場面・引用が競合します"})
            continue
        updates.append({"panel": panel, "line": key, "from": quote, "to": replacement})
    counts = Counter(normalize(r["to"]) for r in updates)
    if any(n > 1 for n in counts.values()):
        skipped.append({"reason": "変更後の複数の引用が重なります"})
    return updates, skipped


def amend(source, updates):
    """Modify only the inside of each matched pair of delimiters in the new document."""
    panels = source[0]["panels"]
    for change in updates:
        targets = [p for p in panels if isinstance(p, dict) and p.get("id") == change["panel"]]
        require(len(targets) == 1, "引用に対応する場面が一意に決まりません")
        panel = targets[0]
        body = panel["intent"]
        matches = [m for m in QUOTED.finditer(body) if m[0][1:-1] == change["from"]]
        require(len(matches) == 1, "演出文で同じ引用が繰り返されています")
        match = matches[0]
        panel["intent"] = body[: match.start() + 1] + change["to"] + body[match.end() - 1 :]
