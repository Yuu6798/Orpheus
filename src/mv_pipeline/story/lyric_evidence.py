"""Opt-in literal correspondence. Ambiguous text must never become a hidden time constraint."""

import math
import re
import unicodedata
from fractions import Fraction

QUOTED = re.compile(r'「([^」\n]+)」|『([^』\n]+)』|“([^”\n]+)”|"([^"\n]+)"')


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def end_frame(line, fps, frames):
    """Clip the exclusive end to the rendered clock after validating the source time."""
    end = math.ceil(Fraction(str(line["end_s"])) * fps)
    return min(frames, end) if frames is not None else end


def collect(data, fps, frames=None):
    if not data.get("link_lyrics"):
        return {}
    owners = {}
    quotes = {}
    for i, panel in enumerate(data["panels"]):
        quotes[i] = dict.fromkeys(m.group(0)[1:-1] for m in QUOTED.finditer(panel["intent"]))
        for item in quotes[i]:
            owners.setdefault(normalize(item), set()).add(i)
    lines = [(line, normalize(line["text"])) for line in data["lyrics"]]
    result = {}
    for i, words in quotes.items():
        evidence = []
        for item in words:
            fragment = normalize(item)
            candidates = [line for line, plain in lines if fragment and fragment in plain]
            row = {"quote": item, "line_ids": [r["id"] for r in candidates]}
            if len(fragment) < (3 if fragment.isascii() else 2):
                row["status"] = "too_short"
            elif not candidates:
                row["status"] = "unmatched"
            elif len(candidates) != 1 or len(owners[fragment]) != 1:
                row["status"] = "ambiguous"
            else:
                song = candidates[0]
                row.update(
                    status="candidate",
                    start=math.ceil(Fraction(str(song["start_s"])) * fps),
                    end=end_frame(song, fps, frames),
                )
            evidence.append(row)
        result[i] = evidence
    # Different quotes referring to one line from different panels cannot prove an owner.
    used = {}
    for i, evidence in result.items():
        for row in evidence:
            if row["status"] == "candidate":
                used.setdefault(row["line_ids"][0], set()).add(i)
    for evidence in result.values():
        for row in evidence:
            if row["status"] == "candidate" and len(used[row["line_ids"][0]]) > 1:
                row["status"] = "ambiguous"
    if data.get("pacing") in ("adaptive", "scenes"):
        _ordered(result, owners, lines, fps, frames)
    return result


def _ordered(result, owners, lines, fps, frames):
    """Resolve a refrain only between two independently identified, ordered neighbours."""
    order = {line["id"]: i for i, (line, _) in enumerate(lines)}
    anchors = [
        (i, order[r["line_ids"][0]]) for i, rows in result.items() for r in rows if r["status"] == "candidate"
    ]
    if len(anchors) < 2:
        return
    first, last = {}, {}
    for i, offset in anchors:
        first[i] = min(first.get(i, offset), offset)
        last[i] = max(last.get(i, offset), offset)
    keys = sorted(first)
    if any(last[a] >= first[b] for a, b in zip(keys, keys[1:])):
        return
    assigned = {offset for _, offset in anchors}
    proposals = {}
    for i, rows in result.items():
        lo = max((last[k] for k in keys if k < i), default=None)
        hi = min((first[k] for k in keys if k > i), default=None)
        if lo is None or hi is None:
            continue
        for row in rows:
            if row["status"] != "ambiguous" or len(row["line_ids"]) < 2 or len(owners[normalize(row["quote"])]) > 1:
                continue
            offsets = [order[key] for key in row["line_ids"] if lo < order[key] < hi]
            if len(offsets) == 1 and offsets[0] not in assigned:
                proposals.setdefault(offsets[0], []).append((i, row))
    for offset, candidates in proposals.items():
        if len({i for i, _ in candidates}) != 1:
            continue
        song = lines[offset][0]
        for _, row in candidates:
            row.update(
                status="candidate",
                via="ordered",
                alternatives=row["line_ids"],
                line_ids=[song["id"]],
                start=math.ceil(Fraction(str(song["start_s"])) * fps),
                end=end_frame(song, fps, frames),
            )


def bounds(links):
    """Summarize the extent of the lines; no claim about the syllable's position."""
    result = {}
    for i, rows in links.items():
        active = [r for r in rows if r["status"] == "candidate"]
        if active:
            result[i] = (min(r["start"] for r in active), max(r["end"] for r in active))
    return result


def verdict(rows, span):
    return [
        {
            **row,
            "status": ("covered" if span["start"] <= row["start"] and row["end"] <= span["end"] else "outside")
            if row["status"] == "candidate"
            else row["status"],
        }
        for row in rows
    ]


def proposed(k, limits):
    left = limits.get(k - 1)
    right = limits.get(k)
    return ([left[1]] if left else []) + ([right[0]] if right else [])


def penalty(k, limits, f, fps):
    left, right = limits.get(k - 1), limits.get(k)
    diff = max(0, left[1] - f if left else 0) + max(0, f - right[0] if right else 0)
    # Soft and bounded. Contradictory lines never overrule a fixed panel or a protected shot.
    return min(12, 1.5 + 1.5 * diff / fps) if diff > 0 else 0
