"""Optional scene allocation from the written form, timed lines and acoustic evidence."""

import bisect
import math
import re
from collections import Counter
from fractions import Fraction

import numpy as np

from . import lyric_evidence, pacing, section_cues

# Relative priors only. A section name is not evidence of an actual bar count.
FORM = (
    ("pre", 6, r"B\d|Bメロ|pre[- ]?chorus|プレコーラス"),
    ("verse", 12, r"A\d|Aメロ|\bverse"),
    ("chorus", 16, r"サビ|chorus|リフレイン"),
    ("intro", 8, r"intro|前奏|イントロ"),
    ("outro", 8, r"outro|終奏|アウトロ|後奏"),
    ("bridge", 8, r"ブリッジ|bridge|Cメロ"),
    ("inter", 6, r"間奏|interlude"),
    ("break", 3, r"ブレイク|break|打点"),
)
INTRO = 0.65
RETURN = 0.50
ACTION = 0.035
ACCENT = 0.025
BLEND = 0.85
MUSIC = 0.15
STANZA = 0.40
RECURRENCE = 0.85
TEXT = 0.5
TIMED = 1.3
ENDING = 2.0
REPEAT = 2.0
BOOKENDS = 0.70
REENTRY = 1.25


def _form(text):
    line = re.search(r"(?im)^(?:楽節|曲構成|Form)[ \t　：:]+(.+)$", text)
    if line:
        for part in re.split(r"[/／・,、+→]", line[1]):
            for name, length, pattern in FORM:
                if re.search(pattern, part, re.I):
                    yield name, length * (0.5 if "前半" in part or "後半" in part else 1.0)
                    break


def priority(data, i):
    panels = data["panels"]
    p = panels[i]
    mode = data.get("importance_mode", "ratio")
    if "weight" in p or ("importance" in p and mode != "accent"):
        return pacing.priority(p, mode)
    text = p["intent"]
    row = pacing.priority({k: v for k, v in p.items() if k != "importance"})
    parts = list(_form(text))
    prologue = i == 0 and bool(re.search(r"前奏|イントロ|\bintro\b", text, re.I))
    closing = i == len(panels) - 1 and bool(re.search(r"暗転|歌の終わり|終幕|結末|エピローグ|fade out", text, re.I))
    resume = bool(
        re.search(
            r"(?:歌声?|歌唱|ボーカル)(?:が|の)?(?:戻|再開|再び)|(?:間奏|無音|ブレイク)(?:が|を)?(?:明け|終え)|vocals? (?:return|resume)",
            text,
            re.I,
        )
    )
    # Saturate long prose and action lists. Describing a scene twice should
    # not automatically double its screen time.
    size = min(1.8, max(0.55, math.sqrt(len(text) / 200)))
    estimate = 1 + 0.48 * (size - 1) + ACTION * (row["action_groups"] - 3) + row["role_delta"] / 400
    estimate += INTRO * (prologue and not parts) + RETURN * resume
    if closing:
        estimate *= 0.78
    if parts:
        estimate = (1 - BLEND) * estimate + BLEND * sum(length for _, length in parts) / 10
    estimate *= 1 + (ACCENT * 0.4 if parts else ACCENT) * (p.get("importance", 3) - 3)
    return {
        **row,
        "units": max(1, round(300 * estimate)),
        "form": [name for name, _ in parts],
        "has_intro": prologue,
        "closing": closing,
        "vocal_return": resume,
        **({"importance": p["importance"]} if "importance" in p else {}),
    }


def allocation(data, rhythm):
    rows = [priority(data, i) for i in range(len(data["panels"]))]
    lyrics = data.get("lyrics", [])
    if len(lyrics) < 4 or len(rows) < 2:
        return rows
    lead = math.ceil(Fraction(str(lyrics[0]["start_s"])) * rhythm.fps)
    tail = rhythm.n - math.ceil(Fraction(str(lyrics[-1]["end_s"])) * rhythm.fps)
    # Intro/outro names describe instrumental spans only if supplied on
    # their own. Partial transcripts cannot justify a very large correction.
    if (lead + tail) > 0.45 * rhythm.n:
        return rows
    total = sum(r["units"] for r in rows)
    for row, part, duration in ((rows[0], "intro", lead), (rows[-1], "outro", tail)):
        if row.get("form") != [part] or duration < rhythm.fps:
            continue
        units = row["units"]
        observed = (total - units) * duration / (rhythm.n - duration)
        support = min(2.1 * units, max(0.5 * units, observed))
        row["unadjusted_units"] = units
        row["vocal_gap_frames"] = duration
        row["units"] = max(1, round((1 - BOOKENDS) * units + BOOKENDS * support))
    return rows


def _tokens(text):
    plain = lyric_evidence.normalize(text)
    ignore = {"って", "った", "して", "いた", "から", "ない", "いる", "えて", "まで", "には", "きに"}
    result = {c: 0.75 for c in plain if "\u3400" <= c <= "\u9fff"}
    result.update({plain[k : k + 2]: 1.0 for k in range(len(plain) - 1) if plain[k : k + 2] not in ignore})
    result.update({plain[k : k + 3]: 1.3 for k in range(len(plain) - 2)})
    return result


def _overlap(panels, lyrics):
    """Soft context, never a literal match. Avoid a dense panel-by-frame matrix."""
    # A sparse inverted index keeps common fragments from dominating the score.
    index = {}
    for i, panel in enumerate(panels):
        for token in _tokens(panel["intent"]):
            index.setdefault(token, []).append(i)
    hits = [[] for _ in panels]
    for k, line in enumerate(lyrics):
        scores = Counter()
        for token, weight in _tokens(line["text"]).items():
            ids = index.get(token, ())
            for i in ids:
                scores[i] += weight / len(ids)
        scale = max(1, max(scores.values(), default=0) / 9) ** 0.5
        for i, value in scores.items():
            if value > 0.6:
                hits[i].append((k, min(3, (value - 0.6) * 0.58) / scale))
    return [
        (np.array([i for i, _ in group], dtype=int), np.cumsum([0.0, *[score for _, score in group]]))
        for group in hits
    ]


class Evidence:
    def __init__(self, data, rhythm, prior):
        metre = rhythm.metre
        fps = rhythm.fps
        n = rhythm.n
        sections = np.zeros(n)
        for f, strength in rhythm.scene.items():
            sections[f] = strength
        base = (
            0.45 * sections
            + 0.25 * metre.pulse
            + 0.28 * metre.harmony
            + 0.5 * metre.tone
            + metre.phrase
            + 0.48 * metre.bar
            + 0.14 * metre.pair
            + 0.12 * metre.beat
        )
        self.benefit = MUSIC * rhythm.style["music"] * base
        self.lines = np.array(sorted(rhythm.lines), dtype=int)
        self.ends = np.array(
            [math.ceil(Fraction(str(line["end_s"])) * fps) for line in data.get("lyrics", [])], dtype=int
        )
        self.cues = section_cues.match(data, self.lines) if data.get("section_cues") else {}
        self.limits = rhythm.limits
        self.forms = [row.get("form", []) for row in prior]
        self.returns = {} if any("start" in p for p in data["panels"][1:]) else metre.recurrence(prior)
        self.text = None
        self.reward = np.zeros(n)
        self.edges = np.zeros(n)
        self.repeated = np.zeros(n)
        self.reentry = np.zeros(n)
        if len(self.lines):
            gap = self.lines - np.r_[0, self.ends[:-1]]
            self.reward[self.lines] = TIMED * (1 + np.clip(gap / (4 * fps), 0, 1))
            self.reward[self.lines[::4]] += STANZA
            if len(self.lines) > 2:
                # Entering a named vocal passage after a long rest carries more
                # information than a pause between neighbouring lines.
                typical = max(2 * fps, np.median(np.diff(self.lines)))
                self.reentry[self.lines] = REENTRY * np.clip(gap / typical - 1, 0, 1)
            valid = self.ends[self.ends < n]
            self.edges[valid] = 0.45
            self.edges[valid[-1:]] = ENDING if len(valid) == len(self.lines) else 0.45
            if data.get("link_lyrics"):
                self.text = _overlap(data["panels"], data["lyrics"])
                # Repeated openings may start a refrain. Reward runs, not an
                # isolated repeated syllable or a guessed story owner.
                words = [lyric_evidence.normalize(line["text"]) for line in data["lyrics"]]
                pairs = list(zip(words, words[1:]))
                counts = Counter(pairs)
                for j, pair in enumerate(pairs):
                    same_run = any(
                        pairs[j - distance] == pair and words[j - distance : j] == words[j : j + distance]
                        for distance in range(2, min(9, j + 1))
                    )
                    if (
                        not same_run
                        and counts[pair] > 1
                        and all(len(word) >= 3 for word in pair)
                        and (not j or counts[pairs[j - 1]] == 1)
                    ):
                        self.repeated[self.lines[j]] = REPEAT
        peaks = np.flatnonzero(
            (base > np.quantile(base, 0.78)) & (base >= np.roll(base, 1)) & (base > np.roll(base, -1))
        )
        self.events = np.unique(
            np.r_[
                peaks,
                np.flatnonzero(sections),
                np.flatnonzero(metre.beat),
                np.arange(0, n, max(1, round(0.75 * fps))),
                self.lines,
                self.ends,
            ]
        ).tolist()

    def cost(self, k, frames, fps):
        cost = -self.benefit[frames]
        if k in self.returns:
            cost -= RECURRENCE * np.array([self.returns[k].get(f, 0.0) for f in frames])
        if not len(self.lines):
            return cost
        if k in self.cues:
            # A line entrance is a soft cue, not an edit point. Prefer it
            # within the same range used for ordinary vocal re-entry.
            distance = np.abs(frames - self.cues[k]["frame"])
            cost -= (TIMED + REENTRY) * np.maximum(0, 1 - distance / (2 * fps))
        left, right = self.forms[k - 1], self.forms[k]
        if right and right[0] in ("inter", "outro", "break"):
            # A transition into an instrumental passage can be at the *end* of a line.
            cost -= self.edges[frames]
        else:
            cost -= self.reward[frames] * (
                0.50 if (left or right) and len(self.limits) < len(self.forms) / 2 else 1.0
            )
        if right and right[0] in ("verse", "pre", "bridge", "chorus"):
            cost -= self.reentry[frames]
        if right and right[0] == "chorus":
            cost -= self.repeated[frames]
        if left == ["intro"]:
            cost -= ENDING * (frames == self.lines[0])
        if self.limits:
            before, after = self.limits.get(k - 1), self.limits.get(k)
            miss = np.maximum(0, before[1] - frames) if before else np.zeros(len(frames))
            if after:
                miss += np.maximum(0, frames - after[0])
            cost += np.where(miss > 0, np.minimum(16, 2 * (1 + miss / fps)), 0)
        if self.text:
            # The difference between adjacent prefix sums telescopes to the
            # overlap of each line with the panel where that line was placed.
            idx = np.searchsorted(self.lines, frames)
            for i, sign in ((k - 1, -1), (k, 1)):
                keys, prefix = self.text[i]
                cost += TEXT * sign * prefix[np.searchsorted(keys, idx)]
        return cost


def _choices(allowed, first, last, goal, width, evidence, k, fps):
    goal = min(allowed[last], max(allowed[first], goal))
    pool = pacing._pool(allowed, first, last, round(goal), evidence.events, max(10 * fps, 2.25 * width))
    if len(pool) > 96:
        times = np.array(sorted(pool))
        cost = 0.7 * ((times - goal) / width) ** 2 + evidence.cost(k, times, fps)
        # Reserve regular samples as well as high-scoring and feasible extremes.
        pool = set(times[np.argsort(cost, kind="stable")[:72]].tolist())
        pool.update(times[np.linspace(0, len(times) - 1, 24, dtype=int)].tolist())
    pool.update((allowed[first], allowed[last]))
    targets = [goal, *lyric_evidence.proposed(k, evidence.limits)]
    if k in evidence.cues:
        targets.append(evidence.cues[k]["frame"])
    for target in targets:
        pos = bisect.bisect_left(allowed, target, first, last + 1)
        for index in (pos - 1, pos):
            if first <= index <= last:
                pool.add(allowed[index])
    return np.array(sorted(pool))


def align(i, j, starts, allowed, latest, gap, lower, prior, rhythm):
    """Bounded shortest path in a gap between hard starts. The latest path remains feasible."""
    a, b = starts[i], starts[j]
    total = sum(row["units"] for row in prior[i:j])
    fps = rhythm.fps
    width = max(3 * fps, 0.40 * (b - a) / (j - i))
    goal = a
    prev = np.array([a])
    best = np.zeros(1)
    history = []
    for k in range(i + 1, j + 1):
        ideal = (b - a) * prior[k - 1]["units"] / total
        goal += ideal
        if k == j:
            now, cost = np.array([b]), 0.0
        else:
            first = bisect.bisect_left(allowed, max(lower[k], prev[0] + gap))
            now = _choices(allowed, first, latest[k], goal, width, rhythm.evidence, k, fps)
            cost = 0.7 * ((now - goal) / width) ** 2 + rhythm.evidence.cost(k, now, fps)
        duration = now[:, None] - prev
        loss = best[None, :] + 0.65 * ((duration - ideal) / max(1.6 * fps, 0.36 * ideal)) ** 2
        loss[duration < gap] = np.inf
        history.append((prev, loss.argmin(axis=1)))
        best = loss.min(axis=1) + cost
        prev = now
    index = 0
    for k, (points, trace) in zip(range(j - 1, i, -1), reversed(history), strict=False):
        index = trace[index]
        starts[k] = int(points[index])
