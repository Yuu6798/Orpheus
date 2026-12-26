"""Explicit priors, conservative textual cues and bounded musical alignment."""

import bisect
import re
from fractions import Fraction

from ..validate import require
from . import lyric_evidence

PROFILES = {
    "balanced": {"period": 1.0, "attack": 0.80, "trend": 0.070, "music": 1.0},
    "linger": {"period": 1.34, "attack": 0.94, "trend": 0.125, "music": 0.80},
    "pulse": {"period": 0.74, "attack": 0.66, "trend": 0.043, "music": 1.15},
}
ROLES = {"setup": -20, "bridge": -45, "build": 10, "reveal": 25, "turn": 35, "climax": 60, "resolution": 20}
_ROLE_WORDS = {
    "climax": r"クライマックス|最高潮|大サビ|\bclimax\b",
    "turn": r"転機|転換点|逆転|\bturning point\b",
    "reveal": r"種明かし|判明|正体を明か|\breveal\b",
    "resolution": r"結末|終幕|エピローグ|\bepilogue\b",
    "build": r"発端|展開部|\brising action\b",
    "setup": r"導入|序章|プロローグ|\bprologue\b",
    "bridge": r"場面転換|つなぎの場面|\binterlude\b",
}
_ACTIONS = (
    r"止ま|止め|静止|\bstop",
    r"開[くきい]|ひら[くきい]|閉[じめ]|\bopen|\bclos",
    r"戻[るりっ]|帰[るりっ]|切り替|\breturn",
    r"変わ|変身|消え|現れ|\btransform|\bvanish",
    r"見[るてえ]|目線|視線|振り向|\blook",
    r"歩[くい]|走[るりっ]|立[つちっ]|昇[るりっ]|\brun|\bwalk",
    r"上[がげ]|下[りげ]|離れ|重な|触れ|\brise|\btouch|\blift",
)


def priority(panel, mode="ratio"):
    """Return integer hundredths of a weight, with auditable evidence. Never read the reference edit."""
    for key in ("weight", "importance"):
        if key in panel:
            if key == "importance" and mode == "soft":
                return {"source": "importance_soft", "importance": panel[key], "units": 300 + (panel[key] - 3) * 30}
            return {"source": key, "units": 100 * panel[key]}
    text = panel["intent"]
    role = panel.get("role")
    explicit = role is not None
    if not role:
        role = next((k for k, pattern in _ROLE_WORDS.items() if re.search(pattern, text, re.I)), None)
    clauses = sum(bool(token.strip()) for token in re.split(r"[\n。！？.!?]+", text))
    actions = sum(bool(re.search(pattern, text, re.I)) for pattern in _ACTIONS)
    # One action is not a licence to multiply duration. Bound all automatic adjustments.
    evidence = min(32, 4 * max(0, clauses - 1)) + 6 * actions
    units = 260 + evidence + ROLES.get(role, 0)
    return {
        "source": "role" if explicit else "inferred",
        "role": role,
        "clauses": clauses,
        "action_groups": actions,
        "role_delta": ROLES.get(role, 0),
        "units": units,
    }


def salience(analysis):
    """Map quarter-second evidence to nearby musical ticks without shifting the analysis clock."""
    info = analysis.get("structure")
    require(info, "演出案には --structure 付きの楽曲解析が必要です")
    fps = analysis["fps"]
    beats = analysis["beat_frames"]
    scene, local = {}, {}

    def add(table, f, strength):
        table[f] = max(table.get(f, 0), strength)
        j = bisect.bisect_left(beats, f)
        for b in beats[max(0, j - 1) : j + 1]:
            if abs(b - f) <= 0.20 * fps:
                table[b] = max(table.get(b, 0), strength * 0.94)

    for row in info["sections"][1:]:
        add(scene, row["start"], min(1.0, 0.48 + row["strength"]))
        add(local, row["start"], min(1.0, 0.40 + row["strength"]))
    for row in info["transitions"]:
        add(local, row["frame"], min(1.0, 0.18 + row["strength"]))
    for prev, now in zip(info["bins"], info["bins"][1:]):
        if now["chord"] != prev["chord"] and min(now["confidence"], prev["confidence"]) >= 0.25:
            add(local, now["frame"], 0.30)
    return scene, local


def _pool(allowed, first, last, goal, events, width):
    # The latest legal path is kept intact even if a wide region contains many events.
    mid = bisect.bisect_left(allowed, goal, first, last + 1)
    candidates = {allowed[k] for k in range(max(first, mid - 2), min(last + 1, mid + 3))}
    candidates.update((allowed[first], allowed[last]))
    a = bisect.bisect_left(events, max(allowed[first], goal - width))
    b = bisect.bisect_right(events, min(allowed[last], goal + width))
    for f in events[a:b]:
        k = bisect.bisect_left(allowed, f, first, last + 1)
        if k <= last and allowed[k] == f:
            candidates.add(f)
    return candidates


def align(i, j, starts, allowed, latest, gap, lower, prior, rhythm, original=None):
    """Minimize duration error, cumulative displacement and musical cost in each fixed gap."""
    a, b = starts[i], starts[j]
    total = sum(p["units"] for p in prior[i:j])
    events = sorted(rhythm.scene.keys() | rhythm.local.keys() | rhythm.down | rhythm.beats | rhythm.lines)

    def benefit(f):
        return (
            1.35 * rhythm.scene.get(f, 0)
            + 0.40 * rhythm.local.get(f, 0)
            + 0.24 * (f in rhythm.down)
            + 0.14 * (f in rhythm.beats)
            + 0.28 * (f in rhythm.lines)
            + 0.12 * rhythm.onset[f]
        )

    prev = {a: 0.0}
    history = []
    cumulative = 0
    for k in range(i + 1, j + 1):
        weight = prior[k - 1]["units"]
        cumulative += weight
        ideal = (b - a) * weight / total
        goal = a + round(Fraction((b - a) * cumulative, total))
        if original is not None:
            goal = b if k == j else original[k]["start"]
            ideal = goal - original[k - 1]["start"]
        width = max(rhythm.fps, min(8 * rhythm.fps, round(ideal * 0.23)))
        if k == j:
            choices = [b]
        else:
            first = bisect.bisect_left(allowed, max(lower[k], min(prev) + gap))
            last = latest[k]
            goal = min(allowed[last], max(allowed[first], goal))
            pool = _pool(allowed, first, last, goal, events, width)

            def estimate(f, goal=goal, width=width):
                return (abs(f - goal) / width - benefit(f), f)

            choices = sorted(set(sorted(pool, key=estimate)[:24]) | {allowed[first], allowed[last]})
            for suggested in lyric_evidence.proposed(k, rhythm.limits):
                p = bisect.bisect_left(allowed, suggested, first, last + 1)
                for index in (p - 1, p):
                    if first <= index <= last and allowed[index] not in choices:
                        choices.append(allowed[index])
        step = {}
        scale = max(1.0, min(ideal * 0.18, rhythm.fps * 4))
        for f in choices:
            moves = [(cost + 0.70 * ((f - t - ideal) / scale) ** 2, t) for t, cost in prev.items() if t + gap <= f]
            if not moves:
                continue
            cost, t = min(moves)
            if k < j:
                cost += 0.8 * ((f - goal) / width) ** 2 - benefit(f) * (
                    rhythm.style["music"] if rhythm.style else 1.0
                )
                if original is not None:
                    cost += 2.5 * abs(f - original[k]["start"]) / rhythm.fps
                elif rhythm.limits:
                    cost += lyric_evidence.penalty(k, rhythm.limits, f, rhythm.fps)
            step[f] = (cost, t)
        require(step, "配分可能な場面境界がありません")
        prev = {f: v[0] for f, v in step.items()}
        history.append(step)
    f = b
    for k, step in zip(range(j - 1, i, -1), reversed(history), strict=False):
        f = step[f][1]
        starts[k] = f


def evidence(data, spans, prior):
    fixed = [i for i, p in enumerate(data["panels"]) if not i or "start" in p] + [len(spans)]
    for i, j in zip(fixed, fixed[1:]):
        duration = spans[j - 1]["end"] - spans[i]["start"]
        total = sum(p["units"] for p in prior[i:j])
        for k in range(i, j):
            row = spans[k]
            row["allocation"] = {
                **prior[k],
                "ideal_frames": round(duration * prior[k]["units"] / total, 3),
                "actual_frames": row["end"] - row["start"],
            }
