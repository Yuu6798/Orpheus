"""Constraint-first shot planning. No external writers, no rendered media."""

import bisect
import math
from fractions import Fraction
from itertools import groupby
from statistics import fmean

from ..validate import require
from . import brief, direction, lyric_evidence, pacing
from .common import digest


class Rhythm:
    def __init__(self, data, music, profile=None):
        self.fps = music["fps"]
        self.n = music["frames"]
        self.rms = music["rms"]
        self.onset = music["onset"]
        self.beats = set(music["beat_frames"])
        self.down = set(music["downbeat_frames"])
        self.lines = {math.ceil(Fraction(str(l["start_s"])) * self.fps) for l in data.get("lyrics", [])}
        self.cadence = max(1, round(data.get("cadence_s", 4) * self.fps))
        require(profile is None or profile in pacing.PROFILES, "演出の種類を確認してください")
        self.style = pacing.PROFILES.get(profile)
        self.scene, self.local = pacing.salience(music) if self.style else ({}, {})
        self.mode = data.get("pacing")
        self.metre = None
        if self.mode:
            require(self.style, "pacing には --profile を指定してください")
            from .metre import Metre

            self.metre = Metre(music)
        self.links = lyric_evidence.collect(data, self.fps, self.n)
        self.limits = lyric_evidence.bounds(self.links)
        require(not self.links or self.style, "歌詞引用の照合には --profile を指定してください")
        self.period = self.cadence
        self.auto_moves = data.get("auto_moves", ("hold", "push_in", "pull_out"))
        if self.style:
            self.period = max(1, round(self.cadence * self.style["period"]))
        else:
            require(
                not any("importance" in p or "role" in p for p in data["panels"]),
                "重要度と役割には --profile を指定してください",
            )

    def cues(self, f):
        return {
            "beat": f in self.beats,
            "downbeat": f in self.down,
            "lyric": f in self.lines,
            "onset": self.onset[f],
            "level": self.rms[f],
            **(self.metre.evidence(f) if self.metre else {}),
            **(
                {"section": round(self.scene.get(f, 0), 4), "change": round(self.local.get(f, 0), 4)}
                if self.style
                else {}
            ),
        }

    def choose(self, target, low, high, radius, *, panel=None, advice=None):
        # Truncate the soft search window only after hard feasibility is known.
        center = max(low, min(high, target))

        def score(f):
            reward = (
                0.46 * (f in self.beats) + 0.35 * (f in self.down) + 0.65 * (f in self.lines) + 0.55 * self.onset[f]
            )
            if self.style:
                reward += self.style["music"] * 0.82 * self.local.get(f, 0)
            return reward - abs(f - center) / radius, -abs(f - center), -f

        window = range(max(low, center - radius), min(high, center + radius) + 1)
        native = max(window, key=score)
        return self.assist(panel, target, native, window, score, advice)

    def assist(self, panel, target, native, window, score, advice):
        if advice is None:
            return native
        if hasattr(advice, "observe"):
            advice.observe(native, window, score)
            return native
        # The adapter may rank already feasible cuts. It cannot add a boundary
        # outside the native search window or move a protected edge.
        offers = {
            f: ids
            for f, ids in advice.near(panel, native, window).items()
            if f in window and abs(f - native) * 4 <= self.fps
        }

        def assisted(f):
            base, proximity, order = score(f)
            return base + (advice.gain if f in offers else 0), proximity, order

        # All unoffered points already lost to native. Compare only sparse offers.
        chosen = max((native, *offers), key=assisted) if offers and native not in offers and advice.gain else native
        advice.record(panel, target, native, chosen, offers)
        return chosen

    def subdivide(self, start, end, *, panel=None, advice=None):
        point = start
        minimum = max(2, round(self.period * 0.44))
        while end - point >= 2 * minimum:
            # High local energy shortens the target; lyric and beat onsets influence its exact position.
            level = fmean(self.rms[point : min(end, point + self.period)])
            goal = max(minimum, round(self.period * (1.28 - 0.49 * min(1, level))))
            if end - point < goal + minimum:
                break
            target = point + goal
            point = self.choose(
                target, point + minimum, end - minimum, max(1, round(goal * 0.32)), panel=panel, advice=advice
            )
            yield point, target


def intervals(data):
    return [(r["start"], r["end"]) for r in data.get("ranges", []) if r["kind"] in ("still", "lock")]


def mandatory(data):
    points = {0}
    for r in data.get("ranges", []):
        points.update((r["start"], r["end"]))
    points.update(a["frame"] for a in data.get("anchors", []))
    for lo, hi in intervals(data):
        require(not any(lo < f < hi for f in points), f"固定区間内に別の切替があります: [{lo},{hi})")
    return points


def _slots(i, j, starts, bounds, margins, lower, upper, spacing):
    """Reserve the latest usable start for each remaining panel.

    A point exactly on a cue is fine. Avoid new slivers next to it when
    possible, relaxing only the preference, never a fixed position.
    """
    a, b = starts[i], starts[j]
    for gap in dict.fromkeys((spacing, 2, 1)):
        allowed = [f for f in range(a + gap, b - gap + 1) if not bounds[f] and margins[f] >= gap]
        if len(allowed) < j - i - 1:
            continue
        latest = {}
        limit = b
        for k in reversed(range(i + 1, j)):
            idx = bisect.bisect_right(allowed, min(upper[k], limit - gap)) - 1
            if idx < 0 or allowed[idx] < lower[k]:
                break
            latest[k] = idx
            limit = allowed[idx]
        else:
            return allowed, latest, gap
    require(False, "指定パネルの順序・保護区間と両立する開始コマがありません")


def panel_spans(data, rhythm, previous=None, *, window=None, frozen=()):
    """Split the gaps between authored starts. Never move a fixed start or split a protected span."""
    panels = data["panels"]
    prior = (
        [pacing.priority(p, data.get("importance_mode", "ratio")) for p in panels] if rhythm.style or window else []
    )
    use_scenes = rhythm.mode in ("scenes", "adaptive") and not window
    if use_scenes:
        from . import scene_time

        prior = scene_time.allocation(data, rhythm)
        rhythm.evidence = scene_time.Evidence(data, rhythm, prior)
    starts = {0: 0, len(panels): rhythm.n}
    starts.update({i: r["start"] for i, r in enumerate(panels) if "start" in r})
    if previous is not None:
        old = previous["panels"]
        require([p["id"] for p in old] == [p["id"] for p in panels], "採用保持には同じパネルの順序が必要です")
        for i, row in enumerate(old):
            if window and window[0] < row["start"] < window[1]:
                continue
            require(starts.get(i, row["start"]) == row["start"], "採用版とパネル開始が競合しています")
            starts[i] = row["start"]
    hard = sorted(starts)
    # A cue belongs to its original panel, not just to a point on the master clock.
    ids = {p["id"]: i for i, p in enumerate(panels)}
    lower = [0] * (len(panels) + 1)
    upper = [rhythm.n] * (len(panels) + 1)
    for r in [*data.get("ranges", []), *data.get("anchors", []), *frozen]:
        if "panel" not in r:
            continue
        k = ids[r["panel"]]
        a, b = (r["frame"], r["frame"] + 1) if "frame" in r else (r["start"], r["end"])
        upper[k] = min(upper[k], a)
        lower[k + 1] = max(lower[k + 1], b)
    for k, value in starts.items():
        if window and lower[k] > upper[k]:
            require(
                False,
                f"指定範囲か保護カットが場面の移動を妨げています。元の場面境界 f{value} と新しい指定を含む範囲を確認してください",
            )
        require(
            lower[k] <= value <= upper[k],
            f"固定位置 f{value} が指定パネルと競合します。許容範囲 [{lower[k]}, {upper[k]}]",
        )
    protected = intervals(data)
    blocked = bytearray(rhythm.n + 1)
    for a, b in protected:
        blocked[a + 1 : b] = bytes([1]) * (b - a - 1)
    require(not any(blocked[f] for f in starts.values()), "固定パネルの開始が静止か固定カットの途中です")
    spacing = max(2, min(round(rhythm.fps / 2), round(rhythm.cadence / 4)))
    margins = bytearray([spacing]) * (rhythm.n + 1)
    cues = {a["frame"] for a in data.get("anchors", [])}
    for row in data.get("ranges", []):
        cues.update((row["start"], row["end"]))
    for cue in cues:
        for f in range(max(0, cue - spacing + 1), min(rhythm.n + 1, cue + spacing)):
            if f not in cues:
                margins[f] = min(margins[f], abs(f - cue))
    for i, j in zip(hard, hard[1:]):
        a, b = starts[i], starts[j]
        require(b - a >= j - i, "パネル開始時刻の順序または尺が不正です")
        if j == i + 1:
            continue
        allowed, latest, gap = _slots(i, j, starts, blocked, margins, lower, upper, spacing)
        if use_scenes:
            scene_time.align(i, j, starts, allowed, latest, gap, lower, prior, rhythm)
            continue
        if rhythm.style or window:
            pacing.align(
                i,
                j,
                starts,
                allowed,
                latest,
                gap,
                lower,
                prior,
                rhythm,
                previous["panels"] if window and previous else None,
            )
            continue
        total = sum(p.get("weight", 1) for p in panels[i:j])
        weight = 0
        for k in range(i + 1, j):
            weight += panels[k - 1].get("weight", 1)
            target = a + round(Fraction((b - a) * weight, total))
            first = bisect.bisect_left(allowed, max(lower[k], starts[k - 1] + gap))
            last = latest[k]
            target = min(allowed[last], max(allowed[first], target))
            radius = max(1, rhythm.fps)
            # Candidate indices remain feasible even for tightly packed protected ranges.
            candidate = rhythm.choose(target, allowed[first], allowed[last], radius)
            idx = bisect.bisect_left(allowed, candidate, first, last + 1)
            if allowed[idx] != candidate:
                before = allowed[idx - 1]
                if candidate - before <= allowed[idx] - candidate:
                    idx -= 1
            starts[k] = allowed[idx]
    spans: list[dict] = [
        {
            "id": p["id"],
            "start": starts[i],
            "end": starts[i + 1],
            "basis": "fixed" if i == 0 or "start" in p else ("previous" if previous and i in hard else "music"),
        }
        for i, p in enumerate(panels)
    ]
    if rhythm.style:
        pacing.evidence(data, spans, prior)
        if use_scenes:
            for i, row in enumerate(spans):
                strength = rhythm.evidence.returns.get(i, {}).get(row["start"], 0.0)
                row["allocation"]["phrase_return"] = round(strength, 5)
                if i in rhythm.evidence.cues:
                    row["allocation"]["section_cue"] = rhythm.evidence.cues[i]
        if rhythm.links:
            for i, row in enumerate(spans):
                row["lyric_links"] = lyric_evidence.verdict(rhythm.links[i], row)
    if window and previous:
        for i, (old_span, new_span) in enumerate(zip(previous["panels"], spans, strict=True)):
            if (old_span["start"], old_span["end"]) == (new_span["start"], new_span["end"]):
                spans[i] = dict(old_span)
    return spans


def _pan(rhythm, panel, start, end):
    """音量の変化が小さい区間。auto_moves にパンがあるときだけ、向きを場面と開始コマから決めて添える。"""
    pans = [m for m in rhythm.auto_moves if m.startswith("pan_")]
    if not pans or end - start < rhythm.fps:
        return "hold", "steady"
    return pans[int(digest([panel["id"], start])[:8], 16) % len(pans)], "steady_pan"


def _choice(rhythm, panel, spans, start, end, span):
    fixed_asset, move, effect = brief.constraints(panel, spans)
    candidates = panel.get("assets", [])
    # Ordered key art should never jump back to the opening drawing when more shots are needed.
    index = ((start + end - 2 * span["start"]) * len(candidates)) // (2 * (span["end"] - span["start"]))
    asset = fixed_asset or (candidates[index] if candidates else None)
    levels = rhythm.rms[start:end]
    third = max(1, len(levels) // 3)
    strength = fmean(levels)
    trend = fmean(levels[-third:]) - fmean(levels[:third])
    attack = max(rhythm.onset[start:end])
    # A transient late in a long shot is not evidence for an accent at the cut.
    head = max(rhythm.onset[start : min(end, start + max(1, round(rhythm.fps * 0.12)))])
    emphasis = start in rhythm.beats or start in rhythm.lines or trend >= 0.15
    short = end - start < max(2, round(rhythm.fps * 0.5))
    camera_reason = "instruction"
    if move is None:
        if short:
            move, camera_reason = "hold", "short"
        elif strength < 0.20:
            move, camera_reason = "hold", "quiet"
        elif abs(trend) < (rhythm.style["trend"] if rhythm.style else 0.07):
            move, camera_reason = _pan(rhythm, panel, start, end)
        elif trend > 0:
            move, camera_reason = "push_in", "rising"
        else:
            move, camera_reason = "pull_out", "falling"
        if move not in rhythm.auto_moves:
            move, camera_reason = "hold", "auto_moves"
        move_reason = "music"
    else:
        move_reason = "instruction"
    effect_reason = "instruction"
    if effect is None:
        threshold = rhythm.style["attack"] if rhythm.style else 0.8
        accent = (
            not short
            and not (move == "hold" and move_reason == "instruction")
            and head >= threshold
            and (emphasis or rhythm.local.get(start, 0) >= 0.55)
        )
        effect = "accent" if accent else "none"
        effect_reason = "attack_and_cue" if accent else "no_accent"
    require(move == "hold" or end - start >= 2, f"{panel['id']}: 1コマではカメラを動かせません")
    return {
        "asset": asset,
        "status": "proposed" if asset else "unselected",
        "take": None,
        "move": move,
        "fx": effect,
        "direction_basis": move_reason,
        "camera_reason": camera_reason,
        "effect_reason": effect_reason,
        "level_change": round(trend, 5),
        "onset_at_cut": head,
        "level_mean": round(strength, 5),
        "onset_peak": attack,
    }


def _ordered_art(data, shots, pinned):
    """Constrain automatic choices between explicit selections on the same panel."""
    for panel, (_, group) in zip(data["panels"], groupby(shots, key=lambda x: x["panel"]), strict=True):
        assets = panel.get("assets", [])
        if len(assets) < 2:
            continue
        indices = {k: i for i, k in enumerate(assets)}
        rows = list(group)
        fixed = [i for i, row in enumerate(rows) if row["start"] in pinned]
        for left, right in zip([-1, *fixed], [*fixed, len(rows)]):
            lo = indices.get(rows[left]["asset"], 0) if left >= 0 else 0
            hi = indices.get(rows[right]["asset"], len(assets) - 1) if right < len(rows) else len(assets) - 1
            # An explicitly repeated or earlier drawing begins a new pass.
            if left >= 0 and hi <= lo:
                hi = len(assets) - 1
            for item in rows[left + 1 : right]:
                item["asset"] = assets[max(lo, min(hi, indices[item["asset"]]))]


def _old_count(data, music, previous, profile, keep, fixed):
    """Use the old profile as a density control. No assets, rendering, or preview calls."""
    original = {k: v for k, v in data.items() if k not in ("pacing", "shot_count", "lyric_cuts", "section_cues")}
    if original.get("importance_mode") == "accent":
        original["importance_mode"] = "soft"
    base = Rhythm(original, music, profile)
    spans = panel_spans(original, base, previous)
    points = mandatory(original) | {music["frames"]} | {s["start"] for s in spans}
    for shot in keep.values():
        points.update((shot["start"], shot["end"]))
    ordered = sorted(points)
    total = len(ordered) - 1
    for a, b in zip(ordered, ordered[1:]):
        if (a, b) not in fixed and a not in keep:
            total += sum(1 for _ in base.subdivide(a, b))
    return total


def generate(data, music, previous=None, *, advice=None, profile=None, window=None, frozen=()):
    rhythm = Rhythm(data, music, profile)
    points = mandatory(data)
    panels = panel_spans(data, rhythm, previous, window=window, frozen=frozen)
    points.update(p["start"] for p in panels)
    points.add(rhythm.n)
    keep = {x["start"]: x for x in previous["shots"] if x["status"] == "accepted"} if previous else {}
    keep.update({x["start"]: x for x in frozen})
    for row in keep.values():
        require(
            not any(row["start"] < p < row["end"] for p in points), f"採用カット内で新しい切替が競合: {row['id']}"
        )
        points.update([row["start"], row["end"]])
    fixed = set(intervals(data))
    require(not any(lo < f < hi for lo, hi in fixed for f in points), "採用カットが保護区間の途中にあります")
    ordered = sorted(points)
    targets = {}
    if advice is not None:
        advice.bind(data, music)
    if rhythm.mode in ("adaptive", "cuts"):
        from .shot_timing import subdivide

        total = data.get("shot_count")
        if total is None:
            total = (
                len(previous["shots"])
                if window and previous
                else _old_count(data, music, previous, profile, keep, fixed)
            )
        targets = subdivide(data, rhythm, panels, ordered, fixed, keep, total, advice)
    else:
        pi = 0
        for left, right in zip(ordered, ordered[1:]):
            if left == panels[pi]["end"]:
                pi += 1
            if (left, right) not in fixed and left not in keep:
                targets.update(rhythm.subdivide(left, right, panel=panels[pi]["id"], advice=advice))
    cuts = sorted(points | targets.keys())
    shots = []
    pinned = set(keep)
    pi = 0
    for start, end in zip(cuts, cuts[1:]):
        if start == panels[pi]["end"]:
            pi += 1
        panel = data["panels"][pi]
        spans = brief.active(data, start, end)
        markers = [r for r in data.get("anchors", []) if r["frame"] == start]
        if any("asset" in r for r in spans + markers):
            pinned.add(start)
        if start in keep:
            saved = keep[start]
            require(
                saved["end"] == end and saved["panel"] == panel["id"] and saved["panel_digest"] == digest(panel),
                f"採用カットのパネルまたは尺が変更されています: {saved['id']}",
            )
            shots.append(dict(saved))
        else:
            shot = {
                "id": f"s{start:08d}",
                "panel": panel["id"],
                "panel_digest": digest(panel),
                "start": start,
                "end": end,
                "start_sample": round(Fraction(start * music["rate"], rhythm.fps)),
                "end_sample": music["samples"]
                if end == rhythm.n
                else round(Fraction(end * music["rate"], rhythm.fps)),
                "basis": "music" if start in targets else ("panel" if start == panels[pi]["start"] else "fixed"),
                "target_frame": targets.get(start),
                "cues": rhythm.cues(start),
                "ranges": [r["id"] for r in spans],
                "anchors": [r["id"] for r in markers],
                **_choice(rhythm, panel, spans + markers, start, end, panels[pi]),
            }
            shots.append(shot)
    _ordered_art(data, shots, pinned)
    direction.propose(data, music, shots, keep, pinned)
    return panels, shots
