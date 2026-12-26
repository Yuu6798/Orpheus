"""Propose retiming automatic cuts toward one beat of each bar. Never change the music grid."""

import argparse
from pathlib import Path

import numpy as np

from mv_pipeline.story import boards, brief, changes, planner, shot_timing, world
from mv_pipeline.story.common import new_directory, seal, write_new
from mv_pipeline.validate import require


def protected(s):
    return bool(
        s["status"] == "accepted"
        or s["anchors"]
        or s["ranges"]
        or s.get("take")
        or s.get("note")
        or "manual" in (s.get("direction_basis"), s.get("camera_reason"), s.get("effect_reason"))
    )


def scores(rhythm, size, number, lyrics):
    """Move only the bar and bar-pair terms. Never touch the observed pickup."""
    m = rhythm.metre
    notes = np.flatnonzero(m.beat)
    bar = np.flatnonzero(m.bar)
    starts = np.searchsorted(notes, bar)
    require(
        len(starts) >= 2
        and bool((starts < len(notes)).all())
        and np.array_equal(notes[starts], bar)
        and bool((np.diff(starts) == size).all()),
        "No complete, regular beat numbering. Keep the original.",
    )
    original = shot_timing._score(rhythm, lyrics)
    if number == 1:
        return original
    weights = rhythm.style["music"] * (shot_timing.BAR * m.bar[bar] + shot_timing.PAIR * m.pair[bar])
    result = original.copy()
    result[bar] -= weights
    shifted = starts + number - 1
    usable = shifted < len(notes)
    result[notes[shifted[usable]]] += weights[usable]
    return result


def targets(board, number):
    data = board["brief"]
    style = board.get("profile")
    clock = board["music"]
    require(style and data.get("pacing") in ("adaptive", "cuts"), "Use a profiled cuts/adaptive plan.")
    grid = clock.get("grid")
    size = grid.get("beats_per_bar") if isinstance(grid, dict) else None
    require(
        type(size) is int and 2 <= size <= 12 and type(number) is int and 1 <= number <= size,
        "Select an existing beat of the bar, starting at 1.",
    )
    shots = board["shots"]
    rhythm = planner.Rhythm(data, clock, style)
    metre = rhythm.metre
    assert metre is not None  # "pacing" was required above
    value = scores(rhythm, size, number, data.get("lyric_cuts", True))
    positions = [s["start"] for s in shots]
    fixed = {i for i, s in enumerate(shots) if protected(s)}
    if number == 1:
        return positions, fixed, {}, metre.source
    hard = planner.mandatory(data)
    boundaries = (
        [0]
        + [
            i
            for i, s in enumerate(shots)
            if i
            and (
                i in fixed
                or i - 1 in fixed
                or s["basis"] != "music"
                or s["start"] in hard
                or s["panel"] != shots[i - 1]["panel"]
            )
        ]
        + [len(shots)]
    )
    reference = {}
    for i, j in zip(boundaries[:-1], boundaries[1:], strict=True):
        if j - i <= 1:
            continue
        start = shots[i]["start"]
        end = shots[j - 1]["end"]
        length = end - start
        parts = j - i
        min_gap = max(2, int(length / parts * shot_timing.MIN_FRACTION))
        require(length >= min_gap * parts, "No feasible gaps between protected starts.")
        chosen = shot_timing._place(start, end, parts, value, min_gap)
        ordered = list(shot_timing._rank(rhythm, shots[i]["panel"], chosen, min_gap, value, None))
        require(len(ordered) == parts - 1, "Changed number of starts.")
        for k, (p, nominal) in enumerate(ordered, i + 1):
            positions[k] = int(p)
            reference[k] = int(nominal)
    require(
        all(x < y for x, y in zip(positions[:-1], positions[1:], strict=True)) and positions[-1] < clock["frames"], "Invalid order."
    )
    return positions, fixed, reference, metre.source


def propose(ledger, board, number):
    """Keep the original brief and panel clock. Temporary planner constraints never become authored cues."""
    report = boards.check(ledger, board)
    require(not report["errors"], "Parent failed validation.")
    starts, fixed, goals, source = targets(board, number)
    before = board["shots"]
    moved = [[s["start"], t] for s, t in zip(before, starts, strict=True) if s["start"] != t]
    if not moved:
        return board, report, None
    data = board["brief"]
    music = board["music"]
    original = data.get("anchors", [])
    temporary = []
    locked = [s for i, s in enumerate(before) if i in fixed]
    for i, (s, f) in enumerate(zip(before, starts, strict=True)):
        if i in fixed:
            continue
        if i not in goals and not s["asset"]:
            continue
        extra = {"asset": s["asset"]} if s["asset"] else {}
        temporary.append(
            dict(id=f"timing-preview-{i}", frame=f, panel=s["panel"], intent="自動切替位置の試算", **extra)
        )
    data_for_planner = dict(data, shot_count=len(starts), anchors=[*original, *temporary])
    brief.validate(data_for_planner, ledger.snapshot(board["world"]), music)
    panels, generated = planner.generate(data_for_planner, music, board, profile=board["profile"], frozen=locked)
    require([r["start"] for r in generated] == starts, "Planner changed the requested distribution.")
    require(
        [(s["id"], s["start"], s["end"]) for s in panels]
        == [(s["id"], s["start"], s["end"]) for s in board["panels"]],
        "Panel moved.",
    )
    shots = []
    for i, (p, r) in enumerate(zip(before, generated, strict=True)):
        require((p["panel"], p["asset"]) == (r["panel"], r["asset"]), "Image order changed.")
        if i in fixed:
            require(p == r, "Protected shot changed.")
        if p["start"] == r["start"] and p["end"] == r["end"]:
            shots.append(p)
            continue
        require(not protected(p) and r["status"] == p["status"], "Cannot retime this shot.")
        r["basis"] = p["basis"]
        r["target_frame"] = goals.get(i, p["target_frame"])
        r["anchors"] = p["anchors"]
        shots.append(r)
    child = seal(
        dict(
            schema=boards.SCHEMA,
            world=board["world"],
            brief=data,
            music=music,
            profile=board["profile"],
            panels=board["panels"],
            operation="cut_beat_preview",
            parent=board["digest"],
            shots=shots,
            change=dict(
                beat_number=number,
                source=source,
                beat_size=music["grid"]["beats_per_bar"],
                moved=moved,
                locked=[s["id"] for s in locked],
                retained=sum(p == r for p, r in zip(before, shots, strict=True)),
            ),
        )
    )
    check = boards.check(ledger, child)
    require(not check["errors"], "Validation failed after timing proposal.")
    patch = changes.delta(board, child)
    require(changes.restore(changes.projection(board), patch) == changes.projection(child), "Delta mismatch.")
    return child, check, patch


def from_bar(board, seconds):
    """Suggest a cut phase from a known bar start. Immutable input grid only."""
    from mv_pipeline.story import music, pulse

    source = board["music"]
    music.validate(source)
    grid = source.get("grid")
    require(
        type(seconds) in (float, int) and 0 <= seconds < source["samples"] / source["rate"], "Time outside audio."
    )
    require(
        isinstance(grid, dict) and source.get("beat_source") == "grid",
        "An explicit grid is required for a bar cue.",
    )
    beats = grid.get("beats_s")
    size = grid.get("beats_per_bar")
    phase = grid.get("downbeat_phase")
    require(
        type(size) is int and 2 <= size <= 12 and type(phase) is int and 0 <= phase < size,
        "No regular bar numbering.",
    )
    require(len(beats) >= 2 * size and grid["downbeats"] == beats[phase::size], "Irregular beat numbering.")
    result = pulse._bar_mark(beats, seconds, size)
    if result is None:
        return None
    point, details = result
    number = (point - phase) % size + 1
    return dict(beat=number, grid_phase=phase, size=size, **details)


def from_bars(board, marks):
    """Abstain unless all user-provided bar starts map to distinct beats with one consistent number."""
    require(isinstance(marks, (list, tuple)) and marks, "Provide bar starts in seconds.")
    cues = [from_bar(board, sec) for sec in marks]
    if any(r is None for r in cues):
        return None
    if len({r["beat"] for r in cues}) != 1 or len({r["beat_index"] for r in cues}) != len(marks):
        return None
    return {**cues[0], "all_marks": cues}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("ledger", "board", "out"):
        p.add_argument(k, type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--beat", type=int, help="One-based. 1 keeps the original, including manual edits.")
    choice.add_argument(
        "--bar-at",
        action="append",
        type=float,
        help="A known musical bar start in seconds. Repeat to check consistency. Requires a grid. Verify tempo and metre too.",
    )
    args = p.parse_args()
    b = boards.read_board(args.board)
    cue = None
    if args.bar_at is not None:
        cue = from_bars(b, args.bar_at)
        if cue is None:
            p.error("No consistent beat at all specified bar starts. Parent kept. No proposal was written.")
        args.beat = cue["beat"]
    child, report, patch = propose(world.Ledger(args.ledger), b, args.beat)
    with new_directory(args.out) as out:
        write_new(out / "board.json", child, compact=True)
        write_new(out / "check.json", report)
        if patch is not None:
            write_new(out / "delta.json", patch)
        write_new(
            out / "review.json",
            dict(parent=b["digest"], beat=args.beat, cue=cue, unchanged=patch is None, result=child["digest"]),
        )
    print("shots", len(child["shots"]), "unchanged", patch is None, "pending", report["unknown"])


if __name__ == "__main__":
    main()
