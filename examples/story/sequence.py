"""Explicit local in-between proposal. No delivery, adoption, overwrite or reference video input."""

import argparse
from itertools import groupby
from pathlib import Path

from mv_pipeline.io import PipelineError
from mv_pipeline.story import boards, changes, planner, replan, world
from mv_pipeline.story import brief as instructions
from mv_pipeline.story.common import digest, new_directory, seal, write_new
from mv_pipeline.validate import require


def protected(shot):
    return bool(
        shot["status"] == "accepted"
        or shot["ranges"]
        or shot.get("note")
        or shot.get("take")
        or "manual" in (shot.get("direction_basis"), shot.get("camera_reason"), shot.get("effect_reason"))
    )


def split(board, panel_id, first, last):
    """All controls come from the current plan. Verify that the list really has a missing pose."""
    brief, shots = board["brief"], board["shots"]
    require(brief.get("pacing") in ("adaptive", "cuts"), "Use the optional adaptive/cuts planner.")
    ids = [p.get("assets", []) for p in brief["panels"] if p["id"] == panel_id]
    require(len(ids) == 1 and first in ids[0] and last in ids[0], "Unknown panel or image.")
    order = ids[0]
    require(len(set(order)) == len(order), "Repeated image IDs are ambiguous.")
    part = order[order.index(first) : order.index(last) + 1]
    require(len(part) >= 3, "A sequence needs a missing intermediate pose.")
    hits = [
        i
        for i, (a, b) in enumerate(zip(shots[:-1], shots[1:], strict=True))
        if a["panel"] == b["panel"] == panel_id and a["asset"] == first and b["asset"] == last
    ]
    require(len(hits) == 1, "There must be exactly one direct transition.")
    i = hits[0]
    s = shots[i]
    start = s["start"]
    end = s["end"]
    require(not protected(s), "The proposed interval is protected.")
    require(not any(start < a < end for a in planner.mandatory(brief)), "Existing timing inside the interval.")
    require(
        any(x["frame"] == end and x.get("asset") == last for x in brief.get("anchors", [])),
        "The final drawing must already be pinned to a frame.",
    )
    require(not any(r["start"] < end and start < r["end"] for r in brief.get("ranges", [])), "Existing range.")
    require(not any(x["panel"] == panel_id and x["asset"] in part[1:-1] for x in shots), "Already present.")
    width, extra = divmod(end - start, len(part) - 1)
    require(width >= 2, "Fewer than two frames per image.")
    spans = []
    cursor = start
    for j, key in enumerate(part[:-1]):
        stop = cursor + width + int(j < extra)
        spans.append(
            dict(
                id=f"sequence-{start}-{j}",
                kind="lock",
                panel=panel_id,
                asset=key,
                intent="指定された原画の順序を保つ局所案",
                start=cursor,
                end=stop,
            )
        )
        cursor = stop
    assert cursor == end
    return i, spans


def candidates(shots, i, allow_motion=False):
    """A removable boundary must be automatic and border the same image in the same panel."""
    options = []
    for j in range(1, len(shots)):
        before, now = shots[j - 1 : j + 1]
        if i in (j - 1, j) or now["basis"] != "music" or now["anchors"] or protected(before) or protected(now):
            continue
        if now["panel"] != before["panel"] or not now["asset"]:
            continue
        if before["asset"] != now["asset"]:
            continue
        if not allow_motion and any(s["move"] != "hold" or s["fx"] != "none" for s in (before, now)):
            continue
        lo = min(shots[i]["start"], before["start"])
        hi = max(shots[i]["end"], now["end"])
        options.append((hi - lo, j, lo, hi))

    def penalty(row):
        _, n, _, _ = row
        left, right = shots[n - 1 : n + 1]
        diff = sum(left[k] != right[k] for k in ("move", "fx"))
        return diff, right["fx"] != "none", right["move"] != "hold", row

    return sorted(options, key=penalty)


def exchange(ledger, board, updated, spans, i, j, lo, hi):
    """Use the same planner, but freeze every shot except two disjoint windows."""
    shots = board["shots"]
    frozen = [r for index, r in enumerate(shots) if index not in (i, j - 1, j)]
    pin = board["world"]
    music = board["music"]
    instructions.validate(updated, ledger.snapshot(pin), music)
    require(
        not any(shots[j - 1]["start"] < f < shots[j]["end"] for f in planner.mandatory(updated)),
        "Cannot remove a fixed point.",
    )
    style = board.get("profile")
    panels, rows = planner.generate(updated, music, board, profile=style, window=(lo, hi), frozen=frozen)
    old = {s["id"]: s for s in shots}
    new = {s["id"]: s for s in rows}
    altered = [
        dict(
            id=k,
            before=digest(old[k]),
            after=digest(new[k]),
            fields=sorted(f for f in old[k].keys() | new[k].keys() if old[k].get(f) != new[k].get(f)),
        )
        for k in sorted(old.keys() & new.keys())
        if old[k] != new[k]
    ]
    change = dict(
        note="同一原画内の自動切替を中間画へ移す。採否は保留",
        expanded=[lo, hi],
        windows=sorted([[shots[i]["start"], shots[i]["end"]], [shots[j - 1]["start"], shots[j]["end"]]]),
        outside=len(frozen),
        outside_digest=digest(frozen),
        retained=[s["id"] for s in frozen],
        instructions=[dict(kind="ranges", id=r["id"]) for r in spans],
        added=sorted(new.keys() - old.keys()),
        removed=sorted(old.keys() - new.keys()),
        updated=altered,
        merged=[{k: s[k] for k in ("start", "end", "asset", "move", "fx")} for s in shots[j - 1 : j + 1]],
        shifted_panels=[],
        profile=style,
        advice_in_window=False,
    )
    child = seal(
        dict(
            schema=boards.SCHEMA,
            world=pin,
            music=music,
            brief=updated,
            shots=rows,
            panels=panels,
            operation="sequence_exchange",
            parent=board["digest"],
            change=change,
            profile=style,
        )
    )
    report = boards.check(ledger, child)
    require(not report["errors"], "Proposed exchange has errors.")
    return child, report


def propose(ledger, board, panel_id, first, last, same=False, *, allow_motion=False):
    """Keep every other start and every scene. A same-count change may extend one neighbour."""
    require(
        type(same) is bool and type(allow_motion) is bool and (same or not allow_motion),
        "Specify a Boolean. Movement permission needs same-count mode.",
    )
    require(not boards.check(ledger, board)["errors"], "Parent failed validation.")
    shots = board["shots"]
    brief = board["brief"]
    i, spans = split(board, panel_id, first, last)
    n = len(spans) - 1
    if same:
        require(n == 1, "The same-count option supports one extra pose.")
    else:
        require("shot_count" not in brief, "The parent specifies a shot budget. Do not override it.")
    updated = dict(brief, ranges=[*brief.get("ranges", []), *spans])
    choices = candidates(shots, i, allow_motion) if same else [(0, None, shots[i]["start"], shots[i]["end"])]
    for _, j, lo, hi in choices:
        try:
            if same:
                child, report = exchange(ledger, board, updated, spans, i, j, lo, hi)
            else:
                child, report = replan.prepare(ledger, board, updated, lo, hi, "連続する指定原画の補間。採否は保留")
            after = {s["start"]: s for s in child["shots"]}
            require(len(after) == len(shots) + (0 if same else n), "Other shots would be reallocated.")
            require(board["panels"] == child["panels"], "Panel change.")
            for p in spans:
                require(p["start"] in after, "Missing pose.")
                r = after[p["start"]]
                require((r["asset"], r["end"]) == (p["asset"], p["end"]), "Pose differs.")
            for index, s in enumerate(shots):
                if i == index:
                    continue
                if j == index:
                    require(s["start"] not in after, "Expected one automatic boundary to disappear.")
                    continue
                require(s["start"] in after, "Lost another boundary.")
                t = after[s["start"]]
                if j == index + 1:
                    require(
                        t["end"] == shots[j]["end"] and t["asset"] == s["asset"] and t["panel"] == s["panel"],
                        "Unexpected image change.",
                    )
                    timing_fields = {"end", "end_sample", "level_change", "level_mean", "onset_peak"}
                    if s["basis"] == "music" and t["basis"] == "fixed":
                        timing_fields.update(("basis", "target_frame"))
                    require(
                        all(s.get(k) == t.get(k) for k in (s.keys() | t.keys()) - timing_fields),
                        "Direction change outside insert.",
                    )
                else:
                    require(s == t, "Unrelated change.")

            def run(seq):
                return [
                    (key, next(rows)["start"]) for key, rows in groupby(seq, key=lambda x: (x["panel"], x["asset"]))
                ]

            desired = shots[:i] + spans + shots[i + 1 :]
            require(run(desired) == run(child["shots"]), "Image order would change.")
            patch = changes.delta(board, child)
            require(
                changes.restore(changes.projection(board), patch) == changes.projection(child),
                "Delta replay mismatch.",
            )
            return child, report, patch
        except PipelineError:
            if not same:
                raise
    raise PipelineError("No safe automatic boundary available. Retain the original.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("ledger", "board", "panel", "first", "last", "out"):
        p.add_argument(k)
    p.add_argument("--same-count", action="store_true")
    p.add_argument(
        "--allow-motion",
        action="store_true",
        help="Same count only. Permit merging across automatic motion or effect changes. Inspect the proposed change before use.",
    )
    args = p.parse_args()
    original = boards.read_board(args.board)
    require("music" in original, "Use the full parent board with music.")
    child, report, patch = propose(
        world.Ledger(Path(args.ledger)),
        original,
        args.panel,
        args.first,
        args.last,
        args.same_count,
        allow_motion=args.allow_motion,
    )
    with new_directory(Path(args.out)) as tmp:
        for filename, data in [("board", child), ("check", report), ("delta", patch), ("brief", child["brief"])]:
            write_new(tmp / (filename + ".json"), data, compact=filename == "board")
    print("shots", len(child["shots"]), "pending", report["unknown"], "digest", child["digest"])
    if args.same_count:
        print("Merged automatic transition. Review the movement and effects.", child["change"]["merged"])


if __name__ == "__main__":
    main()
