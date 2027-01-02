"""Put the actions of a score in order, and let each one write its part into the plan of its fighter."""

from dataclasses import dataclass, field

import numpy as np

from .moves import air, blade, ground, spear, struck
from .moves.blade import WINDUP
from .plan import Plan
from .skeleton import Rig
from .solve import Stage
from .timeline import Clock

SINK = 0.25  # how far hips may be pulled down by a wide step, for legs of neutral length
IDLE_S = 0.25  # a shorter break is not worth a guard
ALOFT_S = 0.25  # a fall that starts within this time starts the take in the air
MOVES = {
    "burst_dash": ground.burst_dash,
    "blink_step": ground.blink_step,
    "slide_brake": ground.slide_brake,
    "aerial_slam": air.aerial_slam,
    "vault_hover_dive": air.vault_hover_dive,
    "iai_draw_slash": blade.iai_draw_slash,
    "slash": blade.slash,
    "chiburi_noto": blade.chiburi_noto,
    "blade_clash": blade.blade_clash,
    "polearm_sweep": spear.polearm_sweep,
    "throw_weapon_anchor": spear.throw_weapon_anchor,
    "recall_weapon": spear.recall_weapon,
    "deploy_polygon_field": spear.deploy_polygon_field,
    "causal_hit": struck.causal_hit,
}
# When an action strikes, and the fields of its data that are moments of the take.
STRIKES = ("iai_draw_slash", "slash", "polearm_sweep", "aerial_slam", "vault_hover_dive")
MOMENTS = (
    "start_s", "impact_s", "recover_end_s", "hover_start_s", "dive_start_s", "throw_s", "land_s", "recall_s",
    "detonate_s", "clash_s",
)  # fmt: skip


@dataclass
class Act:
    actor: str
    kind: str
    data: dict
    begin: float  # when it would like to start
    least: float  # and how late it can
    first: bool = False
    follow: float = np.inf  # when the next one starts
    next_kind: str = ""
    next_data: dict | None = None
    leads: bool = False
    peer: str = ""
    way: np.ndarray | None = None
    done: float = 0.0  # from here on another action may take over
    through: float = 0.0  # but it waits until here if it can: a cut should not stop in the middle
    rest: float = 0.0  # from here on nothing more happens
    home: float | None = None  # when the fighter should be back on guard


@dataclass
class Fighter:
    name: str
    plan: Plan
    clock: Clock
    acts: list = field(default_factory=list)
    stage: Stage | None = None


@dataclass
class Performance:
    fighters: dict
    hits: list
    clashes: list
    cues: list
    remarks: list


def _window(kind, d):
    """When an action wants to start, and the last moment at which it still can."""
    if kind in WINDUP:
        return d["impact_s"] - WINDUP[kind] * d["windup_s"], d["impact_s"] - (0.20 if kind == "slash" else 0.28)
    if kind == "polearm_sweep":
        swing = 0.65 * d["duration_s"]
        return d["impact_s"] - swing - 0.10 - 0.3 * abs(d["step_m"]), d["impact_s"] - swing - 0.04
    if kind == "vault_hover_dive":
        return d["start_s"] - 0.18, d["start_s"] - 0.08
    if kind == "throw_weapon_anchor":
        return d["throw_s"] - 0.34, d["throw_s"] - 0.26
    if kind == "recall_weapon":
        early = 0.19 if d["warp_to_weapon"] else 0.30
        return d["recall_s"] - early, d["recall_s"] - 0.7 * early
    if kind == "deploy_polygon_field":
        return d["start_s"] - 0.32, d["start_s"] - 0.18
    if kind == "blade_clash":
        return d["clash_s"] - 0.38, d["clash_s"] - 0.27
    if kind == "aerial_slam":
        return d["start_s"] - 0.16, d["start_s"] - 0.12
    start = d["impact_s"] if kind == "causal_hit" else d["start_s"]
    return start, start


def _named(act):
    """The moments of an action that stand in the score."""
    return sorted(act.data[k] for k in MOMENTS if k in act.data)


def _acts(score):
    """Everything that happens, for every fighter, in the order of time."""

    def snap(data):  # what has to meet must meet on a frame, not between two
        return {k: round(v * score.fps) / score.fps if k in MOMENTS else v for k, v in data.items()}

    out = []
    for track in score.actors:
        for event in track.events:
            kind, data = event["kind"], snap({k: v for k, v in event.items() if k != "kind"})
            out.append(Act(track.name, kind, data, *_window(kind, data)))
            if kind == "throw_weapon_anchor":
                out.append(Act(track.name, "recall_weapon", data, *_window("recall_weapon", data)))
    for clash in score.clashes:
        data = snap(clash)
        for me, peer in ((clash["actor_a"], clash["actor_b"]), (clash["actor_b"], clash["actor_a"])):
            out.append(
                Act(me, "blade_clash", data, *_window("blade_clash", data), leads=me == clash["actor_a"], peer=peer)
            )
    for hit in score.hits:
        data = snap(hit)
        out.append(Act(hit["victim"], "causal_hit", data, *_window("causal_hit", data), peer=hit["attacker"]))
    out.sort(key=lambda act: (act.least, act.begin))  # a long windup may want to begin before what comes first
    for name in {act.actor for act in out}:
        mine = [act for act in out if act.actor == name]
        first = mine[0]
        if first.kind == "aerial_slam" and first.data["start_s"] <= ALOFT_S:
            first.first, first.begin, first.least = True, -0.5, -0.5
        for act, after in zip(mine, mine[1:], strict=False):
            act.follow, act.next_kind, act.next_data = after.begin, after.kind, after.data
    return out


def _allowed(fighter, act):
    """Say what is missing before a move finds out in a worse way."""
    plan, sword = fighter.plan, fighter.plan.weapon is not None and fighter.plan.weapon.kind == "katana"
    needs_drawn = act.kind in ("slash", "chiburi_noto", "blade_clash")
    if act.kind == "blade_clash" and not sword:
        raise ValueError(f"{act.actor}: a blade clash needs a sword")
    if needs_drawn and not plan.out:
        raise ValueError(f"{act.actor}: {act.kind} needs a drawn sword, put an iai_draw_slash before it")
    if act.kind == "iai_draw_slash" and plan.out:
        raise ValueError(
            f"{act.actor}: the sword is already drawn, put a chiburi_noto before the next iai_draw_slash"
        )
    if plan.away and act.kind in (
        "polearm_sweep",
        "vault_hover_dive",
        "deploy_polygon_field",
        "throw_weapon_anchor",
    ):
        raise ValueError(
            f"{act.actor}: {act.kind} needs the spear, but it stands where it was thrown until recall_s"
        )


def _start(fighter, act):
    """Wait for the action before. What is asked for comes first, but nobody does two things at once."""
    before, plan = fighter.acts[-1] if fighter.acts else None, fighter.plan
    if before is None:
        act.begin = act.begin if act.first else max(act.begin, min(0.0, act.least))
        return before
    free = before.done
    if act.kind == "slide_brake" and before.kind == "burst_dash":
        free -= 0.07  # braking takes over from the last step
    if not np.isfinite(before.rest):
        raise ValueError(
            f"{act.actor} lies on the ground after {before.done:.2f} s and cannot do {act.kind} any more"
        )
    if free > act.least + 1e-6:
        raise ValueError(
            f"{act.actor}: {act.kind} would have to start at {act.least:.2f} s, but {before.kind} takes until "
            f"{before.done:.2f} s. Put it {np.ceil(100 * (free - act.least)) / 100:.2f} s later"
        )
    if before.through > free:
        # When there is not enough time, the end of the one and the windup of the other get their share of it.
        rest, need = before.through - free, min(_named(act)[0] - act.begin, 0.34)
        free += rest * min(1.0, (_named(act)[0] - free) / (rest + need))
    act.begin = max(act.begin, min(free, act.least))
    if plan.cuts and plan.cuts[-1][1] > act.begin:  # the blade does not cut any more once it is taken elsewhere
        plan.cuts[-1] = (plan.cuts[-1][0], act.begin, plan.cuts[-1][2])
    return before


def _settle(fighter, before, act):
    """Use the time between two actions to come back on guard."""
    if before is None or not np.isfinite(before.rest):
        return
    until = act.begin if act else np.inf
    if until - before.rest >= IDLE_S:
        home = before.home if before.home and before.home > before.rest + 0.2 else before.rest + 0.5
        ground.guard(fighter.plan, before.rest, min(home, until))


def _push(act, fighters):
    """Which way a blow sends the one who is hit."""
    d, victim = act.data, fighters[act.actor].plan
    here = victim.root(d["impact_s"])
    way = None
    if d["direction_xy"] is not None:
        way = np.array(d["direction_xy"], float)
    else:
        source = fighters[d["attacker"]].plan
        centre = source.root(d["impact_s"])
        if d["cause"] == "field" and source.fields:
            centre = source.fields[-1]
        way = here - centre
    if np.hypot(*way) < 1e-3:
        way = -ground.ahead(float(victim.yaw(d["impact_s"])))
    return way / np.hypot(*way)


def _stops(score, acts):
    """Who stands still when, and for how many frames. A blow stops everybody alike who has a part in it."""
    found, pairs = {}, []

    def add(name, moment, frames):
        key = name, round(moment * score.fps)
        found[key] = max(found.get(key, 0), frames)
        return key

    for act in acts:
        if act.kind in STRIKES:
            add(act.actor, act.data["impact_s"], act.data["hitstop_frames"])
        elif act.kind in ("blade_clash", "causal_hit"):
            moment = act.data["clash_s" if act.kind == "blade_clash" else "impact_s"]
            pairs.append([add(who, moment, act.data["hitstop_frames"]) for who in (act.actor, act.peer)])
    for _ in pairs:  # one blow may hit several, and one of them may be hit by several
        for one, other in pairs:
            found[one] = found[other] = max(found[one], found[other])
    return found


def direct(score, rigs=None):
    """Let everybody act. Gives the finished bodies, weapons and notes."""
    fighters = {}
    for track in score.actors:
        rig = (rigs or {}).get(track.name) or (
            Rig.load(track.bind_path) if track.bind_path else Rig.default(track.height_m)
        )
        clock = Clock(score.fps)
        plan = Plan(rig, clock, track.origin_xy, track.yaw_deg, track.weapon)
        ground.begin(plan)
        fighters[track.name] = Fighter(track.name, plan, clock)
    acts = _acts(score)
    for act in acts:
        fighter = fighters[act.actor]
        _allowed(fighter, act)
        before = _start(fighter, act)
        _settle(fighter, before, act)
        if act.kind == "causal_hit":
            act.way = _push(act, fighters)
            spot = fighter.plan.root(act.data["impact_s"])
            fighter.plan.cue("causal_hit_reaction", act.data["impact_s"], attacker=act.peer, mode=act.data["mode"],
                             cause=act.data["cause"], origin_m=[*spot, 0.0], direction=[*act.way, 0.0])  # fmt: skip
        try:
            MOVES[act.kind](fighter.plan, act)
        except ValueError as error:
            raise ValueError(f"{act.actor}, {act.kind} at {act.begin:.2f} s: {error}") from error
        act.rest = max(act.rest, act.done, act.through)
        fighter.acts.append(act)
    for fighter in fighters.values():
        if fighter.acts:
            _settle(fighter, fighter.acts[-1], None)
    _freeze(score, fighters, acts)
    for fighter in fighters.values():
        fighter.stage = Stage(fighter.plan, fighter.clock(score.frames))
        _within_reach(fighter)
    remarks = [f"{fighter.name}: {text}" for fighter in fighters.values() for text in fighter.plan.remarks]
    return Performance(fighters, score.hits, score.clashes, _cues(score, fighters), remarks)


def _within_reach(fighter):
    """Hips come down when the feet stand far apart. Legs that are too short for a step would end up on the floor."""
    stage, size = fighter.stage, fighter.plan.size
    worst = int(np.argmax(stage.drop))
    if stage.drop[worst] > SINK * size:
        now = [act.kind for act in fighter.acts if act.begin <= stage.t[worst] + 1e-6]
        raise ValueError(
            f"{fighter.name}: the feet stand too far apart for these legs at {stage.t[worst]:.2f} s ({now[-1]}), the "
            f"hips would sink by {stage.drop[worst]:.2f} m. Make the step or the distance shorter"
        )


def _freeze(score, fighters, acts):
    """The time that a stop takes has to be made up before the next moment that stands in the score."""
    for (name, frame), frames in sorted(_stops(score, acts).items()):
        later = [t for act in fighters[name].acts for t in _named(act) if t > frame / score.fps + 1e-6]
        fighters[name].clock.stop(frame / score.fps, frames, min(later, default=np.inf))


def _cues(score, fighters):
    """Every note with the frame in which it is due. What happens after the take ends is left out."""
    out = []
    for fighter in fighters.values():
        times = fighter.clock(score.frames)
        for cue in fighter.plan.cues:
            note = {k: v for k, v in cue.items() if k not in ("time_s", "end_s")}
            frame = int(np.searchsorted(times, cue["time_s"] - 1e-6))
            if frame >= score.frames:
                continue
            note |= dict(actor=fighter.name, frame=frame, time_s=frame / score.fps)
            if "end_s" in cue:
                last = int(np.searchsorted(times, cue["end_s"] - 1e-6))
                note["end_frame"] = min(last, score.frames - 1)
            out.append(note)
    return sorted(out, key=lambda c: (c["frame"], c["actor"], c["kind"]))
