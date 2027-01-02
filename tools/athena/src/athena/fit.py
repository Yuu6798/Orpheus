"""Choose the free numbers of an action so that both arms can follow the weapon.

An action knows what the blade has to do. Where exactly the hands are on the way, and how far the trunk turns with
them, is found here: the smallest strain on reach, wrists and elbows, near the numbers the action would like best.
"""

import numpy as np

from .geometry import dot, mv, norm, segment_gap, unit
from .solve import ROUGH, Stage, collar, elbow_choices, limb_turns, look, strain
from .weapons import FLYING, HELD

HOLE_M = 0.04  # this close to the line on which it is driven in, the tip of a spear may be in the ground

HOP_S = 0.06  # moments this close together have a way between them, and a shaft may not pass through the body on it
ROUNDS = 14
SPIKE = 6.0  # the burden of a single moment that is worth a closer look
STUCK = 2.6  # a mean burden above this is worth a second attempt from somewhere else
TRUNK, NECK = 0.130, 0.118  # half the thickness of the body for a height of 1.62 m


def burden(plan, times, sides):
    """One row of residuals per moment: each arm, and how close the weapon comes to the body."""
    rig, stage = plan.rig, Stage(plan, times, sketch=True)
    now, chest = stage.trunk, stage.turned("UpperChest")
    line = now["Spine"][0], now["shoulders"]
    out = []
    for s in sides:
        fore = unit(mv(chest, np.array([0.0, -0.7, -0.5])))
        for _ in range(3):
            wrist, order, firm = stage.want(s, fore)
            root, _ = collar(rig, s, chest, now, wrist)
            choices, elbows = elbow_choices(rig, s, root, wrist, chest, ROUGH)
            cost = strain(rig, s, root, elbows, wrist, choices, order, firm, line, ROUGH)
            best = np.argmin(cost, axis=0), np.arange(len(times))
            fore = unit(wrist - elbows[best])
            if plan.weapon is not None and plan.weapon.kind == "spear":
                side = np.broadcast_to(choices, elbows.shape)[best]
                stage.lower[s] = limb_turns(rig, f"UpperArm.{s}", root, elbows[best], wrist, side)[1]
        low = cost.min(axis=0)
        soft = low - 0.1 * np.log(2 * np.sum(np.exp((low - cost) / 0.1), axis=0))
        far = norm(wrist - root) / sum(rig.arm)
        out += [np.sqrt(np.maximum(soft + 0.3, 0)), 45 * np.maximum(0, far - 0.965) + 120 * np.maximum(0, far - 0.998),
                45 * np.maximum(0, 0.28 - far) + 120 * np.maximum(0, 0.23 - far)]  # fmt: skip
        # Nobody holds a weapon with the hands behind the own shoulders.
        behind = dot(wrist - now[f"shoulder.{s}"], chest[:, :, 1]) / (0.1 * plan.reach)
        out.append(4 * np.maximum(0, behind + 0.5))
    # Nor does a back turn further against the hips, or the hips against the feet, than this.
    chest_turn, hip_turn = plan.chest(times)[:, 2], plan.pelvis(times)[:, 2]
    out += [0.25 * np.maximum(0, np.abs(chest_turn - hip_turn) - 38), 0.25 * np.maximum(0, np.abs(hip_turn) - 36)]
    if plan.weapon is None:
        return np.concatenate(out)
    bare = stage.drawn > 0.995
    free, near = bare & (stage.state == HELD), bare & (stage.state != FLYING)
    place, turned = stage.blade
    tip = place + mv(turned, plan.weapon.curve(np.ones(len(times))))
    end = place + mv(turned, plan.weapon.curve(-np.ones(len(times))))
    # Neither end of a weapon goes through the ground, except where a tip is driven into it.
    entering = np.zeros(len(times), bool)
    if plan.into is not None:
        far = tip - plan.into.place - mv(plan.into.turn, plan.weapon.curve(np.ones(len(times))))
        along = plan.into.turn[:, 2]
        entering = norm(far - dot(far, along)[:, None] * along) < HOLE_M
    for v, counts in (tip, free & ~entering), (end, free):
        out.append(counts * (60 * np.maximum(0, 0.03 - v[:, 2]) + 400 * np.maximum(0, 0.005 - v[:, 2])))
    _, _, head, turned = look(plan, times, *now["UpperChest"])
    top = head + 0.06 * rig.height * turned[:, :, 2]
    for a, b, thick in (now["hips"], now["shoulders"], TRUNK), (now["shoulders"], top, NECK):
        size = rig.height / 1.62
        short = _too_close(times, end, tip, a, b, (thick + 0.03) * size) / 0.1
        out.append(near * (8 * short + 40 * np.maximum(0, short - 0.25)))
    return np.concatenate(out)


def _too_close(times, end, tip, a, b, room):
    """How much a weapon is nearer to a part of the body than `room`, at each moment and on the way to the next one."""
    n, hop = len(times), np.diff(times)
    joined = (hop > 0) & (hop < HOP_S)
    short = np.maximum(0, room - segment_gap(end, tip, a, b)[0])
    for share in (0.25, 0.5, 0.75):
        way = (v[:-1] + share * (v[1:] - v[:-1]) for v in (end, tip, a, b))
        passing = np.maximum(0, room - segment_gap(*way)[0])
        short[: n - 1] = np.maximum(short[: n - 1], joined * passing)
    return short


def fitted(plan, write, liked, spread, times, sides, hard=STUCK):
    """`write(plan, x)` does the action with the numbers x. `spread` says how freely each of them may be changed.

    An action that is hard by nature says so, or it would be searched twice every time.
    """
    liked, spread = np.asarray(liked, float), np.asarray(spread, float)

    def try_on(z):
        sketch = plan.fork()
        sketch.worries = []
        write(sketch, liked + spread * z)
        return sketch

    def looking_at(times):
        def rest(z):
            sketch = try_on(z)
            rows = burden(sketch, times, sides) * 1.6 / np.sqrt(len(times))
            return np.concatenate([rows, 0.55 * z, sketch.worries])

        return rest

    def worst(z, times):
        return float((burden(try_on(z), times, sides).reshape(-1, len(times)) ** 2).sum(axis=0).max())

    rest = looking_at(times)
    z, left = _descend(rest, np.zeros(len(liked)))
    if left > hard * 1.6**2:  # look around for better places to start from, this one leads into a dead end
        for start in sorted(_around(len(liked)), key=lambda z: np.sum(rest(z) ** 2))[:3]:
            z, left = min((z, left), _descend(rest, start), key=lambda found: found[1])
            if left <= hard * 1.6**2:
                break
    # What is good at these moments may be bad between them. Then look there, too.
    gaps = np.diff(times)
    between = (times[:-1] + 0.5 * gaps)[(gaps > 1e-3) & (gaps < 2 * HOP_S)]
    if len(between):
        every = np.sort(np.r_[times, between])
        if worst(z, every) > max(2.0 * worst(z, times), SPIKE):
            z, _ = _descend(looking_at(every), z)
    return liked + spread * z


def _around(n, count=24):
    """Places all around, spread evenly and the same every time."""
    golden = 1.5
    for _ in range(40):  # the root of g^(n+1) = g + 1, whose powers fill a space of n dimensions without gaps
        golden = (1 + golden) ** (1 / (n + 1))
    steps = golden ** -np.arange(1.0, n + 1)
    return [1.5 * (2 * ((0.5 + k * steps) % 1) - 1) for k in range(1, count + 1)]


def _descend(rest, z):
    """Levenberg-Marquardt from z downhill. Gives the place and the sum of squares there.

    The slopes are measured, which costs one look per number. In between they are only corrected by what each step
    has shown (Broyden), and measured again when such a step does not help any more.
    """
    now, damp, slope, fresh = rest(z), 0.05, None, False
    for _ in range(2 * ROUNDS):
        if slope is None:
            slope, fresh = np.stack([(rest(z + 0.02 * e) - now) / 0.02 for e in np.eye(len(z))], axis=1), True
            damp = min(damp, 0.05)
        square, down = slope.T @ slope, slope.T @ now
        for _ in range(5 if fresh else 2):
            move = np.linalg.solve(square + damp * np.diag(np.diag(square) + 0.05), -down)
            move *= min(1.0, 1.2 / max(np.abs(move).max(), 1e-9))
            trial = rest(z + move)
            if trial @ trial < now @ now:
                break
            damp *= 4
        else:
            if fresh:
                break
            slope = None
            continue
        gain = now @ now - trial @ trial
        if gain < 1e-3 * (now @ now):
            z, now = z + move, trial
            if fresh:
                break
            slope = None
            continue
        slope = slope + np.outer(trial - now - slope @ move, move) / (move @ move)
        z, now, damp, fresh = z + move, trial, damp / 3, False
    return z, float(now @ now)
