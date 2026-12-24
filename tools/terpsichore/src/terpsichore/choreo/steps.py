"""Named dance steps, written as movements of two feet on the floor.

A move is a few swings (a foot in the air, from ``start`` to ``land``) and slides (a planted foot that
travels, or turns about the ball of the foot). Beats, metres and degrees. x+ is the dancer's left, y- is
the front, a positive yaw turns to the left. ``foot`` is the foot that moves first. Every keyword of a
move can be written beside it in the dance sheet.

``start`` and ``land`` are beats from the counted beat: a dancer lands a little early, never late.
``lift`` is the height of the swing as a share of the leg, ``strike`` how firmly the foot falls (0 eases
onto the floor, 1 meets it with speed).
"""

import inspect

import numpy as np

SIGN = {"R": -1, "L": 1}
OTHER = {"R": "L", "L": "R"}
BALL = np.array([0.0, -0.124])  # contact centre of the sole, seen from the ankle


def whole(count, most):
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= most:
        raise ValueError(f"count has to be a whole number from 1 to {most}")
    return count


def rotated(v, degrees):
    a = np.deg2rad(degrees)
    return np.array([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]])


class Floor:
    """Where both feet are, which way the dancer stands, and everything the feet have done so far."""

    def __init__(self, stance, turn_out):
        self.turn_out = turn_out
        self.facing = 0.0
        self.pos = {s: np.array([SIGN[s] * stance / 2, 0.0]) for s in SIGN}
        self.yaw = {s: SIGN[s] * turn_out for s in SIGN}
        self.initial = {s: dict(xy=self.pos[s].tolist(), yaw=self.yaw[s]) for s in SIGN}
        self.swings, self.slides, self.loads = [], [], []

    def natural(self, side):
        """Direction of a foot that simply follows the body."""
        return self.facing + SIGN[side] * self.turn_out

    def swing(self, name, side, start, land, xy, *, yaw=None, kind="step", lift=0.12, **shape):
        yaw = self.natural(side) if yaw is None else yaw
        if self.swings and self.swings[-1]["end"] >= start:
            raise ValueError(f"{name}: starts at {start:g}, before the landing at {self.swings[-1]['end']:g}")
        self.swings.append(dict(
            name=name, side=side, start=round(start, 6), end=round(land, 6), kind=kind,
            xy=[round(float(v), 6) for v in xy], yaw=round(yaw, 4), lift=lift, **shape,
        ))  # fmt: skip
        self.pos[side], self.yaw[side] = np.array(xy, float), yaw

    def slide(self, name, side, start, end, move=(0, 0), *, yaw=None, heel=0.0, hold=0.0, skew=0.0):
        """The planted foot travels by ``move`` or turns about its ball to ``yaw``.

        ``heel`` lifts the heel on the way, ``hold`` leaves it up until that foot leaves the floor.
        """
        ball = self.pos[side] + rotated(BALL, self.yaw[side]) + np.array(move, float)
        yaw = self.yaw[side] if yaw is None else yaw
        self.slides.append(dict(
            name=name, side=side, start=round(start, 6), end=round(end, 6),
            move=[round(float(v), 6) for v in move], yaw=round(yaw, 4), heel=heel, hold=hold, skew=skew,
        ))  # fmt: skip
        self.pos[side], self.yaw[side] = ball - rotated(BALL, yaw), yaw

    def place(self, forward, left):
        """An offset in the dancer's own directions, as a floor vector."""
        return rotated((left, -forward), self.facing)


STEP = dict(heel_out=12, heel_in=8, pitch=10, knee_out=9, lift_power=1.22, air=0.012, skew=-0.016)
TOUCH = dict(heel_out=12, heel_in=14, pitch=13, knee_out=9, lift_power=1.12, air=-0.016, skew=0.023)


def step(
    floor, beat, foot, *, x=None, y=0.0, out=None, start=-0.70, land=-0.02, lift=0.13, strike=0.2, arc=(0.0, -0.02),
    yaw=None, heel_in=8, heel_out=12, pitch=10, knee_out=9,
):  # fmt: skip
    """One step that takes the weight. ``x`` is a place on the floor, ``out`` a distance from the other foot."""
    if (x is None) == (out is None):
        raise ValueError("give either x or out")
    if out is not None:
        x = floor.pos[OTHER[foot]][0] + SIGN[foot] * out
    if yaw is not None:  # a direction on the floor, the shorter way round
        yaw += 360 * round((floor.natural(foot) - yaw) / 360)
    floor.swing(
        f"step {beat:g} {foot}", foot, beat + start, beat + land, [x, y], lift=lift, arc=list(arc), strike=strike,
        yaw=yaw, **{**STEP, "heel_in": heel_in, "heel_out": heel_out, "pitch": pitch, "knee_out": knee_out},
    )  # fmt: skip


def touch(floor, beat, foot, *, gap=0.17, start=-0.68, land=-0.02, lift=0.10, y=0.0):
    """The free foot closes and touches without weight."""
    x = floor.pos[OTHER[foot]][0] + SIGN[foot] * gap
    floor.swing(
        f"touch {beat:g} {foot}", foot, beat + start, beat + land, [x, y], kind="tap", lift=lift, arc=[0, -0.024], **TOUCH
    )


def kick(
    floor, beat, foot, *, x, start=-0.55, land=0.95, y=0.0, height=0.264, reach=0.52, inset=0.116, skew=0.09, air=0.10,
    pitch=6, knee_out=4,
):  # fmt: skip
    """A kick to the front that lands at ``x``. The beat is the top of the kick."""
    floor.swing(
        f"kick {beat:g} {foot}", foot, beat + start, beat + land, [x, y], kind="kick", lift=height,
        arc=[-SIGN[foot] * inset, -reach], heel_in=8, heel_out=9, pitch=pitch, knee_out=knee_out, skew=skew, air=air,
        lift_power=1.08,
    )  # fmt: skip


def stamps(
    floor, beat, foot, *, x, beats=(0, 0.75, 1.5, 2.25, 3.0), swing=0.50, y=0.0, lift=0.20, land=0.0, strike=0.9,
    reach=0.05, pitch=8, heel_in=0, plant=False, out=None,
):  # fmt: skip
    """Stamps with the whole sole, foot after foot. ``x``: one place for each; ``out``: how far each foot turns out.

    ``plant``: the last stamp takes the weight with the whole sole although the same foot moves next.
    """
    if not isinstance(x, (list, tuple)) or not 0 < len(x) <= len(beats):
        raise ValueError(f"x has to be a list, one place for each stamp, and there are {len(beats)} beats")
    beats = beats[: len(x)]
    ys = y if isinstance(y, (list, tuple)) else [y] * len(x)
    outs = out or [None] * len(x)
    for t, at_x, at_y, turned in zip(beats, x, ys, outs, strict=True):
        last = {"plant": 1.0} if plant and t == beats[-1] else {}
        floor.swing(
            f"stamp {beat + t:g} {foot}", foot, beat + t + land - swing, beat + t + land, [at_x, at_y], lift=lift,
            arc=[0, -reach], yaw=None if turned is None else floor.facing + SIGN[foot] * turned, heel_out=10,
            heel_in=heel_in, pitch=pitch, knee_out=9, lift_power=1.05, air=0.03, skew=0.0, strike=strike, **last,
        )  # fmt: skip
        foot = OTHER[foot]


def v_step(
    floor, beat, foot, *, forward=0.27, wide=0.30, narrow=0.10, start=(-0.56, -0.66, -0.66, -0.66), land=-0.02,
    lift=0.13, strike=0.2, centre=0.0, count=4, back=0.0,
):  # fmt: skip
    """Forward and out, forward and out, back and in, back and in. ``count=3`` leaves the last one to the next step."""
    places = ((wide, -forward), (wide, -forward), (narrow, back), (narrow, back))[: whole(count, 4)]
    for k, (x, y) in enumerate(places):
        side = foot if k % 2 == 0 else OTHER[foot]
        floor.swing(
            f"v_step {beat + k:g} {side}", side, beat + k + start[k], beat + k + land, [centre + SIGN[side] * x, y],
            lift=lift, arc=[0, -0.02], strike=strike, **STEP,
        )  # fmt: skip


def grapevine(
    floor, beat, foot, *, first=0.24, cross=0.05, depth=0.19, second=0.25, gap=0.17, start=-0.70, land=-0.02, lift=0.13,
    cross_lift=0.13, cross_yaw=0.0, touch=True, tap_lift=0.10, strike=0.2, y=0.0, cross_arc=0.05, side_arc=-0.02,
    ball=16.0,
):  # fmt: skip
    """Side, behind, side, touch. The foot that goes behind lands on its ball and stays on it."""
    other, sign = OTHER[foot], SIGN[foot]
    one = np.array([floor.pos[other][0] + sign * first, y])
    floor.swing(
        f"grapevine {beat:g} side {foot}", foot, beat + start, beat + land, one, lift=lift, arc=[0, side_arc],
        strike=strike, **STEP,
    )  # fmt: skip
    behind = np.array([one[0] + sign * cross, y + depth])
    floor.swing(
        f"grapevine {beat + 1:g} behind {other}", other, beat + 1 + start, beat + 1 + land, behind, lift=cross_lift,
        arc=[0, cross_arc], yaw=floor.natural(other) + sign * cross_yaw, strike=strike,
        **{**STEP, "heel_in": 0, "knee_out": 12, "stay": ball},
    )  # fmt: skip
    two = np.array([one[0] + sign * second, y])
    floor.swing(
        f"grapevine {beat + 2:g} side {foot}", foot, beat + 2 + start, beat + 2 + land, two, lift=lift,
        arc=[0, side_arc], strike=strike, **STEP,
    )  # fmt: skip
    if touch:
        floor.swing(
            f"grapevine {beat + 3:g} touch {other}", other, beat + 3 + start, beat + 3 + land,
            two - np.array([sign * gap, 0]), kind="tap", lift=tap_lift, arc=[0, -0.02], **TOUCH,
        )  # fmt: skip


def running_man(
    floor, beat, foot, *, count=4, front=0.19, back=0.20, width=0.18, face=0.0, start=-0.72, land=-0.02, lift=0.40,
    reach=0.10, pitch=20, slide_lead=0.12, slide_tail=0.22, back_heel=9.0, mid=(0.38, 0.80), strike=0.25, centre=None,
    heel_out=22, first_lift=None, first_start=None,
):  # fmt: skip
    """Knee up over a foot that slides in under the body. The next step lands in front while the planted foot slides back."""
    centre = np.array(centre if centre is not None else (floor.pos["R"] + floor.pos["L"]) / 2, float)
    floor.facing = face
    ahead, left = rotated((0, -1), face), rotated((1, 0), face)

    def at(side, distance):
        return centre + left * SIGN[side] * width / 2 + ahead * distance

    for k in range(whole(count, 64)):
        t, standing = beat + k, OTHER[foot]
        if k:
            floor.slide(
                f"running_man {t:g} in {standing}", standing, t - 1 + mid[0], t - 1 + mid[1],
                at(standing, 0) - floor.pos[standing], yaw=floor.natural(standing),
            )  # fmt: skip
        floor.swing(
            f"running_man {t:g} {foot}", foot, t + (first_start if k == 0 and first_start else start), t + land,
            at(foot, front), kind="kick", lift=first_lift if k == 0 and first_lift else lift,
            arc=[float(v) for v in ahead * reach], heel_out=heel_out, heel_in=9, pitch=pitch, knee_out=7,
            lift_power=1.09, air=0.01, skew=0.014, strike=strike,
        )  # fmt: skip
        floor.slide(
            f"running_man {t:g} back {standing}", standing, t - slide_lead, t + slide_tail,
            at(standing, -back) - floor.pos[standing], yaw=floor.natural(standing), hold=back_heel,
        )  # fmt: skip
        foot = standing


def slide_home(floor, beat, foot, *, mid=(0.38, 0.80), y=0.0):
    """The front foot of the last running step comes back under the body."""
    floor.slide(f"slide_home {beat:g} {foot}", foot, beat + mid[0], beat + mid[1], (0, y - floor.pos[foot][1]))


def pivot_turn(
    floor, beat, foot, *, length=0.30, offset=0.02, start=-0.70, land=-0.02, turn=(0.04, 1.26), lift=0.12, heel=12.0,
    pass_arc=0.10, strike=0.2, early=8.0, start2=-0.70, rear=28.0,
    load=((0.12, 0.62), (0.36, 0.50), (0.78, 0.50), (1.04, 0.68)),
):  # fmt: skip
    """Step forward, turn half a circle on both balls of the feet, and again: four beats, back to the front.

    Stepping on the left turns to the right. While both feet turn they share the weight (``load``: beats
    after the step and the share of the foot in front), then it settles on the foot that ends in front.
    """
    other, sign = OTHER[foot], SIGN[foot]
    for k in range(2):
        t = beat + 2 * k
        ball = floor.pos[other] + rotated(BALL, floor.yaw[other])
        yaw = floor.facing - sign * early
        goal = ball + floor.place(length, sign * offset) - rotated(BALL, yaw)
        arc = floor.place(0, sign * (pass_arc if k else 0.02))
        floor.swing(
            f"pivot_turn {t:g} step {foot}", foot, t + (start2 if k else start), t + land, goal, yaw=yaw, lift=lift,
            arc=[float(v) for v in arc], strike=strike, **{**STEP, "heel_in": 10},
        )  # fmt: skip
        floor.facing += -sign * 180
        for side in (foot, other):
            floor.slide(
                f"pivot_turn {t + 1:g} turn {side}", side, t + turn[0], t + turn[1], yaw=floor.natural(side), heel=heel,
                hold=rear if side == foot else 0.0,
            )  # fmt: skip
        keys = [[t + d, round(v if other == "R" else 1 - v, 4)] for d, v in load]
        floor.loads.append(
            dict(name=f"pivot_turn {t + 1:g} share", start=t + land + 0.03, end=t + 2 + start2 - 0.05, keys=keys)
        )


def three_step_turn(
    floor, beat, foot, *, x=(0.2, 0.38, 0.56), y=(0.0, 0.0, 0.0), foot_yaw=(92, 222, 346), pivot=(46, 190, 318),
    trail=(104, 238, 352), lead=(126, 252, None), start=(-0.52, -0.65, -0.65), land=-0.03, lift=0.13,
    arc=((0, 0), (0, 0), (0, 0)), strike=0.2, next_start=0.36, heel=26.0, rear=(28.0, 10.0, 10.0), ready=None,
):  # fmt: skip
    """A full turn in three steps, travelling and turning to the side of ``foot``. The foot on the floor turns on its ball.

    The angles are turned from where the dancer stood: ``foot_yaw`` where each foot lands, ``pivot`` how far
    the standing foot turns during the swing, ``trail`` and ``lead`` how far both go on afterwards.
    ``ready`` = (beats before the count, degrees, heel): the pushing foot already opens on its ball.
    """
    sign, base = SIGN[foot], floor.facing
    if ready:
        begin, yaw, up = ready
        floor.slide(
            f"three_step_turn {beat:g} ready {OTHER[foot]}", OTHER[foot], beat + begin, beat + start[0] - 0.01,
            yaw=base + sign * yaw, hold=up,
        )  # fmt: skip
    for k in range(3):
        standing, t = OTHER[foot], beat + k
        turned, yaw = base + sign * pivot[k], base + sign * foot_yaw[k]
        floor.swings.append(dict(
            name=f"three_step_turn {t:g} {foot}", side=foot, start=round(t + start[k], 6), end=round(t + land, 6),
            kind="pivot", pivot_yaw=turned, xy=[x[k], y[k]], yaw=yaw, lift=lift, arc=list(arc[k]), heel_out=12,
            heel_in=10, pitch=10, knee_out=9, lift_power=1.2, air=-0.007, skew=-0.041, strike=strike, pivot_heel=heel,
        ))  # fmt: skip
        ball = floor.pos[standing] + rotated(BALL, floor.yaw[standing])
        floor.pos[standing], floor.yaw[standing] = ball - rotated(BALL, turned), turned
        floor.pos[foot], floor.yaw[foot] = np.array([x[k], y[k]]), yaw
        # The foot left behind goes on turning on its ball until it lifts, and so does the one that has just landed.
        lift_off = t + 1 + start[k + 1] if k < 2 else t + next_start
        floor.slide(
            f"three_step_turn {t:g} trail {standing}", standing, t + land + 0.01, lift_off - 0.01,
            yaw=base + sign * trail[k], hold=rear[k],
        )  # fmt: skip
        if (onward := lead[k]) is not None:
            floor.slide(
                f"three_step_turn {t:g} lead {foot}", foot, t + land + 0.03, lift_off - 0.01, yaw=base + sign * onward,
                heel=8,
            )  # fmt: skip
        foot = standing
    floor.facing = base + sign * 360


def heel_up(floor, beat, foot, *, time=0.7, deg=24.0):
    """The foot without the weight rests on its ball. The heel stays up until that foot leaves the floor."""
    floor.slide(f"heel_up {beat:g} {foot}", foot, beat, beat + time, hold=deg)


def swivel(floor, beat, foot, *, yaw, time=0.45, heel=7.0):
    """A planted foot turns on its ball to ``yaw`` (a direction on the floor, the shorter way round)."""
    yaw += 360 * round((floor.yaw[foot] - yaw) / 360)
    floor.slide(f"swivel {beat:g} {foot}", foot, beat, beat + time, yaw=yaw, heel=heel)


def load(floor, beat, foot, *, start, end, keys):
    """How the weight is shared while both feet stand: ``keys`` are pairs of a beat and the share of the right foot."""
    times = [start, *(t for t, _ in keys), end]
    if any(b <= a for a, b in zip(times[:-1], times[1:], strict=True)):
        raise ValueError("the beats of start, keys and end have to rise")
    if any(not 0 <= share <= 1 for _, share in keys):
        raise ValueError("a share of the weight lies between 0 and 1")
    floor.loads.append(dict(name=f"load {beat:g}", start=start, end=end, keys=keys))


MOVES = {
    move.__name__: move
    for move in (
        step, touch, kick, stamps, v_step, grapevine, running_man, slide_home, pivot_turn, three_step_turn, heel_up,
        swivel, load,
    )
}  # fmt: skip


def options(name):
    """The keywords of a move and their defaults (``inspect.Parameter.empty`` where one has to be given)."""
    return {
        key: p.default
        for key, p in inspect.signature(MOVES[name]).parameters.items()
        if p.kind is inspect.Parameter.KEYWORD_ONLY
    }


def _sound(value):
    """Numbers, true, false, nothing, and lists of these."""
    if isinstance(value, (list, tuple)):
        return all(map(_sound, value))
    return value is None or (isinstance(value, (int, float)) and np.isfinite(value))


def walk(rows, stance, turn_out):
    """Every move of the sheet in the order of its beat: rows with ``step``, ``beat``, ``foot`` and the options of that move."""
    floor = Floor(stance, turn_out)
    for row in sorted(rows, key=lambda r: r["beat"]):
        given = {k: v for k, v in row.items() if k not in ("step", "beat", "foot")}
        name = row.get("step")
        if name not in MOVES:
            raise ValueError(f"unknown step {name!r}. Known: {', '.join(sorted(MOVES))}")
        known, where, done = options(name), f"{name} at beat {row['beat']:g}", len(floor.swings)
        if extra := set(given) - set(known):
            raise ValueError(f"{where}: unknown options {sorted(extra)}")
        if missing := [k for k, v in known.items() if v is inspect.Parameter.empty and k not in given]:
            raise ValueError(f"{where}: missing {missing}")
        if row.get("foot") not in SIGN and name != "load":
            raise ValueError(f"{where}: foot must be R or L")
        if wrong := [k for k, v in given.items() if not _sound(v)]:
            raise ValueError(f"{where}: these have to be numbers, or lists of numbers: {wrong}")
        try:
            MOVES[name](floor, row["beat"], row.get("foot"), **given)
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError(f"{where}: {error}") from error
        for swing in floor.swings[done:]:
            if not swing["lift"] >= 0:
                raise ValueError(f"{where}: lift is a height above the floor")
            if swing["end"] <= swing["start"]:
                raise ValueError(f"{where}: the foot lands before it has started")
    return floor
