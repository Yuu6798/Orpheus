"""Named dance steps, written as movements of two feet on the floor.

A move is a few swings (a foot in the air, from ``start`` to ``land``) and slides (a planted foot that
travels, or turns about the ball of the foot). Beats, metres and degrees. x+ is the dancer's left, y- is
the front, a positive yaw turns to the left. ``foot`` is the foot that moves first. Every keyword of a
move can be written beside it in the dance sheet.

``start`` and ``land`` are beats from the counted beat: a dancer lands a little early, never late.
``lift`` is the height of the swing as a share of the leg, ``strike`` how firmly the foot falls (0 eases
onto the floor, 1 meets it with speed).

``ANKLE``: three more words for every move that lifts a foot, or for the whole sheet. With ``point`` the foot
goes with its shin while it is in the air, and the leg is free. Without it the foot keeps its angle to the floor.
"""

import inspect

import numpy as np

SIGN = {"R": -1, "L": 1}
OTHER = {"R": "L", "L": "R"}
# Degrees, default first. point: how far a foot in the air points away from its shin (0 as when standing, negative: toes
# up, so that a kick shows its sole). heel_off, heel_on: the heel is up at least so far when the foot leaves and lands.
# Captured dancers: the ankle stays within -8 and 21 in the air, the heel leaves at 27 to 72 and lands at 6 to 36.
ANKLE = dict(point=(None, -30, 50), heel_off=(0.0, 0, 75), heel_on=(0.0, 0, 45))
BALL = np.array([0.0, -0.124])  # contact centre of the sole, seen from the ankle
HEEL = 0.055  # metres from the ankle back to the point on which a foot with its toes up stands and turns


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
        self.swings, self.slides, self.loads, self.flats = [], [], [], []
        self.level = []  # beats between which the pelvis glides without a bob

    def natural(self, side):
        """Direction of a foot that simply follows the body."""
        return self.facing + SIGN[side] * self.turn_out

    def shorter(self, side, yaw):
        """The direction ``yaw`` on the floor for a foot, written so that it gets there the shorter way round."""
        return yaw + 360 * round((self.natural(side) - yaw) / 360)

    def swing(self, name, side, start, land, xy, *, yaw=None, kind="step", lift=0.12, **shape):
        yaw = self.natural(side) if yaw is None else yaw
        if self.swings and self.swings[-1]["end"] >= start:
            raise ValueError(f"{name}: starts at {start:g}, before the landing at {self.swings[-1]['end']:g}")
        self.swings.append(dict(
            name=name, side=side, start=round(start, 6), end=round(land, 6), kind=kind,
            xy=[round(float(v), 6) for v in xy], yaw=round(yaw, 4), lift=lift, **shape,
        ))  # fmt: skip
        self.pos[side], self.yaw[side] = np.array(xy, float), yaw

    def slide(
        self, name, side, start, end, move=(0, 0), *, yaw=None, heel=0.0, hold=0.0, skew=0.0, around=None, until=None,
        shift=None,
    ):  # fmt: skip
        """The planted foot travels by ``move`` or turns about its ball to ``yaw``.

        ``heel`` lifts the heel on the way, ``hold`` leaves it up until that foot leaves the floor, or until the beat
        ``until``. Negative: the toes come up, and the foot stands on its heel. ``around``: another point to turn
        about, metres from the ankle to the back (``HEEL``). ``shift``: beats before and after in which the weight goes
        to that part of the sole and back; a foot that stands alone needs them.
        """
        point = BALL if around is None else np.array([0.0, around])
        place = self.pos[side] + rotated(point, self.yaw[side]) + np.array(move, float)
        yaw = self.yaw[side] if yaw is None else yaw
        more = {k: round(float(v), 6) for k, v in dict(around=around, until=until, shift=shift).items() if v is not None}
        self.slides.append(dict(
            name=name, side=side, start=round(start, 6), end=round(end, 6),
            move=[round(float(v), 6) for v in move], yaw=round(yaw, 4), heel=heel, hold=hold, skew=skew, **more,
        ))  # fmt: skip
        self.pos[side], self.yaw[side] = place - rotated(point, yaw), yaw

    def flat(self, side, start, end):
        """A foot without weight keeps its whole sole on the floor (it would come up on its ball by itself).

        A heel that an earlier step has left up comes down at ``start``.
        """
        own = [r for r in self.swings if r["side"] == side]
        since = max((r["start"] for r in own), default=-np.inf)
        up = [(r, "until") for r in own if r["start"] == since and r.get("stay", 0) > 0]
        up += [(r, "until") for r in self.slides if r["side"] == side and r["start"] > since and r["hold"] > 0]
        up += [(r, "pivot_until") for r in self.swings if r["side"] != side and r["kind"] == "pivot" and r["start"] > since]
        for row, key in up:
            if row.get(key) is None:
                row[key] = round(start, 6)
        self.flats.append([side, round(start, 6), round(end, 6)])

    def both_stand(self):
        """Both feet stand on their whole soles before a move that never leaves the floor.

        A landing only touches when the same foot is the next one to swing. After such a move that says nothing.
        """
        for side in SIGN:
            own = [r for r in self.swings if r["side"] == side]
            if own:
                max(own, key=lambda r: r["start"])["plant"] = True

    def place(self, forward, left):
        """An offset in the dancer's own directions, as a floor vector."""
        return rotated((left, -forward), self.facing)


STEP = dict(heel_out=12, heel_in=8, pitch=10, knee_out=9, lift_power=1.22, air=0.012, skew=-0.016)
TOUCH = dict(heel_out=12, heel_in=14, pitch=13, knee_out=9, lift_power=1.12, air=-0.016, skew=0.023)


def step(
    floor, beat, foot, *, x=None, y=0.0, out=None, start=-0.70, land=-0.02, lift=0.13, strike=0.2, arc=(0.0, -0.02),
    yaw=None, heel_in=8, heel_out=12, pitch=10, knee_out=9, ball=0.0, until=None,
):  # fmt: skip
    """One step that takes the weight. ``x`` is a place on the floor, ``out`` a distance from the other foot.

    ``ball``: it lands on its ball, and the heel stays up so many degrees until the foot leaves, or until ``until``.
    """
    if (x is None) == (out is None):
        raise ValueError("give either x or out")
    if out is not None:
        x = floor.pos[OTHER[foot]][0] + SIGN[foot] * out
    if yaw is not None:
        yaw = floor.shorter(foot, yaw)
    more = {"stay": ball} if ball else {}
    if until is not None:
        more["until"] = until
    floor.swing(
        f"step {beat:g} {foot}", foot, beat + start, beat + land, [x, y], lift=lift, arc=list(arc), strike=strike,
        yaw=yaw, **{**STEP, "heel_in": 0 if ball else heel_in, "heel_out": heel_out, "pitch": pitch, "knee_out": knee_out},
        **more,
    )  # fmt: skip


def touch(floor, beat, foot, *, gap=0.17, start=-0.68, land=-0.02, lift=0.10, y=0.0):
    """The free foot closes and touches without weight."""
    x = floor.pos[OTHER[foot]][0] + SIGN[foot] * gap
    floor.swing(
        f"touch {beat:g} {foot}", foot, beat + start, beat + land, [x, y], kind="tap", lift=lift, arc=[0, -0.024], **TOUCH
    )


def kick(
    floor, beat, foot, *, x, start=-0.55, land=0.95, y=0.0, height=0.264, reach=0.52, inset=0.116, skew=0.09, air=0.10,
    pitch=6, knee_out=4, yaw=None, turned=0.0,
):  # fmt: skip
    """A kick to the front that lands at ``x``. The beat is the top of the kick.

    ``turned``: degrees the leg turns in while it is up. A kick across, with the pelvis turned to the diagonal, needs it:
    otherwise the knee keeps to the direction of the landing foot, and folds aside.
    """
    if yaw is not None:
        yaw = floor.shorter(foot, yaw)
    floor.swing(
        f"kick {beat:g} {foot}", foot, beat + start, beat + land, [x, y], kind="kick", lift=height,
        arc=[-SIGN[foot] * inset, -reach], heel_in=8, heel_out=9, pitch=pitch, knee_out=knee_out, skew=skew, air=air,
        lift_power=1.08, yaw=yaw, **({"turned": -SIGN[foot] * turned} if turned else {}),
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
    heel_out=22, first_lift=None, first_start=None, joined=False, wide=0.0,
):  # fmt: skip
    """Knee up over a foot that slides in under the body. The next step lands in front while the planted foot slides back.

    ``joined``: it goes on from another series, so the foot in front comes in first, also into a new direction ``face``
    (on the floor; the body gets there the shorter way round). ``wide``: metres the first foot goes out to its side on
    the way: into a new direction its shortest way leads through the standing leg.
    """
    centre = np.array(centre if centre is not None else (floor.pos["R"] + floor.pos["L"]) / 2, float)
    floor.facing = face = face + 360 * round((floor.facing - face) / 360)
    ahead, left = rotated((0, -1), face), rotated((1, 0), face)

    def at(side, distance):
        return centre + left * SIGN[side] * width / 2 + ahead * distance

    for k in range(whole(count, 64)):
        t, standing = beat + k, OTHER[foot]
        if k or joined:
            floor.slide(
                f"running_man {t:g} in {standing}", standing, t - 1 + mid[0], t - 1 + mid[1],
                at(standing, 0) - floor.pos[standing], yaw=floor.natural(standing),
            )  # fmt: skip
        floor.swing(
            f"running_man {t:g} {foot}", foot, t + (first_start if k == 0 and first_start else start), t + land,
            at(foot, front), kind="kick", lift=first_lift if k == 0 and first_lift else lift,
            arc=[float(v) for v in ahead * reach + left * SIGN[foot] * (0.0 if k else wide)], heel_out=heel_out,
            heel_in=9, pitch=pitch, knee_out=7,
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


def swivel(floor, beat, foot, *, yaw, time=0.45, heel=7.0, toes=0.0):
    """A planted foot turns on its ball to ``yaw`` (a direction on the floor, the shorter way round).

    With ``toes`` it turns on its heel, and they come up so many degrees.
    """
    yaw += 360 * round((floor.yaw[foot] - yaw) / 360)
    on_heel = dict(heel=-toes, around=HEEL) if toes else dict(heel=heel)
    floor.slide(f"swivel {beat:g} {foot}", foot, beat, beat + time, yaw=yaw, **on_heel)


def turn_step(
    floor, beat, foot, *, by, out=0.18, ahead=0.0, start=-0.70, land=-0.02, lift=0.13, strike=0.2, arc=(0.0, 0.0), yaw=None,
    heel=16.0, ball=0.0, pitch=10, knee_out=9,
):  # fmt: skip
    """One step with which the dancer turns by ``by`` degrees (+ left): the foot on the floor turns on its ball.

    The place is measured from that foot, in the new direction: ``out`` to the side of ``foot`` (negative: it crosses)
    and ``ahead`` to the front. ``yaw``: turned out more or less than the body.
    """
    standing, sign = OTHER[foot], SIGN[foot]
    at = floor.pos[standing] + rotated(BALL, floor.yaw[standing])
    floor.facing += by
    turned = floor.natural(standing)
    floor.pos[standing], floor.yaw[standing] = at - rotated(BALL, turned), turned
    floor.swing(
        f"turn_step {beat:g} {foot}", foot, beat + start, beat + land, floor.pos[standing] + floor.place(ahead, sign * out),
        yaw=floor.natural(foot) + sign * (yaw or 0.0), kind="pivot", lift=lift, arc=[float(v) for v in floor.place(*arc)],
        heel_out=12, heel_in=0 if ball else 8, pitch=pitch, knee_out=knee_out, lift_power=1.2, air=0.0, skew=-0.02, strike=strike,
        pivot_yaw=turned, pivot_heel=heel, **({"stay": ball} if ball else {}),
    )  # fmt: skip


def tap(
    floor, beat, foot, *, x=None, out=None, y=0.0, ball=0.0, toes=0.0, until=None, start=-0.66, land=-0.02, lift=0.10,
    strike=0.2, arc=(0.0, 0.0), yaw=None, turned=0.0, pitch=10, knee_out=9, plant=False,
):  # fmt: skip
    """The free foot touches a place: on its ball (``ball``: heel up, degrees), on its heel (``toes``: toes up) or flat.

    It takes no weight if the same foot goes on. If the other foot goes on, the weight comes over it: ``until`` is the
    beat at which the heel (or the toes) come down for that. ``turned``: degrees the free leg turns on its way.
    """
    if (x is None) == (out is None):
        raise ValueError("give either x or out")
    if out is not None:
        x = floor.pos[OTHER[foot]][0] + SIGN[foot] * out
    if yaw is not None:
        yaw = floor.shorter(foot, yaw)
    more = {"stay": ball - toes} if ball or toes else {}
    if until is not None:
        more["until"] = until
    if plant:
        more["plant"] = 1.0
    floor.swing(
        f"tap {beat:g} {foot}", foot, beat + start, beat + land, [x, y], yaw=yaw, kind="tap", lift=lift, arc=list(arc),
        strike=strike, turned=turned, **{**TOUCH, "heel_in": 0 if more.get("stay") else 8, "pitch": pitch,
        "knee_out": knee_out}, **more,
    )  # fmt: skip


def slide(
    floor, beat, foot, *, x=None, out=None, y=None, start=-0.85, end=-0.05, yaw=None, heel=0.0, flat=True, skew=0.0
):  # fmt: skip
    """A planted foot is drawn over the floor to a place. ``flat``: with its whole sole, although it carries little."""
    if x is not None and out is not None:
        raise ValueError("give either x or out")
    if out is not None:
        x = floor.pos[OTHER[foot]][0] + SIGN[foot] * out
    if yaw is not None:
        yaw += 360 * round((floor.yaw[foot] - yaw) / 360)
    here = floor.pos[foot] + rotated(BALL, floor.yaw[foot])
    goal = np.array([floor.pos[foot][0] if x is None else x, floor.pos[foot][1] if y is None else y], float)
    move = goal + rotated(BALL, floor.yaw[foot] if yaw is None else yaw) - here
    floor.slide(f"slide {beat:g} {foot}", foot, beat + start, beat + end, move, yaw=yaw, heel=heel, skew=skew)
    if flat:
        floor.flat(foot, beat + start - 0.1, beat + end + 0.1)


def turn(floor, beat, foot, *, by, start=-0.9, end=-0.02, heel=12.0, share=0.5, rear=0.0, until=None):
    """Both feet turn on their balls where they stand, by ``by`` degrees (+ left), and the front turns with them.

    With crossed feet it unwinds them. ``foot`` is the one in front; ``share`` is how much it carries on the way (or two
    numbers, early and late), and ``rear`` keeps the heel of the other one up afterwards.
    """
    floor.facing += by
    for side in (foot, OTHER[foot]):
        floor.slide(
            f"turn {beat:g} {side}", side, beat + start, beat + end, yaw=floor.yaw[side] + by, heel=heel,
            hold=rear if side != foot else 0.0, until=until if rear and side != foot else None,
        )  # fmt: skip
    early, late = share if isinstance(share, (list, tuple)) else (share, share)
    early, late = (early, late) if foot == "R" else (1 - early, 1 - late)
    floor.loads.append(dict(
        name=f"turn {beat:g} share", start=beat + start - 0.02, end=beat + end + 0.02,
        keys=[[beat + start * 0.75 + end * 0.25, early], [beat + start * 0.2 + end * 0.8, late]],
    ))  # fmt: skip


def glide(
    floor, beat, foot, *, count=4, forward=0.0, side=0.0, slip=(-0.80, -0.12), swap=(-0.12, 0.05), ball=36.0,
    carry=0.88, first=1.0, last=1.0, ready=-1.0, settle=0.30, swivel=None, spin=0.34, fold=None,
    push=None,
):  # fmt: skip
    """Both feet stay on the floor: one slides with its whole sole, the other one stands on its ball.

    ``foot`` slides first. On every beat they change: one heel drops while the other one comes up. ``forward`` and
    ``side`` (+ left): the metres of a slide, in the dancer's own directions. Forward and backward each foot passes the
    other one, sideways the feet open and close. ``first`` and ``last``: the share of the first and the last slide.
    ``ready``: beats from the count at which the standing heel is up, ``settle``: beats after the last one in which
    both feet share the weight again. Meanwhile the pelvis is held level (``balance.LEVEL``). ``slip``: a faster song
    needs a longer slide in beats, because the push and the stop of the leg shake the pelvis up and down.

    ``carry``: the share of the weight on the standing foot. With 0.88 the body waits over it and hurries across in every
    change; with about 0.65 it floats on at a nearly even speed. ``swivel`` (sideways only, degrees): how far the foot
    behind turns out on its ball while the feet open, how far it turns towards the way with its whole sole while they
    close, and how far the foot in front turns towards the way on its ball meanwhile. Seen from the front this is what
    shows the heels. ``spin``: beats such a turn takes. ``fold``: degrees the ankles may fold here (``pelvis.ANKLE``
    otherwise). A body that glides low with its feet together needs more than one that stands. ``push``: the share on
    the standing foot when the first slide begins, if that is not ``carry``: the body sets off from this foot.
    """
    way, passing = floor.place(forward, side), not side
    t0, end = beat + ready, beat + whole(count, 32) - 1 + settle
    floor.both_stand()
    floor.level.append([round(t0, 6), round(end, 6), *([] if fold is None else [float(fold)])])
    standing = OTHER[foot]

    def carried(by):
        return carry if by == "R" else 1 - carry

    if swivel is not None and passing:
        raise ValueError(f"glide {beat:g}: only the feet of a sideways glide swivel")
    behind, closing, ahead = np.sign(side) * np.array(swivel or (0, 0, 0), float)
    up = {standing: floor.natural(standing) - behind, foot: floor.natural(foot) + ahead}  # where a foot looks on its ball
    down = {standing: floor.natural(standing) + closing, foot: floor.natural(foot)}  # and with its sole on the floor

    def spun(t, side, yaw):
        if swivel is not None:
            floor.slide(f"glide {t:g} turn {side}", side, t, t + spin, yaw=yaw)

    floor.slide(f"glide {beat:g} ready {standing}", standing, t0 - 0.16, t0 + 0.02, hold=ball, until=beat + swap[0])
    spun(t0 - 0.16, standing, up[standing])
    keys = [[t0 + 0.02, carried(standing)]]
    if push is not None:
        off = max(beat + slip[0], t0 + 0.02)
        keys = [[off, push if standing == "R" else 1 - push], [(off + beat + swap[0]) / 2, carried(standing)]]
    for k in range(count):
        t, standing = beat + k, OTHER[foot]
        much = first / 2 if k == 0 and passing else first if k == 0 else last if k == count - 1 else 1.0
        floor.flat(foot, t - 1 + swap[1] if k else t0 - 0.16, t + swap[0])
        # The first slide waits until the other foot carries the weight.
        since = t + slip[0] if k else max(t + slip[0], t0 + 0.02)
        floor.slide(f"glide {t:g} {foot}", foot, since, t + slip[1], way * much, yaw=down[foot] if swivel else floor.natural(foot))
        keys.append([t + swap[0], carried(standing)])
        if k < count - 1:
            floor.slide(f"glide {t:g} up {foot}", foot, t + swap[0], t + swap[1], hold=ball, until=t + 1 + swap[0])
            keys.append([t + swap[1], carried(foot)])
            spun(t + swap[0], foot, up[foot])
            spun(t + swap[0], standing, down[standing])
        else:
            spun(t + swap[0], foot, floor.natural(foot))
            spun(t + swap[0], standing, floor.natural(standing))
        foot = standing
    keys.append([end - 0.02, 0.5])
    floor.loads.append(dict(name=f"glide {beat:g} share", start=t0 - 0.17, end=end, keys=keys, firm=True))


def heel_and_ball(
    floor, beat, foot, *, count=4, every=1.0, turn=(26, 20), start=-0.52, end=-0.02, toes=9.0, heel=9.0, travel=0.0
):  # fmt: skip
    """Both feet walk sideways without a step: one turns on its heel while the other one turns on its ball.

    To the side of ``foot``. The toes open on the first turn (``turn[0]`` degrees) and close on the next (``turn[1]``);
    ``every``: beats between the turns. Heel and ball change sides at every turn, and only the middle between both
    feet can press before and after it, so each foot carries half of the weight until the last turn begins.
    """
    sign, last = SIGN[foot], beat + (whole(count, 64) - 1) * every
    floor.both_stand()
    keys = [[t, 0.5] for t in sorted({beat + start, last + start})]
    name = f"heel_and_ball {beat:g} share"
    floor.loads.append(dict(name=name, start=beat + start - 0.02, end=last + end, keys=keys, firm=True))
    for k in range(whole(count, 64)):
        t, opens = beat + k * every, k % 2 == 0
        for side in (foot, OTHER[foot]):
            angle = turn[0] if opens else -turn[1]
            on_heel = opens == (side == foot)  # its toes go to the side of the way
            floor.slide(
                f"heel_and_ball {t:g} {side}", side, t + start, t + end, (sign * travel, 0),
                yaw=floor.facing + SIGN[side] * angle, heel=-toes if on_heel else heel, around=HEEL if on_heel else None,
            )  # fmt: skip


def t_step(
    floor, beat, foot, *, count=4, turn=(26, 22), out=0.27, y=0.0, lift=0.27, knee_in=0.09, reach=0.05, start=-0.60,
    land=0.97, walk=(-0.56, -0.02), toes=0.0, heel=7.0, travel=0.03, ball=20.0, turned=0.0, tap_yaw=14.0, pitch=22,
    stand=False,
):  # fmt: skip
    """Shuffle to the side of ``foot``: the other foot walks on its heel and its ball, ``foot`` lifts and touches.

    Two beats each time: on the first the knee is up and the toes of the standing foot point to the side of the way,
    on the second the free foot touches and the heel of the standing foot follows. ``travel``: metres that foot also
    glides with every turn. ``toes``: how far they come up while it turns on its heel; at 0 the sole skims the floor.
    ``turned``: degrees the free leg turns in while its knee is up. ``stand``: the last touch becomes a step that takes
    the weight, for the way back.
    """
    standing, sign = OTHER[foot], SIGN[foot]
    for k in range(whole(count, 32)):
        t = beat + 2 * k
        for late, angle, on_heel in ((0, turn[0], True), (1, -turn[1], False)):
            floor.slide(
                f"t_step {t + late:g} {standing}", standing, t + late + walk[0], t + late + walk[1], (sign * travel, 0),
                yaw=floor.facing + sign * angle, heel=-toes if on_heel else heel, around=HEEL if on_heel else None,
                shift=1 + walk[0] - walk[1],
            )  # fmt: skip
        floor.swing(
            f"t_step {t:g} {foot}", foot, t + start, t + land, [floor.pos[standing][0] + sign * out, y],
            yaw=floor.facing + sign * tap_yaw, kind="kick", lift=lift, arc=[-sign * knee_in, -reach], heel_in=0,
            heel_out=20, pitch=pitch, knee_out=6, lift_power=1.08, air=0.06, skew=0.04, strike=0.25,
            stay=0 if stand and k == count - 1 else ball, turned=-sign * turned,
        )  # fmt: skip


def charleston(
    floor, beat, foot, *, count=1, ahead=0.20, behind=0.18, width=0.13, kick=0.34, reach=0.62, back=0.26, twist=(20, 16),
    swing=0.64, quick=0.30, heel=9.0, start=-0.52, land=-0.02, lift=0.14, x=None, y=0.0, turned=18.0, ball=30.0,
    stand=False,
):  # fmt: skip
    """Step forward, kick, step back, touch behind: four beats, and both heels go in and out all the time.

    On every beat the standing foot is turned out (``twist[0]``), between the beats (``swing``: where the short note
    falls) it is turned in (``twist[1]``). ``kick``: how high (share of the leg) and ``reach``: how far in
    front of the standing foot (metres). ``stand``: the last touch becomes a step beside the other foot.
    """
    other, sign = OTHER[foot], SIGN[foot]
    middle = float((floor.pos["R"] + floor.pos["L"])[0] / 2) if x is None else x

    def heels(side, first, last):  # until ``last``, when the foot leaves the floor or the heel has to rest
        t = first
        while t < last - 1e-6:
            for at, angle in ((t + swing, -twist[1]), (t + 1, twist[0])):
                if at <= last + 1e-6:
                    floor.slide(
                        f"charleston {at:g} heel {side}", side, at - quick, at, yaw=floor.facing + SIGN[side] * angle,
                        heel=heel,
                    )  # fmt: skip
            t += 1

    shape = dict(heel_out=16, heel_in=6, pitch=16, knee_out=7, lift_power=1.1, air=0.02, skew=0.0)
    for k in range(whole(count, 16)):
        t = beat + 4 * k
        place = {s: middle + SIGN[s] * width / 2 for s in SIGN}
        floor.swing(
            f"charleston {t:g} step {foot}", foot, t + start, t + land, [place[foot], y - ahead],
            yaw=floor.facing + sign * twist[0], lift=lift, arc=[sign * 0.03, 0], strike=0.3, **shape,
        )  # fmt: skip
        heels(foot, t, t + 3 + start)
        arc = y - ahead - reach - (floor.pos[other][1] + y + behind) / 2  # its highest point lies over the middle of the way
        floor.swing(
            f"charleston {t + 1:g} kick {other}", other, t + 1 - 0.55, t + 2 + land, [place[other], y + behind],
            yaw=floor.facing - sign * twist[0], kind="kick", lift=kick, arc=[0, arc], turned=sign * turned,
            **{**shape, "air": 0.08, "skew": 0.07, "pitch": 30}, strike=0.2,
        )  # fmt: skip
        heels(other, t + 2, t + 3 if stand and k == count - 1 else t + 5 + start)
        if stand and k == count - 1:
            floor.swing(
                f"charleston {t + 3:g} close {foot}", foot, t + 3 + start, t + 3 + land, [place[foot], y + behind],
                lift=lift * 0.7, arc=[sign * 0.02, 0], strike=0.3, **{**shape, "heel_in": 8},
            )  # fmt: skip
            continue
        floor.swing(
            f"charleston {t + 3:g} back {foot}", foot, t + 3 + start, t + 3 + land, [place[foot], y + behind + back],
            yaw=floor.facing + sign * twist[0] * 0.5, kind="tap", lift=lift * 0.9, arc=[sign * 0.04, 0], stay=ball,
            turned=-sign * turned, strike=0.2, **{**shape, "heel_in": 0},
        )  # fmt: skip


def suzy_q(
    floor, beat, foot, *, count=2, side=0.20, cross=0.13, depth=0.17, turn=(40, 28), toes=10.0, start=-0.60, land=-0.02,
    lift=0.11, fan=(-0.36, 0.16), clear=(0.12, 0.08), y=0.0, yaw=0.0,
):  # fmt: skip
    """``foot`` crosses in front on its heel, then fans its toes out while the other foot goes to the side: two beats.

    The way goes to the side of the other foot. ``turn``: where the toes point when the heel is set, and after the fan.
    ``clear``: how far the crossing foot goes round the other one in front, and the other one round it behind (metres).
    """
    other, sign = OTHER[foot], SIGN[OTHER[foot]]
    shape = dict(heel_out=10, pitch=8, knee_out=8, lift_power=1.1, air=0.01, skew=0.0, strike=0.3)
    for k in range(whole(count, 32)):
        t = beat + 2 * k
        floor.swing(
            f"suzy_q {t:g} cross {foot}", foot, t + start, t + land, [floor.pos[other][0] + sign * cross, y - depth],
            yaw=floor.facing + sign * turn[0], lift=lift, arc=[0, -clear[0]], heel_in=0, stay=-toes, **shape,
        )  # fmt: skip
        floor.slide(
            f"suzy_q {t + 1:g} fan {foot}", foot, t + 1 + fan[0], t + 1 + fan[1], yaw=floor.facing - sign * turn[1],
            around=HEEL, heel=-0.1,
        )  # fmt: skip
        floor.swing(
            f"suzy_q {t + 1:g} side {other}", other, t + 1 + start, t + 1 + land, [floor.pos[other][0] + sign * side, y],
            yaw=floor.natural(other) + sign * yaw, lift=lift * 0.8, arc=[0, clear[1]], heel_in=6, **shape,
        )  # fmt: skip


def load(floor, beat, foot, *, start, end, keys, firm=False):
    """How the weight is shared while both feet stand: ``keys`` are pairs of a beat and the share of the right foot.

    Around a stop the feet press as the stillness needs it, and the written shares are only a wish. With ``firm`` they
    hold: for a foot that has to be free of weight before it leaves.
    """
    times = [start, *(t for t, _ in keys), end]
    if any(b <= a for a, b in zip(times[:-1], times[1:], strict=True)):
        raise ValueError("the beats of start, keys and end have to rise")
    if any(not 0 <= share <= 1 for _, share in keys):
        raise ValueError("a share of the weight lies between 0 and 1")
    floor.loads.append(dict(name=f"load {beat:g}", start=start, end=end, keys=keys, **({"firm": True} if firm else {})))


MOVES = {
    move.__name__: move
    for move in (
        step, touch, tap, kick, stamps, slide, v_step, grapevine, running_man, slide_home, t_step, charleston, suzy_q,
        glide, heel_and_ball, turn, turn_step, pivot_turn, three_step_turn, heel_up, swivel, load,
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


def hanging(swing, ankle, asked=False):
    """What the ankle does while this foot is in the air, if the sheet says it.

    A landing on the whole sole or on the heel stays one, unless the row itself asks for a heel that comes down later.
    """
    if ankle.get("point") is None:
        return
    swing.update(point=float(ankle["point"]), heel_out=max(swing["heel_out"], ankle.get("heel_off", 0.0)))
    if swing["heel_in"] > 0 or asked and swing.get("stay", 0) >= 0:
        swing["heel_in"] = max(swing["heel_in"], ankle.get("heel_on", 0.0))


def ankles(row, where):
    """The words of ``ANKLE`` in a row, checked."""
    out = {}
    for key, (_, least, most) in ANKLE.items():
        if key in row and row[key] is not None:
            if isinstance(row[key], bool) or not isinstance(row[key], (int, float)) or not least <= row[key] <= most:
                raise ValueError(f"{where}: {key} has to be a number from {least} to {most}")
            out[key] = float(row[key])
    return out


def walk(rows, stance, turn_out, ankle=None):
    """Every move of the sheet in the order of its beat: rows with ``step``, ``beat``, ``foot`` and the options of that move.

    ``ankle``: the words of ``ANKLE`` for all of them. A row can say it otherwise.
    """
    floor = Floor(stance, turn_out)
    for row in sorted(rows, key=lambda r: r["beat"]):
        given = {k: v for k, v in row.items() if k not in ("step", "beat", "foot", *ANKLE)}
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
        own = ankles(row, where)
        for swing in floor.swings[done:]:
            hanging(swing, {**(ankle or {}), **own}, "heel_on" in own)
            if not swing["lift"] >= 0:
                raise ValueError(f"{where}: lift is a height above the floor")
            if swing["end"] <= swing["start"]:
                raise ValueError(f"{where}: the foot lands before it has started")
    return floor
