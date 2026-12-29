"""Paths of both feet from the steps of the sheet: swings, slides, rolling, and who carries the weight.

Metres, degrees and beats; index 0 is the right foot. The contact point is the ball of the foot (the toe
pad). A planted foot keeps it exactly where it is, unless the sheet slides the foot on purpose: the declared
way is stored, so that every later drift check can subtract it.
"""

import numpy as np

from ..kinematics import X, Z, blur, ease, mv, norm, turn
from ..motion import SIDES
from . import stops

ARM = np.array([0.0, -0.124, 0.0])  # ankle to the contact point, on the floor
BALL = np.array([0.0, -0.09, -0.072])  # ankle to the joint of the toes
HEEL_EDGE = 0.049  # metres from the ankle back to the edge a foot stands on with its toes up
HEEL_PRESS = 0.035  # where such a foot presses
SKIM = 0.6  # a sole that turns under weight presses only this far towards its heel or its ball: the rest of it skims
DROP = 0.18  # beats in which a heel, or the toes, come down when the sheet says so
# Share of a swing in which a foot passes from the floor to its shin, and back again before it lands; and the seconds
# this takes at least. In a swing shorter than QUICK the ankle has no time to let go: it stays nearer to the floor.
HELD, HELD_SECONDS, QUICK = (0.30, 0.48), 0.13, (0.10, 0.34)
HEEL_DOWN = 400  # degrees per second at which a heel comes down after a landing on the ball
KNEE_FOLLOWS = 0.74  # share of the turn-out of the foot that the knee follows
KNEE_IN = 8.5  # degrees: the knee goes over the toes and only a little further out
# Weight falls onto a foot soon after it lands. It does not creep over until that foot has to stand alone.
TAKE_BEATS, TAKE_SHARE = 0.42, 0.78
# A foot that has given its weight away lifts its heel on the ball: the angle (degrees), and the shares
# of the weight at which the heel starts to rise and is up.
HEEL, HEEL_BEGIN, HEEL_FULL = 27.0, 0.36, 0.08


def smoother(u):
    v = np.clip(u, 0, 1)
    return v**3 * (10 + v * (-15 + 6 * v))


def arch(u):
    return np.sin(np.pi * np.clip(u, 0, 1)) ** 2


def pad(body):
    """The contact point seen from the joint of the toes."""
    return np.array([0.0, -0.034, 0.072 - body.ankle_height])


def settled(row, b, follow):
    """The beat at which the heel is down after a landing at ``b``."""
    if row.get("point") is None:
        return b + min(0.24 * (follow - b), 0.167)
    return b + min(0.45 * (follow - b), 0.24)  # a foot that lands on its ball lets the heel down with the weight on it


def under(foot, toe, body):
    """How far the lowest point of a sole lies below its ankle."""
    toe_low = mv(foot, BALL)[:, 2] + mv(toe, [0, -0.085, 0.072 - body.ankle_height])[:, 2]
    heel_low = mv(foot, [0, 0.049, -body.ankle_height])[:, 2]
    return -np.minimum(heel_low, toe_low)


def loose_heels(beat, right, stance, swings, period):
    """Heel angle and how free each foot is (0..1), from the share of the weight it carries."""
    rate = 1 / ((beat[1] - beat[0]) * period)
    loose = np.zeros((len(beat), 2))
    for i in (0, 1):
        share = right if i == 0 else 1 - right
        edge = np.flatnonzero(np.diff(np.r_[0, stance[:, i].astype(int), 0]))
        for a, b in zip(edge[::2], edge[1::2], strict=True):
            carried = np.maximum.accumulate(np.r_[0.5 if a == 0 else 0.0, share[a:b]])[1:]
            up = smoother((HEEL_BEGIN - share[a:b]) / (HEEL_BEGIN - HEEL_FULL)) * smoother((carried - 0.35) / 0.3)
            loose[a:b, i] = np.maximum(loose[a:b, i], up)
            leaving = next(((c, d) for c, d, k, _ in swings if k == i and abs(np.searchsorted(beat, c) - b) <= 2), None)
            if leaving is not None and up[-1] > 0:
                gone = 1 - smoother((beat[b:] - leaving[0]) / (0.38 * (leaving[1] - leaving[0])))
                loose[b:, i] = np.maximum(loose[b:, i], up[-1] * gone)
        loose[:, i] = blur(loose[:, i], 0.022 * rate)
    return HEEL * loose, loose


class _Track:
    """Both feet over all frames, filled in swing by swing."""

    def __init__(self, body, t, score, seconds):
        feet, n = score["feet"], len(t)
        self.leg = body.thigh + body.shank
        self.origin, self.end = score["origin"], score["origin"] + score["beats"]
        self.beat, self.period = self.origin + t * score["bpm"] / 60, 60 / score["bpm"]

        def when(count):
            return float(seconds(count) * score["bpm"] / 60 + self.origin)

        self.when = when
        self.swings = [(when(r["start"]), when(r["end"]), SIDES.index(r["side"]), r) for r in feet["swings"]]
        self.waiting = [
            sorted(
                [(when(r["start"]), when(r["end"]), r) for r in feet["slides"] if r["side"] == s], key=lambda r: r[0]
            )
            for s in SIDES
        ]
        self.loads = [
            (when(r["start"]), when(r["end"]), [(when(b), share) for b, share in r["keys"]]) for r in feet["loads"]
        ]
        self.firm = np.zeros(n, bool)  # frames of a step that only works with its own shares: a stop leaves them alone
        for r in feet["loads"]:
            if r.get("firm"):
                self.firm |= (self.beat >= when(r["keys"][0][0])) & (self.beat <= when(r["keys"][-1][0]))
        self.stops = [(when(a), when(b)) for a, b in score["stops"]]
        self.at = [
            np.tile([*feet["initial"][s]["xy"], feet["initial"][s]["yaw"]], (n, 1)).astype(float) for s in SIDES
        ]
        self.lift, self.bend, self.plantar = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
        self.free_ankle, self.hanging, self.perched = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
        self.heeled = np.zeros((n, 2))  # 1 while a foot stands on its heel
        self.held, self.point = np.zeros((n, 2)), np.zeros((n, 2))  # 1 while a foot in the air goes with its shin; how it points
        self.on_ball, self.on_heel = np.zeros((n, 2)), np.zeros((n, 2))  # where a planted foot turns or slides
        self.flats = [(SIDES.index(s), when(a), when(b)) for s, a, b in feet.get("flats", [])]
        self.level = np.zeros(n)  # 1 while the feet glide and the pelvis must not bob
        self.fold = np.zeros(n)  # degrees the ankles may fold there, 0 where nothing is written
        for a, b, *fold in feet.get("level", []):
            here = self.during(when(a), when(b))
            self.level = np.maximum(self.level, here)
            if fold:
                self.fold = np.maximum(self.fold, fold[0] * here)
        self.pivot, self.stance = np.zeros((n, 2), bool), np.ones((n, 2), bool)
        self.knees = np.full((n, 2), 13.5)
        self.right = np.full(n, 0.5)
        self.declared = np.zeros((n, 2, 2))
        self.planted = []
        self.landed = self.origin

    def after(self, i, at, first=0):
        """The next swing of a foot from ``at`` on."""
        return next(((c, d) for c, d, k, _ in self.swings[first:] if k == i and c >= at), None)

    def leaves(self, swing, late=0.0):
        """0 while the foot still rests on its ball, 1 once it has left with its next swing."""
        if swing is None:
            return late
        return smoother((self.beat - swing[0]) / (0.38 * (swing[1] - swing[0])))

    def ends(self, row, gone):
        """``leaves``, or earlier: the beat at which the sheet lets the heel (or the toes) down."""
        if row.get("until") is None:
            return gone
        return np.maximum(gone, smoother((self.beat - self.when(row["until"])) / DROP))

    def toes_up(self, i, degrees, share):
        """The foot stands on its heel."""
        self.bend[:, i] += degrees * share
        self.heeled[:, i] = np.maximum(self.heeled[:, i], smoother(share / 0.6))

    def travel(self, i, until):
        """Slides and turns of a planted foot that begin before ``until``."""
        beat = self.beat
        while self.waiting[i] and self.waiting[i][0][0] < until - 1e-9:
            a, b, row = self.waiting[i].pop(0)
            if b > until + 1e-9:
                next_one = "the end of the dance" if until > self.end else "the next swing of its foot"
                raise ValueError(f"{row['name']}: runs into {next_one}")
            u = np.clip((beat - a) / (b - a), 0, 1)
            s = smoother(u + row["skew"] * np.sin(np.pi * u))
            old = self.at[i][-1].copy()
            angle = old[2] + s * (row["yaw"] - old[2])
            shift = s[:, None] * np.asarray(row["move"], float)
            arm = ARM if row.get("around") is None else np.array([0.0, row["around"], 0.0])
            first = mv(turn(Z, np.array([old[2]])), arm)[0]
            way = shift + (first - mv(turn(Z, angle), arm))[:, :2]
            self.at[i][:, :2] += way
            self.at[i][:, 2] += angle - old[2]
            if arm is not ARM:  # the ball goes round a point that is not itself
                shift = way + mv(turn(Z, angle) - turn(Z, np.array([old[2]])), ARM)[:, :2]
            self.declared[:, i] += shift
            if row["heel"] < 0:
                self.toes_up(i, row["heel"], arch(u))
            else:
                self.bend[:, i] += row["heel"] * arch(u)
            window = ((beat >= a) & (beat <= b)).astype(float)
            if row.get("shift"):  # the weight is there before the foot begins to turn
                window = smoother(1 + (beat - a) / row["shift"]) * smoother(1 - (beat - b) / row["shift"])
                window *= 1.0 if row["heel"] < 0 else SKIM
            if row["heel"] >= 0 and row["hold"] >= 0 and arm is ARM:
                self.pivot[:, i] |= (beat >= a) & (beat <= b)
                self.on_ball[:, i] = np.maximum(self.on_ball[:, i], window)
            elif row.get("shift"):
                self.on_heel[:, i] = np.maximum(self.on_heel[:, i], window)
            if row["hold"]:
                gone = self.ends(row, self.leaves(self.after(i, b - 1e-9)))
                if row["hold"] < 0:
                    self.toes_up(i, row["hold"], smoother(u) * (1 - gone))
                else:
                    self.bend[:, i] += row["hold"] * smoother(u) * (1 - gone)
                    self.perched[:, i] = np.maximum(self.perched[:, i], smoother(u / 0.6) * (1 - gone))
            self.planted.append((i, a, b, row["name"]))

    def turn_over(self, j, u, progress):
        """The standing foot turns about its ball while the other one swings."""
        a, b, i, row = self.swings[j]
        axis = 1 - i
        old_yaw = self.at[axis][-1, 2]
        angle = old_yaw + progress * (row["pivot_yaw"] - old_yaw)
        old = mv(turn(Z, old_yaw), [0, -0.124, 0])
        self.at[axis][:, :2] += (old - mv(turn(Z, angle), [0, -0.124, 0]))[:, :2]
        self.at[axis][:, 2] += angle - old_yaw
        self.pivot[:, axis] |= (self.beat >= a) & (self.beat <= b)
        self.on_ball[(self.beat >= a) & (self.beat <= b), axis] = 1.0
        # The heel goes up as the body turns over the ball of the foot, and stays up until it leaves.
        gone = self.leaves(self.after(axis, -np.inf, j + 1), smoother((self.beat - b) / 0.5))
        gone = self.ends({"until": row.get("pivot_until")}, gone)
        self.bend[:, axis] += row["pivot_heel"] * smoother(u) * (1 - gone)
        self.perched[:, axis] = np.maximum(self.perched[:, axis], smoother(u / 0.6) * (1 - gone))

    def swing(self, j):
        a, b, i, row = self.swings[j]
        beat, swings = self.beat, self.swings
        before = swings[j - 1][2] if j else i
        follow = swings[j + 1][0] if j + 1 < len(swings) else self.end
        # The same foot moves again: this landing only touches, unless the sheet plants the whole sole.
        tap = j + 1 < len(swings) and swings[j + 1][2] == i and not row.get("plant")
        repeat = bool(j and before == i)
        if j and before != i and a <= self.landed:
            raise ValueError(f"{row['name']}: no time to change the weight before it")
        if b > self.end + 1e-6:
            raise ValueError(f"{row['name']}: lands after the end of the dance")
        self.travel(i, a)
        if row["kind"] == "pivot":
            self.travel(1 - i, a)
        dt = b - a
        u = np.clip((beat - a) / dt, 0, 1)
        v = u + row["skew"] * np.sin(np.pi * u)
        progress = 0.76 * ease(v) + 0.24 * smoother(v)
        arc = arch(v)
        if row["kind"] == "pivot":
            self.turn_over(j, u, progress)
        self.at[i] += (np.array([*row["xy"], row["yaw"]]) - self.at[i][-1]) * progress[:, None]
        self.at[i][:, 0] += row["arc"][0] * (1 - (1 - arc) ** row.get("arc_power", 1.0))
        self.at[i][:, 1] += row["arc"][1] * arc
        if row.get("turned", 0.0):  # the free leg turns out or in on its way, and lands as it is written
            self.at[i][:, 2] += row["turned"] * arc
        self.roll(j, u, a, b, follow, tap, repeat)
        self.stance[:, i] &= ~((beat > a) & (beat < b))
        if not ((beat > a) & (beat < b)).any():
            raise ValueError(f"{row['name']}: the swing is shorter than one frame, or over before the dance begins")
        self.knees[:, i] += (row["knee_out"] - 13.5) * arc
        if a > self.landed:
            moved = ease((beat - self.landed) / (a - self.landed))
            if a - self.landed > TAKE_BEATS:
                moved = TAKE_SHARE * ease((beat - self.landed) / TAKE_BEATS) + (1 - TAKE_SHARE) * moved
            self.right += (i - self.right[-1]) * moved
        else:
            self.right[beat >= a] = i
        self.landed = b

    def roll(self, j, u, a, b, follow, tap, repeat):
        """Heel, ankle and height of one swing: peel off the floor, hang, meet the floor."""
        beat, i, row, dt = self.beat, self.swings[j][2], self.swings[j][3], b - a
        early = arch(u + row["air"] * np.sin(u * np.pi))
        start = a - min(0.7 * (a - self.landed), 0.242)
        peak = a + dt * 0.181
        stop, over = settled(row, b, follow), smoother((u - 0.181) / 0.546)
        begun, early_down, heel_in = smoother((u - 0.49) / 0.32), dt * 0.19, row["heel_in"]
        heeled, slow, lets_go = 0.0, 1.0, 1.0  # how far it leaves from its heel; the time it has, 0..1; off its rocker
        if tap:
            begun = smoother((u - 0.45) / 0.466)
        if loose := row.get("point") is not None:  # the words of ``steps.ANKLE``
            # The heel goes over from one height to the other. In a quick step it has no time to drop in between, and it
            # lands only as high as it can come down before the other foot leaves.
            slow = smoother((dt * self.period - QUICK[0]) / (QUICK[1] - QUICK[0]))
            heeled = float(np.interp(a, beat, self.heeled[:, i])) if repeat else 0.0
            lets_go = heeled + (1 - heeled) * slow
            begun, early_down = over, dt * 0.03
            if not tap:
                heel_in = min(heel_in, HEEL_DOWN * (stop - b + early_down) * self.period)
        prep = ease((beat - start) / (peak - start)) * (1 - over)
        receive = begun * (1 - ease((beat - b + early_down) / (stop - b + early_down)))
        if tap:
            receive = begun * (1 - ease((beat - follow) / (self.swings[j + 1][1] - follow) / 0.181))
        if repeat and not loose:
            prep = ease((beat - a) / (peak - a)) * (1 - over)
        away, near = row["heel_out"] * prep, heel_in * receive
        if loose:
            up = np.maximum(self.bend[:, i], 0) * (beat < b)  # a heel that is up already only rises as far as it has to
            away = ((up**4 + away**4) ** 0.25 - up) * (1 - heeled)  # and a heel that has only tapped does not push off
            stays = max(row.get("stay", 0.0), 0.0) * smoother((u - 0.5) / 0.44)
            near = (stays**4 + near**4) ** 0.25 - stays
        flex = away + near
        free = smoother(u / 0.43) * (1 - smoother((u - 0.56) / 0.44))
        self.hanging[:, i] = np.maximum(self.hanging[:, i], free)
        # The ankle comes off its rocker by time in the swing. A fixed height would brake a high kick twice.
        self.free_ankle[:, i] += smoother(u / 0.48) * smoother((1 - u) / 0.48) * lets_go
        flex = flex * (1 - free * slow) + row["pitch"] * early * slow
        self.bend[:, i] += flex * (1 - free)
        self.plantar[:, i] += flex * free
        if loose:
            share = np.clip(HELD_SECONDS / (dt * self.period), *HELD)
            self.held[:, i] += slow * smoother(u / share) * smoother((1 - u) / share)
            self.point[(beat > a) & (beat < b), i] = row["point"]
        rise = early ** row["lift_power"]
        if row.get("strike", 0.0):
            # A firm landing: from the top of the swing the foot falls with a near-constant acceleration
            # and meets the floor with speed, instead of easing onto it.
            grid = np.linspace(0, 1, 801)
            top = grid[np.argmax(arch(grid + row["air"] * np.sin(grid * np.pi)))]
            fall = np.clip((u - top) / (1 - top), 0, 1)
            rise = np.where(u > top, (1 - row["strike"]) * rise + row["strike"] * (1 - fall**2.1), rise)
        self.lift[:, i] += row["lift"] * self.leg * rise
        if row.get("stay", 0.0):
            # Lands on the ball of the foot, and the heel does not come down before this foot leaves again.
            up = smoother((u - 0.5) / 0.44) * (1 - self.ends(row, self.leaves(self.after(i, -np.inf, j + 1))))
            if row["stay"] < 0:  # ... or on its heel, with the toes up
                self.toes_up(i, row["stay"], up)
            else:
                self.bend[:, i] += row["stay"] * up
                self.perched[:, i] = np.maximum(self.perched[:, i], up)

    def share_loads(self):
        """The written share of the weight while both feet stand."""
        beat = self.beat
        for a, b, keys in self.loads:
            span = (beat >= a) & (beat <= b)
            if not span.any():
                raise ValueError(f"the load from {a:g} to {b:g} lies outside the dance")
            if not np.all(self.stance[span]):
                raise ValueError(f"a load from {a:g} to {b:g} needs both feet on the floor")
            ends = np.interp([a, b], beat, self.right)
            times = [a, *[k[0] for k in keys], b]
            values = [ends[0], *[k[1] for k in keys], ends[1]]
            for t0, t1, v0, v1 in zip(times[:-1], times[1:], values[:-1], values[1:], strict=True):
                part = (beat >= t0) & (beat <= t1)
                self.right[part] = v0 + (v1 - v0) * ease((beat[part] - t0) / (t1 - t0))

    def stand(self):
        """In a stop the weight stays on the feet as it is when the stop begins, unless a ``load`` is written for it."""
        beat = self.beat
        for a, b in self.stops:
            if any(start < b and end > a for start, end, _ in self.loads):
                continue
            goes_on = min([self.end, *(start for start, *_ in (*self.swings, *self.loads) if start >= b - 1e-9)])
            rest, goal = np.interp([a, goes_on], beat, self.right)
            after = (beat >= a) & (beat <= goes_on)
            self.right[after] = rest + (goal - rest) * ease((beat[after] - b) / max(goes_on - b, 1e-6))

    def during(self, a, b):
        """1 between two beats, with soft edges."""
        return smoother((self.beat - a) / 0.14 + 0.5) * smoother((b - self.beat) / 0.14 + 0.5)

    def kept_flat(self):
        """1 while the sheet keeps the sole of a light foot on the floor."""
        level = np.zeros_like(self.bend)
        for i, a, b in self.flats:
            level[:, i] = np.maximum(level[:, i], self.during(a, b))
        return np.maximum(level, self.heeled)

    def rocker(self, i):
        """0 while the whole sole presses, 1 while only the ball can carry weight."""
        beat, swings = self.beat, self.swings
        result = np.maximum(self.on_ball[:, i], self.perched[:, i])
        for j, (a, b, side, row) in enumerate(swings):
            if side != i:
                continue
            last = swings[j - 1][1] if j else self.origin
            follow = swings[j + 1][0] if j + 1 < len(swings) else self.end
            start = a - min(0.7 * (a - last), 0.242)
            stop = settled(row, b, follow)
            result = np.maximum(result, smoother(1 + (beat - start) / 0.24) * smoother(1 - (beat - stop) / 0.217))
            if j + 1 < len(swings) and swings[j + 1][2] == i:
                result = np.where((beat > b) & (beat < follow), 1.0, result)
        return result


def laid(body, t, score, seconds, press=(0.054, 0.116)):
    """The feet as far as only the sheet decides about them: one value per frame, for ``placed``.

    ``press``: how far in front of the ankle a flat sole presses, and one that stands on its ball (metres).
    """
    k = _Track(body, t, score, seconds)
    beat, n = k.beat, len(t)
    if after := [r["name"] for rows in k.waiting for a, _, r in rows if a >= k.end]:
        raise ValueError(f"{after[0]}: begins after the end of the dance")
    for j in range(len(k.swings)):
        k.swing(j)
    for i in (0, 1):
        k.travel(i, k.end + 1.0)
    k.right += (score["feet"]["end_on_right"] - k.right[-1]) * ease((beat - k.landed) / 0.375)
    for i, a, b, name in k.planted:
        if not np.all(k.stance[(beat > a) & (beat < b), i]):
            raise ValueError(f"{name}: the sliding foot must stay on the floor")
    k.share_loads()
    k.stand()
    stance, right = k.stance, k.right
    support = stance * np.cumsum(stance & ~np.vstack([np.zeros((1, 2), bool), stance[:-1]]), axis=0)
    if not np.all(stance.any(1)):
        raise ValueError("one foot has to stay on the floor: jumps are not supported")
    heel, free = loose_heels(beat, right, stance, k.swings, 60 / score["bpm"])
    if (level := k.kept_flat()).any():
        heel, free = heel * (1 - level), free * (1 - level)
    bend = (np.maximum(k.bend, 0) ** 4 + heel**4) ** 0.25 + np.minimum(k.bend, 0)
    k.perched = np.maximum(k.perched, free)
    knees = k.knees - 7.0 * free - KNEE_IN
    pressed = []
    flat, raised = press
    for i in (0, 1):
        yaw = turn(Z, k.at[i][:, 2])
        ahead = -flat - (raised - flat) * k.rocker(i)
        ahead = ahead + (HEEL_PRESS - ahead) * np.maximum(k.heeled[:, i], k.on_heel[:, i])
        pressed.append(k.at[i][:, :2] + mv(yaw, np.c_[np.zeros(n), ahead, np.zeros(n)])[:, :2])
    written = right
    # Around a declared stop the feet press so that the body really stands still, and leaves with a push.
    right = stops.share(beat, t, right, pressed, stance & ~k.firm[:, None], k.stops)
    air: dict[str, np.ndarray] = dict(held=k.held, point=k.point) if k.held.any() else {}
    if k.fold.any():
        air["fold"] = k.fold
    return dict(
        at=k.at,
        lift=k.lift,
        bend=bend,
        plantar=k.plantar,
        hanging=k.hanging,
        free_ankle=k.free_ankle,
        heeled=k.heeled,
        support=support,
        ground=right[:, None] * pressed[0] + (1 - right[:, None]) * pressed[1],
        right=right,
        weight=written,
        pivot=k.pivot,
        knees=knees,
        slide=k.declared,
        level=k.level,
        **air,
    )


def placed(body, k, relax=None):
    """Everything the legs need, one value per frame. ``k``: what ``laid`` says, for the dance or for a stretch of it.

    ``relax``: extra pointing of a foot that leaves or hangs (degrees; see ``pelvis.hang``).
    """
    bend, plantar = k["bend"], k["plantar"]
    if relax is not None:
        # About the toe pad while the foot touches, about the ankle in the middle of the swing.
        bend = bend + relax * (1 - k["hanging"])
        plantar = plantar + relax * k["hanging"]
    ankle, foot, toe, height = [], [], [], []
    for i in (0, 1):
        yaw = turn(Z, k["at"][i][:, 2])
        point = plantar[:, i]
        turned = yaw @ turn(X, bend[:, i] + point)
        back = np.where(k["heeled"][:, i] > 0, np.minimum(bend[:, i], 0), 0)
        tip = yaw @ turn(X, point + back)
        neutral = np.c_[k["at"][i][:, :2], body.ankle_height + k["lift"][:, i]]
        ball = neutral + mv(yaw, BALL)
        pitch = np.deg2rad(point)
        ball[:, 2] += (body.ankle_height - 0.072) * (np.cos(pitch) - 1) + np.where(point >= 0, 0.085, 0) * np.sin(pitch)
        place = ball - mv(turned, BALL)
        if back.any():  # toes up: the foot rolls on the edge of its heel
            edge = np.array([0.0, HEEL_EDGE, -body.ankle_height])
            place = np.where((back < 0)[:, None], neutral + mv(yaw, edge) - mv(yaw @ turn(X, back), edge), place)
        place += (neutral - place) * k["free_ankle"][:, i, None]
        # Retargeting expects the neutral floor offset of this pose. With the lift in it, another rig would never swing.
        height.append(under(turned, tip, body))
        ankle.append(place)
        foot.append(turned)
        toe.append(tip)
    same = "support", "ground", "right", "weight", "pivot", "knees", "slide", "heeled", "level", "held", "point", "fold"
    return dict(ankle=ankle, foot=foot, toe=toe, height=np.stack(height, 1), roll=bend, plantar=plantar,
                **{name: k[name] for name in same if name in k})  # fmt: skip


def contacts(m, body):
    """How far the contact point of every planted foot moves, and how far it leaves the floor (millimetres)."""
    result = []
    slide = m.data.get("slide", np.zeros((m.count, 2, 2)))
    for i, s in enumerate(SIDES):
        j = m.index["Toe." + s]
        spot = m.points[:, j] + mv(m.rotations[:, j], pad(body))
        if "heeled" in m.data and (back := (m.data["heeled"][:, i] > 0) & (m.data["roll"][:, i] < 0)).any():
            # Standing on the heel: where the ball would be if the toes came down.
            foot = m.rotation("Foot." + s)
            edge = m.point("Foot." + s) + mv(foot, [0, HEEL_EDGE, -body.ankle_height])
            ahead = np.cross([0.0, 0.0, 1.0], foot[:, :, 0]) * (ARM[1] - HEEL_EDGE)
            spot[back] = (edge + ahead)[back]
        spot[:, :2] -= slide[:, i]
        tags = m.support[:, i]
        for tag in np.unique(tags[tags > 0]):
            mask = tags == tag
            a = spot[mask]
            result.append(
                dict(
                    side=s,
                    id=int(tag),
                    pivot=bool(m.data["pivot"][mask, i].any()),
                    max_pad_drift_mm=float(norm(a - a[0]).max() * 1000),
                    max_floor_mm=float(abs(a[:, 2]).max() * 1000),
                )
            )
    return result
