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
        self.beat = self.origin + t * score["bpm"] / 60

        def when(count):
            return float(seconds(count) * score["bpm"] / 60 + self.origin)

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
        self.stops = [(when(a), when(b)) for a, b in score["stops"]]
        self.at = [
            np.tile([*feet["initial"][s]["xy"], feet["initial"][s]["yaw"]], (n, 1)).astype(float) for s in SIDES
        ]
        self.lift, self.bend, self.plantar = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
        self.free_ankle, self.hanging, self.perched = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros((n, 2))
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
            first = mv(turn(Z, np.array([old[2]])), ARM)[0]
            self.at[i][:, :2] += shift + (first - mv(turn(Z, angle), ARM))[:, :2]
            self.at[i][:, 2] += angle - old[2]
            self.declared[:, i] += shift
            self.pivot[:, i] |= (beat >= a) & (beat <= b)
            self.bend[:, i] += row["heel"] * arch(u)
            if row["hold"]:
                gone = self.leaves(self.after(i, b - 1e-9))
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
        # The heel goes up as the body turns over the ball of the foot, and stays up until it leaves.
        gone = self.leaves(self.after(axis, -np.inf, j + 1), smoother((self.beat - b) / 0.5))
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
        stop = b + min(0.24 * (follow - b), 0.167)
        prep = ease((beat - start) / (peak - start)) * (1 - smoother((u - 0.181) / 0.546))
        receive = smoother((u - 0.49) / 0.32) * (1 - ease((beat - b + dt * 0.19) / (stop - b + dt * 0.19)))
        if tap:
            receive = smoother((u - 0.45) / 0.466) * (
                1 - ease((beat - follow) / (self.swings[j + 1][1] - follow) / 0.181)
            )
        if repeat:
            prep = ease((beat - a) / (peak - a)) * (1 - smoother((u - 0.181) / 0.546))
        flex = row["heel_out"] * prep + row["heel_in"] * receive
        free = smoother(u / 0.43) * (1 - smoother((u - 0.56) / 0.44))
        self.hanging[:, i] = np.maximum(self.hanging[:, i], free)
        # The ankle comes off its rocker by time in the swing. A fixed height would brake a high kick twice.
        self.free_ankle[:, i] += smoother(u / 0.48) * smoother((1 - u) / 0.48)
        flex = flex * (1 - free) + row["pitch"] * early
        self.bend[:, i] += flex * (1 - free)
        self.plantar[:, i] += flex * free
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
            up = smoother((u - 0.5) / 0.44) * (1 - self.leaves(self.after(i, -np.inf, j + 1)))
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

    def rocker(self, i):
        """0 while the whole sole presses, 1 while only the ball can carry weight."""
        beat, swings = self.beat, self.swings
        result = np.maximum(self.pivot[:, i].astype(float), self.perched[:, i])
        for j, (a, b, side, _) in enumerate(swings):
            if side != i:
                continue
            last = swings[j - 1][1] if j else self.origin
            follow = swings[j + 1][0] if j + 1 < len(swings) else self.end
            start = a - min(0.7 * (a - last), 0.242)
            stop = b + min(0.24 * (follow - b), 0.167)
            result = np.maximum(result, smoother(1 + (beat - start) / 0.24) * smoother(1 - (beat - stop) / 0.217))
            if j + 1 < len(swings) and swings[j + 1][2] == i:
                result = np.where((beat > b) & (beat < follow), 1.0, result)
        return result


def paths(body, t, score, seconds, press=(0.054, 0.116), relax=None):
    """Everything the legs need, one value per frame.

    ``press``: how far in front of the ankle a flat sole presses, and one that stands on its ball (metres).
    ``relax``: extra pointing of a foot that leaves or hangs (degrees; see ``pelvis.hang``).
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
    bend = (np.maximum(k.bend, 0) ** 4 + heel**4) ** 0.25 + np.minimum(k.bend, 0)
    k.perched = np.maximum(k.perched, free)
    knees = k.knees - 7.0 * free - KNEE_IN
    plantar = k.plantar
    if relax is not None:
        # About the toe pad while the foot touches, about the ankle in the middle of the swing.
        bend = bend + relax * (1 - k.hanging)
        plantar = plantar + relax * k.hanging
    ankle, foot, toe, pressed, height = [], [], [], [], []
    flat, raised = press
    for i in (0, 1):
        yaw = turn(Z, k.at[i][:, 2])
        point = plantar[:, i]
        turned = yaw @ turn(X, bend[:, i] + point)
        tip = yaw @ turn(X, point)
        neutral = np.c_[k.at[i][:, :2], body.ankle_height + k.lift[:, i]]
        ball = neutral + mv(yaw, BALL)
        pitch = np.deg2rad(point)
        ball[:, 2] += (body.ankle_height - 0.072) * (np.cos(pitch) - 1) + np.where(point >= 0, 0.085, 0) * np.sin(pitch)
        place = ball - mv(turned, BALL)
        place += (neutral - place) * k.free_ankle[:, i, None]
        # Retargeting expects the neutral floor offset of this pose. With the lift in it, another rig would never swing.
        toe_low = mv(turned, BALL)[:, 2] + mv(tip, [0, -0.085, 0.072 - body.ankle_height])[:, 2]
        heel_low = mv(turned, [0, 0.049, -body.ankle_height])[:, 2]
        height.append(-np.minimum(heel_low, toe_low))
        ankle.append(place)
        foot.append(turned)
        toe.append(tip)
        ahead = -flat - (raised - flat) * k.rocker(i)
        pressed.append(k.at[i][:, :2] + mv(yaw, np.c_[np.zeros(n), ahead, np.zeros(n)])[:, :2])
    written = right
    # Around a declared stop the feet press so that the body really stands still, and leaves with a push.
    right = stops.share(beat, t, right, pressed, stance, k.stops)
    return dict(
        ankle=ankle,
        foot=foot,
        toe=toe,
        height=np.stack(height, 1),
        support=support,
        ground=right[:, None] * pressed[0] + (1 - right[:, None]) * pressed[1],
        roll=bend,
        plantar=plantar,
        right=right,
        weight=written,
        pivot=k.pivot,
        knees=knees,
        slide=k.declared,
    )


def contacts(m, body):
    """How far the contact point of every planted foot moves, and how far it leaves the floor (millimetres)."""
    result = []
    slide = m.data.get("slide", np.zeros((m.count, 2, 2)))
    for i, s in enumerate(SIDES):
        j = m.index["Toe." + s]
        spot = m.points[:, j] + mv(m.rotations[:, j], pad(body))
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
