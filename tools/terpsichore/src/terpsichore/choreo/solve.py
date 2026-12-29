"""From a dance sheet to a motion: the whole calculation, in order.

1. The feet are laid out from the steps. Nothing that follows moves a contact or its time.
2. A draft: pelvis, spine, head and arms take their written poses; the pelvis goes where the body's weight
   presses on the declared contact point; the head swings after the body; free feet point as far as ankles like it.
3. The draft tells how deep the hips can really sit, and where they go. The trunk folds at the hips for a deep
   sit, the arms get weight, and the draft is made again.
4. Balance, as the character: a short solve shows how the trunk will give way. The arms are put together again
   on that moving trunk, and the full solve starts from there.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..biomechanics import G, balance
from ..kinematics import blend, ease, norm
from ..motion import SIDES, Motion
from . import footwork, headride, pelvis
from .arms import Arm
from .balance import INSIDE, MEND, finish, mend, supported
from .character import MASS
from .strokes import MANNER
from .trunk import gaze, riding, torso

ACCENTS = ("hit", "strong", "load")  # manners around which the body may jerk
LEGS = ("Thigh", "Shin", "Foot", "Toe")
MOST_FRAMES = 6000
MENDS = 3  # so many times at most the stretches that still fail are solved again alone
RATES = 24, 120  # frames per second at which steps of a fifth of a second still have a shape
TOUCH = 0.10, 0.25  # seconds before and after a hand touches something: as long as while it does, and fading out


def around(on, rate):
    """1 where ``on`` holds and close to it, 0 far away, a smooth way between them."""
    if not on.any():
        return np.zeros(len(on))
    far = (distance_transform_edt(~on) / rate - TOUCH[0]) / TOUCH[1]
    return ease(np.clip(1 - far, 0, 1))


def clock(score):
    """Seconds from the first frame for a beat of the sheet."""

    def seconds(count):
        return (np.asarray(count, float) - score["origin"]) * 60 / score["bpm"]

    return seconds


@dataclass
class Draft:
    """The body without its fine balance."""

    motion: Motion
    R: dict  # world rotations of every part
    level: np.ndarray  # height of the pelvis that was asked for
    feet: dict
    breath: np.ndarray


class Dance:
    def __init__(self, score, who, fps):
        self.score, self.who, self.body, self.fps = score, who, who.body, fps
        self.rate, self.seconds = float(fps), clock(score)
        if not RATES[0] <= round(self.rate) <= RATES[1]:
            raise ValueError(f"a dance is worked out at {RATES[0]} to {RATES[1]} frames per second")
        n = round(score["beats"] * 60 * self.rate / score["bpm"])
        if not 6 <= n <= MOST_FRAMES:
            raise ValueError(f"a dance has 6 to {MOST_FRAMES} frames, this one would have {n}")
        self.t = np.arange(n) * fps.denominator / fps.numerator
        self.still = [tuple(round(float(self.seconds(b)) * self.rate) for b in stop) for stop in score["stops"]]
        self.arms = [Arm(score, s, self.t, self.seconds, self.body, who) for s in SIDES]
        self.mouth = any(r["options"].get("mouth") for s in SIDES for r in score["arms"][s])
        self.laid = None

    def accents(self):
        """Seconds of everything that is struck."""
        rows = [*self.score["hips"], *self.score["chest"], *self.score["arms"]["R"], *self.score["arms"]["L"]]
        return sorted({float(self.seconds(r["beat"])) for r in rows if r["how"] in ACCENTS})

    def feet(self, relax=None):
        if self.laid is None:
            self.laid = footwork.laid(self.body, self.t, self.score, self.seconds, self.who.press)
        return footwork.placed(self.body, self.laid, relax)

    def reach(self, R, breath, path):
        """Both arms on the trunk in ``R``. Returns the curl of the fingers."""
        return np.stack([arm.dance(R, breath[:, i], path) for i, arm in enumerate(self.arms)], 1)

    def lower(self, R, level, feet, curls):
        return pelvis.lower(self.body, self.fps, R, level, feet, curls)

    def draft(self, bent=None, path=None):
        """All parts in their written poses. ``bent``: the bow of a deep sit; ``path``: where the pelvis goes, once known."""
        t, score, seconds, who = self.t, self.score, self.seconds, self.who
        feet = self.feet()
        R, level, breath = torso(t, score, seconds, feet["weight"], bent)
        gaze(t, score, seconds, R, who.collar_deg)
        curls = self.reach(R, breath, path)
        m = self.lower(R, level, feet, curls)
        if score["head_ride"]:
            # The head comes last: it swings after the body that has just been built.
            much = riding(t, score, seconds)
            for _ in range(2):
                swing = headride.ride(m, R, self.rate, self.body)
                gaze(t, score, seconds, R, who.collar_deg, (*swing, much))
            if self.mouth:  # hands beside the mouth go where the head has gone
                curls = self.reach(R, breath, path)
            m = self.lower(R, level, feet, curls)
        relax = np.zeros((len(t), 2))
        for _ in range(4):
            relax = pelvis.hang(m, who, relax)
            feet = self.feet(relax)
            m = self.lower(R, level, feet, curls)
        return Draft(m, R, level, feet, breath), curls

    def crossed(self, d, curls, opened):
        """If the sheet leaves room between the legs, the knees of legs that cross open until they go round each other.

        ``opened``: how far they are open already (degrees). Returns how far they are now.
        """
        room = self.score.get("legs_apart")
        if room is None:
            return opened
        knees = d.feet["knees"] - opened[:, None]
        for _ in range(2):
            opened = pelvis.open_knees(d.motion, self.who, opened, room, self.still)
            d.feet = {**d.feet, "knees": knees + opened[:, None]}
            d.motion = self.lower(d.R, d.level, d.feet, curls)
        return opened

    def seated(self, d, curls):
        """The draft with its pelvis as low as it is written and as the ankles allow."""
        raised = np.zeros(len(self.t))
        for _ in range(7):
            before, raised = raised, pelvis.sit(d.motion, self.who, raised, self.still)
            raised = pelvis.reached(raised, d.motion, d.level)
            if abs(raised - before).max() < 0.002:
                break
            d.motion = self.lower(d.R, d.level + raised, d.feet, curls)
        d.level = d.level + raised

    def felt(self, d, moved):
        """The arms on the trunk as it really moves; their place against the chest goes back into the draft."""
        trunk = {n: moved.rotation(n).astype(float) for n in map(str, moved.names) if n[-2:] not in (".R", ".L")}
        path = moved.points[:, 0].astype(float)
        curls = []
        for i, (arm, s) in enumerate(zip(self.arms, SIDES, strict=True)):
            T = {**d.R, **trunk}
            curls.append(arm.dance(T, d.breath[:, i], path))
            back = d.R["UpperChest"] @ T["UpperChest"].swapaxes(1, 2)
            d.R.update({n: back @ T[n] for n in T if n.endswith("." + s) and not n.startswith(LEGS)})
        return np.stack(curls, 1)

    def touching(self, d, curls, motion):
        """Hands that hold something in the room or lie on the hip, put there once more on the trunk as it really moves.

        A few millimetres show there. Away from those moments the arms stay as they were solved. Returns the curls,
        and the frames in which an arm is another one now.
        """
        was = {n: d.R[n].copy() for n in d.R if n[-2:] in (".R", ".L") and not n.startswith(LEGS)}
        now, near = self.felt(d, motion), np.zeros((len(self.t), 2))
        for i, (arm, s) in enumerate(zip(self.arms, SIDES, strict=True)):
            near[:, i] = around(arm.touch > 1e-3, self.rate)
            for n in was:
                if n.endswith("." + s):
                    d.R[n] = blend(was[n], d.R[n], near[:, i])
        share = near.reshape(near.shape + (1,) * (now.ndim - 2))
        return curls + share * (now - curls), np.flatnonzero(near.any(1))

    def planned(self):
        """Everything but the balance: a tenth of the time, and close enough to judge poses, steps and timing."""
        first, curls = self.draft()
        path = first.motion.points[:, 0].astype(float)
        bent = pelvis.hinge(self.who, self.fps, first.R, first.level, first.feet, curls, self.still)
        d, curls = self.draft(bent, path)
        opened = self.crossed(d, curls, np.zeros(len(self.t)))
        self.seated(d, curls)
        self.crossed(d, curls, opened)  # higher or lower legs cross at another place
        return d

    def solve(self):
        d, accents = self.planned(), self.accents()
        moved, start = finish(d.motion, self.who, accents, brief=True)
        curls = self.felt(d, moved)
        d.motion = self.lower(d.R, d.level, d.feet, curls)
        motion, path = finish(d.motion, self.who, accents, start=start)
        if touch := any(arm.touch.any() for arm in self.arms):
            curls, near = self.touching(d, curls, motion)
            d.motion = self.lower(d.R, d.level, d.feet, curls)
            motion, path = mend(d.motion, self.who, accents, start["root"], path, near)
        self.who.fitted(motion)
        report = self.report(d.motion, motion)
        for again in range(0 if touch else 1 + MENDS):
            failed = report["support"]["failed_frames"]
            if not failed:
                break
            if again == 0:  # the solver ends on the very edge of a sole, a frame may lie a tenth of a millimetre beyond it
                other, after = finish(d.motion, self.who, accents, start=path, inside=INSIDE)
            else:  # and in a long dance it may stop before a difficult second has settled
                other, after = mend(d.motion, self.who, accents, start["root"], path, [i - 1 for i in failed])
            self.who.fitted(other)
            better = self.report(d.motion, other)
            if len(better["support"]["failed_frames"]) < len(failed):
                motion, path, report = other, after, better
            elif again:
                break
        if report["support"]["failed_frames"]:
            ways = (None, start, None) if touch else (start, None)  # without hands that touch small steps were tried above
            motion, path, report = self.stubborn(d.motion, accents, start["root"], ways, motion, path, report)
        self.who.fitted(motion)
        self.kept = dict(draft=d, curls=curls, start=start, path=path)  # what another version can go on from
        return motion, report

    def stubborn(self, m, accents, zero, ways, motion, path, report):
        """What still fails, one stretch after the other, as if each were a short dance of its own.

        ``ways``: with small steps from where it is (None), or with the rough stage again from an earlier solution.
        """
        frames = np.array(report["support"]["failed_frames"]) - 1
        for spot in np.split(frames, np.flatnonzero(np.diff(frames) > 2 * MEND * self.rate) + 1):
            moved = False  # something helped here: small steps from the new place are another try
            for anew in ways:
                failed = report["support"]["failed_frames"]
                here = [i - 1 for i in failed if spot[0] - MEND * self.rate <= i - 1 <= spot[-1] + MEND * self.rate]
                if not here:
                    break
                other, after = mend(m, self.who, accents, zero, path, here, anew=anew)
                self.who.fitted(other)
                better = self.report(m, other)
                if len(better["support"]["failed_frames"]) < len(failed):
                    motion, path, report, moved = other, after, better, True
                elif anew is not None and not moved:
                    break
        return motion, path, report

    def report(self, before, m, frames=None):
        """What was solved, in numbers. It says whether the dance is possible, not whether it is good.

        ``frames``: only in these the soles are asked whether they can carry it (``supported``).
        """
        contacts = footwork.contacts(m, self.body)
        if any(max(k["max_pad_drift_mm"], k["max_floor_mm"]) > 1e-3 for k in contacts):
            raise ValueError("a planted foot has moved")
        # The character has to stand, not the dancer: it has other arms and legs, and its own shoes.
        t = self.who.pose(m)
        d = balance(t["points"].astype(float), t["mat"][:, :, :3, :3].astype(float), t["names"].tolist(), self.rate, MASS)
        weight = d.force[:, 2] / (MASS * G)
        return dict(
            bpm=self.score["bpm"],
            start_beat=self.score["origin"],
            beats=self.score["beats"],
            legs_m=[self.body.thigh, self.body.shank],
            accents_s=self.accents(),
            contacts=contacts,
            support=supported(m, self.who, d, frames=frames),
            vertical_force_body_weights=[float(weight.min()), float(weight.max())],
            pelvis_moved_by_balance_mm=float(norm(m.points[:, 0] - before.points[:, 0]).max() * 1000),
        )


def choreograph(score, who, fps):
    """The dance of a compiled sheet (``sheet.compiled``) for a ``Character``. Returns the motion and a report."""
    unknown = {r["how"] for s in SIDES for r in score["arms"][s]} - set(MANNER)
    if unknown:
        raise ValueError(f"unknown manner {sorted(unknown)}")
    return Dance(score, who, fps).solve()
