"""The next version of a dance that is solved already: only what a change reaches is worked out again.

Weight ties the frames of a dance together. A standing body is a pendulum on its head, so where the pelvis has to be now
depends on where the feet will press later, and on where they have pressed. That dependence fades to a hundredth within
a second and a half. So a change of the sheet reaches a little back and a little forward, and no further:

1. The sheet is compared with the one before, frame by frame. Rows that are the same keep even their small unevenness.
2. What has changed is widened by ``lead`` and ``warmup`` seconds. These stretches are drafted and balanced again, in the
   same order as a whole dance (``solve``), between frames of the old version that are held.
3. A long stretch is cut into pieces that are solved side by side, each with a margin of its own that is thrown away. Then
   the seams are solved once more. Without an old version the whole dance is one long stretch.
4. The dance is checked as a whole, as always, and what still fails is solved on alone, as always. Outside the stretches
   every frame keeps its old bits.

One thing does not fade: a hand on a rope or at a wall stays where the body was when it took hold (``Arm.holds``). Where
that moment is solved again, all of the hold is, and a piece that begins in a hold begins early enough to see that moment.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from ..biomechanics import balance as weigh
from ..jobs import digest_json
from ..kinematics import blend, ease, norm
from ..motion import SIDES, Motion
from ..skeleton import assemble
from . import footwork, pelvis
from .arms import Arm, unevenness
from .balance import HOLD, INSIDE, MEND, ROUNDS, SEAM, STAGES, WHOLE, Fit, planted, supported, workers
from .character import MASS, Character
from .sheet import WAY, compiled
from .solve import Dance, Draft, clock
from .state import CLOCK, EVERYWHERE, NUMBERS, said
from .trunk import gaze, riding, torso

LEAD, WARMUP = 1.5, 1.5  # seconds of the future that a frame depends on, and of the past
PAD = 0.8  # seconds of the old version that a stretch sees beyond its held frames, so that its arms do not start from rest
LONGEST = 6.0  # seconds of a piece, without its margins
JOINT = 0.9  # seconds before and after a cut that are solved once more
SAME = 1e-5  # metres, radians and shares
PASSING = 0.14, 0.26  # metres between the ankles: nearer than the first, a foot goes by the other one just as it was drafted
DEGREE = 0.01  # what a degree counts beside a metre
FEET = "lift", "ground", "right", "weight", "level", "hanging", "free_ankle", "heeled", "pivot", "held"
FEET_DEGREES = "bend", "plantar", "knees", "point", "fold"
POINTS = "ankle", "foot", "toe", "height", "roll", "plantar"  # what follows from how far a foot points
BONES = "names", "parent", "rest", "tips", "points", "rotations", "fps"  # what ``assemble`` makes of the turns of the bones
ARM = "u", "v", "past", "offset", "open", "girdle", "weight", "touch", "placed", "held"
ARM_DEGREES = "curl", "firm", "roll", "shrug", "arc"
STROKE = "beat", "how", "uneven", "upper", "fore"  # what the numbers of ``ARM`` show of a row; ``wording`` takes the rest


class Stretch(Dance):
    """The frames ``lo`` to ``hi`` of a dance, worked out as if there were no others. ``laid``: the feet there."""

    def __init__(self, score, who, fps, laid, still, lo, hi):
        self.score, self.who, self.body, self.fps = score, who, who.body, fps
        self.rate, self.seconds, self.laid, self.lo = float(fps), clock(score), laid, lo
        self.t = np.arange(lo, hi) * fps.denominator / fps.numerator
        self.still = [(max(a, lo) - lo, min(b, hi - 1) - lo) for a, b in still if a < hi and b >= lo]
        self.arms = [Arm(score, s, self.t, self.seconds, self.body, who) for s in SIDES]
        self.mouth = any(r["options"].get("mouth") for s in SIDES for r in score["arms"][s])

    def accents(self):
        return [a - self.lo / self.rate for a in super().accents()]


# --- numbers per frame ------------------------------------------------------------------------------------------------


def cut(tree, lo, hi):
    """The frames ``lo`` to ``hi`` of everything in ``tree``."""
    if isinstance(tree, dict):
        return {k: v if k in WHOLE else cut(v, lo, hi) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [cut(v, lo, hi) for v in tree]
    return tree[lo:hi]


def paired(old, new):
    """Name, old and new value of everything that either side has. Some numbers are there only when a sheet asks for them
    somewhere (``fold``, ``held``, ``free``): a side without them has 0 everywhere."""
    for k in {**new, **old}:
        a, b = old.get(k), new.get(k)
        yield k, a, a if b is None and k in WHOLE else np.zeros_like(a) if b is None else b


def mix(old, new, share):
    """The old version where ``share`` is 0, bit by bit, the new one where it is 1, and a smooth way between them."""
    if isinstance(new, dict):
        return {k: b if k in WHOLE else mix(a, b, share) for k, a, b in paired(old or {}, new)}
    if isinstance(new, (list, tuple)):
        return [mix(a, b, share) for a, b in zip(old or [None] * len(new), new, strict=True)]
    if new.dtype.kind != "f" or np.all(share >= 1):  # which foot stands is the same in both, only its number may differ
        return new
    old = np.zeros_like(new) if old is None else old
    out, on = np.where(share.reshape(-1, *[1] * (new.ndim - 1)) <= 0, old, new), (share > 0) & (share < 1)
    if on.any():
        a, b, w = old[on], new[on], share[on]
        if new.shape[-2:] == (3, 3) and new.ndim > 2:
            out[on] = blend(a.reshape(-1, 3, 3), b.reshape(-1, 3, 3), np.repeat(w, a[0].size // 9)).reshape(b.shape)
        else:
            out[on] = a + w.reshape(-1, *[1] * (new.ndim - 1)) * (b - a)
    return out


def put(tree, part, lo, share, n):
    """``mix`` into a stretch of a whole dance of ``n`` frames, which is made when it is not there yet."""
    if isinstance(part, dict):
        here = cut(tree or {}, lo, lo + len(share))
        return {k: b if k in WHOLE else put((tree or {}).get(k), b, lo, share, n) for k, _, b in paired(here, part)}
    if isinstance(part, (list, tuple)):
        return [put(a, b, lo, share, n) for a, b in zip(tree or [None] * len(part), part, strict=True)]
    tree = np.zeros((n, *part.shape[1:]), part.dtype) if tree is None else tree.copy()
    hi = lo + len(part)
    on = share > 0
    tree[lo:hi][on] = mix(tree[lo:hi], part, share)[on]
    return tree


def runs(on):
    """First frame and end of every stretch in which ``on`` holds."""
    return np.flatnonzero(np.diff(np.r_[0, np.asarray(on).astype(int), 0])).reshape(-1, 2)


# --- what has changed -------------------------------------------------------------------------------------------------


def tracks(dance):
    """All that the sheet says, frame by frame, before any weight is asked. Equal numbers make an equal draft."""
    t, score, seconds = dance.t, dance.score, dance.seconds
    k = dance.feet() and dance.laid
    R, level, breath = torso(t, score, seconds, k["weight"])
    gaze(t, score, seconds, R)
    body = {"height": level, "breath": breath * DEGREE, "riding": riding(t, score, seconds), **R}
    feet = {**{f"at{i}": v for i, v in enumerate(k["at"])}, "standing": k["support"] > 0,
            **{v: k[v] * (DEGREE if v in FEET_DEGREES else 1.0) for v in (*FEET, *FEET_DEGREES) if v in k}}  # fmt: skip
    arms = {}
    for s, arm in zip(SIDES, dance.arms, strict=True):
        arms.update({s + v: getattr(arm, v) for v in ARM}, **{s + "grip": arm.grips()[0], s + "words": wording(arm)})
        arms.update({s + v: getattr(arm, v) * DEGREE for v in ARM_DEGREES})
    groups = dict(body=body, feet=feet, arms=arms)
    each = {(group, name): v for group, some in groups.items() for name, v in some.items()}
    return {name: np.asarray(v, np.float32).reshape(len(t), -1) for name, v in each.items()}


def wording(arm):
    """What the rows of an arm say about their poses, as three numbers per frame that are mixed like the poses.

    The numbers are made from the words themselves. So another shape of the hand or another height of a rope shows for as
    long as the pose is kept, and a word that a row may say one day shows as well: there is no list to forget it in.
    """
    numbers = []
    for row in arm.rows:
        says = {k: v for k, v in row.items() if k not in STROKE}
        says["options"] = {k: v for k, v in row["options"].items() if k not in WAY}
        numbers.append(np.frombuffer(bytes.fromhex(digest_json(says))[:12], "<u4") / 2**32)
    return arm.mixed(numbers)


def changed(dance, now, old):
    """The frames in which the sheet says something else than the old one: at all, and beside the arms."""
    n, says, said_before = len(dance.t), said(dance.score), old["said"]
    if any(says["everywhere"][k] != said_before["everywhere"][k] for k in EVERYWHERE):
        return np.ones(n, bool), np.ones(n, bool)
    arms, body, was = np.zeros(n, bool), np.zeros(n, bool), old["tracks"]
    for name in now.keys() | was.keys():  # what only one version has was nothing in the other
        a, b = (v[name] if name in v else 0.0 for v in (now, was))
        on = arms if name[0] == "arms" else body
        on |= np.any(abs(a - b) > SAME, axis=1)
    # What a row says beyond these numbers counts at least at its own moment, and a stop from its beginning to its end.
    a, b = ({(part, text): beats for part, text, *beats in some["rows"]} for some in (says, said_before))
    for key in a.keys() ^ b.keys():
        first, last = (max(0, round(float(dance.seconds(v)) * dance.rate)) for v in (a.get(key) or b[key]))
        (arms if key[0] in SIDES else body)[first : last + 1] = True
    return arms | body, body


def version(sheet, who, fps, old=None):
    """The dance of a sheet, ready to go on from ``old``: what ``kept`` or ``again`` returned for the version before."""
    score = compiled(sheet, who)
    if old is not None and any(score[k] != old["said"]["everywhere"][k] for k in CLOCK):
        raise ValueError("another tempo or another length is another dance: solve it as a whole")
    return Dance(remember(score, old), who, fps)


def remember(score, old=None):
    """Rows of the arms that were there before keep their unevenness; a new row gets one from its beat."""
    arms = {}
    for s in SIDES:
        rows = score["arms"][s]
        if old is None:
            own = unevenness(s, len(rows))
        else:
            was = {round(beat, 4): own for beat, *own in old["said"]["uneven"][s]}
            beats = [round(r["beat"], 4) for r in rows]
            own = [was[b] if b in was else unevenness(s, 1 + round(abs(b) * 16) % 997)[-1] for b in beats]
        # New rows, because both arms share theirs.
        arms[s] = [{"uneven": tuple(float(x) for x in v), **r} for r, v in zip(rows, own, strict=True)]
    return {**score, "arms": arms}


def kept(dance, motion, report):
    """Everything another version can go on from. ``dance``: solved by ``Dance.solve``."""
    d, k = dance.kept["draft"], dance.kept
    return dict(
        said=said(remember(dance.score)), tracks=tracks(dance), level=d.level, feet=d.feet, breath=d.breath, curls=k["curls"],
        draft=d.motion.data, zero=k["start"]["root"], early=k["start"]["turn"], root=k["path"]["root"], turn=k["path"]["turn"],
        motion=motion.data, failed=report["support"]["failed_frames"],
    )  # fmt: skip


# --- one piece --------------------------------------------------------------------------------------------------------


def turns(draft):
    """The turns of all bones of a draft. Its legs are made anew whenever it is put on its feet."""
    return dict(zip(map(str, draft["names"]), draft["rotations"].swapaxes(0, 1), strict=True))


def on_its_legs(part, R, level, feet, curls, root):
    """A draft with its pelvis over ``root``, the joint of the hips of another one."""
    return pelvis.stand(part.body, part.fps, R, level, feet, curls, root + 0.03 * R["Hips"][:, :, 2])


def rolling(body, laid, feet, on):
    """The feet with the frames ``on`` made once more, where two versions of them were led into one another.

    How far a foot points can be led over. Where it is follows from that: led over by themselves, the place and the turn of
    a heel that is up would let the toes slip on the floor.
    """
    for a, b in runs(on):
        k, f = cut(laid, a, b), cut(feet, a, b)
        made = footwork.placed(body, k, f["roll"] + f["plantar"] - k["bend"] - k["plantar"])
        feet = {**feet, **{v: put(feet[v], made[v], a, np.ones(b - a), len(on)) for v in POINTS}}
    return feet


def between(part, d, curls, old, share, at=None):
    """The draft ``d`` led over to the old version where ``share`` goes to 0. ``at``: where its pelvis is."""
    at = d.motion.points[:, 0] if at is None else at
    if np.all(share >= 1):
        d.motion = on_its_legs(part, d.R, d.level, d.feet, curls, at)
        return d, curls
    root = mix(old["draft"]["points"][:, 0], at, share)
    feet = rolling(part.body, part.laid, mix(old["feet"], d.feet, share), (share > 0) & (share < 1))
    both = (turns(old["draft"]), d.R), (old["level"], d.level), (old["breath"], d.breath), (old["curls"], curls)
    R, level, breath, curls = (mix(a, b, share) for a, b in both)
    return Draft(on_its_legs(part, R, level, feet, curls, root), R, level, feet, breath), curls


def shod(part, m, held, other):
    """The motion ``m`` with other turns (``other``: bone and rotations) of the feet that are kicked."""
    bones, height = {str(n): m.rotation(n) for n in m.names}, m.data["height"].copy()
    for i, s in enumerate(SIDES):
        on = held[:, i] > 0
        foot, toe = (np.where(on[:, None, None], other[f"{k}.{s}"], bones[f"{k}.{s}"]) for k in ("Foot", "Toe"))
        bones.update({f"Foot.{s}": foot, f"Toe.{s}": toe})
        height[on, i] = footwork.under(foot, toe, part.body)[on]
    more = {k: v for k, v in m.data.items() if k not in BONES}
    return assemble(part.body, part.fps, m.points[:, 0], bones, **{**more, "height": height})


def hung(part, d, m, old, share):
    """The draft ``d`` with its kicked feet on the shins as they really move (``m``), as ``Dance.felt`` puts the arms on the trunk.

    A draft hangs a kicked foot on its own shin. The balance turns that shin by some degrees, as much as twenty where kicks
    follow one another quickly, and the ankle would stay twisted by them. Only where one foot passes close by the other it
    keeps the direction of the draft: with that one the sheet leads it past, and a few degrees would push boot into boot.
    """
    other, k = {}, d.feet
    room = norm(m.point("Foot.R") - m.point("Foot.L"))
    clear = ease(np.clip((room - PASSING[0]) / (PASSING[1] - PASSING[0]), 0, 1))
    for i, s in enumerate(SIDES):
        shin = m.rotation(f"Shin.{s}").astype(float)
        both = pelvis.hanging(shin, k["foot"][i], k["toe"][i], k["held"][:, i], k["point"][:, i], part.rate)
        for name, r in zip((f"Foot.{s}", f"Toe.{s}"), both, strict=True):
            other[name] = blend(d.motion.rotation(name), r, clear)
    if old is not None:
        was = turns(old["draft"])
        other = {name: mix(was[name], r, share) for name, r in other.items()}
    return shod(part, d.motion, d.feet["held"], other)


class Piece:
    """The frames ``a`` to ``b`` of a stretch, solved between held frames of the old version (where ``old`` goes on).

    ``arms``: only the arms have changed. Then the steps and the trunk do not have to be drafted anew.
    """

    def __init__(self, part, old, a, b, left, right, whole, arms=False):
        self.part, self.old, self.a, self.b, self.arms = part, old, a, b, arms
        n, i = len(part.t), np.arange(len(part.t))
        far = np.minimum(i - a if left else np.full(n, n), b - 1 - i if right else np.full(n, n))
        self.share = ease(np.clip(far / (SEAM * part.rate), 0, 1))
        self.lo, self.hi = max(0, a - HOLD) if left else a, min(n, b + HOLD) if right else b
        self.held = (i < a) | (i >= b)
        self.whole = whole

    def fit(self, m, zero=None, turn=None):
        lo, hi = self.lo, self.hi
        start = None if zero is None or turn is None else dict(root=zero[lo:hi], turn=turn[lo:hi])
        accents = [v - lo / self.part.rate for v in self.part.accents()]
        held = self.held[lo:hi] if self.held[lo:hi].any() else None
        return Fit(Motion(cut(m.data, lo, hi)), self.part.who, accents, start, held, self.whole)

    def spread(self, values, old):
        """Values of the solved frames, among the old ones of the stretch."""
        out = np.zeros((len(self.part.t), *values.shape[1:])) if old is None else old.copy()
        a, b, lo = self.a, self.b, self.lo
        out[a:b] = values[a - lo : b - lo]
        return out

    def whole_motion(self, m, fit):
        """The solved frames in balance, among the finished frames of the old version."""
        done = planted(Motion(cut(m.data, self.lo, self.hi)), fit.dancer, fit.x)
        if self.old is None or (self.lo == 0 and self.hi == len(self.part.t) and not self.held.any()):
            return done
        share = np.where(self.held, 0.0, 1.0)
        whole = {k: v for k, v in self.old["motion"].items() if k in done.data or k not in WHOLE}
        inside = np.zeros(len(share))
        inside[self.lo : self.hi] = share[self.lo : self.hi]
        return Motion(put(whole, done.data, self.lo, inside[self.lo : self.hi], len(share)))

    def solve(self, done):
        """``done``: gets the name of every stage."""
        part, old, share, lo, hi = self.part, self.old, self.share, self.lo, self.hi
        if self.arms:  # the trunk moves as before, nearly: the arms find their place on it at once
            d = Draft(Motion(old["draft"]), turns(old["draft"]), old["level"], old["feet"], old["breath"])
            d, curls = between(part, d, part.felt(d, Motion(old["motion"])), old, share, old["draft"]["points"][:, 0])
            self.zero, self.early, root, turn = old["zero"], old["early"], old["root"][lo:hi], old["turn"]
            done.append("arms")
            fit = self.fit(d.motion, self.zero, turn)
            fit.x[:, :3] = root - self.zero[lo:hi]
            fit.roughly(1)
        else:
            d = part.planned()
            d, curls = between(part, d, d.motion.data["fist"], old, share)
            done.append("draft")
            # A short solve shows how the trunk will move. Near the held frames it starts from the old path.
            fit = self.fit(d.motion)
            if old is not None:
                near = 1 - share[lo:hi, None]
                fit.x[:, :3] = near * (old["root"][lo:hi] - fit.dancer.root)
                fit.x[:, 3:] = near * old["turn"][lo:hi]
            fit.roughly(2)
            root, turn = fit.dancer.root + fit.x[:, :3], fit.x[:, 3:].copy()
            m = self.whole_motion(d.motion, fit)
            done.append("brief")
            curls = part.felt(d, m)
            d.motion = part.lower(d.R, d.level, d.feet, curls)
            d, curls = between(part, d, curls, old, share)
            done.append("arms")
            zero = root if old is None else root + (1 - share[lo:hi, None]) * (old["zero"] - old["root"])[lo:hi]
            self.zero, self.early = self.spread(zero, old and old["zero"]), self.spread(turn, old and old["turn"])
            fit = self.fit(d.motion, self.zero, self.early)
            fit.x[:, :3] = root - zero
            fit.roughly(ROUNDS)
        done.append("rough")
        kicks = "held" in d.feet and (d.feet["held"][lo:hi] > 0).any()
        if kicks:
            d.motion = hung(part, d, self.whole_motion(d.motion, fit), old, share)
            fit = self.onward(d, fit)
        fit.exactly()
        m = self.whole_motion(d.motion, fit)
        done.append("exact")
        if any(arm.touch.any() for arm in part.arms):
            at = d.motion.points[:, 0]
            curls, _ = part.touching(d, curls, m)
            if not self.arms:
                d.motion = part.lower(d.R, d.level, d.feet, curls)
                at = d.motion.points[:, 0]
            d, curls = between(part, d, curls, old, share, at)
            if kicks:
                d.motion = hung(part, d, m, old, share)
            fit, m = self.finer(d, fit)
            done.append("touch")
        self.d, self.curls, self.m = d, curls, m
        self.root = self.spread(fit.dancer.root + fit.x[:, :3], old and old["root"])
        self.turn = self.spread(fit.x[:, 3:], old and old["turn"])
        return self

    def onward(self, d, fit):
        """The same solution for a draft that has changed a little."""
        x, root = fit.x, fit.dancer.root
        fit = self.fit(d.motion, self.zero, np.zeros((len(self.part.t), 4)))
        fit.x[:] = x
        fit.x[:, :3] = root + x[:, :3] - fit.dancer.root
        return fit

    def finer(self, d, fit):
        """Small steps on from a solution, on soles that are a little narrower."""
        fit = self.onward(d, fit)
        fit.exactly(INSIDE, STAGES[-2:])
        return fit, self.whole_motion(d.motion, fit)

    def result(self):
        """The new numbers of the solved frames."""
        d = self.d
        every = dict(level=d.level, feet=d.feet, breath=d.breath, curls=self.curls, draft=d.motion.data,
                     zero=self.zero, early=self.early, root=self.root, turn=self.turn, motion=self.m.data)  # fmt: skip
        return cut(every, self.a, self.b)


# --- where two pieces meet, and what still fails ----------------------------------------------------------------------


class Short:
    """The frames ``lo`` to ``hi`` of a dance of ``n`` frames, with all that a solution needs of a dance to be solved on."""

    stubborn = Dance.stubborn

    def __init__(self, who, fps, accents, lo, hi, n):
        self.who, self.body, self.fps, self.rate, self.t = who, who.body, fps, float(fps), np.arange(hi - lo)
        self.struck = [a - lo / self.rate for a in accents]
        # The forces of the first and the last frames ask for frames that are not here.
        self.sure = 0 if lo == 0 else 3, hi - lo - (0 if hi == n else 3)

    def accents(self):
        return self.struck

    def report(self, _, m):
        t = self.who.pose(m)
        d = weigh(t["points"].astype(float), t["mat"][:, :, :3, :3].astype(float), t["names"].tolist(), self.rate, MASS)
        return dict(support=supported(m, self.who, d, frames=range(*self.sure)))


def seam(part, state, a, b):
    """The frames ``a`` to ``b`` around a cut, from the numbers of both sides led into one another."""
    m = on_its_legs(part, dict(state["turns"]), state["level"], state["feet"], state["curls"], state["base"])
    if "held" in state["feet"]:
        m = shod(part, m, state["feet"]["held"], state["turns"])
    piece = Piece(part, None, a, b, True, True, (False, False))
    piece.lo, piece.hi = 0, len(part.t)
    fit = piece.fit(m, state["zero"], state["turn"])
    fit.x[:, :3] = state["root"] - state["zero"]
    fit.exactly(INSIDE)
    done = planted(m, fit.dancer, fit.x)
    return cut(dict(draft=m.data, root=fit.dancer.root + fit.x[:, :3], turn=fit.x[:, 3:], motion=done.data), a, b)


def mended(part, state):
    """What still fails here, solved on as in ``solve``: small steps, then the rough stage again."""
    draft, motion = Motion(state["draft"]), Motion(state["motion"])
    path, start = (dict(root=state[a], turn=state[b]) for a, b in (("root", "turn"), ("zero", "early")))
    report = part.report(draft, motion)
    motion, path, _ = part.stubborn(draft, part.accents(), start["root"], (None, start, None), motion, path, report)
    return dict(motion=motion.data, **path)


# --- the whole dance --------------------------------------------------------------------------------------------------

_who: Character | None = None  # who dances, in a process that has been started for one piece after the other


def _begin(given, threads):
    global _who
    os.environ["TERPSICHORE_THREADS"] = str(threads)
    _who = Character(*given)


def _work(job, who=None):
    """One piece, one seam or one repair, in a process of its own or in this one."""
    (kind, (score, fps, laid, still, lo, hi, n), rest), who = job, who or _who
    note: dict = dict(kind=kind, frames=[lo, hi])
    if kind == "piece":
        note["stages"] = []
        return Piece(Stretch(score, who, fps, laid, still, lo, hi), *rest).solve(note["stages"]).result(), note
    return dict(seam=seam, mend=mended)[kind](Short(who, fps, score, lo, hi, n), *rest), note


class Team:
    """Several pieces are worked on side by side, each in a process of its own with its share of the threads.

    The processes are started anew (``spawn``): a copy of this one could wait for a thread that was not copied. What comes
    out does not depend on how many there are.
    """

    def __init__(self, who):
        self.who, self.pool, self.notes = who, None, []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)

    def do(self, jobs):
        """What comes out of every job, in their order."""
        count = min(workers(), len(jobs))
        if count > 1 and self.pool is None:
            self.pool = ProcessPoolExecutor(count, get_context("spawn"), _begin, (self.who.given, workers() // count))
        # The longest ones first, so that no worker is left alone with one at the end.
        order = sorted(range(len(jobs)), key=lambda i: jobs[i][1][4] - jobs[i][1][5])
        queue = [jobs[i] for i in order]
        out = self.pool.map(_work, queue) if count > 1 and self.pool else [_work(job, self.who) for job in queue]
        done = dict(zip(order, out, strict=True))
        self.notes += [done[i][1] for i in range(len(jobs))]
        return [done[i][0] for i in range(len(jobs))]


def widened(on, rate, lead, warmup, room, holds=()):
    """The stretches to solve: every changed frame, ``lead`` seconds before it and ``warmup`` after it.

    ``holds``: when a hand takes hold of something in the room, and when it is free again. Solved there, solved to its end.
    """
    near, count = np.zeros(len(on), bool), 0
    for a, b in runs(on):
        near[max(0, a - round(lead * rate)) : b + round(warmup * rate)] = True
    while near.sum() > count:  # what is added can reach the next hold
        count = near.sum()
        for took, end in holds:
            if near[took]:
                near[took : end + round(SEAM * rate)] = True
        for a, b in runs(~near):  # too little left between two of them, or at an end, to hold on to
            if b - a < room:
                near[a:b] = True
    return [(int(a), int(b)) for a, b in runs(near)]


def pieces(a, b, rate, lead, warmup, longest, holds=()):
    """A stretch cut into pieces: the frames of each, the frames it solves, and whether it is the first or the last one.

    A hand that holds something at a cut has to take hold of it at the same place on both sides. So the piece after the cut
    begins before that moment, and nothing is cut where it would have to begin more than a whole piece earlier.
    """
    count = max(1, round((b - a) / (longest * rate)))
    cuts = [(a, a)]
    for c in np.round(np.linspace(a, b, count + 1)).astype(int).tolist()[1:-1]:
        took = max(a, min([c, *(took for took, end in holds if took < c and end > c - SEAM * rate / 2)]))
        if c - took <= longest * rate:
            cuts.append((c, max(a, took - round(warmup * rate))))
    ends = [c for c, _ in cuts[1:]] + [b]
    return [(c, e, za, min(b, e + round(lead * rate)), c == a, e == b) for (c, za), e in zip(cuts, ends, strict=True)]


def reach(dance, old, lead=LEAD, warmup=WARMUP):
    """What the sheet says now, where it has changed since ``old`` (at all, and beside the arms), and what to solve again."""
    now, n = tracks(dance), len(dance.t)
    on, body = (np.ones(n, bool),) * 2 if old is None else changed(dance, now, old)
    return now, on, body, widened(on, dance.rate, lead, warmup, 3 * HOLD, holds(dance))


def holds(dance):
    """``Arm.holds`` of both arms."""
    return [hold for arm in dance.arms for hold in arm.holds()]


def again(dance, old=None, lead=LEAD, warmup=WARMUP, longest=LONGEST):
    """The dance with only its changes solved. Returns the motion, the report, and what the next version can go on from.

    ``dance``: of a score whose rows have kept their unevenness (``version``); ``old``: what ``kept`` or this function
    has returned for the version before. ``lead``, ``warmup``: how many seconds of the future and of the past a frame
    depends on. ``longest``: seconds of a piece.
    """
    n, rate = len(dance.t), dance.rate
    now, on, body, spans = reach(dance, old, lead, warmup)
    state = {} if old is None else {k: old[k] for k in NUMBERS}
    with Team(dance.who) as team:
        jobs, plan = laid_out(dance, state, spans, body, lead, warmup, longest)
        state = labelled(joined(state, team, dance, jobs, plan), dance)
        if cuts := [c for _, c, _, _, first, _ in plan if not first]:
            state = labelled(sewn(state, team, dance, cuts), dance)
        new = np.zeros(n, bool)
        for a, b in spans:
            new[a:b] = True
        before = [] if old is None else old["failed"]
        report = asked(dance, state, new, before)
        if failed := report["support"]["failed_frames"]:
            state = labelled(repaired(state, team, dance, np.array(failed) - 1, new), dance)
            report = asked(dance, state, new, before)
    state.update(said=said(dance.score), tracks=now, failed=report["support"]["failed_frames"])
    report["again"] = dict(
        lead_s=lead,
        warmup_s=warmup,
        changed=float(on.mean()),
        solved=float(new.mean()),
        solved_s=[[a / rate, b / rate] for a, b in runs(new).tolist()],
        pieces=team.notes,
    )
    return Motion(state["motion"]), report, state


def laid_out(dance, old, spans, body, lead, warmup, longest):
    """The pieces of all stretches as jobs, and as frames: the first solved one, the piece itself, the last solved one."""
    n, rate, jobs, plan = len(dance.t), dance.rate, [], []
    pad = round(PAD * rate)
    for a, b in spans:
        for c, e, za, zb, first, last in pieces(a, b, rate, lead, warmup, longest, holds(dance)):
            left, right = a > 0 and za == a, b < n and last
            lo, hi = max(0, za - pad) if left else za, min(n, zb + pad) if right else zb
            while left and lo > 0 and any(arm.in_room[2][lo] > 0 for arm in dance.arms):
                lo -= 1  # a hand that holds something took hold of it before
            here = cut(old, lo, hi) if left or right else None
            only_arms = here is not None and not body[lo:hi].any()
            frames = dance.score, dance.fps, cut(dance.laid, lo, hi), dance.still, lo, hi, n
            jobs.append(("piece", frames, (here, za - lo, zb - lo, left, right, (za == 0, zb == n), only_arms)))
            plan.append((za, c, e, zb, first, last))
    return jobs, plan


def joined(state, team, dance, jobs, plan):
    """All pieces solved and put in their place. One goes over into the next where both of them have been solved."""
    n = len(dance.t)
    both = np.zeros(n, bool)
    for i, (out, (za, c, _, zb, first, _)) in enumerate(zip(team.do(jobs), plan, strict=True)):
        share = np.ones(zb - za)
        if not first:
            half = min(SEAM * dance.rate / 2, c - za, plan[i - 1][3] - c)
            share = ease(np.clip((np.arange(za, zb) - c + half) / (2 * half), 0, 1))
        state = put(state, out, za, share, n)
        both[za:zb] |= (share > 0) & (share < 1)
    return {**state, "feet": rolling(dance.body, dance.laid, state["feet"], both)} if jobs else state


def sewn(state, team, dance, cuts):
    """The dance with the frames around every cut solved once more."""
    n, reach, jobs = len(dance.t), round(JOINT * dance.rate), []
    draft = state["draft"]  # not a ``Motion``: where two pieces are led into one another its bones do not meet yet
    base = {k: state[k] for k in ("level", "feet", "curls", "zero", "root", "turn")}
    base.update(turns=turns(draft), base=draft["points"][:, 0])
    for c in cuts:
        a, b = max(0, c - reach), min(n, c + reach)
        lo, hi = max(0, a - HOLD), min(n, b + HOLD)
        frames = dance.accents(), dance.fps, None, None, lo, hi, n
        jobs.append(("seam", frames, (cut(base, lo, hi), a - lo, b - lo)))
    for (_, frames, (_, a, b)), out in zip(jobs, team.do(jobs), strict=True):
        lo = frames[4]
        state = {**state, **{k: put(state[k], v, lo + a, np.ones(b - a), n) for k, v in out.items()}}
    return state


def repaired(state, team, dance, frames, new):
    """The dance with what still fails solved on. Places far enough from each other are worked on side by side."""
    n, reach, jobs = len(dance.t), round(2 * MEND * dance.rate) + HOLD + 3, []
    base = {k: state[k] for k in ("draft", "motion", "zero", "early", "root", "turn")}
    for spot in np.split(frames, np.flatnonzero(np.diff(frames) > 2 * reach) + 1):
        lo, hi = max(0, int(spot[0]) - reach), min(n, int(spot[-1]) + reach + 1)
        jobs.append(("mend", (dance.accents(), dance.fps, None, None, lo, hi, n), (cut(base, lo, hi),)))
    for (_, (*_, lo, hi, _), _), out in zip(jobs, team.do(jobs), strict=True):
        moved = np.any(out["root"] != state["root"][lo:hi], axis=1) | np.any(out["turn"] != state["turn"][lo:hi], axis=1)
        new[lo:hi] |= moved
        state = {**state, **{k: put(state[k], v, lo, moved * 1.0, n) for k, v in out.items()}}
    return state


def labelled(state, dance):
    """Contacts are numbered through the dance, and slides are added up from its beginning: labels, not places."""
    for k in ("support", "slide"):
        for part in ("draft", "motion"):
            state[part] = {**state[part], k: dance.laid[k].copy()}
        state["feet"] = {**state["feet"], k: dance.laid[k]}
    return state


def asked(dance, state, new, before):
    """The report on the whole dance. Only ``new`` frames are asked whether the soles can carry them.

    The others keep their answer (``before``: those that failed). A force asks for the frames beside it, so two more on
    each side are asked again.
    """
    new = np.convolve(new, np.ones(5), "same") > 0
    motion = dance.who.fitted(Motion(state["motion"]))
    report = dance.report(Motion(state["draft"]), motion, np.flatnonzero(new))
    kept = [i for i in before if not new[i - 1]]
    report["support"]["failed_frames"] = sorted(kept + report["support"]["failed_frames"])
    return report


def difference(a, b):
    """Metres between the joints of two motions, frame by frame."""
    return norm(a.points - b.points).max(1)


__all__ = ["again", "changed", "difference", "kept", "reach", "remember", "tracks", "version"]
