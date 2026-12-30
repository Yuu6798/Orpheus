"""The motions of a spec. `motion` goes into every file, those of `motions` are only shown in the viewer.

    "motion":  {"label": "歩く", "gait": ["stand", "start", "walk", "stop", "stand"]},
    "motions": [{"label": "走る", "gait": ["run", "run"]},
                {"label": "踊る", "file": "dance", "fps": [30, 1]},
                {"label": "姿勢", "pose": "tour"}]

Each of `motions` is a gait, the file of a motion, or one of the loops of `pose`. `label` is what its button says, and the
buttons stand in this order.
"""

from copy import copy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .craft.breath import breathing
from .craft.gait import sole, walking
from .craft.sway import Solver
from .craft.tries import tour
from .physics.motion import rate
from .physics.pose import playback
from .physics.swing import apply
from .rig.skeleton import SIDES

CALM = (10, 1)  # frames per second of the breathing. The viewer draws a smooth line through them
LEAD = 2.0  # seconds of the end of a loop that go before its beginning, so that hair and cloth close with it
QUIET = dict(rate=60, rounds=2, settle=0.0, wind=(0.0, 0.0))  # a few long ticks do for what hardly moves


def now(kind, inputs, make):
    """Make it now. `blocks.Ledger.keep` is asked in the same way, and remembers it."""
    return make()


def blown(film, skeleton, chains, keep):
    """`Sway.run` for a film. The bodies that chains keep away from are asked once, and stand in the `Solver`."""

    def inputs():
        told = {k: v for k, v in vars(chains).items() if k not in ("bars", "faces")}
        return ["sway", told, vars(Solver(chains, skeleton, film.fps)), film.base, film.fps, film.air, film.way]

    return keep("motion", inputs, lambda: chains.run(skeleton, film.base, film.fps, film.air, film.way))


@dataclass
class Film:
    """One motion of the figure."""

    label: str
    source: str
    fps: tuple
    base: Any  # the matrices of all bones without any sway, (frames, bones, 4, 4)
    air: Any = 0.0  # metres per second that hair and cloth feel
    way: Any = None  # how far the whole figure has gone
    marks: Any = ()
    report: Any = None  # of a gait
    drivers: Any = ()  # what swings by `rig.chains`: the browser solves these itself
    loose: Any = None  # or `base` with these solved already
    swayed: Any = None  # the matrices of the chains of `ctx.sway`

    @property
    def closes(self):
        """Whether its end runs into its beginning: the step between them is about as large as the others."""
        steps = np.abs(np.diff(self.base, axis=0, append=self.base[:1])).max(axis=(1, 2, 3))
        return bool(steps[-1] <= 1.5 * steps[:-1].max(initial=0))

    def led(self, seconds=LEAD):
        """The same loop with its last seconds before its beginning, and how many frames these are."""
        n, lead = len(self.base), round(seconds * self.fps[0] / self.fps[1])
        at = np.arange(-lead, n) % n
        air = np.broadcast_to(self.air, (n, 2))
        return replace(self, base=self.base[at], air=air[at], way=None if self.way is None else self.way[at]), lead

    def swing(self, skeleton, coords, config, chains, keep=now):
        """Let hair and cloth go along. Gives all matrices, the points of the drivers, and the report of the chains."""
        matrices, self.drivers, points = apply(skeleton, self.base, self.fps, coords, config)
        if not chains:
            return matrices, points, None
        self.swayed, report = blown(self, skeleton, chains, keep)
        matrices[:, -self.swayed.shape[1] :] = self.swayed
        return matrices, points, report


def main(design, skeleton, mesh, name="motion", keep=now):
    """The motion that goes into every file, or the loop of `pose` for a spec without one."""
    motion = design.data.get("motion")
    label = motion.get("label", "") if isinstance(motion, dict) else ""
    if not isinstance(label, str):
        raise ValueError(f"the label of {name} must be text")
    if isinstance(motion, dict) and "gait" in motion:
        if unknown := set(motion) - {"gait", "fps", "label"}:
            raise ValueError(f"{name} with a gait takes only gait, fps and label, not {sorted(unknown)}")
        fps = rate(motion.get("fps", [30, 1]))

        def inputs():  # the soles are all that it looks at in the mesh
            return ["gait", skeleton, [sole(skeleton, mesh, side) for side in SIDES], motion["gait"], fps]

        def make():
            take = walking(skeleton, mesh, motion["gait"], fps)
            return take.matrices, take.air, take.way, take.report

        base, air, way, report = keep("motion", inputs, make)
        return Film(label or "歩きと走り", "gait", fps, base, air, way, report=report)
    if motion is None and design.data.get("pose") == "tour":
        base, marks = tour(skeleton, fps=(30, 1))
        return Film("確認ポーズ", "tour", (30, 1), base, marks=marks)
    base, fps, source = playback(skeleton, design)
    return Film(label or ("確認ポーズ" if motion is None else "Terpsichore"), source, fps, base)


def others(design, skeleton, mesh, keep=now):
    """The motions that only the viewer shows, in the order of their buttons."""
    motions = design.data.get("motions", [])
    if not isinstance(motions, list):
        raise ValueError("motions must be a list: a label and a motion for each button")
    for i, motion in enumerate(motions):
        name = f"motions[{i}]"
        kinds = {"gait", "file", "pose"} & set(motion) if isinstance(motion, dict) else ()
        if len(kinds) != 1 or set(motion) - kinds - {"label"} - (set() if "pose" in kinds else {"fps"}):
            raise ValueError(
                f"{name} needs a label and one of gait, file and pose. It can have fps, but not with pose"
            )
        if not isinstance(motion.get("label"), str) or not motion["label"]:
            raise ValueError(f"{name} needs a label, the text of its button")
        own = dict(motion=None, pose=motion["pose"]) if "pose" in kinds else dict(motion=motion)
        film = main(replace(design, data={**design.data, **own}), skeleton, mesh, name, keep)
        film.label = motion["label"]
        yield film


def solved(film, skeleton, chains, keep, **ways):
    """The chains through a motion once, in another way than they were told. A loop closes: it starts with its end."""
    long, lead = film.led() if film.closes else (film, 0)
    chains = copy(chains)
    # Auxiliary viewer loops have their own lead-in and never overwrite the main clip's audit.
    vars(chains).update(ways, laps=1, lookahead=None)
    swayed, _ = blown(long, skeleton, chains, keep)
    return swayed[lead:]


def beside(film, skeleton, coords, config, chains, keep=now):
    """Swing a motion that only the viewer shows, and give all matrices. A wind that is given for every frame belongs
    to the main one."""
    matrices, film.drivers, _ = apply(skeleton, film.base, film.fps, coords, config)
    if chains:
        wind = chains.wind if np.ndim(chains.wind) == 1 else (0.0, 0.0)
        film.swayed = solved(film, skeleton, chains, keep, wind=wind)
        matrices[:, -film.swayed.shape[1] :] = film.swayed
    return matrices


def breath(skeleton, coords, config, chains, keep=now):
    """What the figure does while it stands. Solved here to the last bone, so that the loop closes for all that swings."""
    film = Film("息づかい", "breath", CALM, *breathing(skeleton, CALM))
    if skeleton.chains:
        long, lead = film.led(10.0)  # light to solve, and some take long to settle
        film.loose = apply(skeleton, long.base, CALM, coords, config)[0][lead:]
    if chains:
        film.swayed = solved(film, skeleton, chains, keep, **QUIET)
    return film
