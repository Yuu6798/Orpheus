"""Being hit: thrown back on sliding feet, shaken by a shock, or knocked onto the back."""

import numpy as np

from ..geometry import mv, turn
from ..plan import Pass, Resting
from ..skeleton import SIDES, SIGN
from ..solve import on_heel
from .ground import BODY, READY, heading_of, heading_to, ready

TREMOR_HZ = 12.0


def causal_hit(plan, act):
    """Everything starts in the frame of the hit. `act.way` is the direction of the push on the ground."""
    {"stagger_slide": _stagger, "electric_convulse": _convulse, "crater_knockdown": _knockdown}[act.data["mode"]](
        plan, act
    )


def _seen_by(plan, t, way):
    """A direction on the ground as the fighter sees it: to its left and forward."""
    local = mv(turn("z", -float(plan.yaw(t))), np.array([*way, 0.0]))
    return float(local[0]), float(-local[1])


def _fling(plan, t, seconds, **places):
    for s, place in places.items():
        if isinstance(plan.hands[s].items[-1][2], Resting):
            plan.hands[s].to(t, t + seconds, Resting(plan, s, place, 1.0, 0.8))
            plan.finger(s, t, "open", 0.06)


def _slide(plan, begin, end):
    """Both feet stay on the floor and go along with the hips, whose way has to be known already."""
    for s in SIDES:
        ball, now = plan.feet[s](np.array([begin]))
        here = ball[0] - mv(turn("z", now[0, 0]), plan.beyond[s]) - plan.point(begin)
        here = mv(turn("z", -float(plan.yaw(begin))), here) / plan.size
        heading = float(now[0, 0] - plan.yaw(begin))
        plan.ride(
            s, begin, begin + 0.04, float(here[0]), float(-here[1]), 0.0, heading, float(now[0, 1]), slide=True
        )
        plan.plant(s, end)


def _stagger(plan, act):
    hit, push, way = act.data["impact_s"], act.data["push_m"], act.way
    left, ahead = _seen_by(plan, hit, way)
    stop = hit + 0.30 + 0.25 * min(push, 1.0)
    hips, pelvis, chest = READY[ready(plan)]
    plan.cut(hit, "root", "yaw", *BODY)
    root = plan.root(hit)
    plan.root.to(hit + 0.03, root + 0.10 * push * way, 2.4 * push / (stop - hit) * way).to(stop, root + push * way)
    plan.yaw.to(stop, float(plan.yaw(hit)) + 7.0 * left)
    _slide(plan, hit, stop)
    plan.pose(hit + 0.07, hips=0.86 * hips, shift=(0.03 * left, 0.03 * ahead), pelvis=(14 * ahead, 10 * left, pelvis[2]),
              chest=(46 * ahead, 30 * left, chest[2]), head=Pass((26 if ahead < 0 else -12, 0), (-60, 0)))  # fmt: skip
    plan.pose(hit + 0.22, hips=0.84 * hips, shift=(-0.03 * left, -0.05 * ahead), pelvis=(6, 0, pelvis[2]),
              chest=(-18 * ahead + 6, -8 * left, chest[2]), head=(4, 0))  # fmt: skip
    plan.pose(
        stop + 0.05, hips=0.88 * hips, shift=0.0, pelvis=(7, 0, pelvis[2]), chest=(14, 0, chest[2]), head=(6, 0)
    )
    _fling(plan, hit, 0.09, R=(0.24, 0.30, -0.04), L=(0.28, 0.24, 0.02))
    _fling(plan, hit + 0.13, 0.16, R=(0.22, 0.16, -0.28), L=(0.26, 0.10, -0.26))
    plan.breathe(hit - 0.02, hit, 0.2)
    act.done = act.rest = stop + 0.06


def _convulse(plan, act):
    hit, push, way = act.data["impact_s"], act.data["push_m"], act.way
    left, ahead = _seen_by(plan, hit, way)
    hips, pelvis, chest = READY[ready(plan)]
    stop, half = hit + 0.62, 0.5 / TREMOR_HZ
    plan.cut(hit, "root", "yaw", *BODY)
    root = plan.root(hit)
    plan.root.to(hit + 0.30, root + push * way)
    plan.yaw.to(hit + 0.30, float(plan.yaw(hit)))
    _slide(plan, hit, hit + 0.30)
    for i in range(1, int((stop - hit) / half)):
        t, size = hit + i * half, 7.0 * np.exp(-(i * half) / 0.26) * (-1) ** i
        bow = -14 + 26 * min(i * half / 0.5, 1.0)  # arched by the cramp at first, then sinking
        plan.pose(t, hips=(0.90 + 0.002 * size) * hips, shift=(0.002 * size, 0.0), pelvis=(0.3 * bow, 0.5 * size, pelvis[2]),
                  chest=(bow + size + 8 * ahead, 0.9 * size + 6 * left, chest[2] + 0.6 * size),
                  head=(-10 - 1.6 * size, 1.2 * size))  # fmt: skip
    plan.pose(
        stop + 0.06, hips=0.86 * hips, shift=0.0, pelvis=(8, 0, pelvis[2]), chest=(20, 0, chest[2]), head=(14, 0)
    )
    _fling(plan, hit, 0.07, R=(0.13, 0.20, -0.14), L=(0.14, 0.22, -0.10))
    for s in SIDES:
        if isinstance(plan.hands[s].items[-1][2], Resting):
            plan.finger(s, hit, "spread", 0.05)
            plan.finger(s, hit + 0.20, "fist", 0.12)
    _fling(plan, hit + 0.40, 0.20, R=(0.12, 0.14, -0.36), L=(0.13, 0.12, -0.36))
    plan.breathe(hit - 0.02, hit, 0.0)
    act.done = act.rest = stop + 0.08


def _knockdown(plan, act):
    hit, push, way = act.data["impact_s"], act.data["push_m"], act.way
    size, stand = plan.size, plan.rig.stand
    down = hit + 0.44
    plan.cut(hit, "root", "yaw", "air", *BODY)
    root, yaw = plan.root(hit), float(plan.yaw(hit))
    # A body falls onto its back, so it turns its face to where the blow came from.
    face = heading_to(yaw, heading_of(-way))
    flat = 0.145 * size / stand
    plan.root.to(hit + 0.03, root + 0.08 * push * way, 1.5 * push / (down - hit) * way)
    plan.root.to(down, root + 0.84 * push * way, 0.5 * push / (down - hit) * way).to(down + 0.24, root + push * way)
    plan.yaw.to(hit + 0.3, face)
    plan.air.to(hit + 0.15, 0.16 * size).to(down, 0.0)
    plan.air.to(down + 0.07, 0.035 * size).to(down + 0.15, 0.0)
    plan.pose(hit + 0.16, hips=0.80, shift=0.0, pelvis=(-26, 0, 0), chest=(-10, 0, 0), head=(20, 0))
    plan.pose(down, hips=Pass(flat, 0.0), shift=0.0, pelvis=(-86, 0, 0), chest=(-80, 0, 0), head=(-52, 0))
    plan.pose(down + 0.10, hips=flat, shift=0.0, pelvis=(-85, 0, 0), chest=(-79, 0, 0), head=(-66, 0))
    plan.pose(down + 0.34, hips=flat, shift=0.0, pelvis=(-86, 0, 0), chest=(-85, 0, 0), head=(-80, 8))
    for s in SIDES:
        plan.ride(s, hit, hit + 0.20, SIGN[s] * 0.15, 0.42, 0.34, SIGN[s] * 14, -40.0)
    heel = (on_heel(plan.rig, "L", -58.0) - plan.ball_height) / size
    # One foot on its sole and one on its heel, both dragged along until the hips stop.
    plan.ride("R", hit + 0.20, down + 0.06, -0.15, 0.48, 0.0, -12, 0.0, slide=True)
    plan.ride("L", hit + 0.20, down + 0.06, 0.17, 0.66, heel, 20, -58.0, slide=True)
    plan.plant("R", down + 0.24)
    _fling(plan, hit, 0.16, R=(0.28, 0.32, 0.02), L=(0.30, 0.30, 0.06))
    _fling(plan, hit + 0.22, down - hit - 0.20, R=(0.40, -0.045, 0.06), L=(0.37, -0.045, 0.16))
    plan.breathe(hit - 0.02, hit, 0.0)
    plan.breathe(down + 0.3, down + 0.8, 0.4)
    act.done, act.rest = down + 0.34, np.inf
