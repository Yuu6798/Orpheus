import json
import math
import shutil
import subprocess

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus.coords import Coords
from daedalus.craft import sway as W
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import Feel, Field, Relief, Sway, fade, relief
from daedalus.craft.weights import Rig
from daedalus.rig import quaternion as Q
from daedalus.rig.skeleton import frames, humanoid
from daedalus.viewer.builder import ROOT, sway_track

C = Coords(0.005, 346)
AXES = dict(x=[1, 0, 0], y=[0, 1, 0], z=[0, 0, 1])


def clip(bones, seconds=1.0, fps=(60, 1), root=(0, 0, 0), **turns):
    """turns: bone="x90": this far after a third of the time, with ease. root: how far the hips go."""
    n = round(seconds * fps[0] / fps[1])
    way = np.clip(np.arange(n) / max((n - 1) / 3, 1), 0, 1)
    way = way * way * (3 - 2 * way)
    angle = {k.replace("_", "."): np.radians(float(v[1:])) * way[:, None] * AXES[v[0]] for k, v in turns.items()}
    rotations = {k: Rotation.from_rotvec(v).as_matrix() for k, v in angle.items()}
    return frames(bones, bones.rest[0] + way[:, None] * root, rotations, local=True)


def tips(sway, matrices):
    p = np.stack([b["tail"] for b in sway.bones])
    return np.einsum("tnij,nj->tni", matrices[..., :3, :3], p) + matrices[..., :3, 3]


def heads(sway, matrices):
    p = np.stack([b["head"] for b in sway.bones])
    return np.einsum("tnij,nj->tni", matrices[..., :3, :3], p) + matrices[..., :3, 3]


def joint(bones, name):
    x, forward, row = C.from_xyz(bones.rest[bones.index(name)])
    return np.array([x, -forward, row])


def line(a, b, n):
    return np.linspace(a, b, n + 1)


def lock(sway, bones, name="lock", across=0.0, back=20.0, feel=W.LONG_HAIR, links=6, length=110, **more):
    top = joint(bones, "Head") + (across, back, -6)
    return sway.chain(name, line(top, top + (0, 4, length), links), "Head", feel, hang="UpperChest", **more)


def sleeve(sway, bones, holds=("arm",), radius=9.0, wide=17.0):
    """Eight chains around a forearm. The bar is its flesh."""
    a, b = joint(bones, "Forearm.L"), joint(bones, "Hand.L")
    e = (b - a) / np.linalg.norm(b - a)
    u = np.cross(e, [0, 1, 0])
    u, v = u / np.linalg.norm(u), np.cross(e, u / np.linalg.norm(u))
    sway.bar("arm", "Forearm.L", a, b, 0.6 * radius, 0.45 * radius)
    columns = []
    for i in range(8):
        t = 2 * np.pi * i / 8
        side = np.cos(t) * u + np.sin(t) * v
        nodes = line(a + radius * side, b + wide * side, 3)
        columns.append(sway.chain(f"sleeve.{i}", nodes, "Forearm.L", W.SLEEVE, hang="Forearm.L", gap=1.0))
    sway.sheet(columns, ring=True, holds=holds)
    return columns


def skirt(sway, bones, n=12, together=True, holds=None):
    top = joint(bones, "Hips")
    columns = []
    for i in range(n):
        t = 2 * np.pi * i / n
        side = np.array([np.sin(t), -np.cos(t), 0])
        columns.append(
            sway.chain(
                f"skirt.{i}",
                line(top + 26 * side, top + 44 * side + (0, 0, 70), 5),
                "Hips",
                W.SKIRT,
                gap=1.5,
                avoid=("leg",),
            )
        )
    if together:
        sway.sheet(columns, ring=True, holds=holds)
    for s in "LR":
        sway.bar("leg", f"Thigh.{s}", joint(bones, f"Thigh.{s}"), joint(bones, f"Shin.{s}"), 13, 9)
        sway.bar("leg", f"Shin.{s}", joint(bones, f"Shin.{s}"), joint(bones, f"Foot.{s}"), 9, 6)
    return columns


@pytest.mark.parametrize("fps", [(24, 1), (30000, 1001), (60, 1)])
def test_nothing_moves_before_the_body_does(fps):
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    hair = lock(sway, bones, back=6, avoid="trunk")  # drawn half inside the trunk
    sway.bar("trunk", "Chest", joint(bones, "Chest"), joint(bones, "UpperChest"), 20)
    sleeve(sway, bones)
    sway.hair_over_cloth([hair], skirt(sway, bones))
    full = sway.grow(bones)
    out, report = sway.run(full, clip(full, 0.5, fps), fps)
    assert np.abs(out - np.eye(4)).max() < 1e-9
    assert report["inside_mm"] <= 0 and report["bones"] == 6 + 24 + 60


def test_a_lock_follows_late_and_comes_to_rest_at_full_length():
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    lock(sway, bones)
    full = sway.grow(bones)
    base = clip(full, 6.0, Head="z70")
    out, report = sway.run(full, base, (60, 1))
    p, q = heads(sway, out), tips(sway, out)
    long = np.linalg.norm(sway.bones[0]["tail"] - sway.bones[0]["head"])
    assert np.allclose(np.linalg.norm(q - p, axis=-1), long, atol=1e-9)
    assert np.allclose(p[:, 1:], q[:, :-1], atol=1e-9)  # the chain stays in one piece
    stiff = tips(sway, base[:, -6:])
    late = np.linalg.norm(q - stiff, axis=-1)
    assert late[60, -1] > 2 * late[60, 0] > 0  # halfway through the turn the tip hangs back more than the root
    assert np.linalg.norm(q[-1] - q[-30], axis=-1).max() < 0.0005
    fold = [
        math.degrees(math.acos(min(1, (q - p)[t, i] @ (q - p)[t, i + 1] / long**2)))
        for t in range(360)
        for i in range(5)
    ]
    assert max(fold) < 25.5 and abs(max(fold) - report["fold_deg"]) < 0.1


def test_a_stiff_chain_goes_with_its_bone():
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    lock(sway, bones, feel=Feel(1.0, 8.0, 1.0, 1.0))
    full = sway.grow(bones)
    base = clip(full, 3.0, Head="x25", UpperChest="z40")
    out, _ = sway.run(full, base, (60, 1))
    assert np.abs(tips(sway, out) - tips(sway, base[:, -6:]))[-1].max() < 1e-6


def test_hair_gives_way_to_an_arm():
    bones = humanoid(C, {})

    def deepest(avoid):
        sway = Sway(Frame(C))
        lock(sway, bones, across=22, back=-26, feel=W.FRONT_LOCK, gap=1.0, avoid=avoid)
        for a, b in (("UpperArm.L", "Forearm.L"), ("Forearm.L", "Hand.L")):
            sway.bar("arm", a, joint(bones, a), joint(bones, b), 7, 5)
        full = sway.grow(bones)
        base = clip(full, 2.0, UpperArm_L="x-32", Forearm_L="y110")
        out, report = sway.run(full, base, (60, 1))
        p, q, worst = heads(sway, out), tips(sway, out), 0.0
        for name, end in (("UpperArm.L", "Forearm.L"), ("Forearm.L", "Hand.L")):
            i = full.index(name)
            a, b = (
                np.einsum("tij,j->ti", base[:, i, :3, :3], full.rest[full.index(k)]) + base[:, i, :3, 3]
                for k in (name, end)
            )
            for s in np.linspace(0, 1, 5):
                x = p + s * (q - p) - a[:, None]
                d = (b - a)[:, None]
                t = np.clip((x * d).sum(-1, keepdims=True) / (d * d).sum(-1, keepdims=True), 0, 1)
                gap = np.linalg.norm(x - t * d, axis=-1) - C.px_to_m * (7 - 2 * t[..., 0])
                worst = max(worst, float(-gap.min()))
        return 1000 * worst, report

    without, _ = deepest(())
    within, report = deepest("arm")
    assert without > 20 and within < 6 and report["inside_mm"] < 6


@pytest.mark.parametrize("wide", [11, 17])
def test_an_arm_never_leaves_its_sleeve(wide):
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    sleeve(sway, bones, wide=wide)
    full = sway.grow(bones)
    base = clip(full, 1.5, UpperArm_L="y-85", Forearm_L="x-125")
    base = np.concatenate([base, base[::-1]])
    out, report = sway.run(full, base, (60, 1))
    arm = full.index("Forearm.L")
    a, b = full.rest[arm], full.rest[full.index("Hand.L")]
    e = (b - a) / np.linalg.norm(b - a)
    p = np.einsum("tji,tnj->tni", base[:, arm, :3, :3], tips(sway, out) - base[:, arm, None, :3, 3]) - a
    p = (p - (p @ e)[..., None] * e).reshape(len(p), 8, 3, 3)
    q = np.roll(p, -1, axis=1)
    rounds = np.abs(np.arctan2(np.cross(p, q) @ e, (p * q).sum(-1)).sum(axis=1)) / (2 * np.pi)
    assert np.allclose(rounds, 1)  # the ring goes once around the arm, at every height and in every frame
    t = np.clip(-(p * (q - p)).sum(-1) / ((q - p) ** 2).sum(-1), 0, 1)
    assert np.linalg.norm(p + t[..., None] * (q - p), axis=-1).min() > 0.6 * 0.45 * 9 * C.px_to_m
    assert report["bones"] == 24


def test_cloth_stays_together_over_a_kick_and_off_the_floor():
    bones = humanoid(C, {})
    whole = Sway(Frame(C))
    skirt(whole, bones)

    def kick(together):
        sway = Sway(Frame(C))
        skirt(sway, bones, together=together)
        full = sway.grow(bones)
        out, report = sway.run(full, clip(full, 2.0, root=(0, 0, -0.55), Thigh_L="x-70", Shin_L="x60"), (60, 1))
        q = tips(sway, out)
        return np.array([np.linalg.norm(q[:, a] - q[:, b], axis=-1) - far for a, b, far in whole.links]), q, report

    alone, _, _ = kick(False)
    sheet, q, report = kick(True)
    assert (alone.max(axis=1) > 0.02).mean() > 0.4 and (sheet.max(axis=1) > 0.02).mean() < 0.1
    assert abs(report["apart_mm"] - 1000 * sheet.max()) < 0.001
    assert abs(q[..., 2].min() - 0.012 * whole.scale(bones)) < 1e-9  # the hem lies on the floor
    assert abs(report["lowest_mm"] - 1000 * q[..., 2].min()) < 0.001


def poke(bones, base, rings):
    """How far the flesh of a leg reaches out between neighbours, in metres, and in how many rings no leg is inside.

    base: matrices of the body. rings: (frames, chains, links, 3), the tips of the skirt."""
    found = []
    for s, flesh in (("L", 9), ("R", 9)):  # as thick as a leg is at the knee, where the hem is
        i = bones.index(f"Thigh.{s}")
        ends = np.stack([bones.rest[bones.index(f"{bone}.{s}")] for bone in ("Thigh", "Shin")])
        a, b = (np.einsum("nij,j->ni", base[:, i, :3, :3], p) + base[:, i, :3, 3] for p in ends)
        d = b - a
        for level in (1, 2, 3):
            p = rings[:, :, level] - a[:, None]
            u = np.einsum("nki,ni->nk", p, d) / (d * d).sum(1)[:, None]
            p = p - u[..., None] * d[:, None]
            e = np.roll(p, -1, axis=1) - p
            t = np.clip(-(p * e).sum(-1) / (e * e).sum(-1), 0, 1)
            near = np.linalg.norm(p + t[..., None] * e, axis=-1)  # from the core of the leg to the edge
            there = (u > 0.05) & (u < 0.95)
            deep = flesh * C.px_to_m - near[there].min(initial=1.0)
            turn = np.arctan2(
                (np.cross(p, np.roll(p, -1, axis=1)) * d[:, None]).sum(-1) / np.linalg.norm(d, axis=1)[:, None],
                (p * np.roll(p, -1, axis=1)).sum(-1),
            ).sum(1)
            around = there.all(axis=1)
            found.append((deep, (np.abs(turn[around]) < np.pi).sum()))
    return np.array(found).max(axis=0)


@pytest.mark.parametrize("holds", [None, ("leg",), ()])
def test_a_leg_never_leaves_its_skirt(holds):
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    columns = skirt(sway, bones, holds=holds)
    full = sway.grow(bones)
    base = clip(full, 2.0, Thigh_L="x-55", Shin_L="x75", Thigh_R="x25")
    out, report = sway.run(full, base, (60, 1))
    deep, left = poke(full, base, tips(sway, out).reshape(len(out), len(columns), -1, 3))
    if holds == ():  # the chains only avoid the legs
        assert deep > 0.03
    else:
        assert deep < 1.5 * C.px_to_m and not left and report["apart_mm"] < 25


def test_thick_cloth_keeps_its_inner_side_off_a_leg_between_two_chains():
    bones, deep = humanoid(C, {}), {}
    for thick in (0.0, 4.0):
        sway = Sway(Frame(C))
        columns = skirt(sway, bones, together=False)
        sway.sheet(columns, ring=True, thick=thick)
        full = sway.grow(bones)
        base = clip(full, 1.0, Thigh_L="x-55", Shin_L="x75", Thigh_R="x25")
        out, _ = sway.run(full, base, (60, 1))
        deep[thick] = poke(full, base, tips(sway, out).reshape(len(out), len(columns), -1, 3))[0] / C.px_to_m
    assert deep[0.0] > -1 and deep[4.0] < -2.5  # pixels: the middle of the cloth, from the skin of the leg


def test_a_quick_knee_needs_finer_steps():
    bones = humanoid(C, {})

    def up(rate):
        sway = Sway(Frame(C), rate=rate)
        columns = skirt(sway, bones)
        full = sway.grow(bones)
        base = clip(full, 0.45, Thigh_L="x-80", Shin_L="x90")
        out, report = sway.run(full, base, (60, 1))
        return *poke(full, base, tips(sway, out).reshape(len(out), len(columns), -1, 3)), report["fold_deg"]

    deep, left, fold = up(240)
    assert up(120)[0] > 0.005 and deep < 0 and not left and fold < 90


def test_finer_steps_do_not_make_cloth_harder():
    bones = humanoid(C, {})

    def hem(**how):
        sway = Sway(Frame(C), **how)
        skirt(sway, bones, n=8)
        full = sway.grow(bones)
        out, _ = sway.run(full, clip(full, 1.8, (30, 1), Thigh_L="x-25"), (30, 1))
        return tips(sway, out)[-1]

    rest = hem()
    assert max(np.linalg.norm(hem(**how) - rest, axis=-1).max() for how in (dict(rate=240), dict(rounds=9))) < 0.001


def test_hair_lies_on_the_cloth():
    bones = humanoid(C, {})

    def deepest(layered):
        sway = Sway(Frame(C))
        hair = lock(sway, bones, back=40, length=190, links=8)
        panels = skirt(sway, bones)
        if layered:
            sway.hair_over_cloth([hair], panels)
        full = sway.grow(bones)
        out, _ = sway.run(full, clip(full, 2.5, Spine="x28"), (60, 1))
        p, q = heads(sway, out), tips(sway, out)
        cloth, deep = slice(8, None), 0.0
        middle = (p[:, cloth] + q[:, cloth]).mean(axis=1, keepdims=True) / 2
        for t in range(0, len(q), 5):  # how far a point of hair lies inside its nearest panel
            ring = (p[t, cloth] + q[t, cloth]) / 2
            for x in q[t, 4:8]:
                k = np.argsort(np.linalg.norm(ring - x, axis=1))[0]
                out_ = (ring[k] - middle[t, 0]) * [1, 1, 0]
                if abs(ring[k][2] - x[2]) < 0.05:
                    deep = max(deep, float(-(x - ring[k]) @ out_ / np.linalg.norm(out_)))
        return 1000 * deep

    without, within = deepest(False), deepest(True)
    assert without > 100 and within < without / 5


@pytest.mark.parametrize("fps", [(24, 1), (30, 1), (60000, 1001)])
def test_every_frame_rate_tells_the_same_story(fps):
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    lock(sway, bones)
    full = sway.grow(bones)

    def at(rate):
        out, report = sway.run(full, clip(full, 3.0, rate, Head="z60", Chest="x20"), rate)
        t = np.arange(len(out)) * rate[1] / rate[0]
        return t, tips(sway, out)[:, -1], report["ticks"]

    t, p, ticks = at(fps)
    t0, p0, _ = at((120, 1))
    there = np.stack([np.interp(t, t0, p0[:, k]) for k in range(3)], -1)
    assert ticks == round(120 * fps[1] / fps[0]) and np.linalg.norm(p - there, axis=1).max() < 0.012


def test_a_loop_closes_on_the_second_lap():
    bones = humanoid(C, {})

    def seam(laps):
        sway = Sway(Frame(C), laps=laps)
        lock(sway, bones)
        full = sway.grow(bones)
        t = np.arange(90) / 90 * 2 * np.pi
        turn = Rotation.from_rotvec(np.radians(25) * np.sin(t)[:, None] * [0, 0, 1]).as_matrix()
        base = frames(full, np.broadcast_to(full.rest[0], (90, 3)), {"UpperChest": turn}, local=True)
        q = tips(sway, sway.run(full, base, (60, 1))[0])[:, -1]
        step = np.linalg.norm(np.diff(q, axis=0), axis=1).max()
        return np.linalg.norm(q[0] - q[-1]) / step

    assert seam(1) > 3 and seam(3) < 1.3


def test_wind_blows_all_chains_the_same_way():
    bones = humanoid(C, {})
    sway = Sway(Frame(C), wind=(0.0, 1.5))
    lock(sway, bones)
    full = sway.grow(bones)
    out, _ = sway.run(full, clip(full, 2.0), (60, 1))
    move = (tips(sway, out) - [b["tail"] for b in sway.bones])[-1]
    assert (move[:, 1] > 0).all() and move[-1, 1] > 0.02 and np.abs(move[:, 0]).max() < 1e-9


def test_a_figure_that_goes_away_takes_its_chains_along():
    """As on the spot, only elsewhere. In still air the same way would pull the hair behind."""
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    lock(sway, bones)
    full = sway.grow(bones)
    base = clip(full, 2.0, Head="y30")
    way = np.linspace(0, 1, len(base))[:, None] * [0, -2.0, 0]
    gone = base.copy()
    gone[..., :3, 3] += way[:, None]
    here, there = (
        tips(sway, sway.run(full, b, (60, 1), (0.0, 0.35), w)[0]) for b, w in ((base, None), (gone, way))
    )
    assert np.allclose(there - way[:, None], here, atol=1e-9)
    behind = tips(sway, sway.run(full, gone, (60, 1), (0.0, 0.35))[0]) - way[:, None]
    assert behind[-1, -1, 1] > here[-1, -1, 1] + 0.03


def test_a_wall_keeps_the_fringe_off_the_face():
    bones = humanoid(C, {})

    def nearest(wall):
        sway = Sway(Frame(C))
        top = joint(bones, "Head") + (0, -30, -30)
        sway.chain("fringe", line(top, top + (0, -1, 24), 2), "Head", Feel(0.6, 3.0, 0.3), wall=wall)
        full = sway.grow(bones)
        base = clip(full, 0.6, Head="x-50")
        out, _ = sway.run(full, base, (60, 1))
        head = base[:, full.index("Head")]
        back = np.einsum("tji,tnj->tni", head[:, :3, :3], tips(sway, out) - head[:, None, :3, 3])[..., 1]
        return (back - [b["tail"][1] for b in sway.bones]).max()  # the face is behind the fringe, towards +Y

    assert nearest(None) > 0.005 and nearest(tuple(joint(bones, "Head")[:2])) < 0.0005


def test_relief_reads_the_outermost_points_and_lets_go_beside_them():
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 400), np.linspace(-1, 1, 400))
    ball = np.stack(
        [30 * np.sqrt(1 - v * v) * np.cos(u), 30 * np.sqrt(1 - v * v) * np.sin(u), 200 + 30 * v], -1
    ).reshape(-1, 3)
    across, rows = np.arange(-60.0, 61, 4), np.arange(170.0, 231, 4)
    depth = relief(ball, across, rows, back=True, beside=-10)
    assert 28 < depth[len(rows) // 2, len(across) // 2] < 30.1 and np.allclose(depth[:, [0, -1]], -10, atol=1)
    sway = Sway(Frame(C))
    shape = sway.relief(ball, across, rows, back=True, beside=-10)
    assert isinstance(shape, Relief)
    p = Frame(C).metres([[0, 40, 200], [0, 25, 200]])
    gap, way = shape.gap(p)
    assert np.allclose(gap / C.px_to_m, [10.5, -4.5], atol=1.2) and (way[:, 1] > 0.97).all()


def test_the_front_of_the_trunk_carries_hair():
    bones = humanoid(C, {})

    def deepest(avoid):
        sway = Sway(Frame(C))
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 300), np.linspace(90, 200, 200))
        trunk = np.stack([24 * np.cos(u), 15 * np.sin(u), v], -1).reshape(-1, 3)
        front = sway.relief(trunk, np.arange(-48.0, 49, 4), np.arange(92.0, 199, 4), beside=6)
        lock(sway, bones, across=9, back=-24, feel=W.FRONT_LOCK, gap=1.0, avoid=avoid)
        sway.face("front", front, [("UpperChest", None, 110), ("Chest", 110, None)])
        full = sway.grow(bones)
        base = clip(full, 2.0, Spine="x-30")
        out, _ = sway.run(full, base, (60, 1))
        i = full.index("Chest")
        p = np.einsum("tji,tnj->tni", base[:, i, :3, :3], tips(sway, out) - base[:, i, None, :3, 3])
        return 1000 * float(-front.gap(p[:, 2:].reshape(-1, 3))[0].min())

    assert deepest(()) > 15 and deepest("front") < 4


def test_a_field_knows_the_body_all_around_it():
    middle, half = np.array([5.0, -10.0, 220.0]), np.array([30.0, 40.0, 50.0])

    def egg(p):
        return (((p - middle) / half) ** 2).sum(-1) - 1

    frame = Frame(C)
    field = Field(frame, egg, (-60, -80, 140), (70, 60, 300), step=3.0)
    ways = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    skin = middle + ways * half
    for off, by in ((-8, 2), (0, 1.6), (12, 1.6)):  # half a step, and a little for what is smoothed away
        gap, way = field.gap(frame.metres(skin + off * ways))
        assert np.allclose(gap / C.px_to_m, off, atol=by)
        outward = frame.metres(skin + ways) - frame.metres(skin)
        assert (np.einsum("ij,ij->i", way, outward / np.linalg.norm(outward, axis=1, keepdims=True)) > 0.98).all()
    assert field.gap(frame.metres([[900.0, 0, 220]]))[0][0] > 0  # far away it is outside too
    with pytest.raises(ValueError, match="outside the room"):
        Field(frame, egg, (200, 200, 200), (260, 260, 260))


def test_a_lock_slides_around_the_head_and_not_into_it():
    """The head is narrow at the temple and wide at the cheek. A bar only knows how thick it is where the lock hangs."""
    bones = humanoid(C, {})
    head = joint(bones, "Head")

    def deepest(avoid):
        def solid(p):
            x, y, row = np.moveaxis(p - head, -1, 0)
            half = 20 + 8 * np.clip((row + 40) / 30, 0, 1)
            return np.where(np.abs(row + 20) < 45, (x / half) ** 2 + (y / 30) ** 2 - 1, 9.0)

        sway = Sway(Frame(C))
        nodes = line(head + (23, -8, -45), head + (31, -10, 15), 4)
        sway.chain("lock", nodes, "Head", W.LONG_HAIR, gap=1.0, avoid=avoid)
        field = Field(Frame(C), solid, head - (60, 60, 80), head + (60, 60, 60), step=2.0)
        sway.face("head", field, [("Head", None, None)])
        full = sway.grow(bones)
        base = clip(full, 2.0, Head="y-40")
        out, _ = sway.run(full, base, (60, 1))
        i = full.index("Head")
        p = np.einsum("tji,tnj->tni", base[:, i, :3, :3], tips(sway, out) - base[:, i, None, :3, 3])
        return 1000 * float(-field.gap(p.reshape(-1, 3))[0].min())

    free, kept = deepest(()), deepest("head")
    assert free > 10 and kept < 1.5, (free, kept)


def test_chains_become_bones_and_mistakes_are_named():
    bones = humanoid(C, {"helpers": "full"})
    sway = Sway(Frame(C))
    chain = lock(sway, bones)
    full = sway.grow(bones)
    assert list(chain) == full.sway["lock"] == [f"lock.{i:02}" for i in range(6)]
    assert [full.names[full.parent[full.index(b)]] for b in chain] == ["Head", *chain.bones[:-1]]
    assert full.record()["sway"] == full.sway and "sway" not in bones.record()
    assert (
        Rig.of(full).bends.keys() == Rig.of(bones).bends.keys()
        and Rig.of(full).twists.keys() == Rig.of(bones).twists.keys()
    )
    assert np.allclose(chain.rows, joint(bones, "Head")[2] - 6 + np.linspace(0, 110, 7))
    with pytest.raises(ValueError, match="new name"):
        lock(sway, bones)
    with pytest.raises(ValueError, match="stiff: 2 values for 6"):
        lock(sway, bones, "other", feel=Feel([1, 0], 2.0))
    with pytest.raises(ValueError, match="same spot"):
        sway.chain("flat", [(0, 0, 9), (0, 0, 9)], "Head", W.PENDANT)
    lock(sway, bones, "lost", follow="Tail")
    with pytest.raises(ValueError, match="no bone Tail"):
        sway.grow(bones)
    with pytest.raises(ValueError, match="no chain"):
        Sway(Frame(C)).run(bones, clip(bones, 0.1), (60, 1))
    assert np.allclose(fade(0.8, 0.1, 2)(np.array([0, 0.5, 1])), [0.8, 0.275, 0.1])


def test_quaternions_agree_with_matrices():
    spin = Rotation.random(50, random_state=3)
    other = Rotation.random(50, random_state=4)
    a, b = spin.as_quat(), other.as_quat()
    v = np.random.default_rng(5).normal(size=(50, 3))
    assert np.allclose(Q.matrix(Q.multiply(a, b)), (spin * other).as_matrix())
    assert np.allclose(Q.rotate(a, v), spin.apply(v)) and np.allclose(Q.rotate(Q.back(a), Q.rotate(a, v)), v)
    assert np.allclose(Q.matrix(Q.arc(v, v[::-1])) @ (v / np.linalg.norm(v, axis=1, keepdims=True))[..., None],
                       (v[::-1] / np.linalg.norm(v[::-1], axis=1, keepdims=True))[..., None])  # fmt: skip
    heading = Q.twist(Q.multiply(Q.about([0.0, 0, 1], 50.0), Q.about([1.0, 0, 0], 20.0)), np.array([0.0, 0, 1]))
    assert np.allclose(heading, Q.about([0.0, 0, 1], 50.0), atol=1e-9)
    assert np.allclose(Q.slerp(a, b, np.zeros(50)), a) and np.allclose(
        Q.matrix(Q.slerp(a, b, np.ones(50))), other.as_matrix()
    )


def test_viewer_rows_say_the_same_as_the_solver():
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node is required to compare the rows of the viewer")
    bones = humanoid(C, {})
    sway = Sway(Frame(C))
    lock(sway, bones)
    full = sway.grow(bones)
    base = clip(full, 0.4, Head="z70", Chest="x30")
    out, _ = sway.run(full, base, (60, 1))
    whole = base.copy()
    whole[:, -6:] = out
    data = sway_track(full, out)
    body = base[:, :-6].swapaxes(-1, -2).astype("<f4").ravel().tolist()
    code = (
        (ROOT / "sway.js").read_text("utf-8")
        + """
const d = JSON.parse(require("fs").readFileSync(0, "utf8"));
const read = (s, T) => { const b = Buffer.from(s, "base64"); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const track = carried(new Float32Array(d.body), d.stride, d.count, d.sway);
const full = solved(track, d.stride, d.count, d.sway, read(d.sway.turns, Int16Array), read(d.sway.places, Float32Array), read(d.sway.rest, Float32Array));
process.stdout.write(JSON.stringify([Array.from(track), Array.from(full)]));"""
    )
    message = json.dumps(dict(body=body, stride=len(full.names) * 16, count=len(base), sway=data))
    rows = json.loads(subprocess.check_output([node, "-e", code], input=message, encoding="utf-8", timeout=20))
    stiff, moving = (np.reshape(r, base.shape).swapaxes(-1, -2) for r in rows)
    assert np.abs(stiff - base).max() < 1e-6
    assert np.abs(moving - whole).max() < 6e-5
    assert np.abs(tips(sway, moving[:, -6:]) - tips(sway, out)).max() < 0.0001
