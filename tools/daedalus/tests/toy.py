"""A toy of five blocks for the tests of `blocks` and `sheets`: a ball for a head, a hat, a stain, legs and a cape."""

from pathlib import Path

from daedalus.contract import write

RECIPE = '''"""A toy."""
import numpy as np

from daedalus.craft import trims, weights
from daedalus.craft.pieces import Frame
from daedalus.craft.proxy import hung
from daedalus.craft.sway import RIBBON

AXES = np.array([(1.0, 0, 0), (0, 0, 1.0), (0, 1.0, 0)])
TONE = {"skin": (250, 214, 190), "felt": (70, 90, 160)}
LEG = 11


def dyed(name, size=8):
    """Two blocks paint with it."""
    return np.full((size, size, 3), TONE[name])


def ball(ctx):
    ctx.picture("skin", dyed("skin"))
    size = ctx.section("ball").start
    yield Frame(ctx.coords).part(trims.ball((0, 0, 50), AXES, (size, 34, 30), 24, 15), "ball", "skin")


def hat(ctx, wide):
    rim = trims.ball((0, -6, 26), AXES, (wide, 6, 34), 24, 9)
    ctx.give(brim=rim.points)
    ctx.picture("felt", dyed("felt"))
    yield Frame(ctx.coords).part(rim, "hat", "felt")


def stain(ctx, brim):
    """A picture without any part."""
    tone = np.array(ctx.spec["tone"]) * np.clip(np.ptp(brim[:, 0]) / 100, 0, 1)
    ctx.picture("cheek", np.broadcast_to(tone, (4, 4, 3)))


def legs(ctx, rig):
    at = {n: p / ctx.coords.px_to_m * (1, 1, -1) + (0, 0, ctx.coords.floor_row) for n, p in rig.at.items()}
    trunk = trims.ball((0, 0, 140), AXES, (26, 62, 18), 24, 15)
    share = weights.Table.one(len(trunk.points), "Hips")
    yield Frame(ctx.coords).part(trunk, "trunk", "cloth", shares=share)
    for s in "LR":
        hip, knee, ankle = (at[f"{b}.{s}"] for b in ("Thigh", "Shin", "Foot"))
        path = np.concatenate([np.linspace(hip, knee, 12), np.linspace(knee, ankle, 12)[1:]])
        leg = trims.tube(path, LEG, 12)
        low = np.clip((leg.points[:, 2] - knee[2]) / 8 + 0.5, 0, 1)
        yield Frame(ctx.coords).part(leg, f"leg.{s}", "cloth", shares=rig.shares(
            Frame(ctx.coords).metres(leg.points), {f"Thigh.{s}": np.ones(len(low)), f"Shin.{s}": low}))


def cape(ctx, shell):
    piece = shell.rough()[0]
    yield Frame(ctx.coords).part(piece, "cape", "cape", shares=shell.shares(piece.points))


def assemble(ctx):
    rig = weights.Rig.of(ctx.skeleton)
    x, row = np.meshgrid(np.linspace(-24, 24, 9), np.linspace(96, 200, 14))
    back = np.stack([x, 24 + 0 * x, row], axis=-1)
    shell, _ = hung(ctx.sway(Frame(ctx.coords), rate=60), "cape", back, "Chest", RIBBON, 3, 3, ring=False)
    under = ctx.block("hat", hat, ctx.spec["wide"])
    yield from ctx.block("ball", ball)
    ctx.block("stain", stain, under["brim"])
    yield from under
    yield from ctx.block("legs", legs, rig)
    yield from ctx.block("cape", cape, shell)
'''
VIEW = {"size": [120, 180], "origin": [60, 4], "scale": 0.5}
SPEC: dict = dict(
    schema_version="daedalus-spec/0.1",
    coords=dict(px_to_m=0.005, floor_row=346),
    recipe="toy.py",
    wide=44,
    tone=[240, 120, 100],
    sections=dict(ball=[[30, 1, 1, -1], [60, 1, 1, -1]]),
    materials=dict(
        skin=dict(kind="skin", group="face", picture="skin", width_mm=2),
        felt=dict(group="hair", picture="felt", width_mm=2, ink="#101020"),
        cheek=dict(group="face", picture="cheek"),
        cloth=dict(group="legs", color="#405a50", width_mm=2),
        cape=dict(group="body", color="#b04048", width_mm=0),
    ),
    look=dict(face_blockers=["hat"]),
    rig=dict(bindings=dict(ball="Head", hat="Head")),
    pose="tour",
    views=dict(front=VIEW, oblique=VIEW),
)


def toy(folder, *edits, **changes):
    """Write the toy, with [(text, other text)] put into its recipe and other values into its spec."""
    text = RECIPE
    for a, b in edits:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "toy.py").write_text(text, encoding="utf-8")
    write(Path(folder) / "spec.json", SPEC | changes)
    return Path(folder) / "spec.json"
