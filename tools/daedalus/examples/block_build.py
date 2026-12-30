"""A doll in seven blocks that walks: head, fringe, long hair, limbs, coat, skirt, flower. Every table was made up for it.

    daedalus build examples/block_spec.json OUT --ledger LEDGER
    daedalus look examples/block_spec.json OUT --ledger LEDGER --poses rest tour

With "stage": "rough" in the spec, long hair, sleeves and skirt are bare shells, and chains, bars and shares are settled
with them in every posture. With "stage": "fine" the details lie inside of the same shells, and nothing is tuned again.
The head is drawn five times larger than on the body sheet. Points are (across, back, row): the front has negative depths.
"""

import numpy as np

from daedalus.craft import cloth as C
from daedalus.craft import eyes, forms, pen, tint, trims, weights
from daedalus.craft import sway as W
from daedalus.craft.curves import curve, directions, smoothstep, unit
from daedalus.craft.hairpaint import Dark
from daedalus.craft.locks import FrontLock, Lock, covers, dress, settle
from daedalus.craft.pieces import Frame, Piece, grid_normals, quad_uv, quads
from daedalus.craft.proxy import hung
from daedalus.craft.shell import Curtain, Outline, Shell
from daedalus.craft.tresses import Envelope, Fringe, cap, crescent, passes, sides

K = 5.0  # drawing pixels per sheet pixel, for everything on the head
CHINA, BLUSH, LIP = (255, 225, 193), (246, 150, 128), (176, 62, 58)
TEAL, PALE, GOLD, CREAM = (24, 112, 126), (66, 158, 164), (255, 196, 92), (255, 244, 220)
PLAIN = dict(
    face=CHINA, eye=(70, 40, 40), fringe=(136, 50, 38), mane=(136, 50, 38), coat=TEAL, skirt=PALE, petal=CREAM
)
SIDES = {"L": 1, "R": -1}
AXES = np.array([(1.0, 0, 0), (0, 0, 1.0), (0, 1.0, 0)])

# fmt: off
# Eyes: (away from the middle, row), from the inner to the outer corner
UNDER = [(36, 270), (46, 253), (62, 243), (80, 242), (96, 250), (108, 264)]
OVER = [(34, 268), (44, 246), (61, 234), (81, 232), (99, 240), (114, 258)]
WHITE = [(38, 270), (48, 252), (64, 244), (82, 244), (97, 254), (104, 272), (99, 294), (84, 306), (66, 306), (48, 296)]
EYE_BOX = (30, 226, 118, 314)
BROW = [(42, 205), (66, 195), (92, 196), (110, 206)], (2, 5.4, 4.2, 0.4)

# Head and hair together: row, half width, front, back, front power, back power
HAIR = [
    (16, 6, -4, 16, 2, 2), (34, 78, -70, 88, 2, 2), (70, 136, -126, 146, 2, 2), (120, 176, -166, 184, 2, 2),
    (180, 199, -188, 206, 2, 2), (250, 207, -196, 214, 2, 2), (330, 205, -194, 210, 2, 2),
    (410, 194, -182, 200, 2, 2), (480, 176, -160, 182, 2, 2),
]
TIPS = [  # of the fringe: across, row, lift, and how near to the face
    (-180, 432, 2, 0.0), (-146, 296, 4, 0.45), (-104, 280, 6, 0.45), (-62, 262, 3.5, 0.45), (-20, 250, 5.5, 0.45),
    (24, 238, 7, 0.45), (72, 256, 3, 0.45), (120, 274, 5, 0.45), (156, 300, 4, 0.2), (182, 430, 2, 0.0),
]
HAIRLINE = [0, 40, 62, 80, 110, 180], [112, 120, 236, 380, 448, 460]  # angle from the face, row
FLOWER = (176, -112, 150)
PETAL = [(0, 0.16), (0.25, 0.62), (0.6, 1.0), (0.86, 0.72), (1, 0.05)]  # share of the length, of the width
RED = Dark(
    rows=((20, (62, 18, 16), (112, 36, 30), (164, 66, 48), (206, 104, 74)),
          (240, (70, 20, 18), (124, 42, 33), (178, 76, 54), (220, 120, 84)),
          (480, (78, 24, 20), (136, 50, 38), (192, 88, 62), (232, 138, 98)),
          (980, (92, 30, 24), (156, 62, 44), (212, 106, 74), (244, 160, 116))),
    sheen=((206, 104, 76), (240, 158, 116), (255, 214, 176)), rim=(236, 150, 112),
)

# From here on the body sheet. Bodice: half width, front, back, widest, both powers, rows in front, beside and behind
BODICE = [
    (9, -9, 9, 0, 2, 2, 94, 92, 91), (17, -13, 12, 0, 2, 2, 99, 97, 96), (28, -18, 16, 0, 2.2, 2.2, 109, 106, 106),
    (30, -21, 18, 0, 2.2, 2.2, 122, 122, 122), (25, -19, 17, 0, 2, 2, 142, 142, 142),
    (22, -17, 17, 0, 2, 2, 160, 160, 160), (27, -20, 21, 0, 2, 2, 176, 176, 176),
]
TRUNK = {"Spine": (182, 164), "Chest": (144, 124), "UpperChest": (118, 106), "Neck": (101, 95)}  # share 0, share 1
LEG, ARM = [13.5, 12, 10, 9.4, 8.6, 6.6, 6], [8.6, 7.6, 6.8, 6.4, 5.8, 5]  # radii from the root to the end

# The shells. Their thickness holds every detail that is laid in them later
SKIRT = [(156, 23, 19), (170, 30, 26), (190, 39, 35), (215, 48, 44), (242, 56, 52), (268, 62, 58)]  # row, across, back
BELL = [(-0.10, 10.5), (0.25, 11.5), (0.6, 14.5), (1.0, 19), (1.18, 21.5)]  # way from elbow to wrist, radius
MANE = [  # row, half width, depth beside, depth behind
    (5, 14, 2, 17), (12, 26, 2, 28), (24, 36, 2, 38), (40, 41, 2, 43), (60, 41, 3, 43), (80, 38, 6, 41),
    (98, 35, 11, 37), (120, 35, 15, 35), (150, 37, 17, 36), (180, 39, 18, 39), (205, 40, 19, 42),
]
BARS = [("Chest", 114, 13, 19), ("Chest", 133, 11, 19), ("Spine", 156, 8, 18), ("Hips", 180, 10, 22)]
THICK = dict(skirt=dict(inner=3.5, outer=4.5), bell=dict(inner=3, outer=2.5), mane=dict(inner=4, outer=5))
# fmt: on


def joints(ctx, rig):
    """Where the joints lie on the body sheet."""
    px, floor = ctx.coords.px_to_m, ctx.coords.floor_row
    return {name: p / px * (1, 1, -1) + (0, 0, floor) for name, p in rig.at.items()}


# ---- What moves: chains, bars and shares, on shells without any detail


def shells(ctx, rig):
    body, sway = Body(ctx, rig), ctx.sway(Frame(ctx.coords), rate=240)
    at = body.at
    for bone, row, half, radius in BARS:
        sway.bar("trunk", bone, (-half, 0, row), (half, 0, row), radius)
    for s in SIDES:
        hip, knee, ankle, elbow, wrist = (at[f"{b}.{s}"] for b in ("Thigh", "Shin", "Foot", "Forearm", "Hand"))
        sway.bar("leg", f"Thigh.{s}", hip, knee, LEG[0] + 4, LEG[3] + 4)
        sway.bar("leg", f"Shin.{s}", knee, ankle, LEG[3] + 4, LEG[6] + 4)
        sway.bar(f"arm.{s}", f"Forearm.{s}", elbow, wrist, ARM[3] + 1, ARM[-1] + 1)

    y = curve([row[:1] for row in MANE], 52)
    mane = Curtain(MANE).point(np.linspace(76, 284, 37)[None], y)[0]
    top = int(np.searchsorted(y[:, 0], 68))
    long = dict(hang="UpperChest", avoid=("trunk",), stretch=1.3, even=0.1, top=top, ring=False)
    out = {}
    out["mane"], hair = hung(sway, "mane", mane, "Head", W.LONG_HAIR, 7, 6, **THICK["mane"], **long)

    a = 2 * np.pi * np.arange(96) / 96
    row, across, back = curve(SKIRT, 34).T[..., None]
    skirt = np.stack(np.broadcast_arrays(across * np.sin(a), -back * np.cos(a), row), axis=-1)
    out["skirt"], cloth = hung(sway, "skirt", skirt, "Hips", W.SKIRT, 12, 5, **THICK["skirt"], avoid=("leg",))
    sway.hair_over_cloth(hair, cloth)
    for s in SIDES:
        elbow, wrist = at[f"Forearm.{s}"], at[f"Hand.{s}"]
        u = unit(np.cross(wrist - elbow, (0, 1.0, 0)))
        v = unit(np.cross(wrist - elbow, u))
        way, radius = curve(BELL, 22).T[..., None, None]
        a = np.radians(np.arange(0, 360, 5.625))[:, None]
        bell = elbow + way * (wrist - elbow) + radius * (np.cos(a) * u + np.sin(a) * v)
        bend = body.limb(bell.reshape(-1, 3), body.arm(s))  # around the elbow a sleeve bends as the arm does
        more = dict(hang=f"Forearm.{s}", avoid=(f"arm.{s}",), top=5, body=bend)
        out[f"bell.{s}"], _ = hung(sway, f"bell.{s}", bell, f"Forearm.{s}", W.SLEEVE, 8, 3, **THICK["bell"], **more)
    return out


def bare(ctx, name, shell, material):
    """A shell as it is, in the first builds."""
    piece, shares = shell.rough()
    return Frame(ctx.coords).part(piece, name, material, shares=shares)


def plain(ctx, name):
    ctx.picture(name, np.full((8, 8, 3), PLAIN[name]))


# ---- The head


def bald(ctx):
    """The skin as a ring grid, and its front depth for everything that is laid on it."""
    face = ctx.section("face")
    row = 50.5 - 40.45 * np.cos(np.pi * np.linspace(0, 1, 72))[:, None]
    x, forward = face.ring(row, np.radians(np.linspace(-180, 180, 97)[:-1])[None])
    grid = np.stack(np.broadcast_arrays(x, -forward, row), axis=-1) * K
    grid[[0, -1]] = grid[[0, -1]].mean(axis=1, keepdims=True)
    return grid, lambda across, y: -K * face.surface(np.asarray(across) / K, np.asarray(y) / K)


def head(ctx, rough):
    sheet, (grid, depth) = Frame(ctx.coords, scale=1 / K), bald(ctx)
    size = grid.shape[:2]
    skull = Piece(grid.reshape(-1, 3), quads(*size, ring=True), quad_uv(*size, ring=True))
    yield sheet.part(skull, "head", "china")
    if rough:
        for name in ("face", "eye"):
            plain(ctx, name)
        return
    for side, s in SIDES.items():
        eye = eyes.Eye(depth, s, under=UNDER, over=OVER, opening=WHITE, scale=0.9)
        if s > 0:
            ctx.picture("eye", iris(eye))
        white = eye.plate([(60, 276), (86, 276)])
        white.uv = eyes.on_box(white.points, white.faces, EYE_BOX)
        yield sheet.part(white, "eye." + side, "eye")
        yield sheet.part(eye.lashes(), "lash." + side, "ink")
        yield sheet.part(eyes.ribbon(depth, s, *BROW, rise=0.8), "brow." + side, "brow")


def iris(eye):
    f = pen.Field.over(EYE_BOX, 8, (252, 250, 250))
    below = eye.below(f)
    f.mix(1 - smoothstep(3, 14, below), (206, 190, 206))
    ring = eyes.Iris(f, (73, 276), (25, 31))
    ring.rows([(246, (44, 22, 34)), (262, (92, 38, 44)), (278, (164, 74, 58)), (306, (250, 190, 120))], 73)
    ring.pupil((73, 274), (9, 12), (34, 14, 24))
    ring.ring((44, 18, 26), [(250, 1.0), (306, 0.5)], width=(1.2, 2.6))
    ring.shade(0.8, below, (3, 11), (0.56, 0.46, 0.56))
    ring.light((63, 262), (6.5, 7.5), (255, 255, 255))
    ring.put(8)
    return f.c


def face(ctx, hair):
    """The skin's picture. Under the fringe it takes a warm tone, so it needs the locks: only this picture does."""
    grid, _ = bald(ctx)
    skin = pen.Field.on(grid, 12, CHINA)
    front = smoothstep(20, -60, skin.back)
    skin.mix(0.62 * front * skin.spot((112, 330), (32, 17), both=True), BLUSH)
    skin.mix(
        front * skin.line([(-17, 371), (-8, 376), (0, 374.5), (8, 376), (17, 371)], [0.5, 1.5, 1.2, 1.5, 0.5]), LIP
    )
    ways, on_front = directions(32, (0, -0.93, -0.30), 66), grid[..., 1] < 60
    warm = tint.warmth(grid, grid_normals(grid, ring=True), hair, inside=on_front, folds=0.1, ways=ways)
    ctx.picture("face", tint.stain(skin.c, tint.spread(warm, skin.c.shape[:2]), (0.86, 0.62, 0.62)))


# ---- Hair


def front_hair(ctx, rough):
    """Ten locks over a cap. Neighbours share the line between them, and each one is widened a little over the next."""
    _, depth = bald(ctx)
    shell, sheet = Shell.from_outline((0.0, 6.0, 240.0), Outline(HAIR), low=-60), Frame(ctx.coords, scale=1 / K)
    under = cap(shell, 20.0, lambda a: np.interp(a, *HAIRLINE), inset=9.0)
    if rough:
        plain(ctx, "fringe")
        yield sheet.part(under, "hair.front", "fringe")
        return
    skin = Envelope(depth, (-190, 120, 190, 440), (-165, 130, 165, 430))
    fringe = Fringe(shell, lambda y: np.interp(y, *np.array(HAIR)[:, :2].T), (190, 262), face=skin)
    n, locks = len(TIPS), []
    lines = [
        ((r, 27), (0.52 * m, 66), (0.86 * m, 116), (m, 168))
        for r, m in zip(np.linspace(-26, 30, n + 1), np.linspace(-192, 192, n + 1), strict=True)
    ]
    for i, (x, y, lift, near) in enumerate(TIPS):
        edges = []
        for line, over in ((lines[i], -5), (lines[i + 1], 5)):
            m = line[-1][0]
            way = [(p + over * k, q) for k, (p, q) in zip((0, 0.6, 1, 1), line, strict=True)]
            end = [(m + (x - m) * k + over * (1 - k), 168 + (y - 168) * v) for k, v in ((0.3, 0.45), (0.68, 0.8))]
            edges.append(fringe.edge([*way, *end, (x, y)], 90))
        (a, free), (b, _) = edges
        a, b = crescent(a, b, 0.86, 1.2)
        more = dict(
            paint=RED, density=4, group="front", lift=lift, seed=11 + i, sheen=[(passes(a, b, 132), 26, 0.9)]
        )
        locks.append(FrontLock(f"lock{i}", a, b, fringe.toward(near, 10.0), free=free, **more))
    picture, groups = dress(settle(locks, shell), width=2048, fill=(112, 36, 30), lining=(70, 22, 20))
    ctx.picture("fringe", picture)
    ctx.give(covers=covers(locks, 4))
    yield sheet.part(groups["front"], "hair.front", "fringe")
    yield sheet.part(under, "under", "under")


def back_hair(ctx, shell, rough):
    """Two layers of locks, drawn in the places of their shell: v down the rows, u from lane to lane, h outwards."""
    if rough:
        plain(ctx, "mane")
        yield bare(ctx, "hair.back", shell, "mane")
        return
    rows, columns, _ = shell.grid.shape
    ground, locks = Shell.from_outline((0.0, 6.0, 240.0), Outline(HAIR), low=-60), []
    for layer, (count, h, tip) in enumerate(((9, -1.4, 0.97), (8, 1.6, 0.93))):
        for i in range(count):
            u = np.interp(i, [0, count - 1], [0.9, count - 0.9]) / count * (columns - 1)
            v = np.linspace(0, (rows - 1) * (tip - 0.07 * (i * 7 % 3)), 90)
            line = shell.at(v, u, h)
            wide = np.linalg.norm(shell.at(v, u + 0.5) - shell.at(v, u - 0.5), axis=1) * (columns - 1) / count
            wide = 1.3 * wide * np.interp(v / v[-1], [0, 0.55, 1], [1, 0.95, 0.7])
            a, b, out = sides(K * line, K * wide, shell.out(v, u))
            a, b = crescent(a, b, 0.80, 1.3, lean=0.3 * (-1) ** i)
            more = dict(
                paint=RED, density=3, group="back", seed=40 + 20 * layer + i, sheen=[(passes(a, b, 150), 34, 0.9)]
            )
            locks.append(Lock(f"back{layer}.{i}", a, b, snap=0.0, normal=out, fade=50, **more))
    picture, groups = dress(settle(locks, ground), width=2048, fill=(112, 36, 30), lining=(70, 22, 20))
    ctx.picture("mane", picture)
    piece = groups["back"]
    yield Frame(ctx.coords, scale=1 / K).part(piece, "hair.back", "mane", shares=shell.shares(piece.points / K))


# ---- The body


class Body:
    """Shares of everything that is not on chains."""

    def __init__(self, ctx, rig):
        self.sheet, self.rig, self.at = Frame(ctx.coords), rig, joints(ctx, rig)

    def trunk(self, points):
        values = weights.by_row(TRUNK, points[:, 2])
        for s, k in SIDES.items():
            values[f"Clavicle.{s}"] = smoothstep(12, 30, k * points[:, 0]) * smoothstep(130, 112, points[:, 2])
        return self.rig.shares(self.sheet.metres(points), values)

    def limb(self, points, names, soft=9.0):
        """names are the joints of a limb, from the one before it to the end of its last bone."""
        before = ("Spine", "Chest", "UpperChest", names[0]) if names[0] != "Hips" else ()
        values = {j: np.ones(len(points)) for j in before}
        for last, joint, after in zip(names, names[1:], names[2:], strict=False):
            ahead = unit(self.at[after] - self.at[last])
            values[joint] = smoothstep(-soft, soft, (points - self.at[joint]) @ ahead)
        return self.rig.shares(self.sheet.metres(points), values)

    def arm(self, s):
        return [f"{bone}.{s}" for bone in ("Clavicle", "UpperArm", "Forearm", "Hand", "Middle1")]


def limbs(ctx, rig):
    body = Body(ctx, rig)
    part, at = body.sheet.part, body.at
    neck = trims.tube([(0, 0, 80), (0, 0, 100)], 7.5, 16)
    yield part(neck, "neck", "skin", shares=body.trunk(neck.points))
    seat = trims.ball((0, 1, 178), AXES, (22, 17, 18), 32, 21)
    yield part(seat, "shorts", "navy", shares=weights.Table.one(len(seat.points), "Hips"))
    for s in SIDES:
        names = body.arm(s)
        path = curve([at[n] for n in names[1:4]], 40)
        arm = trims.tube(path, np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, 6), ARM), 16, tip=0.5)
        yield part(arm, f"arm.{s}", "skin", shares=body.limb(arm.points, names))
        hand = trims.ball(at[names[-1]], AXES, (5.4, 9.5, 6), 18, 13)
        yield part(hand, f"hand.{s}", "skin", shares=body.limb(hand.points, names))
        names = ["Hips", *(f"{bone}.{s}" for bone in ("Thigh", "Shin", "Foot", "Toe"))]
        bend = [at[n] for n in names[1:4]]
        path = curve([*bend, bend[-1] + (0, 0, 9)], 60)  # on into the shoe
        leg = trims.tube(path, np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, 7), LEG), 20)
        yield part(leg, f"leg.{s}", "navy", shares=body.limb(leg.points, names))
        toe = at[names[-1]]
        shoe = trims.ball((toe[0], toe[1] + 11, 337), AXES, (9.5, 10, 27), 30, 19, power=2.6)
        shoe.points[:, 2] = np.minimum(shoe.points[:, 2], ctx.coords.floor_row)  # a flat sole
        values = {joint: np.ones(len(shoe.points)) for joint in names[1:4]}
        values[names[-1]] = smoothstep(8, -8, shoe.points[:, 1] - toe[1])
        yield part(shoe, f"shoe.{s}", "shoe", shares=rig.shares(body.sheet.metres(shoe.points), values))


# ---- Clothes


def woven(ground, motif, seed, bands=(), creases=None):
    """Scattered flowers, a soft dark side, dark creases, and gold bands that are measured from the lower edge."""

    def paint(t):
        s, d = C.lengths(t)
        inside, share, _, _ = C.florets(*C.crumple(s, d, seed), 17, 4.6, seed, share=0.8)
        c = np.empty((*s.shape, 3), np.float32)
        c[:] = ground
        c = pen.blend(c, motif, 0.75 * pen.cover(inside))
        c = pen.blend(c, GOLD, 0.8 * pen.cover(0.22 - share, 0.06)) * C.form(t, (0.62, 0.68, 0.82))
        for a, b in bands:
            c = pen.blend(c, GOLD, pen.cover(np.minimum(d[-1:] - d - a, b - d[-1:] + d)))
        if creases is not None:
            near = np.abs((t["u"][..., None] * 360 - creases + 180) % 360 - 180).min(axis=-1)
            shade = np.exp(-((near / 2.4) ** 2)) * np.clip(0.25 + t["v"], 0, 1)
            c = pen.blend(c, c * np.array([0.45, 0.52, 0.70]), 0.9 * shade)
        return c

    return paint


def lace(t):
    c = np.empty((*t["s"].shape, 3), np.float32)
    c[:] = CREAM
    return C.lace_edge(c, t, 9, 4.2, (240, 222, 196), (190, 150, 120), GOLD, (200, 160, 130), (120, 92, 92))


def sewn(ctx, cloth, name, lining, shares):
    """Every piece of a `Cloth` with its lining, and the shares of its points."""
    picture, outside, inside = cloth.finish()
    ctx.picture(name, picture)
    for key, piece in outside.items():
        yield Frame(ctx.coords).part(piece, key, name, shares=shares(key, piece.points))
        yield Frame(ctx.coords).part(inside[key], key + ".in", lining, shares=shares(key, inside[key].points))


def coat(ctx, rig, bells, rough):
    """A bodice, and two sleeves on every arm: a wide one of cloth and one of lace below it."""
    body, cloth = Body(ctx, rig), C.Cloth(width=2048, density=6, fill=TEAL)
    more = dict(ring=True, lining=True)
    cloth.add("bodice", forms.Rings(BODICE).grid(96, 48)[2], woven(TEAL, PALE, 3), rims=("top",), **more)
    for s in SIDES:
        if rough:
            yield bare(ctx, f"sleeve.{s}", bells[s], "plain")
            continue
        shell = bells[s]
        rows, around, _ = shell.grid.shape
        v, u = np.linspace(0, rows - 1, 48)[:, None], np.linspace(0, around, 97)[:-1][None]
        fold = np.sin(9 * 2 * np.pi * u / around) * smoothstep(0.3, 1, v / rows)
        wide = shell.at(v, u, 1.2 + 1.1 * fold)
        cloth.add(
            f"sleeve.{s}", wide, woven(TEAL, PALE, 21, [(0, 1.0), (3.6, 7.6)]), thick=0.8, rims=("bottom",), **more
        )
        w = rows - 1 - 5 * (1 - np.linspace(0, 1, 14)[:, None])
        under = shell.at(w, u, -1.6 + 0.8 * np.sin(13 * 2 * np.pi * u / around) * (w / rows))
        cloth.add(f"lace.{s}", under, lace, thick=0.5, rims=("bottom",), **more)

    def shares(key, points):
        return body.trunk(points) if key == "bodice" else bells[key[-1]].shares(points)

    yield from sewn(ctx, cloth, "coat", "lining", shares)
    for s in SIDES:
        names = body.arm(s)
        puff = trims.ball(body.at[names[1]] * (1.02, 1, 1.03), AXES, (13, 12.5, 13.5), 28, 17)
        yield body.sheet.part(puff, f"puff.{s}", "plain", shares=body.limb(puff.points, names))


def skirt(ctx, rig, shell, rough):
    """Twenty-four pleats over a petticoat, both within the thickness of the shell, and a belt around the waist."""
    body, a = Body(ctx, rig), np.radians(np.arange(0, 360, 6.0))
    belt = trims.tube(np.stack([25 * np.sin(a), -20.5 * np.cos(a), 0 * a + 159], 1), 2.8, 8, closed=True)
    yield body.sheet.part(belt, "belt", "cream", shares=body.trunk(belt.points))
    if rough:
        plain(ctx, "skirt")
        yield bare(ctx, "skirt", shell, "skirt")
        return
    rows, around, _ = shell.grid.shape
    angle, valley, place, _ = forms.pleats(np.arange(0, 360, 15.0), half=1.6)
    v, u = np.linspace(0, rows - 1, 44)[:, None], np.sort(angle % 360)[None] / 360 * around
    order = np.argsort(angle % 360)
    lift = 1.6 + forms.pleat_lift(valley[order], place[order], 0.55 * (v / rows) ** 0.8, deep=5.2, crown=2.6)
    creases = np.unique(np.round(angle[(valley > 0) & (place == 0)] % 360))
    cloth = C.Cloth(width=2048, density=6, fill=PALE)
    more = dict(ring=True, lining=True, rims=("bottom",))
    cloth.add("skirt", shell.at(v, u, lift), woven(PALE, CREAM, 8, [(4.0, 8.0), (9.4, 10.4)], creases), **more)
    w, r = np.linspace(0.62 * rows, rows - 1, 20)[:, None], np.linspace(0, around, 145)[:-1][None]
    wave = 0.7 * np.sin(36 * 2 * np.pi * r / around) * (w / rows) ** 3
    cloth.add("petticoat", shell.at(w, r, -2.3 + wave), lace, thick=0.5, **more)
    yield from sewn(ctx, cloth, "skirt", "lining", lambda key, points: shell.shares(points))


# ---- An ornament


def flower(ctx):
    small, sheet = trims.Trims(), Frame(ctx.coords, scale=1 / K)
    cream = [(0, (232, 150, 60)), (0.35, (255, 226, 170)), (1, (255, 250, 236))]
    more = dict(fold=(0.86, 0.80, 0.78), vein=(226, 160, 110), rim=(255, 255, 250), density=3)
    small.tile("petal", trims.petal_tile(74, 62, PETAL, 4, stops=cream, **more))
    for layer, (long, wide, rise) in enumerate(((74, 62, 0.30), (48, 42, 0.62))):
        petal = trims.petal(long, wide, PETAL, rise=rise, droop=0.16, cup=0.18, thick=3.0, lean=0.10, foot=5.0)
        for i in range(5):
            piece = trims.place(petal, np.array(FLOWER, float), 58.0, 14.0, 72 * i + 36 * layer, 3.0 + 5 * layer)
            small.add("flower", piece, "petal")
    picture, named = small.finish(width=512)
    ctx.picture("petal", picture)
    yield sheet.part(named["flower"], "flower", "petal")


def assemble(ctx):
    rough = ctx.spec["stage"] == "rough"
    rig = weights.Rig.of(ctx.skeleton)  # before any chain: limbs do not ask how many of them there are
    shell = shells(ctx, rig)
    yield from ctx.block("head", head, rough)
    fringe = ctx.block("hair.front", front_hair, rough)
    yield from fringe
    if rough:
        plain(ctx, "petal")
    else:
        ctx.block("face.paint", face, fringe["covers"])
        yield from ctx.block("flower", flower)
    yield from ctx.block("hair.back", back_hair, shell["mane"], rough)
    yield from ctx.block("limbs", limbs, rig)
    yield from ctx.block("coat", coat, rig, {s: shell[f"bell.{s}"] for s in SIDES}, rough)
    yield from ctx.block("skirt", skirt, rig, shell["skirt"], rough)
