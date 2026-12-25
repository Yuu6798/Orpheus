"""The synthetic doll of build.py again, dressed with daedalus.craft. Every table was made up for this doll.

    daedalus build examples/craft_spec.json OUT

The order below is the order of work: the bald head, eyes, hair on a shell, clothes, trims, hands, shares. The head
is drawn five times larger than on the body sheet, because locks and lashes are read on an enlargement.
Points of craft are (across, back, row): the front of the body has negative depths.
"""

import numpy as np

from daedalus.craft import cloth as C
from daedalus.craft import curves as V
from daedalus.craft import eyes, forms, pen, tint, trims, weights
from daedalus.craft.hairpaint import Dark
from daedalus.craft.locks import FrontLock, Lock, covers, dress, settle
from daedalus.craft.pieces import Frame, Piece, grid_normals, join, quad_uv, quads
from daedalus.craft.shell import Outline, Shell
from daedalus.craft.tresses import Envelope, Fringe, cap, climb, crescent, flow, parting, passes, sides, strand
from daedalus.geometry.loft import loft
from daedalus.geometry.sdf import surface_nets
from daedalus.tables import Sections

K = 5.0  # drawing pixels per sheet pixel, for everything on the head
DENSITY = 6  # picture pixels per sheet pixel, for clothes

CHINA, BLUSH, LIP = (255, 225, 193), (246, 150, 128), (176, 62, 58)
TEAL, PALE, GOLD, CREAM = (24, 112, 126), (66, 158, 164), (255, 196, 92), (255, 244, 220)
FOLD = (0.52, 0.60, 0.76)  # what a fold does to a colour

# fmt: off
# Eyes: (away from the middle, row), from the inner to the outer corner
UNDER = [(36, 270), (46, 253), (62, 243), (80, 242), (96, 250), (108, 264)]
OVER = [(34, 268), (44, 246), (61, 234), (81, 232), (99, 240), (114, 258)]
SHUT = [(36, 288), (52, 297), (72, 301), (92, 297), (108, 286)]
WHITE = [(38, 270), (48, 252), (64, 244), (82, 244), (97, 254), (104, 272), (99, 294), (84, 306), (66, 306), (48, 296)]
EYE_BOX = (30, 226, 118, 314)
LINES = [  # single lashes, the crease of the lid, the lower lashes: points, widths
    ([(104, 252), (113, 250), (122, 243)], (5, 3.4, 0.2)),
    ([(97, 243), (108, 239), (116, 230)], (5, 3, 0.2)),
    ([(50, 226), (72, 219), (96, 224), (108, 233)], (0.3, 1.6, 1.4, 0.2)),
    ([(62, 308), (82, 309), (98, 300)], (0.2, 1.7, 0.6)),
]
BROW = [(42, 205), (66, 195), (92, 196), (110, 206)], (2, 5.4, 4.2, 0.4)

# Head and hair together: row, half width, front, back, front power, back power
HAIR = [
    (16, 6, -4, 16, 2, 2), (34, 78, -70, 88, 2, 2), (70, 136, -126, 146, 2, 2), (120, 176, -166, 184, 2, 2),
    (180, 199, -188, 206, 2, 2), (250, 207, -196, 214, 2, 2), (330, 205, -194, 210, 2, 2),
    (410, 194, -182, 200, 2, 2), (480, 176, -160, 182, 2, 2),
]
# Fringe as seen from the front: left edge, right edge, lift, and how near the face it hangs. One lock is one closed
# shape: both edges run from the root to the same tip. The forehead shows between the locks "opens" and "closes", so
# no lock lies across it. A drawn character needs about five times as many locks, with ten or so points an edge
FRONT = {
    "side.R": (
        [(8, 30), (-60, 44), (-122, 80), (-170, 140), (-192, 214), (-197, 290), (-190, 362), (-172, 432)],
        [(20, 27), (-22, 54), (-66, 102), (-106, 162), (-136, 226), (-154, 300), (-161, 372), (-172, 432)], 2, 0.0,
    ),
    "swept.1": (
        [(18, 27), (-26, 56), (-74, 104), (-114, 164), (-136, 222), (-144, 262), (-143, 296)],
        [(25, 26), (-4, 62), (-42, 112), (-78, 166), (-106, 216), (-128, 258), (-143, 296)], 4, 0.45,
    ),
    "swept.2": (
        [(23, 26), (-8, 60), (-46, 108), (-82, 162), (-103, 212), (-110, 250), (-104, 280)],
        [(29, 26), (12, 64), (-14, 114), (-44, 164), (-68, 210), (-88, 250), (-104, 280)], 6, 0.45,
    ),
    "swept.3": (
        [(28, 26), (10, 62), (-18, 112), (-48, 162), (-66, 206), (-70, 240), (-62, 266)],
        [(33, 26), (32, 68), (18, 118), (-6, 164), (-30, 206), (-48, 240), (-62, 266)], 3.5, 0.45,
    ),
    "opens": (
        [(31, 26), (28, 66), (14, 116), (-9, 162), (-27, 202), (-31, 232), (-22, 254)],
        [(37, 27), (60, 70), (68, 116), (54, 160), (25, 200), (-2, 232), (-22, 254)], 5.5, 0.45,
    ),
    "thin": (
        [(33, 27), (42, 70), (40, 112), (27, 152), (12, 186), (6, 210), (10, 232)],
        [(35, 27), (49, 72), (49, 114), (38, 154), (24, 186), (14, 211), (10, 232)], 8, 0.45,
    ),
    "closes": (
        [(36, 27), (46, 66), (58, 112), (82, 158), (104, 202), (119, 240), (130, 274)],
        [(42, 27), (86, 62), (118, 108), (140, 156), (149, 204), (145, 242), (130, 274)], 3, 0.45,
    ),
    "temple": (
        [(41, 27), (84, 60), (118, 104), (144, 154), (156, 206), (160, 250), (155, 292)],
        [(46, 28), (106, 58), (146, 106), (172, 160), (181, 212), (176, 256), (155, 292)], 4.5, 0.2,
    ),
    "side.L": (
        [(45, 28), (104, 60), (140, 104), (160, 160), (166, 226), (166, 300), (167, 372), (176, 430)],
        [(52, 30), (118, 50), (164, 92), (191, 150), (201, 220), (202, 292), (195, 364), (176, 430)], 2, 0.0,
    ),
}  # fmt: skip
# Back and sides: angle, width, row of the tip, lift. The wide ones lie below and close the gaps. Few and wide locks
# keep the table short: a drawn character has many more of them, a third to half as wide
AROUND = [
    (66, 104, 440, 0.5), (100, 108, 456, 0.5), (136, 108, 468, 0.5), (166, 84, 474, 0.5),
    (52, 58, 430, 4), (84, 66, 452, 5), (118, 66, 466, 4), (150, 66, 480, 5), (180, 66, 486, 6),
]
STRAY = [
    [(100, -150, 46), (158, -130, 88), (192, -90, 150), (206, -60, 224), (204, -45, 300)],
    [(-44, -150, 40), (-112, -140, 74), (-166, -110, 134), (-196, -70, 212), (-204, -45, 300)],
]
HAIRLINE = [0, 40, 62, 80, 110, 180], [112, 120, 236, 380, 448, 460]  # angle from the face, sheet row
RED = Dark(
    rows=((20, (62, 18, 16), (112, 36, 30), (164, 66, 48), (206, 104, 74)),
          (240, (70, 20, 18), (124, 42, 33), (178, 76, 54), (220, 120, 84)),
          (480, (78, 24, 20), (136, 50, 38), (192, 88, 62), (232, 138, 98))),
    sheen=((206, 104, 76), (240, 158, 116), (255, 214, 176)), rim=(236, 150, 112),
)

# Coat: half width, front, back, widest, front power, back power, rows in front, at the side and behind
COAT = [
    (10.5, -11.5, 9.5, -1, 2, 2, 89, 86, 85), (20, -15, 14, 0, 2, 2, 94, 90, 90),
    (30, -20, 19, 0, 2.2, 2.2, 103, 99, 99), (33, -23, 21, 0, 2.2, 2.2, 115, 114, 114),
    (30, -22, 21, 0, 2.1, 2.1, 134, 134, 134), (26, -20, 21, 0, 2, 2, 156, 156, 156),
    (35, -26, 26, 0, 2, 2, 178, 177, 177), (49, -35, 32, 0, 2, 2, 209, 206, 206),
]
WAIST, HEM = 5, 7  # table rows
# Folds drawn on the coat and the sleeve: view, points from the top down, width
SEAMS = [
    ("front", [(24, 112), (19, 128), (17, 152)], 1.6), ("front", [(-24, 112), (-19, 130), (-16, 153)], 1.6),
    ("front", [(9, 138), (7, 154)], 1.1),
    ("back", [(20, 112), (15, 130), (12, 153)], 1.5), ("back", [(-20, 112), (-14, 134), (-12, 153)], 1.5),
]
ELBOW = [([(30, 116), (40, 121), (52, 122)], 1.5), ([(44, 146), (54, 143), (62, 134)], 1.5),
         ([(52, 170), (57, 158), (58, 146)], 1.2)]
# Sleeve: outer line, inner line (across, row), depth of the middle, half depth
SLEEVE = [
    (26, 94.5, 15, 104, 0, 9), (37, 98.5, 21, 112, 0, 10.5), (47, 110, 28, 122, 0, 11),
    (64, 137, 41, 151, 0, 12.5), (85, 168, 55, 186, 0, 15),
]

# Hand: rows of the palm, then for every finger its base, bends, lengths, radii and splay
PALM = [(-9, 3.6, 3.2, 0, 0), (0, 3.9, 3.1, 0, 0), (5, 5.2, 2.9, 0.2, 0.2), (9.4, 5.5, 2.4, 0, 0.2)]
FINGERS = {
    "index": ((9.0, 3.9, 0.2), (12, 16, 12), (4.4, 3.0, 2.4), (1.75, 1.6, 1.4, 1.05), 5),
    "middle": ((9.6, 1.2, 0.3), (16, 20, 15), (4.9, 3.3, 2.6), (1.8, 1.65, 1.45, 1.05), 1),
    "ring": ((9.2, -1.5, 0.2), (21, 25, 18), (4.5, 3.0, 2.4), (1.7, 1.55, 1.4, 1.0), -3),
    "little": ((8.4, -3.9, 0.0), (26, 28, 20), (3.4, 2.4, 2.0), (1.5, 1.35, 1.2, 0.9), -8),
}
THUMB = [(1.5, 3.6, -0.6), (4.8, 6.6, -1.6), (8.0, 7.8, -2.4), (10.6, 8.2, -2.9)], [2.0, 1.9, 1.6, 1.1]

PETAL = [(0, 0.16), (0.25, 0.62), (0.6, 1.0), (0.86, 0.72), (1, 0.05)]  # share of the length, of the width
FLOWER = 58.0, 14.0  # azimuth and elevation it faces
# Joints of the trunk: the row where the share is 0, the row where it is 1
TRUNK = {"Spine": (184, 164), "Chest": (146, 124), "UpperChest": (120, 106), "Neck": (98, 90)}
# fmt: on


# ---- The head -------------------------------------------------------------------------------------------------
def head(ctx):
    """The bald head as a ring grid, and its front depth for everything that is laid on it."""
    face = ctx.section("face")
    row = 50.5 - 40.45 * np.cos(np.pi * np.linspace(0, 1, 72))[:, None]
    x, forward = face.ring(row, np.radians(np.linspace(-180, 180, 97)[:-1])[None])
    grid = np.stack(np.broadcast_arrays(x, -forward, row), axis=-1) * K
    grid[[0, -1]] = grid[[0, -1]].mean(axis=1, keepdims=True)
    return grid, lambda across, y: -K * face.surface(np.asarray(across) / K, np.asarray(y) / K)


def head_picture(grid, locks):
    skin = pen.Field.on(grid, 12, CHINA)
    front = V.smoothstep(20, -60, skin.back)
    skin.mix(0.62 * front * skin.spot((112, 330), (32, 17), both=True), BLUSH)
    skin.mix(0.30 * front * skin.spot((0, 338), (9, 5)), BLUSH)
    skin.mix(0.55 * front * skin.spot((4, 326), (4, 5)), (255, 246, 232))
    lips = skin.line([(-17, 371), (-8, 376), (0, 374.5), (8, 376), (17, 371)], [0.5, 1.5, 1.2, 1.5, 0.5])
    skin.mix(front * lips, LIP)
    skin.mix(0.35 * front * skin.spot((0, 386), (9, 3)), (240, 176, 150))
    ways = V.directions(32, (0, -0.93, -0.30), 66)
    on_front = grid[..., 1] < 60
    warm = tint.warmth(grid, grid_normals(grid, ring=True), covers(locks, 4), inside=on_front, folds=0.1, ways=ways)
    return tint.stain(skin.c, tint.spread(warm, skin.c.shape[:2]), (0.86, 0.62, 0.62))


def eye_picture(eye):
    f = pen.Field.over(EYE_BOX, 8, (252, 250, 250))
    below = eye.below(f)
    f.mix(1 - V.smoothstep(3, 14, below), (206, 190, 206))
    iris = eyes.Iris(f, (73, 276), (25, 31))
    dark, light = [(246, (44, 22, 34)), (262, (92, 38, 44))], [(294, (232, 140, 88)), (306, (250, 190, 120))]
    iris.rows([*dark, (278, (164, 74, 58)), *light], 73)
    iris.glow(0.75, (73, 297), (15, 7), (255, 214, 150))
    iris.pupil((73, 274), (9, 12), (34, 14, 24), glow=(0.5, 274, 286, (110, 40, 44)))
    iris.ring((44, 18, 26), [(250, 1.0), (280, 0.85), (306, 0.5)], width=(1.2, 2.6))
    iris.shade(0.8, below, (3, 11), (0.56, 0.46, 0.56))
    iris.light((63, 262), (6.5, 7.5), (255, 255, 255))
    iris.light((84, 290), (3, 3.4), (255, 240, 222))
    iris.put(8)
    return f.c


def face(ctx, sheet, depth):
    for side, s in (("R", -1), ("L", 1)):
        eye = eyes.Eye(depth, s, under=UNDER, over=OVER, opening=WHITE, shut=SHUT, scale=0.9)
        if s > 0:
            ctx.picture("eye", eye_picture(eye))
        white = eye.plate([(60, 276), (86, 276)])
        white.uv = eyes.on_box(white.points, white.faces, EYE_BOX)
        yield sheet.part(white, "eye." + side, "eye")
        lashes = [eye.lashes(), *(eyes.ribbon(depth, s, points, width, rise=1.2) for points, width in LINES)]
        for i, line in enumerate(lashes):
            yield sheet.part(line, f"lash.{i}.{side}", "lash")
        yield sheet.part(eyes.ribbon(depth, s, *BROW, rise=0.8), "brow." + side, "brow")


# ---- Hair -----------------------------------------------------------------------------------------------------
def hair(depth):
    """Closed locks on a shell around head and hair, bent and stacked, and the plain ground below them."""
    shell = Shell.from_outline((0.0, 6.0, 240.0), Outline(HAIR), low=-60)
    skin = Envelope(depth, (-190, 120, 190, 440), (-165, 130, 165, 430))
    fringe = Fringe(shell, V.table([r[:2] for r in HAIR]), (190, 262), face=skin)
    look, locks = dict(paint=RED, density=4), []
    for i, (name, (left, right, lift, near)) in enumerate(FRONT.items()):
        (a, free), (b, _) = fringe.edge(left, 90), fringe.edge(right, 90)
        a, b = crescent(a, b, 0.86, 1.2)
        more = dict(look, group="front", lift=lift, seed=11 + i, sheen=[(passes(a, b, 132), 26, 0.9)])
        locks.append(FrontLock(name, a, b, fringe.toward(near, 10.0), free=free, **more))
    for i, (angle, wide, tip, lift) in enumerate(AROUND):
        for s in (1, -1) if angle < 180 else (1,):
            start = shell.top(14.0, -96.0 + 150.0 * (angle - 58) / 122)
            rows = np.linspace(220, tip, 12)
            down = shell.around(s * (angle + 5 * V.smoothstep(300, tip, rows)), rows)
            goal = shell.around(s * angle, 210.0)
            line = flow(parting(shell, start, goal, (s * 46.0, 16.0, -4.0)), down, n=110)
            grow = np.interp(line[:, 2], [16, 40, 90, 200], [0.16, 0.52, 0.86, 1.0])
            grow *= np.interp(np.linspace(0, 1, len(line)), [0.7, 1], [1, 0.74])
            a, b, out = sides(line, wide * grow, shell.normal(line))
            a, b = crescent(a, b, 0.84, 1.3, lean=0.3 * s)
            more = dict(look, group="back", seed=40 + 2 * i + (s > 0), sheen=[(passes(a, b, 128), 30, 0.9)])
            locks.append(
                Lock(f"back{i}{s:+}", a, b, lift=climb(lift - 3, (3.0, 4, 60)), normal=out, fade=50, **more)
            )
    for i, path in enumerate(STRAY):
        path = shell.snap(np.array(path, float))
        locks.append(strand(f"stray{i}", path, 3.2, shell=shell, lift=9.0, seed=90 + i, group="front", **look))
    picture, groups = dress(settle(locks, shell), width=2048, fill=(112, 36, 30), lining=(70, 22, 20))
    return shell, locks, picture, groups, cap(shell, 20.0, lambda a: np.interp(a, *HAIRLINE), inset=9.0)


# ---- Clothes, on the body sheet --------------------------------------------------------------------------------
def woven(t, seed, middle=0.5):
    """The ground of the coat: scattered flowers and a soft dark side."""
    s, d = C.lengths(t, middle)
    s = s + 97.0 * np.round(middle * 360)  # no two pleats show the same flowers
    c = np.empty((*s.shape, 3), np.float32)
    c[:] = TEAL
    inside, share, vein, _ = C.florets(*C.crumple(s, d, seed), 17, 4.6, seed, share=0.8)
    c = pen.blend(c, PALE, 0.75 * pen.cover(inside) * (1 - 0.4 * pen.cover(0.18 - vein)))
    c = pen.blend(c, GOLD, 0.8 * pen.cover(0.22 - share, 0.06))
    return c * C.form(t, (0.62, 0.68, 0.82)), d


def bands(c, d, rows):
    """Gold bands, measured from the lower edge."""
    end = d[-1:] - d
    for a, b in rows:
        c = pen.blend(c, GOLD, pen.cover(np.minimum(end - a, b - end)))
    return c


def bodice(t):
    c, d = woven(t, 3)
    k = C.Folds(t, DENSITY, wrap=True)
    for view, points, width in SEAMS:
        k.line(pen.OnView(t, view), points, width, 0.8, side=1 if points[0][0] < 0 else -1)
    c = k.on(c, FOLD)
    pen.Pen(c, to=pen.OnView(t, "front")).stroke([(0, 90), (0, 154)], 0.45, GOLD)
    return np.where((d < 5.5)[..., None], np.where((d < 4.6)[..., None], CREAM, GOLD), c)


def skirt(creases):
    """creases are the places of the valleys around the picture, in degrees. Every pleat has its own middle."""

    def paint(t):
        u = t["u"] * 360
        k = np.searchsorted(creases, u) % len(creases)
        a, b = creases[k - 1] - 360 * ((k == 0) & (u < 180)), creases[k] + 360 * ((k == 0) & (u >= 180))
        c, d = woven(t, 8, (0.5 * (a + b) / 360).astype(np.float32))
        c = bands(c, d, [(4.0, 8.0), (9.4, 10.4)])
        shade = np.exp(-((np.minimum(u - a, b - u) / 2.6) ** 2)) * np.clip(0.25 + t["v"], 0, 1)
        return pen.blend(c, c * np.array([0.45, 0.52, 0.70]), 0.9 * shade)

    return paint


def sleeves(t):
    c, d = woven(t, 21)
    k = C.Folds(t, DENSITY, wrap=True)
    for points, width in ELBOW:
        k.line(pen.OnView(t, "front"), points, width, 0.9)
    return k.on(bands(c, d, [(0, 1.0), (3.6, 7.6)]), FOLD)


def lace(t):
    c = np.empty((*t["s"].shape, 3), np.float32)
    c[:] = CREAM
    return C.lace_edge(c, t, 9, 4.2, (240, 222, 196), (190, 150, 120), GOLD, (200, 160, 130), (120, 92, 92))


def clothes():
    """The coat as grids that share a picture: a bodice, a pleated skirt, sleeves and lace cuffs."""
    coat, cloth = forms.Rings(COAT), C.Cloth(width=2048, density=DENSITY, fill=TEAL)
    more = dict(ring=True, lining=True)
    cloth.add("coat.top", coat.grid(120, 64, 0, WAIST)[2], bodice, rims=("top",), **more)
    angle, valley, place, _ = forms.pleats(np.arange(-172, 180, 24.0), half=2.2)
    s = np.linspace(WAIST - 0.05, HEM, 40)[:, None]
    grow = np.clip((s - WAIST) / (HEM - WAIST), 0, 1) ** 1.2
    creases = np.flatnonzero((valley > 0) & (place == 0))[::2] / len(angle) * 360
    pleated = coat(angle[None], s, forms.pleat_lift(valley, place, 0.9 * grow))
    cloth.add("coat.skirt", pleated, skirt(creases), rims=("bottom",), **more)

    def slack(a, d):
        return 0.5 * np.sin(3 * a + 0.12 * d) * V.smoothstep(8, 40, d)

    sleeve = forms.Sleeve(SLEEVE, tilt=(5.0, 0.6), slack=slack)
    turn, d = np.arange(-180, 180, 7.5)[None], np.linspace(0, sleeve.length, 48)[:, None]
    edge = np.linspace(0, 1, 9)[:, None]
    for side, k in (("L", 1), ("R", -1)):
        arm, cuff = sleeve(turn, d, k), sleeve.cuff(turn, edge, 7.0, k, waves=12, scallop=2.0, cut=2.0, inside=5.0)
        for name, grid, paint, thick in (("sleeve", arm, sleeves, 1.0), ("cuff", cuff, lace, 0.6)):
            cloth.add(f"{name}.{side}", grid[:, ::k], paint, thick=thick, rims=("bottom",), **more)
    return coat, *cloth.finish()


# ---- Hands and trims -------------------------------------------------------------------------------------------
def hand(ctx, side, k):
    """A hand read as joints and lengths. Its field lives in sheet pixels, the net around it in metres."""
    along = V.unit(np.array([0.44 * k, -0.06, 0.90]))
    thumb = np.array([0.0, -1.0, 0.0])
    thumb = V.unit(thumb - (thumb @ along) * along)
    field = forms.Hand(
        (71 * k, 1, 181), [along, thumb, np.cross(along, thumb) * -k], PALM, FINGERS, THUMB, web=1, root=3
    )
    px, floor = ctx.coords.px_to_m, ctx.coords.floor_row

    def metres(p):
        return field(p / px * (1, 1, -1) + (0, 0, floor)) * px

    ends = np.array(
        [field.world(q) for q in ((-9, 0, 0), (22, 0, 0), (8, 9, 0), (8, -7, 0), (14, 0, -13), (8, 0, 5))]
    )
    corners = np.array([ends.min(axis=0) - 4, ends.max(axis=0) + 4])
    box = np.sort((corners - (0, 0, floor)) * (px, px, -px), axis=0)
    part = surface_nets("hand." + side, metres, box, 0.6 * px)
    part.material, part.shares = "skin", weights.Table.one(len(part.vertices), "Hand." + side).w
    return part


def ornaments(coat, shell):
    """A flower in the hair, a rope belt with a knot and two tassels, and a stone at the neck."""
    small = trims.Trims()
    cream = [(0, (232, 150, 60)), (0.35, (255, 226, 170)), (1, (255, 250, 236))]
    more = dict(fold=(0.86, 0.80, 0.78), vein=(226, 160, 110), rim=(255, 255, 250), density=3)
    small.tile("petal", trims.petal_tile(74, 62, PETAL, 4, stops=cream, **more))
    amber = [(150, 84, 24), (222, 150, 50), (255, 204, 104), (255, 240, 190)]
    small.tile("cord", trims.cord_tile(60, 1.5, amber, (110, 56, 20), density=8))
    ruby = [(0, (150, 24, 34)), (0.5, (214, 54, 52)), (1, (255, 150, 110))]
    small.tile("gem", trims.gem_tile(ruby, (90, 10, 24), (255, 240, 226), (70, 8, 20)))
    silk = [(0, (180, 100, 30)), (0.4, (242, 176, 74)), (1, (255, 220, 140))]
    for i in range(5):
        tile = trims.strand_tile(i, silk, (0.72, 0.62, 0.60), (150, 80, 26), (120, 60, 20), (160, 20))
        small.tile(f"strand{i}", tile)

    middle = shell.around(FLOWER[0], 150.0)
    middle = middle + 9 * shell.normal(middle)
    for layer, (long, wide, rise) in enumerate(((74, 62, 0.30), (48, 42, 0.62))):
        petal = trims.petal(long, wide, PETAL, rise=rise, droop=0.16, cup=0.18, thick=3.0, lean=0.10, foot=5.0)
        for i in range(5):
            small.add("flower", trims.place(petal, middle, *FLOWER, 72 * i + 36 * layer, 3.0 + 5 * layer), "petal")
    n, r, u = trims.facing(*FLOWER)
    axes, size = np.array([r, u, n]), (4.2, 4.2, 4.2)
    seeds = [trims.ball(middle + 22 * n + a * r + b * u, axes, size, 8, 5) for a, b in trims.scatter(9, 11.0)]

    angle = np.arange(0, 360, 3.0)
    for piece in trims.rope(coat(angle, coat.at_row(angle, 157.0), 1.6), 1.9, 1.5, 9.0, squash=0.8):
        small.add("belt", piece, "cord")
    knot = coat(14.0, coat.at_row(np.array(14.0), 157.0), 4.0)
    n, r, u = trims.facing(14.0)
    small.add("belt", trims.ball(knot, np.array([r, u, n]), (5.0, 4.4, 3.2), power=2.8), "cord")
    for i, x in enumerate((-2.2, 2.4)):
        down = np.array([0.05 * x, -0.16, 1.0])
        top = knot + x * r + (0, -0.4, 5.0) + 9 * down
        small.add("belt", trims.tube(np.array([knot + x * r, top]), 1.2, 8), "cord")
        for piece, kind in trims.tassel(top, down, n, 22 - 3 * i, 4.2, 7.0, 5 + i, strands=14, rows=8):
            small.add("belt", piece, f"strand{kind}")
    stone = coat(0.0, coat.at_row(np.array(0.0), 101.0), 2.0) - (0, 0, 5)
    cut = [(0, 0.1), (3, 3.6), (5, 4.2), (10, 0.1)]
    small.add("belt", trims.turned(stone, (0, 0, 1), cut, sides=6), "gem")
    return *small.finish(width=1024), join(seeds)


# ---- Shares ---------------------------------------------------------------------------------------------------
def share(rig, body, name, piece):
    """Every layer of the trunk reads the same function of the row. A sleeve adds the arm to a full trunk."""
    x, _, row = piece.points.T
    p = body.metres(piece.points)
    if name.startswith(("sleeve", "cuff")):
        side = name[-1]
        shoulder, elbow, wrist = (rig.at[f"{b}.{side}"] for b in ("UpperArm", "Forearm", "Hand"))
        values = {j: np.ones(len(row)) for j in ("Spine", "Chest", "UpperChest", "Clavicle." + side)}
        before = weights.along(p, shoulder - (elbow - shoulder), elbow) * 2 - 1
        values["UpperArm." + side] = V.smoothstep(-0.18, 0.30, before)
        bend = 0.9 * weights.along(p, shoulder, elbow) + 0.2 * weights.along(p, elbow, wrist)
        values["Forearm." + side] = V.smoothstep(0.80, 1.0, bend)
    else:
        values = weights.by_row(TRUNK, row)
        for side, k in (("L", 1), ("R", -1)):
            values["Thigh." + side] = 0.7 * V.smoothstep(180, 208, row) * V.smoothstep(-12, 24, k * x)
    return rig.shares(p, values)


def assemble(ctx):
    sheet, body = Frame(ctx.coords, scale=1 / K), Frame(ctx.coords)
    grid, depth = head(ctx)
    shell, locks, picture, groups, ground = hair(depth)
    ctx.picture("face", head_picture(grid, locks))
    ctx.picture("hair", picture)
    size = grid.shape[:2]
    skull = Piece(grid.reshape(-1, 3), quads(*size, ring=True), quad_uv(*size, ring=True))
    yield sheet.part(skull, "head", "china")
    yield from face(ctx, sheet, depth)
    for name, piece in groups.items():
        yield sheet.part(piece, "hair." + name, "hair")
    yield sheet.part(ground, "under", "under")

    rig = weights.Rig.of(ctx.skeleton)
    coat, picture, outside, inside = clothes()
    ctx.picture("cloth", picture)
    for name, piece in outside.items():
        yield body.part(piece, name, "cloth", shares=share(rig, body, name, piece))
        yield body.part(inside[name], name + ".in", "lining", shares=share(rig, body, name, inside[name]))
    picture, named, seeds = ornaments(coat, shell)
    ctx.picture("trims", picture)
    ctx.picture("gold", pen.metal((120, 60, 24), (224, 150, 60), (255, 214, 120), (255, 250, 226)))
    yield sheet.part(named["flower"], "flower", "petal")
    yield sheet.part(seeds, "flower.heart", "gold")
    yield body.part(named["belt"], "belt", "trims", shares=share(rig, body, "belt", named["belt"]))
    for side, k in (("R", -1), ("L", 1)):
        yield hand(ctx, side, k)
        rows = ctx.section("leg").data.copy()
        rows[:, 5] = [k * x for x in (18, 21, 23, 23, 23)]
        leg = loft("leg." + side, ctx.coords, Sections(rows), rows=30)
        leg.material = "navy"
        yield leg
