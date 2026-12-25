"""A bald, rough doll's head with eight expressions, five vowels and a blink. Every table was made up for this doll.

    daedalus build examples/face_spec.json OUT

The order below is the order of work: the standing face first, then the lids, the brows, the mouth, the marks, and at
last the table that names them. The head is drawn five times larger than on the body sheet, as in craft_build.py.
Points are (across, back, row), lines of an eye (away from the middle, row) from the inner corner to the outer one.
"""

import numpy as np

from daedalus.craft import curves as V
from daedalus.craft import eyes, pen
from daedalus.craft.gaze import Gaze, Tile
from daedalus.craft.lids import Lids, border, brow, brush, inner_edge
from daedalus.craft.moods import Cast, Mark, moves
from daedalus.craft.mouth import Mouth, enamel, interior, whole
from daedalus.craft.patch import Depth
from daedalus.craft.pieces import Frame, Piece, quad_uv, quads
from daedalus.craft.shell import Outline, Shell
from daedalus.craft.tresses import cap

K = 5.0  # drawing pixels per sheet pixel
SKIN, BLUSH = (255, 226, 200), (255, 176, 160)

# fmt: off
# ---- The standing eye
UNDER = [(30, 270), (41, 251), (57, 240), (76, 238), (94, 245), (108, 258), (118, 266)]
OVER = [(30, 267), (39, 246), (55, 232), (76, 229), (97, 236), (112, 252), (118, 265)]  # ends in a point outside
SHUT = [(30, 286), (50, 299), (72, 303), (94, 299), (118, 284)]
TOP = [(32, 270), *((a, y - 1.5) for a, y in UNDER[1:-1]), (111, 272)]  # the white starts behind the lashes
LID = [(41, 291), (50, 300), (62, 307), (80, 309), (96, 303), (107, 290), (112, 275)], [0.3, 0.8, 1.5, 2, 1.7, 1.2, 0.8]
FOLD = [(46, 229), (68, 219), (92, 222), (111, 235)], [0.3, 1.8, 1.6, 0.3]
SPIKES = [([(103, 248), (114, 244), (123, 236)], 5), ([(94, 240), (105, 233), (112, 223)], 4)]  # points, width
EYE_BOX = 22, 214, 128, 322
IRIS, RADII = (73, 274), (25, 32)
BROW = [(42, 206), (66, 196), (92, 196), (112, 206)]

# ---- The same lines in every expression. An edge that is not named follows its neighbour, or stays
JOY = [(30, 292), (48, 275), (72, 268), (96, 274), (118, 290)]
WIDE = [(30, 266), (40, 243), (56, 230), (76, 227), (95, 235), (109, 250), (118, 260)]
SHARP = [(30, 279), (43, 266), (58, 256), (76, 249), (94, 248), (108, 255), (118, 262)]
DROOP = [(30, 266), (42, 253), (57, 247), (76, 249), (94, 259), (108, 271), (118, 279)]
HALF = [(30, 276), (42, 270), (57, 266), (76, 266), (94, 270), (108, 276), (118, 280)]
RAISED = [(41, 285), (50, 291), (62, 296), (80, 298), (96, 294), (107, 284), (112, 274)]
BROWS = dict(
    up=[(42, 197), (66, 184), (92, 184), (112, 196)],
    high=[(42, 188), (66, 172), (92, 171), (112, 184)],
    knit=[(36, 224), (62, 208), (90, 196), (113, 196)],
    grief=[(42, 191), (64, 194), (90, 204), (112, 218)],
)

# ---- The mouth: the drawn line, then upper and lower edge from the middle to one corner
LINE = whole([(0, 374), (8, 375), (17, 371)])
THICK = dict(upper=(2.0, 1.2), lower=(1.6, 1.0))
MOUTHS = dict(
    smile=dict(upper=whole([(0, 377), (12, 374.5), (25, 366)]), ink=dict(upper=(2.4, 1.4))),
    joy=dict(upper=whole([(0, 364), (14, 363), (29, 359)]), lower=whole([(0, 397), (19, 385), (29, 359)]), jaw=18,
             teeth=(25, 7), tongue=(384, 392), ink=THICK),
    grit=dict(upper=whole([(0, 367), (11, 369), (21, 377)]), lower=whole([(0, 380), (12, 382), (21, 377)]), jaw=5,
              teeth=(19, None), ink=THICK),
    grief=dict(upper=whole([(0, 373), (7, 374.5), (14, 379)]), ink=dict(upper=(2.2, 1.2))),
    a=dict(upper=whole([(0, 361), (10, 362), (20, 367)]), lower=whole([(0, 394), (14, 385), (20, 367)]), jaw=17,
           teeth=(16, 6), tongue=(384, 391), ink=THICK),
    i=dict(upper=whole([(0, 366), (13, 366.5), (25, 369)]), lower=whole([(0, 380), (14, 378), (25, 369)]), jaw=5,
           teeth=(23, None), ink=THICK),
    u=dict(upper=whole([(0, 368), (5, 369.5), (8, 374)]), lower=whole([(0, 380), (5, 378.5), (8, 374)]), jaw=4,
           forward=3, ink=THICK),
    e=dict(upper=whole([(0, 364), (11, 364.5), (22, 368)]), lower=whole([(0, 386), (14, 380), (22, 368)]), jaw=10,
           teeth=(18, 5), tongue=(379, 384), ink=THICK),
    o=dict(upper=whole([(0, 361), (8, 364), (12, 374)]), lower=whole([(0, 391), (8, 387), (12, 374)]), jaw=14,
           forward=2, ink=THICK),
)
HAIR = [(12, 6, -5, 16, 2, 2), (34, 82, -74, 88, 2, 2), (72, 142, -130, 146, 2, 2), (130, 186, -174, 184, 2, 2),
        (210, 203, -190, 202, 2, 2), (300, 206, -190, 204, 2, 2), (400, 180, -160, 186, 2, 2)]
HAIRLINE = [0, 40, 64, 84, 110, 180], [118, 132, 232, 340, 392, 400]  # angle from the face, sheet row
# fmt: on


def head(ctx):
    """The head as a ring grid with narrow columns in front, because the mouth needs points, and its front depth."""
    face = ctx.section("face")
    row = 51 - 40.9 * np.cos(np.pi * np.linspace(0, 1, 130))[:, None]
    turn = np.linspace(-np.pi, np.pi, 181)[:-1]
    x, forward = face.ring(row, (turn - 0.5 * np.sin(turn))[None])
    grid = np.stack(np.broadcast_arrays(x, -forward, row), axis=-1) * K
    grid[[0, -1]] = grid[[0, -1]].mean(axis=1, keepdims=True)
    return grid, lambda across, y: -K * face.surface(np.asarray(across) / K, np.asarray(y) / K)


def gaze():
    """White and iris as two flat pictures. Lights and the shadow of the lid are not painted: they move."""
    white = pen.Field.over((20, -8, 124, 92), 6, (253, 251, 252))
    white.mix(1 - V.smoothstep(2, 15, white.y), (200, 188, 210))  # y is the distance below the lid here
    field = pen.Field.over((-30, -38, 30, 38), 8, (255, 255, 255))
    iris = eyes.Iris(field, (0, 0), RADII)
    iris.rows([(-30, (34, 44, 66)), (-8, (44, 84, 112)), (10, (82, 150, 160)), (30, (176, 226, 208))], 0)
    iris.pupil((0, -1), (9, 12), (20, 26, 44))
    iris.ring((24, 32, 52), [(-30, 1.0), (0, 0.9), (30, 0.6)], width=(1.2, 2.8), inner=1.0)
    return Gaze(EYE_BOX, Tile.of(white), Tile.of(iris.layer), centre=IRIS, radii=RADII, pupil=(0, -1, 9, 12),
                lights=[(-10, -13, 6.5, 7.5), (10, 14, 3.0, 3.4)], shade=[((0.55, 0.5, 0.62), 0.8, 2, 12)],
                ends=(30, 118))  # fmt: skip


def white_low(line):
    """The lower edge of the white: it ends at the upper edge of the line along the lid, also when that moves."""
    high = V.table(inner_edge(line, LID[1]))
    return [(32, 271), *((a, y - float(high(a))) for a, y in line[:-1]), (111, 273)]


def raised(line):
    return dict(lower=line, white=white_low(line))


def band(line):
    """The upper lash band along another lower edge, as thick as in the standing eye."""
    return dict(under=line, over=[(a, y - float(V.steps(UNDER, a) - V.steps(OVER, a))) for a, y in line])


def eye(ctx, sheet, depth, skin_at, side, s, k, cast):
    lids = Lids(k, crease=FOLD[0], lower=LID[0])
    white = k.plate([(56, 274), (88, 274)])
    white.uv = eyes.on_box(white.points, white.faces, EYE_BOX)

    less = [(a, 0.6 * y + 0.4 * r) for (a, y), (_, r) in zip(LID[0], RAISED, strict=True)]
    shapes = dict(
        blink=lids.closed(),
        joy=lids.closed(JOY),
        soft=dict(band([(a, y + 3) for a, y in UNDER]), **raised(RAISED)),
        wide=band(WIDE),
        sharp=dict(band(SHARP), **raised(less)),
        droop=band(DROOP),
        half=band(HALF),
    )
    cast.lids(side, shapes, lambda lines, a: lids.rims(lines, a, border(white.points)[1]))

    def part(name, material, make, standing=None, **more):
        piece = make(None) if standing is None else standing
        moved = moves("eye" + side, shapes, make, piece)
        return sheet.part(piece, f"{name}.{side}", material, moves=moved, line=0, **more)

    yield part("eye", "eye", lambda x: Piece(lids.white(x, white.points), white.faces, white.uv), white)
    yield part("lash", "lash", lids.lashes)
    yield part("cover", "china", lambda x: lids.cover(x, span=(31, 113), uv_at=skin_at))
    yield part("pouch", "china", lambda x: lids.pouch(x, span=(40, 109), uv_at=skin_at))
    yield part("fold", "lash", lambda x: lids.crease(x, *FOLD))
    yield part("lid", "lash", lambda x: lids.lower(x, *LID))
    for i, (points, width) in enumerate(SPIKES):
        yield part(f"spike{i}", "lash", lambda x, p=points, w=width: lids.spike(x, p, w))

    def hairs(line):
        return brow(depth, s, *brush(line or BROW, 9), rise=0.8)

    line = hairs(None)
    yield sheet.part(line, "brow." + side, "brow", moves=moves("brow" + side, BROWS, hairs, line), line=0)


def assemble(ctx):
    sheet = Frame(ctx.coords, scale=1 / K)
    grid, depth = head(ctx)
    size = grid.shape[:2]
    opening = TOP + white_low(LID[0])[-2:0:-1]
    pair = {s: eyes.Eye(depth, s, under=UNDER, over=OVER, opening=opening, shut=SHUT) for s in (1, -1)}
    for k in pair.values():
        grid = k.hollow(grid)
    skin = pen.Field.on(grid, 6, SKIN)
    front = V.smoothstep(-20, -90, skin.back)
    skin.mix(0.5 * front * skin.spot((0, 338), (8, 5)), BLUSH)  # under the nose
    blush = pen.Field.on(grid, 6, (255, 255, 255))  # white leaves the skin alone
    blush.mix(front * np.clip(1.3 * blush.spot((104, 334), (30, 15), both=True), 0, 1), (255, 186, 176))

    look = gaze()
    cast = Cast(gaze=look, shut=("joy",), marks=[Mark.cut("blush", "head", blush.c)])
    mouth = Mouth.on_grid(grid, Depth(depth, (-120, 300, 120, 450)), LINE, (-42, 324, 42, 434), front=-40,
                          hinge=(0, 300), chin=448, ramp=(0, 60), deep=(10, -70), laid="skin", firm=False,
                          ink=dict(upper=(2.0, 1.0)))  # fmt: skip
    plain = Piece(grid.reshape(-1, 3), quads(*size, ring=True), quad_uv(*size, ring=True))
    skull = mouth.open(plain)
    shapes = moves("mouth", MOUTHS, lambda x: Piece(mouth.skin(x), skull.faces))
    yield sheet.part(skull, "head", "china", line=mouth.thin(), moves=shapes)
    inner = {shape: mouth.parts(lips) for shape, lips in MOUTHS.items()}
    for name, standing in mouth.parts().items():
        shapes = {"mouth." + shape: parts[name].points for shape, parts in inner.items()}
        yield sheet.part(standing, "mouth." + name, "mouth", moves=shapes)

    # An even skin tone within the mouth picture, since it is shown without any shade
    ink, red = (112, 44, 48), (176, 70, 70)
    ctx.picture("mouth", interior(
        [(0, (150, 56, 60)), (0.3, (96, 30, 40)), (1, (60, 18, 30))],
        (enamel((214, 150, 146), (255, 253, 250), (236, 226, 228), (150, 96, 100)), (206, 180, 190), 0.6, 0.55, 0.75),
        [(0, (238, 130, 124)), (1, (214, 98, 100))], red, [(0, ink), (1, ink)], [(0, red), (1, ink)]))  # fmt: skip
    skin_at = eyes.locate(grid, grid[..., 1] < -40)
    for side, s in (("L", 1), ("R", -1)):
        yield from eye(ctx, sheet, depth, skin_at, side, s, pair[s], cast)
    ctx.picture("face", skin.c)
    ctx.picture("eye", look.picture(6, *cast.rims["L"]["rest"]))
    shell = Shell.from_outline((0.0, 6.0, 240.0), Outline(HAIR), low=-60)
    yield sheet.part(cap(shell, 18.0, lambda a: np.interp(a, *HAIRLINE), inset=0.0), "hair", "hair", line=1)

    # The table. A face names one shape for every channel, so few shapes make many faces
    cast.speak(a="a", i="i", u="u", e="e", o="o")
    cast.face("smile", "ほほえみ", eyes="soft", brows="up", mouth="smile", marks=dict(blush=0.6), vrm="relaxed")
    cast.face("joy", "笑顔", eyes="joy", brows="up", mouth="joy", marks=dict(blush=0.8), quick=True, vrm="happy")
    cast.face("angry", "怒り", eyes="sharp", brows="knit", mouth="grit", look=dict(iris=(0, -2, 0, 0.92, 0.92)),
              quick=True, vrm="angry")  # fmt: skip
    cast.face("sad", "悲しみ", eyes="droop", brows="grief", mouth="grief", look=dict(iris=(0, 4, 0, 1, 1)), wet=1,
              slow=1.4, vrm="sad")  # fmt: skip
    cast.face("surprise", "驚き", eyes="wide", brows="high", mouth="o", quick=True, over=1.1, over_eye=0.8,
              look=dict(iris=(0, 0, 0, 0.84, 0.84), pupil=(0.7, 0.7), lights=(0, 0, 0.8, 0.8)), vrm="surprised")  # fmt: skip
    cast.face("wink", "ウインク", eyes=("joy", "rest"), brows=("rest", "up"), mouth="smile", quick=True)
    cast.face("sleepy", "眠い", eyes="half", brows="grief", look=dict(iris=(0, 5, 0, 1, 1)), slow=2.2)
    cast.face("shy", "照れ", eyes="soft", brows="grief", mouth="u", look=dict(iris=(8, 5, 0, 1, 1)),
              marks=dict(blush=1))  # fmt: skip
    ctx.expressions(cast)
