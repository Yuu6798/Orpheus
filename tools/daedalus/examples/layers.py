"""The layers of an invented head, to try `daedalus crops` and `daedalus head` without a drawing of your own.

    python examples/layers.py KIT
    daedalus crops KIT/kit.json CROPS
    daedalus head KIT/kit.json DESIGN
    daedalus build DESIGN/spec.json TAKE

It draws what an image model returns when it takes a character sheet apart: hair, bald head, horns and ornaments on
canvases of one size, from the front and from the left, and the parts of the eyes on a canvas of their own. Points are
(across, row) from the front and (back, row) from the side: the crown of the bald head on row 40, its chin on row 440.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from daedalus.contract import destination, write
from daedalus.craft.curves import resample, spline

SKIN, FLUSH, LINE = (255, 228, 208), (250, 196, 178), (96, 48, 44)
NECK = (232, 186, 166)
INK, HAIR, DEEP, GLOSS = (58, 28, 30), (150, 82, 66), (112, 56, 50), (222, 160, 126)
IRIS = [(40, 62, 74), (52, 120, 128), (150, 214, 196)]
VIEWS = {"front": ((1760, 1320), (-400, -80)), "left": ((1320, 1320), (-250, -80))}  # pixels, upper left corner
SCALE = 2.2  # pixels per unit
FINE = 2  # everything is drawn larger and made smaller

# fmt: off
FACE = [(0, 40), (46, 45), (84, 64), (116, 96), (136, 136), (145, 184), (146, 232), (142, 282), (132, 326),
        (112, 364), (82, 398), (48, 422), (22, 435), (0, 440)]
THROAT = [(47, 396), (49, 440), (54, 480), (74, 512), (150, 545)]
PROFILE = [(0, 40), (-46, 47), (-86, 70), (-112, 104), (-125, 146), (-128, 186), (-125, 216), (-117, 246),
           (-120, 270), (-131, 296), (-149, 320), (-143, 329), (-127, 333), (-129, 342), (-135, 351), (-126, 361),
           (-130, 371), (-121, 382), (-122, 402), (-114, 424), (-98, 437), (-86, 440), (-60, 432), (-24, 420)]
BEHIND = [(-18, 452), (-20, 486), (-34, 516), (-66, 560), (112, 560), (92, 506), (82, 452), (84, 408), (108, 364),
          (152, 312), (178, 250), (184, 190), (170, 126), (130, 74), (70, 46), (0, 40)]
EAR = [(24, 262), (42, 254), (60, 262), (68, 284), (62, 312), (48, 336), (34, 340), (28, 322), (24, 296)]
SHUT, OPEN = [(30, 270), (40, 253), (60, 243), (80, 246), (95, 259)], [(95, 259), (86, 278), (64, 286), (42, 282), (30, 270)]
# Locks: the way from the root to the tip, and how wide the lock is at its widest
BANGS = [
    ([(-2, 24), (-70, 44), (-122, 120), (-150, 250), (-146, 410)], 44), ([(2, 24), (70, 44), (122, 120), (150, 250), (146, 410)], 44),
    ([(-2, 24), (-60, 52), (-104, 120), (-124, 200), (-116, 300)], 46), ([(2, 24), (60, 52), (104, 120), (124, 200), (116, 300)], 46),
    ([(-1, 25), (-44, 60), (-78, 130), (-92, 190), (-82, 246)], 46), ([(1, 25), (44, 60), (78, 130), (92, 190), (82, 246)], 46),
    ([(-1, 26), (-26, 70), (-46, 140), (-52, 194), (-40, 240)], 44), ([(1, 26), (26, 70), (46, 140), (52, 194), (40, 240)], 44),
    ([(0, 26), (-2, 80), (-6, 150), (-8, 198), (4, 244)], 46),
]
REAR = [([(3 * s, 20), (90 * s, 40), (160 * s, 130), ((190 - 4 * i) * s, 300), ((198 - 30 * i) * s, 478 - 4 * i)], 62)
        for i in range(6) for s in (-1, 1)]
SIDE = [
    ([(-24, 24), (60, 26), (150, 90), (196, 220), (206, 474)], 62), ([(-24, 24), (50, 34), (130, 110), (176, 240), (184, 478)], 62),
    ([(-24, 24), (36, 44), (104, 130), (148, 260), (158, 480)], 60), ([(-24, 24), (22, 56), (80, 150), (120, 280), (132, 476)], 58),
    ([(-24, 24), (8, 70), (50, 170), (92, 280), (106, 470)], 54), ([(-24, 25), (-14, 80), (10, 170), (62, 250), (84, 400)], 44),
    ([(-25, 26), (-34, 80), (-32, 150), (-18, 210), (12, 256)], 50),
    ([(-25, 26), (-50, 80), (-62, 170), (-66, 280), (-56, 412)], 46), ([(-26, 26), (-72, 74), (-92, 150), (-100, 220), (-88, 300)], 42),
    ([(-27, 25), (-90, 66), (-120, 134), (-130, 196), (-116, 246)], 38), ([(-28, 24), (-100, 54), (-138, 120), (-148, 184), (-136, 240)], 32),
]
# fmt: on


def curve(points, n=60, closed=False):
    return resample(points, n, closed)


def mirror(points):
    return [(-x, y) for x, y in points][::-1]


class Page:
    """One transparent canvas. at: the point of the table at its upper left corner, scale: pixels per unit."""

    def __init__(self, size, at, scale):
        self.size, self.at, self.scale = size, np.array(at, float), scale * FINE
        self.image = Image.new("RGBA", [FINE * n for n in size])
        self.pen = ImageDraw.Draw(self.image)

    def on(self, points):
        return [tuple(p) for p in (np.asarray(points, float) - self.at) * self.scale]

    def shape(self, points, fill, line=0.0, ink=LINE):
        if line:
            self.stroke([*points, points[0]], line, ink)
        self.pen.polygon(self.on(points), fill=(*fill, 255))
        if line:
            self.stroke([*points, points[0]], line, ink)

    def stroke(self, points, wide, ink=LINE):
        """A line of one width, or of a width per point: it may start and end in a tip."""
        p = np.asarray(points, float)
        wide = np.broadcast_to(np.asarray(wide, float), len(p))
        for a, b, v, w in zip(p[:-1], p[1:], wide[:-1], wide[1:], strict=True):
            self.pen.line(self.on([a, b]), fill=(*ink, 255), width=max(1, round(0.5 * (v + w) * self.scale)))
        for q, w in zip(p, wide, strict=True):
            self.oval(q, (0.5 * w, 0.5 * w), ink)

    def oval(self, middle, radii, fill):
        (x0, y0), (x1, y1) = self.on([np.subtract(middle, radii), np.add(middle, radii)])
        self.pen.ellipse([x0, y0, x1, y1], fill=(*fill, 255))

    def lock(self, way, wide):
        """A lock of hair: bent like a ribbon, dark at its root and its edges, with a gloss and two thin lines."""
        n = 72
        p, t = spline(way)(np.linspace(0, 1, n)), np.linspace(0, 1, n)
        d = np.gradient(p, axis=0)
        side = np.column_stack([-d[:, 1], d[:, 0]]) / np.linalg.norm(d, axis=1)[:, None]
        half = 0.5 * wide * np.minimum((t / 0.35) ** 0.6, 1) * np.sqrt(np.clip(1 - t**3.5, 0, 1))
        a, b = p - side * half[:, None], p + side * half[:, None]
        for edge in (a, b):
            self.stroke(edge, 2.6, INK)
        gloss = np.exp(-(((p[:, 1] - 128) / 17) ** 2))[:, None] * (p[:, 1] < 200)[:, None]
        depth = np.clip((p[:, 1] - 330) / 150, 0, 1)[:, None] + np.clip(1 - t / 0.12, 0, 1)[:, None]
        tone = np.array(HAIR) * (1 - depth) + np.array(DEEP) * depth
        for i in range(n - 1):
            for u, v in ((0, 0.2), (0.2, 0.45), (0.45, 0.7), (0.7, 1)):  # the gloss fades towards the edges
                k = gloss[i] * (0.9 if 0.1 < u < 0.6 else 0.35)
                ring = [a[i] * (1 - u) + b[i] * u, a[i] * (1 - v) + b[i] * v]
                ring += [a[i + 1] * (1 - v) + b[i + 1] * v, a[i + 1] * (1 - u) + b[i + 1] * u]
                self.pen.polygon(
                    self.on(ring), fill=(*(int(c) for c in tone[i] * (1 - k) + np.array(GLOSS) * k), 255)
                )
        for u, start, end in ((0.34, 0.3, 0.86), (0.62, 0.42, 0.93)):
            m = (t > start) & (t < end)
            thin = np.sin(np.pi * np.linspace(0, 1, m.sum())) * 1.1 + 0.2
            self.stroke((a * (1 - u) + b * u)[m], thin, DEEP)
        for edge in (a, b):
            self.stroke(edge[t > 0.05], 1.6, INK)

    def done(self):
        return self.image.resize(self.size, Image.Resampling.BOX)


def eyes(page, parts=("white", "iris", "lash", "brow")):
    """Both eyes from the front. Without its lids and lashes an iris is a whole disc."""
    for s in (-1, 1):

        def to(points, s=s):
            return [(s * x, y) for x, y in np.asarray(points, float)]

        rim = to(np.vstack([curve(SHUT, 24), curve(OPEN, 24)[1:]]))
        if "white" in parts:
            page.shape(rim, (250, 246, 246))
        if "iris" in parts:
            whole = Page(page.size, page.at, page.scale / FINE)
            for i in range(30):
                k = i / 29
                c = np.array(IRIS[0]) * (1 - k) + np.array(IRIS[1]) * k
                whole.oval((62 * s, 265 + 3 * k), (19 - 3 * k, 23 - 4 * k), tuple(int(v) for v in c))
            whole.oval((62 * s, 277), (10, 8), IRIS[2])
            whole.oval((62 * s, 265), (6, 9), IRIS[0])
            whole.oval((62 * s - 7, 256), (4.4, 4.6), (255, 255, 255))
            if "lash" in parts:  # with its lids: only what lies in the opening shows
                mask = Image.new("L", whole.image.size)
                ImageDraw.Draw(mask).polygon(page.on(rim), fill=255)
                whole.image.putalpha(Image.composite(whole.image.getchannel("A"), Image.new("L", mask.size), mask))
            page.image.alpha_composite(whole.image)
        if "lash" in parts:
            page.stroke(
                to(curve([*SHUT, (103, 252)], 50)), np.r_[np.linspace(1.5, 7, 25), np.linspace(7, 2, 25)], INK
            )
            page.stroke(to(curve([(94, 264), (85, 281), (62, 288)], 24)), np.linspace(2.2, 0.8, 24), LINE)
            page.stroke(to(curve([(40, 238), (62, 230), (92, 240)], 24)), 1.2, LINE)
        if "brow" in parts:
            page.stroke(to(curve([(36, 222), (66, 209), (98, 216)], 30)), np.linspace(5, 2, 30), DEEP)


def heads():
    """The bald head from the front and from the left."""
    page = Page(*VIEWS["front"], SCALE)
    right = curve(FACE, 90)
    for s in (-1, 1):
        ear = [(150, 262), (164, 254), (171, 268), (167, 302), (155, 334), (140, 340), (136, 300)]
        page.shape(curve([(s * x, y) for x, y in ear], 60, closed=True), SKIN, 3)
        page.stroke([(s * x, y) for x, y in curve([(158, 268), (162, 288), (152, 318)], 20)], 1.6)
    throat = curve(THROAT, 40)
    page.shape([*throat, *mirror(throat)], NECK, 3)
    page.shape([*right, *mirror(right)], SKIN, 3)
    for s in (-1, 1):
        for k in range(12):  # the flush of the cheeks
            c = np.array(SKIN) + (np.array(FLUSH) - SKIN) * k / 22
            page.oval((s * 86, 322), (30 - 2.3 * k, 17 - 1.3 * k), tuple(int(v) for v in c))
    eyes(page)
    page.stroke([(3, 318), (6, 326)], 2, FLUSH)
    page.stroke(
        curve([(-19, 368), (0, 371), (19, 368)], 20), np.r_[np.linspace(1, 2.4, 10), np.linspace(2.4, 1, 10)]
    )
    side = Page(*VIEWS["left"], SCALE)
    side.shape([*curve(PROFILE, 160), *BEHIND[:4], *curve(BEHIND[4:], 90)], SKIN, 3)
    side.shape(curve(EAR, 60, closed=True), SKIN, 2.4)
    side.stroke(curve([(34, 276), (48, 270), (57, 286), (50, 314)], 30), 1.8)
    side.stroke(curve([(38, 292), (46, 300), (40, 320)], 20), 1.6)
    side.shape(
        curve([(-112, 268), (-105, 250), (-82, 250), (-78, 262), (-88, 280), (-104, 284)], 40, closed=True),
        (250, 246, 246),
    )
    side.oval((-103, 266), (7, 18), IRIS[1])
    side.oval((-104, 264), (3, 8), IRIS[0])
    side.stroke(curve([(-114, 254), (-100, 244), (-80, 248), (-66, 256)], 30), np.linspace(3, 6.5, 30), INK)
    side.stroke(curve([(-120, 222), (-104, 212), (-76, 216)], 20), 3.5, DEEP)
    side.stroke(curve([(-127, 361), (-112, 363)], 8), np.linspace(2.4, 1, 8))
    return page, side


def worn():
    """Horns, a flower at the left temple and a band around the neck: {(view, layer): page}."""
    out = {(view, part): Page(*VIEWS[view], SCALE) for view in VIEWS for part in ("solid", "charm")}
    ways = {
        "front": [[(s * x, y) for x, y in ((74, 74), (96, 20), (108, -44))] for s in (-1, 1)],
        "left": [[(-34, 70), (-20, 16), (-52, -48)]],
    }
    for view, horns in ways.items():
        page = out[view, "solid"]
        for way in horns:
            p, t = curve(way, 60), np.linspace(0, 1, 60)
            half = 17 * (1 - t) ** 0.8 + 0.3
            page.stroke(p, 2 * half + 4, INK)
            for shift, share, tone in ((0, 1.0, (92, 84, 98)), (-0.25, 0.45, (150, 142, 158))):
                page.stroke(p + np.column_stack([shift * half, 0 * t]), 2 * share * half, tone)
        page = out[view, "charm"]
        middle, wide = ((158, 152), 0.55) if view == "front" else ((22, 152), 1.0)
        for k in range(5):
            a = np.radians(72 * k - 90)
            petal = np.array(middle) + np.array([np.cos(a) * wide, np.sin(a)]) * 20
            page.oval(petal, (15 * wide + 1.5, 16.5), INK)
            page.oval(petal, (15 * wide, 15), (238, 128, 92))
        page.oval(middle, (9 * wide + 1.4, 10.4), INK)
        page.oval(middle, (9 * wide, 9), (250, 214, 120))
        band = curve(
            [(-53, 466), (0, 474), (53, 466)] if view == "front" else [(-20, 474), (30, 462), (84, 450)], 40
        )
        page.stroke(band, 13, INK)
        page.stroke(band, 9, (64, 110, 128))
    return out


def layers():
    """{(view, layer): picture} of the whole kit."""
    out = dict(zip((("front", "head"), ("left", "head")), heads(), strict=True))
    for view, part, locks in (("front", "back", REAR), ("front", "bangs", BANGS), ("left", "hair", SIDE)):
        page = out[view, part] = Page(*VIEWS[view], SCALE)
        for way, wide in locks:
            page.lock(way, wide)
    out |= worn()
    for part in ("white", "iris", "lash", "brow"):
        page = out["eyes", part] = Page((1200, 514), (-150, 200), 4.0)
        eyes(page, (part,))
    return {key: page.done() for key, page in out.items()}


def draw(target):
    """Write the kit: its layers, a sheet with both views put together, and `kit.json`."""
    made = layers()
    with destination(target) as folder:
        names = {}
        for (view, part), picture in made.items():
            (folder / view).mkdir(exist_ok=True)
            picture.save(folder / view / f"{part}.png")
            names.setdefault(view, {})[part] = f"{view}/{part}.png"
        sheet, crops, x = Image.new("RGB", (3080, 1320), "white"), {}, 0
        for view, order in (("front", ("back", "head", "bangs")), ("left", ("head", "hair"))):
            for part in (*order, "solid", "charm"):
                sheet.paste(made[view, part], (x, 0), made[view, part])
            wide = VIEWS[view][0][0]
            crops[view] = [x + wide // 2, 660, wide]
            x += wide
        crops["eyes"] = [880, round((265 + 80) * SCALE), 660]
        sheet.save(folder / "sheet.png")
        words = dict(
            hair="chestnut bob hair",
            short="chestnut",
            eyes="teal",
            bangs="the bangs and the two long locks before the ears",
            bare="no horns, flower or band",
            solid="the two grey horns",
            charm="the orange flower and the blue band around the neck",
        )
        write(
            folder / "kit.json",
            dict(schema_version="daedalus-kit/0.1", sheet="sheet.png", crops=crops, words=words, layers=names),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the layers of an invented head.")
    parser.add_argument("target", type=Path, metavar="KIT")
    draw(parser.parse_args().target)
