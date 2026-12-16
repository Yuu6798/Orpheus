"""断面を等倍で重ねた確認用 PNG。英数字だけを使い、環境のフォントに依存しない。"""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#18253b"
SOFT = "#556880"
GRID = "#d5dfe9"
OLD = "#d57847"
NEW = "#006b83"
WIDTH, TOP = 1200, 94


@lru_cache
def _font(size):
    return ImageFont.load_default(size=size)


def _mm(x, signed=False):
    if x is None:
        return "--"
    if abs(x) >= 1e5:
        return f"{x:+.1e}" if signed else f"{x:.1e}"
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def _bar(draw, y, delta, limit):
    draw.line((1060, y, 1176, y), GRID)
    draw.line((1118, y - 8, 1118, y + 8), SOFT)
    if delta and limit:
        draw.line((1118, y, 1118 + 58 * delta / limit, y), NEW, 5)


class SectionSheet:
    def __init__(self, vertices, count, columns):
        self.height = max(260, 79 + 28 * columns)
        self.image = Image.new("RGB", (WIDTH, TOP + self.height * count), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.changes = []
        lo = np.min([v[:, :2].min(axis=0) for v in vertices], axis=0)
        hi = np.max([v[:, :2].max(axis=0) for v in vertices], axis=0)
        self.scale = min(364 / max(hi[0] - lo[0], 1), (self.height - 40) / max(hi[1] - lo[1], 1))
        self.center = (hi + lo) / 2
        self.draw.rectangle((0, 0, WIDTH, TOP - 1), INK)
        self._text(30, 29, "FACE SECTIONS", 25, "white")
        self._text(30, 65, "Top view    /    +X right, front up (-Y)    /    mm", 17, GRID)
        for x, color, name in ((742, "#ffb989", "BEFORE"), (950, "#92edff", "AFTER")):
            self.draw.line((x, 47, x + 44, 47), color, 5)
            self._text(x + 60, 47, name, 18, "white")

    def _text(self, x, y, label, size=17, fill=INK, align="lm"):
        self.draw.text((x, y), label, font=_font(size), fill=fill, anchor=align)

    def add(self, index, row, before, after):
        y = TOP + index * self.height
        self.draw.line((0, y, WIDTH, y), GRID, 2)
        self._text(30, y + 37, f"{index+1:02d}", 24, NEW)
        self._text(30, y + 75, "HEIGHT Z", 15, SOFT)
        self._text(30, y + 105, _mm(row["z_mm"]), 20)
        origin = np.array([342, y + self.height / 2]) - self.center * self.scale
        for probe in row["front_mm"]:
            x = origin[0] + self.scale * probe["x"]
            if 151 <= x <= 534:
                self.draw.line((x, y + 16, x, y + self.height - 16), GRID, 1)
        for data, color, width in ((before, OLD, 5), (after, NEW, 2)):
            for edge in (origin + data * self.scale).reshape(-1, 4).round().astype(int).tolist():
                self.draw.line(edge, color, width)
        if not len(before) and not len(after):
            self._text(342, y + self.height / 2, "No section", 18, SOFT, "mm")
        for x, name in zip((642, 769, 892, 1022), ("X", "BEFORE", "AFTER", "FRONT DELTA")):
            self._text(x, y + 35, name, 15, SOFT, "rm")
        self.draw.line((546, y + 54, 1176, y + 54), GRID)
        for n, p in enumerate(row["front_mm"]):
            self.changes.append((y + 77 + n * 28, p["delta"]))
            for x, key, color in ((642, "x", SOFT), (769, "before", INK), (892, "after", INK), (1022, "delta", NEW)):
                self._text(x, y + 77 + n * 28, _mm(p[key], key == "delta"), 18, color, "rm")

    def save(self, path):
        limit = max(abs(d or 0) for _, d in self.changes)
        for y, delta in self.changes:
            if delta is not None:
                _bar(self.draw, y, delta, limit)
        for top in range(TOP, self.image.height, self.height):
            self._text(1118, top + 35, f"+/- {_mm(limit)}", 15, SOFT, "mm")
        self.image.save(path, format="PNG")
