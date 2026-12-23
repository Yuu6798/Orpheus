"""設定画の置き方と読み方。自分のキャラでは、このファイルを書き直す（draw_sheets は、手元の設定画を写すだけになる）。

ここでは合成の設定画を使う: 正しい寸法の表（TRUE）から、全身の三面図と、左から見た頭部の図を描く。最初の表（first_reading）には、わざと読み違いを
入れる。作る側（doll.py）は、正しい表を見ない。長さは設定画の画素。行は頭の上が 0 で下へ増え、横はキャラの左が正、前は顔の向く側が正。
"""
import numpy as np
from doll import COLORS, EYE, EYE_ROW, SIDE_LOCK, curve, paint_eye, section, tips
from PIL import Image, ImageDraw

# ---- 設定画の置き方（自分の設定画を目盛りで読んで書き直す） ----
SIZE, TOP, WIDE = (680, 460), 28, 220            # 三面図の大きさ、その中での頭の上の行（表の行 0）、1 つの向きに使う幅
CENTERS = {"front": 120, "left": 340, "back": 560}            # 向きごとの、体の中心の列
ROWS = (TOP + 2, TOP + 404)                      # 比べる行の範囲（頭の上から足もと）
HEAD_SIZE, HEAD_SCALE, HEAD_AT = 480, 4, (15, 62)             # 頭部の図（正方形）の大きさ、三面図の何倍か、図の真ん中に来る所（前, 行）
PAPER = {"r": [236, 255], "g": [236, 255], "b": [236, 255], "r-g": [-8, 8], "r-b": [-8, 8], "g-b": [-8, 8]}      # 紙の色（明るくて、色味が無い）
GUIDES = [1, 1]                                  # 案内線の太さ（縦, 横）
IRIS, EYE_BOX = {"b": [150, 255], "b-r": [80, 255]}, [150, 205, 200, 275]      # 頭部の図の、瞳の色と、瞳のある枠
PROFILE_BOX = [60, 255, 290, 408]                # 頭部の図の、横顔の輪郭を読む枠（目の下から、顎の後ろまで）
PLACES = {"髪": (6, 12, 26, 24), "服": (-6, 212, 6, 226)}      # 色を比べる枠（中心からの横, 行）

# ---- 合成の設定画（自分の設定画があれば要らない） ----
# 部品ごとの表。行 → 正面から見た半分の幅と、横から見た前の端・後ろの端（頭の cheek は、鼻と唇の両わきの面）
TRUE = {
    "hair": {"row": [2, 3, 5, 9, 16, 26, 42, 60, 84, 110, 150, 185, 205, 214],
             "half": [0, 8.9, 15.3, 22.7, 30.6, 36.9, 41, 42, 42.5, 45, 46, 40, 26, 6],
             "front": [-8, -1, 5, 11, 16, 16, 10, 4, 0, -10, -16, -20, -26, -31],
             "back": [-8, -15.5, -21, -27.5, -34, -40, -44, -45, -43.5, -39, -36, -36, -35, -32]},
    "head": {"row": [14, 15, 18, 24, 34, 48, 56, 62, 68, 73, 75, 77.5, 81, 83.5, 86, 89, 92.5, 95, 96.5, 98, 100],
             "half": [0, 8, 15, 23, 30, 33.5, 34, 34, 33.5, 32.5, 32, 31, 29, 27.5, 25.5, 22.5, 18, 14, 12, 10.5, 10],
             "front": [2, 9, 16, 24, 31, 35.5, 35, 35.6, 38, 42, 41, 36.8, 38.6, 36.9, 37.8, 35.4, 36, 34, 31, 18, 10],
             "back": [2, -6, -13, -20, -27, -31, -31, -31, -30, -28.5, -28, -27, -25, -23, -21, -18.5, -15, -12, -11.5, -11, -11],
             "cheek": [2, 9, 16, 24, 31, 34.5, 34.4, 34, 33.7, 33.3, 33, 32.6, 31.8, 31, 30, 28.4, 26, 23, 20, 15, 10]},
    "dress": {"row": [106, 112, 120, 132, 160, 190, 215, 260, 330, 404],
              "half": [11, 22, 36, 43, 44, 36, 41, 54, 70, 80],
              "front": [9, 13, 17, 21, 25, 21, 26, 38, 54, 64],
              "back": [-12, -16, -19, -21, -21, -18, -24, -36, -50, -60]},
    "neck": {"row": [90, 114], "half": [10, 10], "front": [8, 8], "back": [-12, -12]},
    "bangs": {"row": [4, 7, 12, 20, 30, 42, 56, 80, 112],
              "half": [13, 20, 27.5, 34, 38, 40.2, 41, 41, 40], "front": [10, 18, 26, 33, 38, 40.5, 41.5, 41, 39]},
}
# わざと入れる読み違い。（部品, 列）→ 行ごとのずれ
MISREAD = {
    ("hair", "half"): {42: -4, 60: -7, 84: -8, 110: -6, 150: -3}, ("hair", "back"): {60: 4, 84: 9, 110: 11, 150: 7},
    ("dress", "half"): {160: 4, 190: 9, 215: 6, 330: -7, 404: -12}, ("dress", "front"): {190: 3, 215: 7, 260: 9, 330: 5},
    ("dress", "back"): {215: -4, 260: -8, 330: -6},
    ("head", "front"): {68: -1.4, 73: -2.6, 75: -2.7, 77.5: -2.7, 81: -2.8, 83.5: -2.8, 86: -2.9, 89: -3, 92.5: -3.2, 95: -3.2, 96.5: -3},
}


def first_reading():
    """読み違いの入った、最初の寸法の表。"""
    table = {part: {key: [float(v) for v in values] for key, values in rows.items()} for part, rows in TRUE.items()}
    for (part, key), wrong in MISREAD.items():
        for row, amount in wrong.items():
            table[part][key][table[part]["row"].index(row)] += amount
    return table


class Figure:
    """1 つの向きの図。中心の画素 centre に、体の origin（横か前, 行）が来る。左から見た図は、前が左を向く。"""

    def __init__(self, view, centre, origin, scale):
        self.view, self.centre, self.origin, self.scale = view, centre, origin, scale
        self.side = view == "left"

    def pixel(self, across, row):
        turn = -1 if self.side else 1
        return self.centre[0] + turn * (across - self.origin[0]) * self.scale, self.centre[1] + (row - self.origin[1]) * self.scale

    def outline(self, part, top=None, bottom=None):
        """表のとおりの輪郭（横か前, 行）。"""
        rows = TRUE[part]["row"]
        first, last = rows[0] if top is None else top, rows[-1] if bottom is None else bottom
        y = first + (last - first) * np.linspace(0, 1, 400) ** 1.6
        near, far = (curve(y, rows, TRUE[part][key]) for key in (("front", "back") if self.side else ("half", "half")))
        return [*zip(near, y, strict=True), *zip((far if self.side else -far)[::-1], y[::-1], strict=True)]

    def bangs(self):
        """前髪の板の輪郭: 毛先に沿って行き、端を上がり、上の辺を戻り、反対の端を下りる。"""
        a = np.linspace(0 if self.side else -SIDE_LOCK, SIDE_LOCK, 400)
        (first, last), top, points = tips(a[[0, -1]]), TRUE["bangs"]["row"][0], []
        for angle, y in ((a, tips(a)), (a[-1], np.linspace(last, top, 80)), (a[::-1], top), (a[0], np.linspace(top, first, 80))):
            points += zip(*np.broadcast_arrays(section(TRUE, "bangs", y, angle)[int(self.side)], y), strict=True)
        return points

    def shapes(self):
        """（色の名前, 輪郭）を、奥の物から順に。"""
        hair = ("hair", self.outline("hair"))
        if self.view == "front":
            yield hair
        yield "skin", self.outline("neck")
        yield "dress", self.outline("dress")
        yield "obi", self.outline("dress", 170, 204)
        yield "hem", self.outline("dress", 384, 404)
        if self.view != "back":
            turn = np.linspace(0, 2 * np.pi, 60)
            middle, wide = (float(curve(187.0, TRUE["dress"]["row"], TRUE["dress"]["front"])), 4) if self.side else (0, 9)
            yield "gold", [*zip(middle + wide * np.sin(turn), 187 + 9 * np.cos(turn), strict=True)]
            yield "skin", self.outline("head")
        if self.view != "front":
            yield hair
        if self.view != "back":
            yield "hair", self.bangs()

    def eyes(self):
        """目の（横か前, 行）と、横の縮み（横顔では細く見える）。"""
        if self.side:
            half = float(curve(EYE_ROW, TRUE["head"]["row"], TRUE["head"]["half"]))
            return [(float(section(TRUE, "head", EYE_ROW, np.arcsin(EYE / half))[1]), EYE_ROW, 0.42)]
        return [(side * EYE, EYE_ROW, 1.0) for side in (-1, 1)] if self.view == "front" else []


def draw(path, size, figures, marks=()):
    """図を 1 枚の絵に描く。marks は、案内線の行と文字。"""
    fine = 4                                     # 4 倍の大きさで描いて縮める
    image = Image.new("RGB", (size[0] * fine, size[1] * fine), (255, 255, 255))
    pen = ImageDraw.Draw(image)
    for figure in figures:
        for name, points in figure.shapes():
            ring = [tuple(fine * v for v in figure.pixel(*point)) for point in points]
            pen.polygon(ring, fill=COLORS[name])
            pen.line([*ring, *ring[:2]], fill=COLORS["ink"], width=round(1.7 * fine * figure.scale ** 0.3), joint="curve")
    rgb = np.asarray(image.resize(size, Image.Resampling.BOX)).astype(float)
    x, y = np.meshgrid(np.arange(size[0]) + 0.5, np.arange(size[1]) + 0.5)
    for figure in figures:
        for across, row, wide in figure.eyes():
            at = figure.pixel(across, row)
            rgb = paint_eye(rgb, x / figure.scale, y / figure.scale, (at[0] / figure.scale, at[1] / figure.scale), wide)
    image = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8))
    pen = ImageDraw.Draw(image)
    for row, text in marks:
        pen.line([(0, TOP + row), (size[0], TOP + row)], fill=(176, 184, 196))
        pen.text((12, TOP + row - 11), text, fill=(120, 128, 140))
    image.save(path)


def draw_sheets(body, head):
    """全身の三面図（案内線と文字つき）と、左から見た頭部の図を書く。"""
    draw(body, SIZE, [Figure(view, (cx, TOP), (0, 0), 1) for view, cx in CENTERS.items()],
         [(2, "TOP"), (62, "EYE"), (97, "CHIN"), (187, "WAIST"), (404, "FEET")])
    draw(head, (HEAD_SIZE, HEAD_SIZE), [Figure("left", (HEAD_SIZE / 2, HEAD_SIZE / 2), HEAD_AT, HEAD_SCALE)])
