"""試しの人形: 寸法の表から、面と、塗りの絵を作る。別のキャラでは、このファイルを書き直す（回し方の demo.py はそのまま使える）。

長さは設定画の画素。行は頭の上が 0 で下へ増え、横はキャラの左が正、前は顔の向く側が正。表は、部品 → 行ごとの、正面から見た半分の幅（half）と、
横から見た前の端（front）・後ろの端（back）。
"""
import numpy as np

PX, FLOOR = 0.003, 404                           # 設定画の 1 画素が何 m か（設定画に身長が無いので、仮の値）と、足もとの行
EYE, EYE_ROW, LASH = 14.0, 62.0, 1.3             # 目の真ん中（横、行）と、まつ毛の太さ
SIDE_LOCK = 1.75                                 # 前髪の板が回り込む角度（ラジアン）。両脇は、顔の横に垂れる髪
LOFTS = {"dress": (64, 64), "hair": (72, 64), "head": (90, 72), "neck": (2, 24)}        # 筒の形の部品の、縦と周りの分け方
COLORS = {"skin": (250, 219, 201), "hair": (92, 70, 66), "dress": (92, 140, 158), "obi": (206, 112, 96), "hem": (243, 220, 178),
          "gold": (230, 184, 92), "iris": (44, 112, 196), "ink": (58, 40, 46), "brow": (70, 46, 48), "lip": (190, 92, 92)}
BANDS = {"dress": 384, "hair": 256, "bangs": 256, "head": 512, "neck": 32, "brow": 32, "clasp": 64}      # 塗りの絵の中の、部品ごとの帯の高さ
WIDTH, HEIGHT, MARGIN = 1024, sum(BANDS.values()), 4          # 塗りの絵の大きさと、帯の縁の塗り足し（画素）


def curve(y, rows, values):
    """表の行と行の間を、なめらかな 3 次の曲線でつなぐ。"""
    rows, values = np.asarray(rows, float), np.asarray(values, float)
    slope = np.gradient(values, rows)
    k = np.clip(np.searchsorted(rows, y, "right") - 1, 0, len(rows) - 2)
    step = rows[k + 1] - rows[k]
    t = np.clip((y - rows[k]) / step, 0, 1)
    return ((1 + 2 * t) * (1 - t) ** 2 * values[k] + t * (1 - t) ** 2 * step * slope[k]
            + t * t * (3 - 2 * t) * values[k + 1] + t * t * (t - 1) * step * slope[k + 1])


def section(table, part, y, angle):
    """部品の表面の点（横, 前）。angle は 0 が正面、正でキャラの左。頭だけは、鼻・唇・顎を、真ん中の狭い所で頬（cheek）より前へ出す。"""
    at = table[part]
    half, front = curve(y, at["row"], at["half"]), curve(y, at["row"], at.get("cheek", at["front"]))
    if part == "bangs":
        return half * np.sin(angle), front * np.cos(angle)
    back = curve(y, at["row"], at["back"])
    x, forward = half * np.sin(angle), (front + back) / 2 + (front - back) / 2 * np.cos(angle)
    if part == "head":
        ridge = np.maximum(curve(y, at["row"], at["front"]) - front, 0)
        forward = forward + ridge * np.exp(-(x / 7) ** 2) * (np.cos(angle) > 0)
    return x, forward


def tips(angle):
    """前髪の毛先の行。真ん中は 7 つの束の先、両脇は顔の横に垂れる髪。"""
    lock = 1 - np.abs(2 * np.mod(angle / 2.1 * 7 + 0.5, 1) - 1) ** 1.3
    side = np.clip((np.abs(angle) - 1.05) / 0.35, 0, 1)
    return (43 + 11 * lock) * (1 - side) + (100 + 8 * np.cos((np.abs(angle) - 1.5) * 9)) * side


# ---- 塗り（色の絵 1 枚。陰影と柄まで描く） ---------------------------------------------------------------------

def blend(base, color, cover):
    return base + (np.asarray(color, float) - base) * np.asarray(cover)[..., None]


def disc(x, y, at, radius):
    """楕円の中が 1、外が 0（縁は 1 画素弱でぼける）。"""
    far = np.hypot((x - at[0]) / radius[0], (y - at[1]) / radius[1])
    return np.clip((1 - far) * min(radius) * 2 + 0.5, 0, 1)


def paint_eye(rgb, x, y, at, wide):
    """目を 1 つ描く。wide は横の縮み。塗りの絵と設定画が、同じ絵柄を使う（置き場所は別々に決める）。"""
    cx, cy = at
    rgb = blend(rgb, COLORS["ink"], disc(x, y, (cx, cy - 0.7), (7.1 * wide, 6.4)) * (y < cy - 1))
    rgb = blend(rgb, (255, 252, 250), disc(x, y, (cx, cy + LASH / 2), (6.3 * wide, 6 - LASH / 2)))
    rgb = blend(rgb, COLORS["iris"], disc(x, y, (cx, cy + 0.4), (4.2 * wide, 5.4)))
    rgb = blend(rgb, (24, 48, 104), disc(x, y, (cx, cy), (2.0 * wide, 2.9)))
    return blend(rgb, (255, 255, 255), disc(x, y, (cx - 1.4 * wide, cy - 2.2), (1.3 * wide, 1.5)))


def paint(table):
    """部品の帯を縦に並べた、1 枚の色の絵。"""
    bands = []
    for part, height in BANDS.items():
        u, v = np.meshgrid((np.arange(WIDTH) + 0.5) / WIDTH, (np.arange(height) + 0.5 - MARGIN) / (height - 2 * MARGIN))
        angle = (u - 0.5) * 2 * np.pi
        first, last = (table[part]["row"][k] for k in (0, -1)) if part in table else (0, 1)
        y = first + np.clip(v, 0, 1) * (last - first)
        color = COLORS[{"head": "skin", "neck": "skin", "bangs": "hair", "clasp": "gold"}.get(part, part)]
        rgb = np.broadcast_to(np.asarray(color, float), (height, WIDTH, 3))
        if part == "dress":
            fold = np.cos(angle * 11 + np.sin(angle * 3)) ** 2 * np.clip((y - 200) / 160, 0, 1)
            rgb = blend(rgb * (1 - 0.16 * fold[..., None]), COLORS["hem"], np.clip((y - 384) * 2, 0, 1))
            rgb = blend(rgb, COLORS["obi"], np.clip(np.minimum(y - 170, 204 - y) * 2, 0, 1))
        elif part in ("hair", "bangs"):
            streak = 0.5 + 0.5 * np.sin(u * 190 + 2 * np.sin(u * 47))
            gloss = np.exp(-((y - 30 - 2 * np.sin(u * 60)) / 3.5) ** 2) * (0.35 + 0.65 * streak)
            rgb = blend(rgb * (0.94 + 0.08 * streak[..., None]), (196, 160, 140), 0.55 * gloss)
        elif part == "head":
            x, _ = section(table, part, y, angle)
            face = rgb
            for side in (-1, 1):
                face = blend(face, (240, 150, 140), 0.45 * np.exp(-((x - side * 21) / 7) ** 2 - ((y - 76) / 4.5) ** 2))
                face = paint_eye(face, x, y, (side * EYE, EYE_ROW), 1.0)
            face = blend(face, COLORS["lip"], np.clip(1.2 - np.abs(y - 83.5) * 1.6, 0, 1) * (np.abs(x) < 5))
            rgb = np.where(np.abs(angle[..., None]) < np.pi / 2, face, rgb)      # 後ろ頭には描かない
        bands.append(rgb)
    return np.clip(np.concatenate(bands) + 0.5, 0, 255).astype(np.uint8)


def gold(size=128):
    """帯留めの絵（look.lit の matcap が、面の向きで引く。真ん中がカメラを向いた面）。"""
    x, y = np.meshgrid(*(np.linspace(-1, 1, size),) * 2)
    light = np.clip(0.55 * np.sqrt(np.clip(1 - x * x - y * y, 0, 1)) - 0.35 * x - 0.55 * y, 0, 1)
    rgb = blend(np.broadcast_to((122.0, 74.0, 40.0), (size, size, 3)), COLORS["gold"], np.clip(light * 1.6, 0, 1))
    return np.clip(blend(rgb, (255, 247, 214), np.clip((light - 0.72) * 5, 0, 1)) + 0.5, 0, 255).astype(np.uint8)


# ---- 面 --------------------------------------------------------------------------------------------------

def quads(ids):
    """格子に並んだ頂点の番号から、四角形。行が下へ、列がキャラの左へ進む格子で、外が表になる。"""
    return np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], axis=-1).reshape(-1, 4)


def grid(shape):
    return np.arange(np.prod(shape)).reshape(shape)


def piece(part, x, forward, y, u, v, cells, line=1.0):
    """面の 1 枚。u・v は塗りの帯の中の場所（0〜1）、cells は四角形、line は輪郭線の太さの割合。"""
    x, forward, y, u, v, line = np.broadcast_arrays(x, forward, y, u, v, line)
    points = np.stack([x * PX, -forward * PX, (FLOOR - y) * PX], axis=-1).reshape(-1, 3)
    row = sum(BANDS[name] for name in list(BANDS)[:list(BANDS).index(part)]) + MARGIN + v * (BANDS[part] - 2 * MARGIN)
    tris = np.concatenate([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]])
    a, b, c = (points[tris[:, k]] for k in range(3))
    tris = tris[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12]      # 1 点に集まる所の、つぶれた三角形を除く
    return {"part": part, "vertices": points, "faces": tris, "uv": np.stack([u, 1 - row / HEIGHT], axis=-1).reshape(-1, 2), "line": line.ravel()}


def loft(table, part):
    """行ごとの断面をつないだ、筒の形の部品。"""
    down, around = LOFTS[part]
    first, last = table[part]["row"][0], table[part]["row"][-1]
    v, u = np.meshgrid(np.linspace(0, 1, down + 1) ** (1.6 if part in ("hair", "dress") else 1), np.linspace(0, 1, around + 1), indexing="ij")
    y = first + v * (last - first)                                     # 丸い頭の上と肩ほど、行を細かく
    x, forward = section(table, part, y, (u - 0.5) * 2 * np.pi)
    line = np.clip((last - y) / 30, 0.1, 1) if part == "hair" else 1.0  # 毛先ほど細い線
    return piece(part, x, forward, y, u, v, quads(grid(x.shape)), line)


def hem(table):
    """裾の底。頂点を分けて、裾の角がなまらないようにする。"""
    at, u = table["dress"], np.linspace(0, 1, LOFTS["dress"][1] + 1)
    x, forward = section(table, "dress", float(at["row"][-1]), (u - 0.5) * 2 * np.pi)
    middle, ring = (at["front"][-1] + at["back"][-1]) / 2, np.array([[1.0], [0.0]])
    return piece("dress", x * ring, middle + (forward - middle) * ring, float(at["row"][-1]), u, 1.0, quads(grid((2, len(u)))))


def bangs(table):
    """前髪: 毛先で切った、裏のある薄い板。"""
    angle, depth = np.linspace(-SIDE_LOCK, SIDE_LOCK, 113), np.linspace(0, 1, 10)[:, None]
    first, last = table["bangs"]["row"][0], table["bangs"]["row"][-1]
    y = first + (tips(angle) - first) * depth
    x, forward = section(table, "bangs", y, angle)
    thin = 1 - 1.4 / np.maximum(np.hypot(x, forward), 5)               # 裏は 1.4 画素だけ内側
    outer = grid(x.shape)
    inner = outer + x.size
    rim, back = (np.concatenate([ids[0], ids[1:, -1], ids[-1, -2::-1], ids[-2::-1, 0]]) for ids in (outer, inner))
    cells = np.concatenate([quads(outer), quads(inner)[:, ::-1], np.stack([rim[:-1], rim[1:], back[1:], back[:-1]], axis=-1)])
    return piece("bangs", np.stack([x, x * thin]), np.stack([forward, forward * thin]), y, angle / (2 * np.pi) + 0.5, (y - first) / (last - first),
                 cells, np.clip((1 - depth) / 0.3, 0.1, 1))


def brow(table, side):
    """眉: 額に沿う薄い板。前髪に隠れる（look.lit の over が、髪の上へ薄く透かす）。"""
    x, low = np.meshgrid(side * np.linspace(8, 20, 9)[::side], [0.0, 1.0])
    y = 48.5 + 0.02 * (np.abs(x) - 13) ** 2 + 2.2 * low * (1 - np.abs(np.abs(x) - 14) / 9)
    _, forward = section(table, "head", y, np.arcsin(x / curve(y, table["head"]["row"], table["head"]["half"])))
    return piece("brow", x, forward + 0.8, y, 0.5, 0.5, quads(grid(x.shape)))


def clasp(table):
    """帯留め: 前後につぶした球。"""
    lat, lon = np.meshgrid(np.linspace(0, np.pi, 9), np.linspace(-np.pi, np.pi, 17), indexing="ij")
    out = float(curve(187.0, table["dress"]["row"], table["dress"]["front"]))
    return piece("clasp", 9 * np.sin(lat) * np.sin(lon), out + 4 * np.sin(lat) * np.cos(lon), 187 - 9 * np.cos(lat), 0.5, 0.5, quads(grid(lat.shape)))


def build(table):
    """表 → 頂点（m。上が +Z、前が -Y）・三角形・uv・輪郭線の太さの割合と、部品 → 三角形の番号。"""
    pieces = [*(loft(table, part) for part in LOFTS), hem(table), bangs(table), brow(table, -1), brow(table, 1), clasp(table)]
    starts = np.cumsum([0, *(len(p["vertices"]) for p in pieces)])
    faces = np.concatenate([p["faces"] + start for p, start in zip(pieces, starts[:-1], strict=True)])
    owner = np.concatenate([np.full(len(p["faces"]), p["part"]) for p in pieces])
    used, corners = np.unique(faces, return_inverse=True)              # どの面も使わない点を除く
    made = {key: np.concatenate([p[key] for p in pieces])[used] for key in ("vertices", "uv", "line")}
    return {**made, "faces": corners.reshape(-1, 3), "parts": {part: np.flatnonzero(owner == part) for part in BANDS}}
