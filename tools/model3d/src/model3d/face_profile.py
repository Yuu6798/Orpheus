"""横顔の設定画と、モデルを真横から描いた絵を、目の位置と「目から顎の下端まで」の長さでそろえ、鼻先・唇・顎先のずれを測る
（docs/model3d/sheet-match.md の「横顔を照らす」。numpy と Pillow だけ）。

どちらの絵も同じ手順で測る。長さは、目から顎の下端までの縦の距離を 1000 とした値。向きは forward（顔の向く側が正）と down（下が正）。
関数に渡す絵は、どれも顔が左を向いたもの（右向きの絵は、左右を返してから渡す）。
"""
import numpy as np

from .checkpoint import color_rule, save_picture, side_by_side
from .color_marks import largest_component
from .io import ToolError
from .sheet_match import RENDER_LINE, SHEET_LINE, fill_holes, framed

UNIT = 1000.0
LANDMARKS = ("nose", "subnasal", "upper_lip", "mouth", "lower_lip", "chin", "menton")   # 鼻先、鼻の下、上唇、口、下唇、顎先、顎の下端
TIPS = ("nose", "upper_lip", "chin")                       # 尖り具合（当てはめた円の半径）を出す所
LINE_LEVEL = 200                                           # 輪郭の線: R・G・B のいちばん小さい値がこれより暗い画素
PAPER_LEVEL = 235                                          # 下からの走査は、同じ値がこれ以上の画素（紙）から始める
INSIDE = (0.005, 0.010, 0.015)                             # 縁の内側の色を見る 3 点（枠の高さに対する割合）
SMOOTH, TIP_SPAN = 5.0, 28                                 # 輪郭のならし（標準偏差）と、円を当てはめる長さ（片側）
PROMINENCE, NOSE_CLEAR = 4.0, 40.0                         # くぼみに数える深さと、鼻先のすぐ下で数えない長さ
CUT = 0.03                                                 # 四角の前の端に、続けて人物がかかってよい長さ（目から顎に対する割合。細い案内線の分）
CANVAS, EYE_AT = (1180, 1560), (760, 300)                  # 重ねた絵の大きさと、目を置く位置（1 画素 = 1 単位）


def smoothed(values, sigma, mode):
    """ガウスのならし（標準偏差 sigma、4 倍で切る）。mode（numpy.pad の名前）: edge は端の値を、symmetric は折り返した値を外に置く。"""
    radius = int(4.0 * sigma + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return np.convolve(np.pad(np.asarray(values, float), radius, mode=mode), kernel / kernel.sum(), mode="valid")


def eye_centre(rgb, rule, box):
    """四角 box（左, 上, 右, 下。整数）の中で、瞳の色の決まり rule に入る画素のいちばん大きいかたまり（中の照りも含める）の重心。左上の角が 0。"""
    x0, y0, x1, y1 = box
    iris = largest_component(color_rule(rgb[y0:y1, x0:x1], rule))
    if iris is None:
        raise ToolError(f"eye の四角 {list(box)} の中に、瞳の色の画素がありません（四角と rule を確かめるか、位置を [x, y] で渡してください）")
    rows, columns = np.nonzero(fill_holes(iris)[0])
    return [float(columns.mean()) + x0 + 0.5, float(rows.mean()) + y0 + 0.5]


def _line(values, width):
    """紙の側から見て最初の線の真ん中（暗さの重心）と、その最初と最後の番号。width 画素より太い線は、外から width 画素だけを使う。最初の画素が
    もう暗ければ、枠を横切る線（高さをそろえる案内線など）なので None。"""
    dark = np.flatnonzero(values < LINE_LEVEL)
    if not len(dark) or dark[0] == 0:
        return None
    first = last = int(dark[0])
    while last + 1 < len(values) and values[last + 1] < LINE_LEVEL and last - first + 1 < width:
        last += 1
    weight = LINE_LEVEL - values[first:last + 1]
    return float((weight * np.arange(first, last + 1)).sum() / weight.sum()), first, last


def _crossing(values, level):
    """外から見て最初に level を越える位置（前の画素との間を比例で割る）。最初の画素がもう越えていれば None。"""
    over = np.flatnonzero(values > level)
    if not len(over) or over[0] == 0:
        return None
    k = int(over[0])
    return k - 1 + (level - values[k - 1]) / (values[k] - values[k - 1])


def _is_skin(colours, rule):
    return color_rule(np.rint(np.asarray(colours, float)).astype(int).reshape(-1, 1, 3), rule)[:, 0]


def line_scans(rgb, box, skin=None, line_width=3):
    """線で描いた横顔の、輪郭線の真ん中。四角の左の端から右へ、下の端から上へ走査する。skin があれば、線の色が決まりに入る点だけ（髪の線を外す）。
    戻り: 横の走査の点、下からの走査の点（どちらも [x, y]）。"""
    x0, y0, x1, y1 = box
    part = rgb[y0:y1, x0:x1].astype(np.float64)
    dark = part.min(axis=2)
    across, under = [], []
    for y in range(len(part)):
        found = _line(dark[y], line_width)
        if found and (skin is None or _is_skin(part[y, found[1]:found[2] + 1].mean(axis=0), skin)[0]):
            across.append((x0 + found[0] + 0.5, y0 + y + 0.5))
    for x in range(part.shape[1]):
        found = _line(dark[::-1, x], line_width) if dark[-1, x] >= PAPER_LEVEL else None
        if found:
            under.append((x0 + x + 0.5, y1 - 0.5 - found[0]))
    return np.array(across).reshape(-1, 2), np.array(under).reshape(-1, 2)


def fill_scans(rgb, cover, box, skin=None, level=0.5):
    """塗った絵の横顔の、人物の縁。cover は人物の割合（0〜1）で、level を越える所を画素の間まで読む。skin があれば、縁から INSIDE だけ内側の 3 点の
    うち 2 点以上が、人物の中で、決まりに入る点だけ（髪の縁を外す。口の線のような細い線は残る）。戻りは line_scans と同じ。"""
    x0, y0, x1, y1 = box
    height, width = cover.shape
    steps = [max(1, round(part * (y1 - y0))) for part in INSIDE]
    across, under = [], []

    def keep(points):
        if skin is None:
            return True
        spots = [(min(max(y, 0), height - 1), min(max(x, 0), width - 1)) for x, y in points]
        return sum(cover[s] > level and bool(ok) for s, ok in zip(spots, _is_skin([rgb[s] for s in spots], skin), strict=True)) > 1

    for y in range(y0, y1):
        found = _crossing(cover[y, x0:x1], level)
        if found is not None and keep([(round(x0 + found) + k, y) for k in steps]):
            across.append((x0 + found + 0.5, y + 0.5))
    for x in range(x0, x1):
        found = _crossing(cover[y0:y1, x][::-1], level)
        if found is not None and keep([(x, round(y1 - 1 - found) - k) for k in steps]):
            under.append((x + 0.5, y1 - 0.5 - found))
    return np.array(across).reshape(-1, 2), np.array(under).reshape(-1, 2)


def joined(across, under):
    """横の走査の点（額から顎先）と、下からの走査の点（顎の裏）を、1 本の線にまとめる。輪郭が走査の向きに寝ている所は当てにならないので、傾きが
    45 度を越える所で受け渡す。顎の下で、走査が首や髪に当たって飛ぶ所から先は捨てる。"""
    if len(across) < 20:
        raise ToolError(f"横顔の輪郭が {len(across)} 行しか読めません（box・edge・skin と、顔の向き facing を確かめてください）")
    across, under = across[np.argsort(across[:, 1])], under[np.argsort(under[:, 0])]
    if len(under):
        across = across[across[:, 1] <= under[:, 1].max()]                   # 顎の下端の線の、真ん中より下の太さは数えない
    span, half = np.ptp(across[:, 1]), len(across) // 2
    jump = np.flatnonzero(np.diff(across[half:, 0]) > 0.04 * span)
    if len(jump):
        across = across[:half + jump[0] + 1]
    slope = np.gradient(smoothed(across[:, 0], 2.0, "symmetric"), across[:, 1])
    cut = len(across)
    while cut > 2 and slope[cut - 1] > 1.0:
        cut -= 1
    front = across[:cut]
    under = under[under[:, 0] > front[-1, 0] + 0.25]
    if len(under) > 1:
        jump = np.flatnonzero(np.abs(np.diff(under[:, 1])) > 0.035 * np.ptp(across[:, 1]))
        if len(jump):
            under = under[:jump[0] + 1]
    return np.vstack([front, under])


def even(line, step=1.0):
    """折れ線を、線に沿って step おきの点にする。"""
    line = line[np.concatenate([[True], np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-6])]
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.arange(0.0, along[-1], step)
    return np.stack([np.interp(at, along, line[:, 0]), np.interp(at, along, line[:, 1])], axis=1)


def in_front(points, a, b):
    """上の点 a から下の点 b への直線より、点が前へどれだけ出ているか。"""
    d = (b - a) / np.linalg.norm(b - a)
    return (points - a) @ np.array([d[1], -d[0]])


def dents(values, depth):
    """値の列を前からたどり、depth より大きく折り返した谷の番号を順に返す。"""
    low = high = 0
    out, going = [], None
    for k in range(1, len(values)):
        low, high = (k if values[k] < values[low] else low), (k if values[k] > values[high] else high)
        if going != "up" and values[k] - values[low] > depth:
            out.append(low)
            going, high = "up", k
        elif going != "down" and values[high] - values[k] > depth:
            going, low = "down", k
    return out


def landmarks(profile):
    """横顔の線（[forward, down]、上から順）の、鼻先・鼻の下・上唇・口・下唇・顎先・顎の下端。

    鼻先 = 目と顎の間でいちばん前の点。顎先 = 顎のまわりで前下 45 度にいちばん出た点。鼻の下・口 = 鼻先と顎先を結ぶ線からの引っ込みの、上から
    1 つ目と 2 つ目の谷。上唇・下唇 = 鼻の下と口、口と顎先を結ぶ線から、いちばん前へ出た点。"""
    p = even(profile)
    p = np.stack([smoothed(p[:, 0], SMOOTH, "edge"), smoothed(p[:, 1], SMOOTH, "edge")], axis=1)
    forward, down = p[:, 0], p[:, 1]
    menton = int(np.argmax(down))
    nose_zone = (np.arange(len(p)) <= menton) & (down > 100) & (down < 650)
    if not nose_zone.any() or not (down > 780).any():
        raise ToolError("横顔の輪郭に、鼻か顎の高さの点がありません（box が、目の下から顎の裏までを含むか確かめてください）")
    nose = int(np.argmax(np.where(nose_zone, forward, -np.inf)))
    chin = int(np.argmax(np.where(down > 780, forward + down, -np.inf)))
    if chin - nose < 10:
        raise ToolError("鼻先と顎先の間の輪郭が読めません（facing と box を確かめてください）")
    valleys = [nose + k for k in dents(in_front(p[nose:chin + 1], p[nose], p[chin]), PROMINENCE) if down[nose + k] > down[nose] + NOSE_CLEAR]
    if len(valleys) < 2:
        raise ToolError(f"横顔の輪郭に、鼻の下と口の 2 つのくぼみが見つかりません（見つかった数 {len(valleys)}。口を閉じた絵か、box と edge を確かめてください）")
    subnasal, mouth = valleys[:2]
    upper = subnasal + int(np.argmax(in_front(p[subnasal:mouth + 1], p[subnasal], p[mouth])))
    lower = mouth + int(np.argmax(in_front(p[mouth:chin + 1], p[mouth], p[chin])))
    return {name: [float(forward[k]), float(down[k])] for name, k in zip(LANDMARKS, (nose, subnasal, upper, mouth, lower, chin, menton), strict=True)}


def tip_radius(profile, at):
    """点 at のまわり（線に沿って ±TIP_SPAN）に当てはめた円の半径。小さいほど尖っている。"""
    p = even(profile)
    k = int(np.argmin(np.linalg.norm(p - np.asarray(at), axis=1)))
    q = p[max(k - TIP_SPAN, 0):k + TIP_SPAN + 1]
    x, y, rest = np.linalg.lstsq(np.column_stack([2 * q, np.ones(len(q))]), (q ** 2).sum(axis=1), rcond=None)[0]
    return float(np.sqrt(max(rest + x ** 2 + y ** 2, 0.0)))


def measure(line, eye):
    """輪郭の線（画素）と目の位置から、1000 分率にした線（profile）・目印（marks）・尖り具合（radius）・1 画素が何単位か（scale）。"""
    chin = float(line[:, 1].max())
    if chin <= eye[1]:
        raise ToolError(f"顎の下端（{chin:.1f} 行）が目（{eye[1]:.1f} 行）より下にありません（eye と box を確かめてください）")
    scale = UNIT / (chin - eye[1])
    profile = np.stack([(eye[0] - line[:, 0]) * scale, (line[:, 1] - eye[1]) * scale], axis=1)
    marks = landmarks(profile)
    return {"profile": profile, "marks": marks, "radius": {name: tip_radius(profile, marks[name]) for name in TIPS}, "scale": scale}


def check_front(rgb, on, box, skin, eye, scale, where):
    """四角の前の端（左）に顔がかかっている行は、外から見た縁が無いので読み飛ばされ、鼻先などが欠けたまま測れてしまう。目から顎までの行に、
    CUT より長く続けてかかっている所があれば止める。on は、端の画素が人物か（行ごと）。skin があれば、その色が決まりに入る行だけを見る（端を
    横切る髪は、もともと輪郭から外してある）。"""
    rows = slice(max(box[1], int(eye[1])), min(box[3], int(eye[1] + UNIT / scale)))
    hit = on[rows] if skin is None else on[rows] & _is_skin(rgb[rows, box[0]], skin)
    turns = np.flatnonzero(np.diff(np.concatenate([[0], hit.astype(int), [0]])))                      # かかり始めと終わりが交互に並ぶ
    cut = int((turns[1::2] - turns[::2]).max(initial=0))
    if cut > CUT * UNIT / scale:
        raise ToolError(f"{where}: 顔が box の前の端にかかっています（{cut} 行）。box を、顔の前へ広げてください（紙に色があるなら、紙の決まり paper も）")


def draw_profiles(pictures, measured, eyes, mirrored, path):
    """[設定画 | 描いた絵 | 半分ずつ重ねた絵]。目の位置と、目から顎の下端までの長さをそろえてある。重ねた絵の輪郭と印は、設定画が青・描いた絵が赤、
    数は描いた絵 − 設定画（前へ、下へ）。mirrored なら、右向きの元の絵の向きに戻す。"""
    from PIL import Image, ImageDraw, ImageFont
    width, height = CANVAS
    placed = []
    for rgb, got, eye in zip(pictures, measured, eyes, strict=True):
        centre = [eye[0] + (width / 2 - EYE_AT[0]) / got["scale"], eye[1] + (height / 2 - EYE_AT[1]) / got["scale"]]
        cut = framed(rgb, None, {"center": centre, "height": height / got["scale"]}, CANVAS)[0]
        placed.append(cut[:, ::-1] if mirrored else cut)
    image = Image.fromarray(((placed[0].astype(np.uint16) + placed[1]) // 2).astype(np.uint8))
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=24)

    def spot(point):
        x = EYE_AT[0] - point[0]
        return (width - x if mirrored else x), EYE_AT[1] + point[1]

    for got, colour in zip(measured, (SHEET_LINE, RENDER_LINE), strict=True):
        draw.line([spot(p) for p in got["profile"]], fill=colour, width=2)
        for name in LANDMARKS:
            x, y = spot(got["marks"][name])
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=colour, width=3)
    ex, ey = spot((0, 0))
    draw.line([(ex - 16, ey), (ex + 16, ey)], fill=(0, 140, 0), width=2)
    draw.line([(ex, ey - 16), (ex, ey + 16)], fill=(0, 140, 0), width=2)
    for name in LANDMARKS:
        sheet, render = (got["marks"][name] for got in measured)
        text = f"{name}  {render[0] - sheet[0]:+.0f}, {render[1] - sheet[1]:+.0f}"
        x, y = spot(sheet)
        room = draw.textlength(text, font=font) + 24
        draw.text((x + 24 if mirrored else x - room, y + (4 if name == "menton" else -14)), text, fill=(30, 30, 30), font=font, stroke_width=3, stroke_fill=(255, 255, 255))
    save_picture(Image.fromarray(side_by_side([*placed, np.asarray(image)])), path)
