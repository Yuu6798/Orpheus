"""設定画と、モデルを同じ向きから描いた絵を照らす（docs/model3d/sheet-match.md。numpy と Pillow だけ）。

数と絵を出すだけで、良し悪しは決めない。長さは設定画の画素と、測った範囲の高さに対する割合（%）で出す。
"""
import numpy as np

from .checkpoint import ALPHA_MIN, open_mask, outline, person_mask, save_picture, side_by_side
from .color_marks import components, largest_component
from .io import ToolError

PAPER = {"r": [236, 255], "g": [236, 255], "b": [236, 255], "r-g": [-8, 8], "r-b": [-8, 8], "g-b": [-8, 8]}   # 設定画の紙: 明るくて、色味が無い
SHEET_LINE, RENDER_LINE = (0, 150, 255), (235, 30, 30)       # 重ねた絵の輪郭の色（設定画、描いた絵）
APART = 0.05                                                 # 離れた所を挙げるとき、前に挙げた所から、測った範囲の高さのこの割合までは飛ばす


def on_paper(rgb, alpha):
    """透けのある絵を白い紙に重ねた色。透けの無い絵はそのまま。"""
    if alpha is None:
        return rgb
    cover = alpha[:, :, None].astype(np.uint32)
    return ((rgb * cover + 255 * (255 - cover) + 127) // 255).astype(np.uint8)


def framed(rgb, alpha, at, size):
    """設定画のうち、描いた絵の枠に当たる所を、描いた絵の大きさ size（幅、高さ）で切り出す。at の center が枠の真ん中、height が枠の縦の長さ。
    戻り: RGB、透け（無ければ None）、設定画の中の画素か、倍率（設定画の 1 画素が何画素か）、枠の左上（設定画の画素）。"""
    from PIL import Image
    width, height = size
    scale = height / at["height"]
    left, top = at["center"][0] - width / scale / 2, at["center"][1] - at["height"] / 2
    right, bottom = left + width / scale, top + at["height"]
    rows, columns = rgb.shape[:2]
    if right <= 0 or bottom <= 0 or left >= columns or top >= rows:
        raise ToolError(f"at の枠（左 {left:g}・上 {top:g}・右 {right:g}・下 {bottom:g}）が設定画（{columns} × {rows}）の外です")
    (above, below), (before, after) = pad = [(int(np.ceil(max(0.0, -low))), int(np.ceil(max(0.0, high - full))))
                                             for low, high, full in ((top, bottom, rows), (left, right, columns))]
    if (rows + above + below) * (columns + before + after) > 10 ** 8:
        raise ToolError(f"at の枠が、設定画（{columns} × {rows}）に比べて大きすぎます（height は、描いた絵の縦が設定画の何画素ぶんか）: {at}")
    box = (left + before, top + above, right + before, bottom + above)

    def cut(data, fill):
        padded = np.pad(data, pad + [(0, 0)] * (data.ndim - 2), constant_values=fill)
        return np.asarray(Image.fromarray(padded).resize((width, height), Image.Resampling.BICUBIC, box=box)).copy()

    x, y = (np.arange(width) + 0.5) / scale + left, (np.arange(height) + 0.5) / scale + top
    inside = ((y >= 0) & (y < rows))[:, None] & ((x >= 0) & (x < columns))[None, :]
    return cut(rgb, 255), None if alpha is None else cut(alpha, 0), inside, scale, (left, top)


def fill_holes(mask, area=None):
    """人物の中の穴（絵の端につながらない、人物でない所。肌の照りや白目は、紙と同じ色なので穴になる）をふさぐ。area があれば、その画素の数より
    小さい穴だけ。戻り: 人物の画素、ふさいだ穴の広さ（画素の数）。"""
    labels, count = components(~mask, diagonal=False)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    hole = np.ones(count + 1, bool) if area is None else areas < area
    hole[0] = False
    hole[np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = False
    return mask | hole[labels], areas[hole]


def sheet_figure(rgb, alpha, inside, scale, paper=None, guide_lines=None):
    """設定画の人物の画素と、使った決め方。紙の色でない画素（alpha があれば、透けていない画素）から、guide_lines（縦の線の太さ・横の線の
    太さ。設定画の画素）までの案内線を消し、いちばん大きいかたまりだけを残す（文字や、隣の向きの絵を外す）。
    どちらで見分けるかは、枠で切り出す前の絵で決めて渡す（枠が絵の外へ出ると、足した余白が透けて見え、切り出した後では決められない）。"""
    from PIL import Image, ImageFilter
    smooth = np.asarray(Image.fromarray(rgb).filter(ImageFilter.MedianFilter(3)))
    mask, used = person_mask(smooth, alpha, "color" if alpha is None else "alpha", paper or PAPER, ALPHA_MIN)
    mask = mask & inside
    if guide_lines:
        across, down = (int(width * scale) + 1 for width in guide_lines)      # 線より太い、いちばん小さい奇数の四角で開く
        mask = open_mask(mask, (across + 1 - across % 2, down + 1 - down % 2))
    figure = largest_component(mask)
    if figure is None:
        raise ToolError("設定画の枠の中に人物の画素がありません（at の位置と、paper の色の決まりを確かめてください）")
    return figure, used


def _edge(mask):
    rows, columns = np.nonzero(outline(mask, 1))
    return np.column_stack([columns, rows])


def _gap(points, others):
    """輪郭の点ごとの、相手の輪郭のいちばん近い点までの距離（画素）。点が無ければ空。"""
    from .spatial import nearest
    if not len(points):
        return np.zeros(0)
    others, points = (np.column_stack([p, np.zeros(len(p))]) for p in (others, points))
    return nearest(others, points, cell=8.0)[1]


def match(sheet, render, rows, scale, origin, span, spots=5):
    """同じ枠の 2 つの人物の画素の、行 rows（始まり、終わりの次）の中での、重なり（両方の画素 ÷ どちらかの画素）と、輪郭どうしの離れ方。
    origin は枠の左上（設定画の画素）、span は割合の分母（設定画の画素）。離れ方は、範囲の中の輪郭の点から、相手の輪郭の（範囲の外も含めた）
    いちばん近い点までの距離で、どちらの輪郭からも測って一緒にした値。範囲の中に片方の輪郭しか無くても（足が長い、など）測る。"""
    from .multiview import overlap
    whole = _edge(render), _edge(sheet)
    edges = [edge[(edge[:, 1] >= rows[0]) & (edge[:, 1] < rows[1])] for edge in whole]
    points = np.concatenate(edges)
    if not len(points) or not all(len(edge) for edge in whole):
        raise ToolError("比べる範囲に輪郭がありません（rows と、2 つの絵の人物の画素を確かめてください）")
    far = np.concatenate([_gap(edges[0], whole[1]), _gap(edges[1], whole[0])]) / scale
    x, y = points.T
    outside = np.where(np.arange(len(points)) < len(edges[0]), ~sheet[y, x], render[y, x])      # 描いた絵の方が外へ出ているか
    left, worst = far.copy(), []
    while len(worst) < spots and left.max() > 0:
        k = int(np.argmax(left))
        worst.append({"at": [round(float(v), 1) for v in (points[k] + 0.5) / scale + origin], "distance_px": round(float(far[k]), 3),
                      "percent": round(float(far[k] / span * 100), 3), "outer": "render" if outside[k] else "sheet"})
        left[np.linalg.norm(points - points[k], axis=1) < APART * span * scale] = 0
    values = {"mean": far.mean(), "p95": np.percentile(far, 95), "max": far.max()}
    return {"overlap": round(overlap(*(mask[slice(*rows)] for mask in (sheet, render))), 4), "span_px": round(float(span), 3),
            "distance": {**{f"{key}_px": round(float(v), 3) for key, v in values.items()},
                         **{f"{key}_percent": round(float(v / span * 100), 3) for key, v in values.items()}}, "worst": worst}


def place_colours(pictures, masks, places, scale, origin):
    """名前を付けた四角（設定画の画素）ごとの、色の平均（L*a*b*。設定画、描いた絵）と差（ΔE*ab）。figure は、四角のうち人物の画素の割合。"""
    from .texture import rgb_to_lab
    height, width = masks[0].shape
    out = {}
    for name, (x0, y0, x1, y1) in places.items():
        rows, columns = (slice(round((a - o) * scale), round((b - o) * scale)) for a, b, o in ((y0, y1, origin[1]), (x0, x1, origin[0])))
        if not (0 <= rows.start < rows.stop <= height and 0 <= columns.start < columns.stop <= width):
            raise ToolError(f"places.{name} の四角 {[x0, y0, x1, y1]} が、比べる枠の外か、1 画素より小さいです")
        sheet, render = (rgb_to_lab(p[rows, columns]).reshape(-1, 3).mean(axis=0) for p in pictures)
        out[name] = {"sheet": [round(float(v), 1) for v in sheet], "render": [round(float(v), 1) for v in render],
                     "difference": round(float(np.linalg.norm(sheet - render)), 2), "figure": [round(float(m[rows, columns].mean()), 3) for m in masks]}
    return out


def draw_match(pictures, masks, rows, worst, scale, origin, path):
    """[設定画 | 描いた絵 | 半分ずつ重ねた絵]。重ねた絵の輪郭は、設定画が青・描いた絵が赤。離れた所に番号、測った範囲の端 rows に灰色の線。"""
    from PIL import Image, ImageDraw, ImageFont
    both = ((pictures[0].astype(np.uint16) + pictures[1]) // 2).astype(np.uint8)
    for mask, colour in zip(masks, (SHEET_LINE, RENDER_LINE), strict=True):
        both[outline(mask)] = colour
    image = Image.fromarray(both)
    draw = ImageDraw.Draw(image)
    size = max(12, image.height // 60)
    font = ImageFont.load_default(size=size)
    for y in rows:
        draw.line([(0, y), (image.width, y)], fill=(160, 160, 160), width=1)
    for k, spot in enumerate(worst):
        x, y = ((v - o) * scale for v, o in zip(spot["at"], origin, strict=True))
        for grow, colour, width in ((2, (255, 255, 255), 6), (0, (30, 30, 30), 2)):                # 暗い髪の上でも読めるように、白い縁を付ける
            r = size * 0.7 + grow
            draw.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=width)
        draw.text((x + size, y - size), str(k + 1), fill=(30, 30, 30), font=font, stroke_width=3, stroke_fill=(255, 255, 255))
    save_picture(Image.fromarray(side_by_side([*pictures, np.asarray(image)])), path)
