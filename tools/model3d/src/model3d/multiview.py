"""何枚かの視点（正面・横・背面など、水平に回しただけの絵）から初期モデルを作る生成器の、手前と後の処理。

手前: 前景の高さをそろえ、同じ大きさの正方形に置く（視点ごとに切り出し方が違うと、生成器には体の大きさが変わって見えるため）。
向かい合う視点の輪郭を裏返して重ね、同じ姿勢の絵かを数で見る。
後: できたメッシュを同じ向きから描いた輪郭を、入力の輪郭と重ねる。
視点の向きは azimuth（度）。0 が正面、正でカメラがキャラの左（+X）へ回る（view_camera.py と同じ）。
"""
import numpy as np

from .io import ToolError

AZIMUTHS = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}


def foreground(pixels, name):
    """前景（アルファが 128 以上）の矩形 [左, 上, 右, 下)。"""
    solid = np.argwhere(pixels[:, :, 3] >= 128)
    if not len(solid):
        raise ToolError(f"視点 {name} の絵に前景がありません（背景を透明にした RGBA が要ります）")
    if (pixels[:, :, 3] >= 128).all():
        raise ToolError(f"視点 {name} の絵に透明な背景がありません（背景を切り抜いてください）")
    (top, left), (bottom, right) = solid.min(0), solid.max(0) + 1
    if bottom - top < 8:
        raise ToolError(f"視点 {name} の前景が小さすぎます（高さ {bottom - top} 画素）")
    return [int(left), int(top), int(right), int(bottom)]


def prepare(images, ratio=.85):
    """視点ごとの RGBA → 前景の高さをそろえて真ん中に置いた、同じ大きさの正方形の RGBA と、条件（倍率・矩形）。"""
    from PIL import Image
    boxes = {name: foreground(pixels, name) for name, pixels in images.items()}
    height = max(box[3] - box[1] for box in boxes.values())
    crops, rows = {}, {}
    for name, pixels in images.items():
        left, top, right, bottom = boxes[name]
        scale = height / (bottom - top)
        crop = pixels[top:bottom, left:right]
        if bottom - top != height:
            size = (max(1, round((right - left) * scale)), height)
            crop = np.asarray(Image.fromarray(crop, "RGBA").convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA"))
        crops[name] = crop
        rows[name] = {"box_xyxy": boxes[name], "scale": round(scale, 6), "width_over_height": round((right - left) / (bottom - top), 6)}
    side = int(np.ceil(max(height, max(crop.shape[1] for crop in crops.values())) / ratio))
    squares = {}
    for name, crop in crops.items():
        canvas = np.zeros((side, side, 4), np.uint8)
        y, x = (side - height) // 2, (side - crop.shape[1]) // 2
        canvas[y:y + height, x:x + crop.shape[1]] = crop
        squares[name] = canvas
    return squares, {"side": side, "foreground_height": height, "views": rows}


def overlap(a, b):
    """2 つの輪郭（真偽の絵）の、重なり ÷ 合わせた広さ。"""
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def opposite(squares, azimuths):
    """向かい合う視点の組ごとの、片方を裏返して重ねた輪郭の一致（正射影で同じ姿勢なら 1 に近い）。"""
    names = list(squares)
    return [{"views": [a, b], "overlap": round(overlap(squares[a][:, :, 3] >= 128, squares[b][:, ::-1, 3] >= 128), 4)}
            for i, a in enumerate(names) for b in names[i + 1:] if abs((azimuths[a] - azimuths[b]) % 360 - 180) < 1e-6]


def silhouette(points, triangles, azimuth, size):
    """メッシュを横（azimuth）から見た輪郭を、高さと横の真ん中をそろえた side 四方の絵にしたもの。"""
    from . import texture
    turn = np.radians(azimuth)
    flat = np.stack([points @ [np.cos(turn), np.sin(turn), 0], -points[:, 2]], 1)
    low, high = flat.min(0), flat.max(0)
    scale = size["foreground_height"] / max(high[1] - low[1], 1e-12)
    flat = (flat - (low + high) / 2) * scale + size["side"] / 2
    out = np.zeros((size["side"], size["side"]), bool)
    _, x, y, _ = texture.rasterize(flat[triangles], size["side"], size["side"])
    out[y, x] = True
    return out


def compare(mesh, squares, azimuths, size):
    """できたメッシュの輪郭と、入力の輪郭の一致（視点ごと）。左右を裏返した方がはっきり合う視点は mirrored。"""
    from .mesh import DEFAULT_AXES, transform
    points = (mesh if mesh.axes == DEFAULT_AXES else transform(mesh, to_axes=DEFAULT_AXES)).vertices
    triangles, rows = mesh.triangles()[0], []
    for name, pixels in squares.items():
        got, want = silhouette(points, triangles, azimuths[name], size), pixels[:, :, 3] >= 128
        straight, flipped = overlap(got, want), overlap(got[:, ::-1], want)
        rows.append({"view": name, "azimuth": azimuths[name], "overlap": round(straight, 4), "mirrored_overlap": round(flipped, 4),
                     "mirrored": bool(flipped > straight + .02)})
    return rows
