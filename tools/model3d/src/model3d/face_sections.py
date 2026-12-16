"""顔の高さごとに実際の三角形を切る。位置合わせ済みの別の面割りでも比較できる。"""
import math

import numpy as np

from .io import ToolError
from .mesh import _npz_arrays


def _skin(path, name):
    arrays = _npz_arrays(path, name, ["co", "tris"])
    co, tris = arrays["co"], arrays["tris"]
    if (co.ndim != 2 or co.shape[1] != 3 or not np.issubdtype(co.dtype, np.floating)
            or not len(co) or not np.isfinite(co).all()):
        raise ToolError(f"{name}: co は有限な頂点の位置 (N, 3) を m の浮動小数点数で指定してください")
    if (tris.ndim != 2 or tris.shape[1] != 3 or not np.issubdtype(tris.dtype, np.integer)
            or not len(tris) or tris.min() < 0 or tris.max() >= len(co)):
        raise ToolError(f"{name}: tris は存在する頂点番号の整数の三つ組 (F, 3) が必要です")
    with np.errstate(over="ignore"):
        mm = np.asarray(co, dtype=float) * 1000
    if not np.isfinite(mm).all():
        raise ToolError(f"{name}: mm に換算できない座標があります")
    z = mm[tris, 2]
    return mm, tris, z.min(axis=1), z.max(axis=1)


def _slice(skin, height):
    """XY の線分群。面をまたいで頂点を結ばない。面と重なる三角形は辺を残す。"""
    v, t, low, high = skin
    tri = v[t[(low <= height) & (height <= high)]]
    z = tri[:, :, 2]
    # 頂点がちょうど平面上なら上側に含める。両側に点がある三角形の交点は必ず二つ。
    cut = tri[(z < height).any(axis=1) & (z > height).any(axis=1)]
    end = np.roll(cut, -1, axis=1)
    crossing = (cut[:, :, 2] < height) != (end[:, :, 2] < height)
    a, b = cut[crossing], end[crossing]
    ratio = (height - a[:, 2]) / (b[:, 2] - a[:, 2])
    points = a[:, :2] + ratio[:, None] * (b[:, :2] - a[:, :2])

    # 二頂点とも平面上なら辺そのもの。頂点だけで触れる場合は断面を作らない。
    along = (z == height) & (np.roll(z, -1, axis=1) == height)
    edges = np.stack((tri[along], np.roll(tri, -1, axis=1)[along]), axis=1)[:, :, :2]
    return np.concatenate((points.reshape(-1, 2, 2), edges))


def _front(segments, x):
    """X を通る辺との交点のうち最前面。穴をまたぐ補間や近い頂点への吸着はしない。"""
    a, b = segments[:, 0], segments[:, 1]
    lo, hi = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
    hits = (lo <= x) & (x <= hi)
    if not hits.any():
        return None
    a, b = a[hits], b[hits]
    dx = b[:, 0] - a[:, 0]
    y = np.minimum(a[:, 1], b[:, 1])
    moving = dx != 0
    p, q = a[moving], b[moving]
    y[moving] = p[:, 1] + (x - p[:, 0]) / dx[moving] * (q[:, 1] - p[:, 1])
    return float(-y.min())


def _extent(segments, yaw):
    """正投影した画像の左右端。+90° では鼻先が画面の右に来る。"""
    if not len(segments):
        return None, None
    t = math.radians(yaw)
    u = segments.reshape(-1, 2) @ [0.0 if abs(yaw) == 90 else math.cos(t), -math.sin(t)]
    return float(u.min()), float(u.max())


def _pair(before, after):
    delta = None if before is None or after is None else after - before
    return {"before": before, "after": after, "delta": delta}


def _row(before, after, height, samples, angles):
    probes = [{"x": x, **_pair(_front(before, x), _front(after, x))} for x in samples]
    projections = []
    for angle in angles:
        left, right = _extent(before, angle)
        new_left, new_right = _extent(after, angle)
        projections.append({"angle_deg": angle, "left": _pair(left, new_left), "right": _pair(right, new_right)})
    return {"z_mm": height, "front_mm": probes, "outline_mm": projections}


def measure(before, after, heights, samples, angles, sheet=None):
    skins = [_skin(before, "before"), _skin(after, "after")]
    rows = []
    if sheet is not None:
        from .section_sheet import SectionSheet
        board = SectionSheet([skin[0] for skin in skins], len(heights), len(samples))
    for index, height in enumerate(heights):
        old, new = (_slice(skin, height) for skin in skins)
        row = _row(old, new, height, samples, angles)
        rows.append(row)
        if sheet is not None:
            board.add(index, row, old, new)
    if sheet is not None:
        board.save(sheet)

    missing = sum(point["delta"] is None for row in rows for point in row["front_mm"])
    return {
        "schema_version": "model3d-face-sections/0.1",
        "axes": {"front": "-Y", "up": "+Z", "right_at_zero": "+X"},
        "sections": rows, "missing_pairs": missing,
        "pass": None, "reason": "断面の前後差と投影端の比較です。造形と表情は同じ画角の絵でも確認してください。",
    }
