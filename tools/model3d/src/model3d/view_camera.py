"""テクスチャの投影と描画の視点のうち、座標軸に沿わないもの（斜めの正射影と、遠近のあるカメラ）。texture.check_view から使う。

- 斜めの正射影: {"azimuth", "elevation", "target", "span", "size", "roll_deg"}。向きは狙う点 target から見たカメラの側で、azimuth 0 が正面（-Y）、
  正でキャラの左（+X）へ回り、elevation は正で上（blender_adapter/face_sheet.py と同じ約束。度）。span は画像の高さに当たる長さ。
- 遠近のあるカメラ: {"eye", "target", "fov_deg", "size", "roll_deg"}。fov_deg は画像の高さに当たる画角。
- どちらも target が画像の真ん中。roll_deg（任意）は、画像を時計回りに回す角度。長さはメッシュの単位、上は +Z。
- 遠近のあるカメラの奥行きは -1/距離で持つ（画面の上で線形なので、正射影と同じ z バッファと奥行きの平面が使える。小さいほど手前なのも同じ）。
  許容差などで長さが要るときは metres で距離に戻す。
"""
import math
from dataclasses import dataclass

import numpy as np

from .io import ToolError

ORTHOGRAPHIC = ("azimuth", "elevation", "target", "span", "size")
PERSPECTIVE = ("eye", "target", "fov_deg", "size")


@dataclass(frozen=True)
class Camera:
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    scale: float                      # 正射影は 1 m あたりの画素、遠近は 距離 1 の面での 1 m あたりの画素
    center: np.ndarray                # 画像の真ん中の [右, 上]（遠近は使わない）
    size: tuple
    eye: np.ndarray | None = None     # 遠近のあるカメラの位置


def is_free(view):
    return isinstance(view, dict) and "from" not in view and ("azimuth" in view or "eye" in view)


def _numbers(view, key, length=None):
    value = view.get(key)
    items = value if length else [value]
    if (length and (not isinstance(value, (list, tuple)) or len(value) != length)) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in items):
        raise ToolError(f"view.{key} は{f' {length} 個の' if length else ''}有限の数にしてください: {value!r}")
    return np.asarray(value, dtype=np.float64) if length else float(value)


def camera(view):
    """斜めの正射影か、遠近のあるカメラの視点を確かめて Camera にする。"""
    keys = PERSPECTIVE if "eye" in view else ORTHOGRAPHIC
    if set(view) - {"roll_deg"} != set(keys):
        raise ToolError(f"view のキーは、斜めの正射影なら {', '.join(ORTHOGRAPHIC)}、遠近のあるカメラなら {', '.join(PERSPECTIVE)}"
                        f"（どちらも roll_deg は任意）にしてください: {sorted(view)}")
    size = view["size"]
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 16384 for v in size)):
        raise ToolError(f"view.size は [幅, 高さ]（1〜16384 の整数）にしてください: {size!r}")
    target, eye = _numbers(view, "target", 3), None
    if "eye" in view:
        eye, fov = _numbers(view, "eye", 3), _numbers(view, "fov_deg")
        if not 0 < fov < 170:
            raise ToolError(f"view.fov_deg は 0 より大きく 170 未満にしてください: {fov:g}")
        forward = target - eye
        scale = size[1] / (2 * math.tan(math.radians(fov) / 2))
    else:
        azimuth, elevation, span = (_numbers(view, key) for key in ("azimuth", "elevation", "span"))
        if not -90 <= elevation <= 90 or span <= 0:
            raise ToolError(f"view.elevation は -90〜90、view.span は 0 より大きくしてください: {elevation:g}、{span:g}")
        a, e = math.radians(azimuth), math.radians(elevation)
        forward = -np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        scale = size[1] / span
    length = float(np.linalg.norm(forward))
    if length < 1e-9:
        raise ToolError("view.eye と view.target が同じ所にあります")
    forward = forward / length
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:                      # 真上・真下: 正面から前へ倒した向き（画像の右は azimuth で決まる）
        turn = math.radians(view.get("azimuth", 0.0))
        right = np.array([math.cos(turn), math.sin(turn), 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    if "roll_deg" in view:
        roll = math.radians(_numbers(view, "roll_deg"))
        right, up = math.cos(roll) * right + math.sin(roll) * up, -math.sin(roll) * right + math.cos(roll) * up
    return Camera(right, up, forward, scale, np.array([target @ right, target @ up]), (int(size[0]), int(size[1])), eye)


def perspective_points(points, cam):
    """遠近のあるカメラでの画素の座標 (N,2) と奥行き -1/距離 (N,)。カメラの面より後ろの点があれば止める。"""
    local = points - cam.eye
    away = local @ cam.forward
    if len(away) and away.min() <= 1e-6:
        raise ToolError(f"カメラの位置より後ろにある頂点が {int((away <= 1e-6).sum())} 個あります（eye を離すか、写す部品だけのメッシュにしてください）")
    x = local @ cam.right / away * cam.scale + cam.size[0] / 2
    y = cam.size[1] / 2 - local @ cam.up / away * cam.scale
    return np.stack([x, y], axis=1), -1.0 / away


def metres(depth, cam):
    """奥行きを長さにする（正射影はそのまま。遠近は -1/距離 → 距離。面の平面が届かない所と、面の無い所は inf）。"""
    if cam.eye is None:
        return depth
    with np.errstate(divide="ignore"):
        return np.where((depth < 0) & np.isfinite(depth), -1.0 / np.where(depth < 0, depth, -1.0), np.inf)


def facing_cosine(normal, surface, cam):
    """面の向きの余弦（1 でカメラを向く）。遠近では、点ごとにカメラへの向きで測る。"""
    if cam.eye is None:
        return -(normal @ cam.forward)
    toward = cam.eye - surface
    return (normal * toward).sum(axis=1) / np.maximum(np.linalg.norm(toward, axis=1), 1e-12)
