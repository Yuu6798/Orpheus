"""描画モード（乗算・スクリーンなど）。重なる色 top（乗算していない色）と不透明度 alpha を、下の画 below に掛ける。

    out = blend(below, top, alpha, "multiply", space="display")

below は線形 float32 (H, W, 3)。式は W3C Compositing and Blending Level 1 の分離できるモードと同じで、
out = below·(1 − alpha) + B(below, top)·alpha（下の画は不透明）。space: "display"（既定）は B を sRGB で符号化した値で計算して
線形へ戻す（画像ソフトの既定と同じ見え方）。"linear" は線形のまま計算する。重ねの割合（alpha）は、どちらも線形で掛ける。
"""
import numpy as np

from ..io import PipelineError
from .color import from_srgb_float, to_srgb_float

MODES = ("normal", "multiply", "screen", "overlay", "soft_light", "hard_light", "lighten", "darken", "add", "subtract", "difference",
         "color_dodge", "color_burn")


def _formula(b, s, mode):
    if mode == "multiply":
        return b * s
    if mode == "screen":
        return b + s - b * s
    if mode == "overlay":
        return np.where(b <= 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s))
    if mode == "hard_light":
        return np.where(s <= 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s))
    if mode == "soft_light":
        d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(np.maximum(b, 0)))
        return np.where(s <= 0.5, b - (1 - 2 * s) * b * (1 - b), b + (2 * s - 1) * (d - b))
    if mode == "lighten":
        return np.maximum(b, s)
    if mode == "darken":
        return np.minimum(b, s)
    if mode == "add":
        return b + s
    if mode == "subtract":
        return b - s
    if mode == "difference":
        return np.abs(b - s)
    if mode == "color_dodge":
        return np.where(b <= 0, 0, np.where(s >= 1, 1, np.minimum(1, b / np.maximum(1 - s, 1e-6))))
    if mode == "color_burn":
        return np.where(b >= 1, 1, np.where(s <= 0, 0, 1 - np.minimum(1, (1 - b) / np.maximum(s, 1e-6))))
    raise PipelineError(f"描画モードは {', '.join(MODES)} から選んでください: {mode}")


def blend(below, top, alpha, mode, space="display"):
    alpha = np.asarray(alpha, np.float32)
    alpha = alpha[..., None] if alpha.ndim == below.ndim - 1 else alpha
    if mode == "normal":
        mixed = top
    elif space == "linear":
        mixed = np.clip(_formula(below, top, mode), 0, None if mode == "add" else 1)
    else:
        mixed = from_srgb_float(_formula(to_srgb_float(below), to_srgb_float(top), mode).astype(np.float32))
    return (below + (mixed - below) * alpha).astype(np.float32)


def over(below, premult, alpha, mode, space="display"):
    """乗算済みの色 premult（線形）で重ねる。normal なら通常の over と同じ式。"""
    if mode == "normal":
        return premult + (np.float32(1.0) - alpha)[..., None] * below
    top = np.where(alpha[..., None] > 1e-6, premult / np.maximum(alpha, np.float32(1e-6))[..., None], np.float32(0))
    return blend(below, top.astype(np.float32), alpha, mode, space)
