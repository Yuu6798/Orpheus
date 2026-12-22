"""書き出しの色の変換（encode_formats が使う）。表示の値（sRGB で符号化・BT.709 の原色）→ Display P3・PQ・HLG の信号。"""
import numpy as np

from .encode_formats import SDR_WHITE_NITS

_TO_2020 = np.array([[0.627404, 0.329283, 0.043313], [0.069097, 0.919540, 0.011362], [0.016391, 0.088013, 0.895595]], np.float32)
_TO_P3 = np.array([[0.822462, 0.177538, 0.0], [0.033194, 0.966806, 0.0], [0.017083, 0.072397, 0.910520]], np.float32)


def to16(display):
    """表示の値（0..255。float32 か uint8）→ uint16（0..65535。四捨五入）。"""
    return (display * np.float32(257.0) + np.float32(0.5)).astype(np.uint16)


def decode(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((np.maximum(x, 0) + 0.055) / 1.055, 2.4)).astype(np.float32)


def encode(x):
    x = np.maximum(x, 0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def pq(nits):
    """輝度（cd/m²）→ SMPTE ST 2084 の信号 0..1。"""
    y = np.power(np.clip(np.asarray(nits, np.float64) / 10000.0, 0, 1), 0.1593017578125)
    return np.power((0.8359375 + 18.8515625 * y) / (1 + 18.6875 * y), 78.84375).astype(np.float32)


def hlg(nits_rgb, peak=1000.0):
    """表示の光（cd/m²、BT.2020 の線形 RGB）→ BT.2100 HLG の信号。peak の表示（γ = 1.2）を仮定して OOTF を戻す。"""
    light = np.asarray(nits_rgb, np.float64) / peak
    luma = light @ np.array([0.2627, 0.6780, 0.0593])
    scene = light * np.power(np.maximum(luma, 1e-9), (1 - 1.2) / 1.2)[..., None]
    scene = np.clip(scene, 0, 1)
    high = 0.17883277 * np.log(np.maximum(12 * scene - 0.28466892, 1e-9)) + 0.55991073
    return np.where(scene <= 1 / 12, np.sqrt(3 * scene), high).astype(np.float32)


def convert(rgb, color):
    """表示の値 0..1（sRGB で符号化・BT.709 の原色）→ color の信号 0..1。"""
    if color == "bt709":
        return rgb
    linear = decode(rgb)
    if color == "p3":
        return encode(np.clip(linear @ _TO_P3.T, 0, 1))
    nits = np.clip(linear @ _TO_2020.T, 0, 1) * SDR_WHITE_NITS
    return pq(nits) if color == "pq" else hlg(nits)
