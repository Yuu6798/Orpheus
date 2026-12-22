"""深度を色で塗った絵の、カラーマップの曲線と復号（`mv handoff unpack` の depth）。NumPy だけで動く。

曲線は 0 が遠景・1 が手前。`viridis`・`plasma`（matplotlib、CC0）は 256 色の表、`jet` は式、`turbo` は多項式の近似。
`metric-rainbow` は Gemini の公式文書にある距離ごとの色（0 m 黒 → 赤 → 黄 → 緑 → シアン → 青 → マゼンタ → 無限遠 白）で、
表の 16 点から読み取った式 `t = 1 - (1 + d/10)^-2`（d は m）で、色の列を 7 等分する。手前を 1 にするため `1 - t` を返す。
"""
from __future__ import annotations

import base64

import numpy as np

_VIRIDIS = (
    "RAFURAJWRQRXRQVZRgdaRghcRgpdRgteRw1gRw5hRxBjRxFkRxNlSBRnSBZoSBdpSBhqSBpsSBttSBxuSB1vSB9wSCBxSCFzSCN0SCR1SCV2SCZ3SCh4SCl5"
    "Ryp6Ryx6Ry17Ry58Ry99RjB+RjJ+RjN/RjSARTWBRTeBRTiCRDmDRDqDRDuEQz2EQz6FQj+FQkCGQkGGQUKHQUSHQEWIQEaIP0eIP0iJPkmJPkqJPkyKPU2K"
    "PU6KPE+KPFCLO1GLO1KLOlOLOlSMOVWMOVaMOFiMOFmMN1qMN1uNNlyNNl2NNV6NNV+NNGCNNGGNM2KNM2ONMmSOMmWOMWaOMWeOMWiOMGmOMGqOL2uOL2yO"
    "Lm2OLm6OLm+OLXCOLXGOLHGOLHKOLHOOK3SOK3WOKnaOKneOKniOKXmOKXqOKXuOKHyOKH2OJ36OJ3+OJ4COJoGOJoKOJoKOJYOOJYSOJYWOJIaOJIeOI4iO"
    "I4mOI4qNIouNIoyNIo2NIY6NIY+NIZCNIZGMIJKMIJKMIJOMH5SMH5WLH5aLH5eLH5iLH5mKH5qKHpuKHpyJHp2JH56JH5+IH6CIH6GIH6GHH6KHIKOGIKSG"
    "IaWFIaaFIqeFIqiEI6mDJKqDJauCJayCJq2BJ62BKK6AKa9/KrB/LLF+LbJ9LrN8L7R8MbV7MrZ6NLZ5Nbd5N7h4OLl3Orp2O7t1Pbx0P7xzQL1yQr5xRL9w"
    "RsBvSMFuSsFtTMJsTsNrUMRqUsVpVMVoVsZnWMdlWshkXMhjXsliYMpgY8tfZcteZ8xcac1bbM1abs5YcM9Xc9BWddBUd9FTetFRfNJQf9NOgdNNhNRLhtVJ"
    "idVIi9ZGjtZFkNdDk9dBldhAmNg+m9k8ndk7oNo5oto3pds2qNs0qtwyrdwwsN0vst0ttd4ruN4put4ovd8mwN8lwt8jxeAhyOAgyuEfzeEd0OEc0uIb1eIa"
    "2OIZ2uMZ3eMY3+MY4uQY5eQZ5+QZ6uUa7OUb7+Uc8eUd9OYe9uYg+OYh++cj/ecl"
)
_PLASMA = (
    "DQiHEAeIEweJFgeKGQaMGwaNHQaOIAaPIgaQJAaRJgWRKAWSKgWTLAWULgWVLwWWMQWXMwWXNQSYNwSZOASaOgSaPASbPgScPwScQQSdQwOeRAOeRgOfSAOf"
    "SQOgSwOhTAKhTgKiUAKiUQKjUwKjVQKkVgGkWAGkWQGlWwGlXAGmXgGmYAGmYQCnYwCnZACnZgCnZwCoaQCoagCobACobgCobwCocQCocgGodAGodQGodwGo"
    "eAGoegKoewKofQOofgOogASogQSngwWnhAWnhgamhwemiAimigmliwqljQuljgykjw2kkQ6jkg+jlBCilRGhlhOhmBSgmRWfmhafnBeenRidnhmdoBqcoRub"
    "oh2aox6apR+ZpiCYpyGXqCKWqiOVqySUrCaUrSeTriiSsCmRsSqQsiuPsyyOtC6NtS+MtjCLtzGKuDKJujOIuzSIvDWHvTeGvjiFvzmEwDqDwTuCwjyBwz2A"
    "xD5/xUB+xkF9x0J8yEN7yUR6ykV6y0Z5zEd4zEl3zUp2zkt1z0x00E1z0U5y0k9x01Fx1FJw1VNv1VRu1lVt11Zs2Fdr2Vhq2lpq2ltp21xo3F1n3V5m3l9l"
    "3mFk32Jj4GNj4WRi4mVh4mZg42hf5Gle5Wpd5Wtd5mxc525b529a6HBZ6XFY6XJX6nRX63VW63ZV7HdU7XlT7XpS7ntR73xR735Q8H9P8IBO8YFN8YNM8oRL"
    "84VL84dK9IhJ9IlI9YtH9YxG9o1F9o9E95BE95FD95NC+JRB+JVA+Zc/+Zg++Zo++ps9+pw8+p47+586+6E5+6I4/KM4/KU3/KY2/Kg1/Kk0/asz/awz/a4y"
    "/a8x/bEw/bIv/bQv/bUu/rct/rgs/ros/rsr/r0q/r4q/sAp/cIp/cMo/cUn/cYn/cgn/com/csm/M0l/M4l/NAl/NIl+9Mk+9Uk+9ck+tgk+tok+dwk+d0l"
    "+N8l+OEl9+Il9+Ql9uYm9ugm9ekm9esn9O0n8+4n8/An8vIn8fQm8fUl8Pck8Pkh"
)
_RAINBOW = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1), (1, 1, 1))


def _turbo_lut(samples: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Google Turbo カラーマップ（0=遠景の藍〜1=手前の赤）の多項式近似 LUT を返す。"""
    t = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    v4 = np.stack([np.ones_like(t), t, t ** 2, t ** 3], axis=1)
    v2 = np.stack([t ** 4, t ** 5], axis=1)
    r = v4 @ np.array([0.13572138, 4.61539260, -42.66032258, 132.13108234], dtype=np.float32) + v2 @ np.array([-152.94239396, 59.28637943], dtype=np.float32)
    g = v4 @ np.array([0.09140261, 2.19418839, 4.84296658, -14.18503333], dtype=np.float32) + v2 @ np.array([4.27729857, 2.82956604], dtype=np.float32)
    b = v4 @ np.array([0.10667330, 12.64194608, -60.58204836, 110.36276771], dtype=np.float32) + v2 @ np.array([-89.90310912, 27.34824973], dtype=np.float32)
    lut = np.clip(np.stack([r, g, b], axis=1), 0.0, 1.0)
    return t, lut


def _table(text: str) -> tuple[np.ndarray, np.ndarray]:
    lut = np.frombuffer(base64.b64decode(text), dtype=np.uint8).reshape(256, 3).astype(np.float32) / 255
    return np.linspace(0, 1, 256, dtype=np.float32), lut


def _jet() -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 1, 256, dtype=np.float32)
    return t, np.clip(np.stack([1.5 - np.abs(4 * t - k) for k in (3, 2, 1)], axis=1), 0, 1)


def _metric_rainbow() -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 1, 7 * 64 + 1, dtype=np.float32)
    anchors = np.array(_RAINBOW, dtype=np.float32)
    lut = np.stack([np.interp(t * 7, np.arange(8), anchors[:, k]) for k in range(3)], axis=1).astype(np.float32)
    return 1 - t, lut


COLORMAPS = {
    "turbo": lambda: _turbo_lut(256),
    "viridis": lambda: _table(_VIRIDIS),
    "plasma": lambda: _table(_PLASMA),
    "jet": _jet,
    "metric-rainbow": _metric_rainbow,
}


def curve(name: str) -> tuple[np.ndarray, np.ndarray]:
    """(値, 0〜1 の RGB)。値は 1 が手前。"""
    return COLORMAPS[name]()


def decode(rgb_u8: np.ndarray, name: str = "turbo") -> tuple[np.ndarray, np.ndarray]:
    """RGB (H, W, 3) uint8 をカラーマップの曲線へ最近傍射影し、(depth_01 float32 (H,W), residual_rgb float32 (H,W)) を返す。"""
    h, w, _ = rgb_u8.shape
    t_vals, lut = curve(name)
    lut255 = lut * np.float32(255.0)
    flat = rgb_u8.reshape(-1, 3).astype(np.float32)
    # 量子化キャッシュ: 同じ RGB 8bit 組は多いが、チャンク行列積 ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x·c が高速
    c_sq = (lut255 * lut255).sum(axis=1)[None, :]
    n = flat.shape[0]
    depth = np.empty(n, dtype=np.float32)
    resid = np.empty(n, dtype=np.float32)
    chunk = 65536
    for s in range(0, n, chunk):
        x = flat[s:s + chunk]
        d2 = np.maximum(0.0, (x * x).sum(axis=1, keepdims=True) + c_sq - 2.0 * (x @ lut255.T))
        idx = d2.argmin(axis=1)
        depth[s:s + chunk] = t_vals[idx]
        resid[s:s + chunk] = np.sqrt(d2[np.arange(x.shape[0]), idx])
    return depth.reshape(h, w), resid.reshape(h, w)


def residuals(rgb_u8: np.ndarray, limit: int = 20000) -> dict[str, float]:
    """間引いた画素で測った、各カラーマップの曲線からの色の距離の平均（0〜255 の RGB）。"""
    flat = rgb_u8.reshape(-1, 3)
    sample = flat[:: max(1, len(flat) // limit)][None]
    return {name: round(float(decode(sample, name)[1].mean()), 4) for name in COLORMAPS}
