"""二重写し（任意の検査 extras: ["ghost"]）: 前後のコマを混ぜた絵に近いコマを探す。

動いている所の画素で、コマ i を前後のコマ A = i−a と B = i+b の混ぜ合わせ αA + (1−α)B として最小二乗で表し、残差を |A−B| で割る。
本当の動きの途中なら、その画素は A か B のどちらかに近いので残差は 0.3〜0.5、混ぜた絵なら 0 に近い。
動きの小さい所（1 画素未満の動きは混ぜた絵と見分けられない）は、A と B の間のオプティカルフローで除く。

分かるのは「近いコマどうしを混ぜた」二重写しだけ。生成の途中で手足が半透明になる・背景が透けるような崩れは、混ぜる元の絵が前後に無いので
見つからない（部位の拡大か VLM の連続コマで見る）。画面全体の重なり（クロスフェード）も候補に出る。意図したものなら cues に書く。
"""
import math

import cv2
import numpy as np

from . import detect, video

WIDTH = 240            # 測る幅
REACH = 2              # 前後の何コマ先まで混ぜる元を探すか
MOVED = 3.0            # 見る所: A と B の間で動いた画素数（測る幅で）
CHANGED = 28           # 見る所: A と B の RGB の差（0..255 の最大の成分）
AREA = 0.004           # 見る所の下限（画面の割合）
MIX = (0.2, 0.8)       # 混ぜる割合の範囲（外は、ただの重複や少しの動き）


def _moving(first, second):
    """A と B の間で MOVED 画素より動き、絵も変わった所。"""
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (first, second))
    flow = cv2.calcOpticalFlowFarneback(a, b, np.zeros((*a.shape, 2), np.float32), 0.5, 4, 17, 3, 5, 1.2, 0)
    back = cv2.calcOpticalFlowFarneback(b, a, np.zeros((*a.shape, 2), np.float32), 0.5, 4, 17, 3, 5, 1.2, 0)
    moved = np.maximum(np.hypot(flow[..., 0], flow[..., 1]), np.hypot(back[..., 0], back[..., 1])) >= MOVED
    return moved & (np.abs(first.astype(np.int16) - second).max(axis=2) >= CHANGED)


def blend(first, image, second, where=None):
    """(残差, A の割合, 見た所の割合, 見た所の囲み)。動いた所が足りなければ残差は nan。where は _moving の結果（使い回す）。"""
    where = _moving(first, second) if where is None else where
    share = float(where.mean())
    if share < AREA:
        return math.nan, math.nan, share, None
    a, x, b = (v[where].astype(np.float32) for v in (first, image, second))
    span = a - b
    power = float(np.sum(span * span))
    mix = float(np.sum((x - b) * span)) / power
    residual = math.sqrt(float(np.sum((x - (b + mix * span)) ** 2)) / power)
    rows, cols = np.nonzero(where)
    height, width = where.shape
    return residual, mix, share, [round(float(v), 4) for v in (cols.min() / width, rows.min() / height, (cols.max() + 1) / width,
                                                               (rows.max() + 1) / height)]


def series(path, info, start, end):
    """コマごとの (残差, 割合, 見た所, 囲み, (a, b))。前後 1〜REACH コマの組のうち残差のいちばん小さいもの。"""
    size = video.even_size(info["width"], info["height"], WIDTH)
    held, moving, out, reach = {}, {}, {}, 2 * REACH + 1

    def measure(i):
        best, residual = (math.nan, math.nan, 0.0, None, None), math.inf
        for a in range(1, REACH + 1):
            for b in range(1, REACH + 1):
                if a + b > REACH + 1 or i - a not in held or i + b not in held:
                    continue
                pair = (i - a, i + b)
                if pair not in moving:
                    moving[pair] = _moving(held[i - a], held[i + b])
                found = blend(held[i - a], held[i], held[i + b], moving[pair])
                if found[0] < residual:                 # nan は比べて偽になる
                    best, residual = (*found, (a, b)), found[0]
        out[i] = best

    last = None
    for index, rgb in video.frames(path, size, info, start, end):
        held[index] = rgb
        held.pop(index - reach, None)
        for pair in [p for p in moving if p[0] <= index - reach]:
            del moving[pair]
        last = index
        if index - REACH >= start:
            measure(index - REACH)
    for i in range(max(start, (last if last is not None else start) - REACH + 1), (last if last is not None else start - 1) + 1):
        measure(i)
    return [out[i] for i in range(start, start + len(out))]


def measured(rows):
    """動きが足りて、残差を測れたコマの数。"""
    return sum(math.isfinite(row[0]) for row in rows)


def signals(rows, features, th, fps):
    """series の結果 → 混ぜた絵に近いコマの信号。一定の間隔で続くなら（fps の変換の混ぜ込み）1 つにまとめる。"""
    residual = np.array([r[0] for r in rows])
    window = max(4, int(round(th["window_s"] * fps)))
    flags = np.array([math.isfinite(r[0]) and r[0] <= th["ghost_max"] and MIX[0] <= r[1] <= MIX[1] for r in rows], bool)
    usual = np.full(len(rows), math.nan)
    for a, b in detect.runs(flags):
        # 動きが遅くなって残差がなだらかに下がった所は除く（すぐ前後のコマから急に落ちたものだけ）
        beside = [residual[k] for k in (a - 1, b) if 0 <= k < len(rows) and math.isfinite(residual[k])]
        around = residual[max(0, a - window):b + window]
        around = around[np.isfinite(around) & (around > th["ghost_max"])]
        if len(beside) < 2 or len(around) < 2 or float(residual[a:b].min()) > th["ghost_ratio"] * min(beside):
            flags[a:b] = False
        usual[a:b] = float(np.median(around)) if len(around) else math.nan
    hits = [int(i) for i in np.flatnonzero(flags)]
    if len(hits) >= 5:
        gaps = np.diff(hits)
        step = int(np.median(gaps))
        if step >= 2 and float(np.mean(np.abs(gaps - step) <= 1)) >= 0.7:
            peak = min(hits, key=lambda i: residual[i])
            return [detect.make_signal("ghost", "continuity", features, hits[0], hits[-1] + 1, "segment", peak, float(residual[peak]), float(usual[peak]),
                                       th["ghost_max"], "混ぜ合わせの残差", rows[peak][3],
                                       f"約 {step} コマごとに、前後のコマを混ぜたような絵があります（{len(hits)} 回。fps の変換で混ざった可能性）",
                                       extra={"period": step, "blended": [features.frame(i) for i in hits]})]
    out = []
    for a, b in detect.runs(flags):
        peak = a + int(np.argmin(residual[a:b]))
        before, after = rows[peak][4]
        out.append(detect.make_signal(
            "ghost", "continuity", features, a, b, "segment", peak, float(residual[peak]), float(usual[peak]), th["ghost_max"], "混ぜ合わせの残差",
            rows[peak][3], f"コマ {features.frame(peak)} の動いている所が、コマ {features.frame(peak - before)} と {features.frame(peak + after)} を"
            f"混ぜた絵に近いです（二重写しの候補。割合 {rows[peak][1]:.0%}、残差 {residual[peak]:.2f}、周りの動きでは {usual[peak]:.2f}）"))
    return out
