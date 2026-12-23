"""部位を拡大した比較（任意の検査 extras: ["parts"]）。解析の幅 320 では見えない顔・手の変化を、元の解像度から切り出して測る。

部位の箱は 3 通り（設定の `parts`）:
- 省略: 人物の切り抜きがあれば頭・上半身・下半身。帯の中の切り抜きの中央に、一定の幅で合わせる。
- {"name", "box", "space": "person"|"frame"}: 人物の囲みか画面の割合の箱。
- {"name", "track": "hands.json"}: コマごとの箱（inspect-part-track/0.1）。手や顔の検出は外の道具で行い、箱だけ渡す。

測るもの（切り出しを高さ SIDE にそろえた灰色の画で）:
- 前のコマの部位をオプティカルフローで動かして重ね、なお合わない構造の差（part_pop）。動きそのものは差に数えない。
- 細かさ（ラプラシアンの標準偏差）が周りのコマより急に落ちた所（part_blur）。

指の本数のような意味は数えない。前後で変わらず崩れている形も出ない。目視用に、部位を並べた画も書く。
"""
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import detect, video

SIDE = 160                 # 部位をそろえる高さ
MAX_SIDE = 1920            # 切り出す元のコマの長辺の上限
MARGIN = 24                # そろえた画の周りに付ける余白（画素）。箱の揺れで端から出入りする絵を、重ねる元には使い、差には数えない
QUIET = 0.01               # 差がこれ以下のコマは、もう一度測らない（速さのため。下限 part_min よりずっと小さい）
FLAT = 1.0                  # 周りのコマの細かさがこれ（8 ビットの 1 段）未満なら平らな面。圧縮の揺れと区別できないので、ぼけは測らない
SPREAD = 0.0015            # 差のばらつきの下限。spike_z（6）倍しても part_min（0.02）より小さく、part_min がそのまま下限になる
SMOOTH = 5                 # 箱のならし（コマ）
STRIP = 12                 # 目視用に並べるコマ数
DEFAULTS = ("head", "upper", "lower")
NAMES = {"head": "頭", "upper": "上半身", "lower": "下半身"}


def _smooth(boxes):
    """箱の中央値でならす（切り抜きの縁の揺れを部位の変化に数えない）。無いコマは nan のまま。"""
    out = np.full_like(boxes, math.nan)
    half = SMOOTH // 2
    for i in range(len(boxes)):
        part = boxes[max(0, i - half):i + half + 1]
        part = part[np.isfinite(part[:, 0])]
        if np.isfinite(boxes[i, 0]) and len(part):
            out[i] = np.median(part, axis=0)
    return out


def _boxes(spec, features):
    """部位の箱の列（画面の割合。人物のいないコマ・track に無いコマは nan）。"""
    boxes = np.full((features.count, 4), math.nan)
    if "boxes" in spec:
        for i in range(features.count):
            if features.frame(i) in spec["boxes"]:
                boxes[i] = spec["boxes"][features.frame(i)]
        return boxes
    if spec.get("space", "person") == "frame":
        boxes[:] = spec["box"]
        return boxes
    x0, y0, x1, y1 = spec["box"]
    for i in np.flatnonzero(features.present):
        left, top, right, bottom = features.bbox[i]
        width, height = right - left, bottom - top
        if spec.get("fit") and features.masks is not None:             # 帯の中の切り抜きの中央に合わせる
            hs, ws = features.masks[i].shape
            band = features.masks[i][int((top + y0 * height) * hs):max(int((top + y0 * height) * hs) + 1, int((top + y1 * height) * hs))]
            weight = band.sum(axis=0)
            if weight.any():                                             # 仮の幅。下で中央の位置を残し、幅を全体の中央値にそろえる
                center, columns = float(np.average(np.arange(ws) + 0.5, weights=weight)) / ws, np.flatnonzero(weight)
                half = 0.55 * (columns[-1] + 1 - columns[0]) / ws
                boxes[i] = [center - half, top + y0 * height, center + half, top + y1 * height]
                continue
        boxes[i] = [left + x0 * width, top + y0 * height, left + x1 * width, top + y1 * height]
    if spec.get("fit"):                                                  # 腕が帯に出入りしても箱の幅を変えない（幅 / 高さを一定にする）
        center, tall = (boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3] - boxes[:, 1]
        half = 0.5 * float(np.nanmedian((boxes[:, 2] - boxes[:, 0]) / tall)) * tall if np.isfinite(tall).any() else tall
        boxes[:, 0], boxes[:, 2] = center - half, center + half
    return _smooth(boxes)


def specs_for(specs, features):
    if specs is not None:
        return specs
    if not features.has_person_mask:
        return []
    return [{"name": name, "box": [0.0, a, 1.0, b], "fit": True} for name, (a, b) in zip(DEFAULTS, detect.BANDS)]


def _crop(image, box, shape):
    """箱を (高さ SIDE, 幅) にそろえ、周りに MARGIN を付けた RGB。画面の外は縁の色。"""
    height, width = image.shape[:2]
    sx, sy = (box[2] - box[0]) * width / shape[1], (box[3] - box[1]) * height / shape[0]
    matrix = np.array([[sx, 0, box[0] * width - MARGIN * sx], [0, sy, box[1] * height - MARGIN * sy]], np.float32)
    shrink = max(matrix[0, 0], matrix[1, 1])
    if shrink > 1.5:
        image = cv2.GaussianBlur(image, (0, 0), 0.4 * shrink)
    return cv2.warpAffine(image, matrix, (shape[1] + 2 * MARGIN, shape[0] + 2 * MARGIN), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _mismatch(previous, current, slack=1):
    """previous をフローで current に重ねても合わない構造の差（0..1）。余白は見ない。

    まっすぐな縁の動きはフローで測れない（縁に沿う向きが決まらず、動かないと答える）。そのため、slack 画素以内のずれで説明できる差は数えない。"""
    a, b = cv2.GaussianBlur(previous, (5, 5), 0), cv2.GaussianBlur(current, (5, 5), 0)
    flow = cv2.calcOpticalFlowFarneback(b, a, np.zeros((*a.shape, 2), np.float32), 0.5, 4, 21, 3, 7, 1.5, 0)
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32)
    moved = cv2.remap(a, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * slack + 1,) * 2)
    wanted = b.astype(np.float32) - b.mean() + moved.mean()
    away = np.maximum(0, np.maximum(wanted - cv2.dilate(moved, near), cv2.erode(moved, near) - wanted))
    away = away[MARGIN:-MARGIN, MARGIN:-MARGIN]
    # 部位の一部だけ（指 1 本など）が変わっても平均で薄まらないよう、1/8 の升ごとの平均の大きい方から 1 割を取る
    cells = cv2.resize(away, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    return float(np.sort(cells)[-6:].mean()) / 255.0


def measure(clip, features, specs, out):
    """部位ごとに (箱, 前のコマとの差, 細かさ, 灰色の切り出し) を測り、目視用の並びを書く。→ {name: {...}}。"""
    info, (first, last) = clip["info"], clip["inspected"]
    scale = min(1.0, MAX_SIDE / max(info["width"], info["height"]))
    size = video.even_size(info["width"], info["height"], int(info["width"] * scale))
    found: dict[str, dict[str, Any]] = {}
    for spec in specs:
        boxes = _boxes(spec, features)
        seen = np.flatnonzero(np.isfinite(boxes[:, 0]))
        if len(seen) < 5:
            found[spec["name"]] = {"frames": len(seen)}
            continue
        spans = boxes[seen]
        ratio = float(np.median((spans[:, 2] - spans[:, 0]) * size[0] / ((spans[:, 3] - spans[:, 1]) * size[1])))
        shape = (SIDE, int(np.clip(round(SIDE * ratio), 40, 3 * SIDE)))
        found[spec["name"]] = {"frames": len(seen), "boxes": boxes, "shape": shape, "gray": {}, "change": np.full(features.count, math.nan),
                               "detail": np.full(features.count, math.nan), "picks": set(seen[np.linspace(0, len(seen) - 1, STRIP).astype(int)].tolist()),
                               "cells": [], "source_height": float(np.median(spans[:, 3] - spans[:, 1])) * info["height"]}
        # 元の 1 画素（縮めて読んだときも、読んだ画の 1 画素）は、そろえた画でこの画素数。これより細かいずれは絵の違いではない
        found[spec["name"]]["slack"] = max(1, round(SIDE / max(1.0, float(np.median(spans[:, 3] - spans[:, 1])) * size[1])))
    active = {name: data for name, data in found.items() if "boxes" in data}
    if active:
        before = None
        for index, rgb in video.frames(clip["path"], size, info, first, last):
            i = index - first
            if i >= features.count:
                break
            for data in active.values():
                if not math.isfinite(data["boxes"][i, 0]):
                    continue
                crop = _crop(rgb, data["boxes"][i], data["shape"])
                gray = data["gray"][i] = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                data["detail"][i] = float(cv2.Laplacian(gray, cv2.CV_32F)[MARGIN:-MARGIN, MARGIN:-MARGIN].std())
                if i - 1 in data["gray"] and before is not None:
                    # 箱は解析の画の画素の刻みで動くので、前のコマを同じ箱で切り出した方とも比べ、小さい方を取る（箱の飛びを絵の変化に数えない）
                    value = _mismatch(data["gray"][i - 1], gray, data["slack"])
                    if value > QUIET:
                        same = cv2.cvtColor(_crop(before, data["boxes"][i], data["shape"]), cv2.COLOR_RGB2GRAY)
                        value = min(value, _mismatch(same, gray, data["slack"]))
                    data["change"][i] = value
                if i in data["picks"]:
                    data["cells"].append((index, crop))
            before = rgb
    for name, data in active.items():
        data["sheet"] = f"manual/{clip['id']}_part_{name}.jpg"
        _strip(Path(out) / data["sheet"], data["cells"])
    return found


def _strip(path, cells, columns=6):
    from .. import sheet
    path.parent.mkdir(parents=True, exist_ok=True)
    shown = [sheet.cell(image, image.shape[1], f"f{index}", keep_picture=True) for index, image in cells]
    Image.fromarray(sheet._grid(shown, min(columns, len(shown)))).save(path, format="JPEG", quality=90)


def signals(clip, features, found, th, fps):
    out = []
    window = max(4, int(round(th["window_s"] * fps)))
    for name, data in found.items():
        if "boxes" not in data:
            continue
        label = NAMES.get(name, name)

        def region(i, boxes=data["boxes"]):
            return [round(float(np.clip(v, 0, 1)), 4) for v in boxes[i]]

        def distance(i, j, gray=data["gray"], slack=data["slack"]):
            return _mismatch(gray[i], gray[j], slack) if i in gray and j in gray else math.nan

        jumps = detect.spikes(data["change"], window, th["part_min"], th["spike_z"], th["spike_ratio"], SPREAD)
        for a, b, kind, (i, value, median, z) in detect.pair(jumps, distance, max(2, int(round(th["pair_max_s"] * fps))), th["return_ratio"]):
            text = f"{b - a} コマだけ形や模様が変わって戻ります" if kind == "pair" else f"コマ {features.frame(a)} で形や模様が変わります"
            out.append(detect.make_signal("part_pop", "shape", features, a, b, kind, i, value, median, th["part_min"], "動きをならした構造の差", region(i),
                                          f"{label}の拡大で、{text}（{value:.3f}、周りの中央値 {median:.3f}）", z, extra={"part": name}))
        detail = data["detail"]
        ratio = np.full(len(detail), math.nan)
        for i in np.flatnonzero(np.isfinite(detail)):
            around = np.concatenate([detail[max(0, i - window):i], detail[i + 1:i + 1 + window]])
            around = around[np.isfinite(around)]
            usual = float(np.median(around)) if len(around) >= 4 else math.nan
            if usual < FLAT:                                                                    # 元から平らな面。細かさが「落ちた」とは言えない
                data["flat"] = data.get("flat", 0) + 1
            elif usual >= FLAT:
                ratio[i] = detail[i] / usual
        for a, b in detect.runs(np.isfinite(ratio) & (ratio <= th["part_blur_ratio"])):
            peak = a + int(np.nanargmin(ratio[a:b]))
            out.append(detect.make_signal("part_blur", "shape", features, a, b, "segment", peak, float(ratio[peak]), 1.0, th["part_blur_ratio"],
                                          "細かさの比", region(peak), f"{label}の拡大で、{b - a} コマだけ細かさが周りの {ratio[peak]:.0%} に落ちます（ぼけ・溶けの候補）",
                                          extra={"part": name}))
    return out


def summary(found):
    """報告に残す、部位ごとの見たコマ数と元の大きさ。"""
    return {name: {"frames": data["frames"], **({"blur_unmeasured_frames": data["flat"]} if data.get("flat") else {}), **({"sheet": data["sheet"], "source_height_px": round(data["source_height"]), "measured_height_px": SIDE}
                                                if "boxes" in data else {"reason": "見えるコマが 5 未満です"})}
            for name, data in found.items()}
