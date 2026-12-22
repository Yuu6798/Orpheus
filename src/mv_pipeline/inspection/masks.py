"""緑背景でない動画の人物の切り抜き（前景）。どれも features に「コマ番号と RGB → bool のマスク」を渡す口（Provider）にする。

- masks: 利用者が用意したマスク列（連番の画像のフォルダー、またはマスクの動画）。
- program: 明示した外部プログラム（--segmenter。人物切り抜きのモデルなど）にコマを渡し、コマごとのマスクを受け取る。
- estimate: 依存を足さない推定。
    motion … カメラの動きをならして背景の画（時間の中央値）を作り、そこから違う所を人物とみなす。**動かない人物は背景に入る**。
    grabcut … 最初のコマの箱から色で切り抜き、オプティカルフローで次のコマへ運んで切り抜き直す。色の近い背景には広がる。

推定の切り抜きは縁が揺れ、髪・持ち物・影を取りこぼす。使えない切り抜き（ほとんど空・画面の大半）は理由を返し、呼んだ側が人物の検査を未実施にする。
"""
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..io import PipelineError
from . import video

PERSON_KINDS = ("key", "masks", "program", "estimate")      # 人物の輪郭・位置を測れる前景（box は固定の観測枠）
METHODS = ("motion", "grabcut")
SAMPLES = 48                # 背景の画を作るコマ数の上限
MIN_SCENE = 8               # これより短い場面（カットの間）では背景を作れない
DIFF_DE = 14.0              # 背景との色の差（Lab）の下限
EMPTY, FULL = 0.004, 0.85   # 切り抜きの面積の中央値がこの外なら使わない（画面の割合）
WHOLE = (0, 0, 1, 1)        # マスクで始める grabCut では使わない箱
PRESENT = 0.6               # 人物が写ったコマがこの割合より少なければ使わない


def sequence_files(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in video.IMAGE_SUFFIXES)
    if not files:
        raise PipelineError(f"マスクのフォルダーに画像がありません: {folder}")
    return files


def _binary(gray, size, threshold, invert):
    """灰色のマスク（元の大きさ）→ 解析の大きさの bool。縦横比が 2% より違えば止める。"""
    width, height = size
    if abs(gray.shape[1] / gray.shape[0] - width / height) > 0.02 * width / height:
        raise PipelineError(f"マスクの縦横比が動画と違います（マスク {gray.shape[1]}×{gray.shape[0]}、動画の解析 {width}×{height}）")
    if gray.shape != (height, width):
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA if gray.shape[1] > width else cv2.INTER_LINEAR)
    mask = gray.astype(np.float32) / 255.0 > threshold
    return ~mask if invert else mask


def image_gray(path):
    """マスクの画像 → uint8 (h, w)。透明のある画像はアルファ、ほかは明るさ。"""
    rgba = video.load_rgba(path)
    return rgba[..., 3] if rgba[..., 3].min() < 250 else cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)


class Files:
    """連番の画像のマスク。file 番号 k はコマ first + k。"""
    def __init__(self, path, size, start, end, first=0, threshold=0.5, invert=False):
        self.files, self.first, self.size, self.threshold, self.invert = sequence_files(path), first, size, threshold, invert
        if start < first or end > first + len(self.files):
            raise PipelineError(f"マスクが足りません: {Path(path).name} はコマ {first}〜{first + len(self.files) - 1} の {len(self.files)} 枚、"
                                f"見るのはコマ {start}〜{end - 1}")

    def __call__(self, index, rgb):
        return _binary(image_gray(self.files[index - self.first]), self.size, self.threshold, self.invert)


class Movie:
    """マスクの動画（人物が白）。動画のコマと同じ順に読む。"""
    def __init__(self, path, size, start, end, first=0, threshold=0.5, invert=False):
        info = video.describe(path)
        self.size, self.threshold, self.invert, self.name = size, threshold, invert, Path(path).name
        if start < first:
            raise PipelineError(f"マスクの動画はコマ {first} から始まりますが、見るのはコマ {start} からです")
        self.reader = video.frames(path, None, info, start - first, end - first)

    def __call__(self, index, rgb):
        item = next(self.reader, None)
        if item is None:
            raise PipelineError(f"マスクの動画 {self.name} のコマが足りません（コマ {index} の分がありません）")
        return _binary(cv2.cvtColor(item[1], cv2.COLOR_RGB2GRAY), self.size, self.threshold, self.invert)


def given(spec, path, size, start, end):
    if not path.exists():
        raise PipelineError(f"マスクが見つかりません: {spec['path']}")
    kind = Files if path.is_dir() else Movie
    return kind(path, size, start, end, spec.get("first", 0), spec.get("threshold", 0.5), spec.get("invert", False))


# ---- 推定: 背景の画との差 ----

def _camera_step(previous, gray, avoid=None):
    """前のコマ → このコマの、画面全体の動き（2×3 の相似変換）。対応点が足りないか合わなければ None（カットとみなす）。"""
    points = cv2.goodFeaturesToTrack(previous, 400, 0.01, 6, mask=avoid)
    if points is None or len(points) < 12:                      # 模様の無い画: 動きを測れないので、差が小さければ止まっているとみなす
        return np.eye(2, 3, dtype=np.float32) if float(np.mean(cv2.absdiff(previous, gray))) < 12 else None
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, winSize=(15, 15), maxLevel=3)
    good = ok.reshape(-1) == 1
    if good.sum() < 12:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(points[good], moved[good], method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if matrix is None or inliers.sum() < 0.25 * len(points):
        return None
    return matrix.astype(np.float32)


def _full(matrix):
    return np.vstack([matrix, [0, 0, 1]]).astype(np.float64)


def _scenes(frames):
    """[(開始, 終了, コマごとの「場面の最初のコマ → このコマ」の 3×3)]。カメラの動きを追えない所で場面を分ける。"""
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    scenes, start, chain = [], 0, [np.eye(3)]
    for i in range(1, len(frames)):
        step = _camera_step(grays[i - 1], grays[i])
        if step is None:
            scenes.append((start, i, chain))
            start, chain = i, [np.eye(3)]
        else:
            chain.append(_full(step) @ chain[-1])
    return [*scenes, (start, len(frames), chain)]


def _clean(mask):
    """縁の雑音を除き、穴を埋め、いちばん大きい塊と、その近くの塊だけを残す。"""
    height, width = mask.shape
    size = max(3, int(round(width / 100)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask > 0
    largest = max(contours, key=cv2.contourArea)
    kept = np.zeros_like(mask)
    cv2.drawContours(kept, [largest], -1, 1, -1)
    x, y, w, h = cv2.boundingRect(largest)
    pad = 0.15 * max(w, h)
    for contour in contours:
        a, b, c, d = cv2.boundingRect(contour)
        near = a < x + w + pad and a + c > x - pad and b < y + h + pad and b + d > y - pad
        if near and cv2.contourArea(contour) >= 0.01 * cv2.contourArea(largest):
            cv2.drawContours(kept, [contour], -1, 1, -1)
    return kept > 0


def _differences(frames, notes, exclude=None):
    """場面ごとに、カメラの動きをならした背景の画（中央値）を作り、(コマの番号, 背景との色の差, 差の下限, 背景の分かる所) を返す。
    exclude（コマごとの人物の目安）を渡すと、その外だけから背景を作る（人物が動かず、背景の見えない所は「分からない」になる）。"""
    height, width = frames[0].shape[:2]
    scenes = _scenes(frames)
    if len(scenes) > 1:
        notes.append(f"カメラの動きを追えない所で {len(scenes)} つの場面に分けて背景を推定しました")
    for start, end, chain in scenes:
        if end - start < MIN_SCENE:
            notes.append(f"{end - start} コマだけの場面（区間の {start} コマ目から）は背景を推定できません")
            continue
        corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]], float).T
        spots = np.concatenate([(np.linalg.inv(m) @ corners)[:2] for m in chain], axis=1)
        low, high = np.floor(spots.min(axis=1)), np.ceil(spots.max(axis=1))
        canvas = (int(min(high[0] - low[0], 4 * width)), int(min(high[1] - low[1], 4 * height)))
        shift = np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1]], float)
        placed = [shift @ np.linalg.inv(m) for m in chain]               # コマ → 背景の画
        chosen = sorted({int(round(k)) for k in np.linspace(0, end - start - 1, min(SAMPLES, end - start))})
        stack = np.full((len(chosen), canvas[1], canvas[0], 3), np.nan, np.float32)
        for row, k in enumerate(chosen):
            usable = np.full((height, width), 255, np.uint8)
            if exclude is not None:
                usable[exclude[start + k]] = 0
            image = cv2.warpAffine(frames[start + k], placed[k][:2], canvas, flags=cv2.INTER_LINEAR)
            inside = cv2.warpAffine(usable, placed[k][:2], canvas, flags=cv2.INTER_NEAREST) > 0
            stack[row][inside] = image[inside]
        seen = np.isfinite(stack[..., 0]).sum(axis=0) >= (1 if exclude is None else 3)
        plate = np.zeros((canvas[1], canvas[0], 3), np.float32)
        for y in range(0, canvas[1], 32):                                 # 行をまとめて中央値（メモリーを抑える）
            part = stack[:, y:y + 32]
            rows = seen[y:y + 32]
            plate[y:y + 32][rows] = np.nanmedian(part[:, rows], axis=0)
        del stack
        for k in range(end - start):
            back = np.linalg.inv(placed[k])[:2]
            background = np.clip(cv2.warpAffine(plate, back, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0, 255)
            known = cv2.warpAffine(seen.astype(np.uint8), back, (width, height), flags=cv2.INTER_NEAREST) > 0
            blur = [cv2.GaussianBlur(np.asarray(x, np.float32) / 255.0, (3, 3), 0) for x in (frames[start + k], background)]
            away = np.linalg.norm(cv2.cvtColor(blur[0], cv2.COLOR_RGB2Lab) - cv2.cvtColor(blur[1], cv2.COLOR_RGB2Lab), axis=2)
            values = away[known] if known.any() else away
            usual = float(np.median(values))
            yield start + k, away, max(DIFF_DE, usual + 5 * 1.4826 * float(np.median(np.abs(values - usual)))), known


def from_background(frames):
    """RGB のコマの列 → (マスクの列, 注意の文の列)。"""
    masks, notes = [np.zeros(frames[0].shape[:2], bool) for _ in frames], []
    for i, away, limit, _ in _differences(frames, notes):
        masks[i] = _clean(away > limit)
    return masks, notes


# ---- 推定: 箱からの切り抜きを運ぶ ----

def from_box(frames, box):
    """最初のコマの箱 [x0, y0, x1, y1]（画面の割合）から GrabCut で切り抜き、次のコマへ運ぶ。→ (マスクの列, 注意の文の列)。"""
    height, width = frames[0].shape[:2]
    scale = min(1.0, 200 / width)
    small = (max(32, int(round(width * scale))), max(32, int(round(height * scale))))
    x0, y0, x1, y1 = (int(round(v)) for v in (box[0] * small[0], box[1] * small[1], box[2] * small[0], box[3] * small[1]))
    x0, y0, x1, y1 = max(1, x0), max(1, y0), min(small[0] - 1, x1), min(small[1] - 1, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        raise PipelineError("grabcut の box が小さすぎます（人物を囲む箱にしてください）")
    cv2.setRNGSeed(0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out, previous, current = [], None, None
    models = np.zeros((1, 65)), np.zeros((1, 65))           # 人物と背景の色（最初の切り抜きの色を保ち、少しずつ広がるのを防ぐ）
    for i, frame in enumerate(frames):
        image = cv2.resize(frame, small, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        labels = np.full((small[1], small[0]), cv2.GC_BGD, np.uint8)
        if current is None or previous is None:
            labels[y0:y1, x0:x1] = cv2.GC_PR_FGD
            cv2.grabCut(image, labels, WHOLE, *models, 5, cv2.GC_INIT_WITH_MASK)
        else:
            flow = cv2.calcOpticalFlowFarneback(gray, previous, None, 0.5, 3, 15, 3, 5, 1.2, 0)     # このコマ → 前のコマ
            yy, xx = np.mgrid[:small[1], :small[0]].astype(np.float32)
            carried = cv2.remap(current.astype(np.float32), xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR) > 0.5
            solid = carried.astype(np.uint8)
            labels[cv2.dilate(solid, kernel) > 0] = cv2.GC_PR_BGD
            labels[solid > 0] = cv2.GC_PR_FGD
            labels[cv2.erode(solid, kernel, iterations=1) > 0] = cv2.GC_FGD
            if (labels == cv2.GC_FGD).sum() >= 16 and (labels == cv2.GC_BGD).sum() >= 16:
                cv2.grabCut(image, labels, WHOLE, models[0].copy(), models[1].copy(), 1, cv2.GC_EVAL_FREEZE_MODEL)
        current = _clean((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD))
        out.append(cv2.resize(current.astype(np.uint8) * 255, (width, height), interpolation=cv2.INTER_LINEAR) > 127)
        previous = gray
    # 運んだ切り抜きの外から背景の画を作り、背景の分かる所は「背景と同じ色なら人物でない・違えば人物」で直す
    wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(width / 24) | 1),) * 2)
    around = [cv2.dilate(m.astype(np.uint8), wide) > 0 for m in out]
    for i, away, limit, known in _differences(frames, [], around):
        fixed = np.where(known, (away > limit) & around[i], out[i])
        if fixed.mean() >= 0.3 * out[i].mean():
            out[i] = _clean(fixed)
    areas = np.array([float(m.mean()) for m in out])
    odd = np.flatnonzero((areas < 0.4 * areas[0]) | (areas > 2.5 * areas[0])) if areas[0] > 0 else []
    notes = [f"区間の {int(odd[0])} コマ目から、切り抜きの面積が最初の {areas[odd[0]] / areas[0]:.1f} 倍になる所があります"
             "（背景へ広がったか、人物を見失った可能性）"] if len(odd) else []
    return out, notes


class Estimated:
    """区間のコマを先に読み、全コマのマスクを推定しておく。"""
    def __init__(self, path, info, size, start, end, spec):
        frames = [f.copy() for _, f in video.frames(path, size, info, start, end)]
        if len(frames) < MIN_SCENE:
            raise PipelineError(f"{Path(path).name}: foreground.estimate には {MIN_SCENE} コマ以上が要ります（{len(frames)} コマ）")
        self.start = start
        self.masks, self.notes = from_background(frames) if spec["method"] == "motion" else from_box(frames, spec["box"])

    def __call__(self, index, rgb):
        return self.masks[index - self.start]


class Checked:
    """マスクの面積を数え、確かめ用に等間隔のコマへ重ねた画を残す。"""
    def __init__(self, provider, start, end, previews=6):
        self.provider, self.areas = provider, []
        self.wanted = {int(round(k)) for k in np.linspace(start, end - 1, previews)}
        self.panels = []

    def __call__(self, index, rgb):
        mask = self.provider(index, rgb)
        self.areas.append(float(mask.mean()))
        if index in self.wanted:
            shown = rgb.copy()
            shown[~mask] = (shown[~mask] * 0.35).astype(np.uint8)
            edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            shown[edge] = (255, 60, 60)
            self.panels.append((index, shown))
        return mask

    def summary(self):
        areas = np.array(self.areas or [0.0])
        return {"area_median": round(float(np.median(areas)), 4), "area_min": round(float(areas.min()), 4), "area_max": round(float(areas.max()), 4),
                "frames_with_person": int((areas >= EMPTY).sum()), "frames": len(self.areas)}

    def problem(self):
        """使えない切り抜きなら理由。使えるなら None。"""
        found = self.summary()
        if found["area_median"] < EMPTY or found["frames_with_person"] < PRESENT * found["frames"]:
            return (f"人物の切り抜きがほとんど空です（面積の中央値 {found['area_median']:.1%}、人物のあるコマ "
                    f"{found['frames_with_person']}/{found['frames']}）")
        if found["area_median"] > FULL:
            return f"人物の切り抜きが画面の大半です（面積の中央値 {found['area_median']:.0%}）"
        return None

    def save(self, path):
        from .. import sheet
        cells = [sheet.cell(image, min(320, image.shape[1]), f"f{index} mask", keep_picture=True) for index, image in self.panels]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sheet._grid(cells, min(3, len(cells)))).save(path, format="JPEG", quality=88)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else math.nan
