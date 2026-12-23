"""時刻で変わるマスク・深度の素材（fx-shot/0.7）: 動画・連番のフォルダ・座標で描く形。

どれも、その時刻の値を float32 (H, W) 0..1 で返す。動画と連番は「いちばん近いコマ」を使う（マスクを混ぜると縁が二重になるため）。
終わりを過ぎたら最後のコマのまま。形（rect・ellipse・polygon・bezier）の座標は元画像の正規化座標で、4 倍の大きさで塗ってから縮める。
"""
import math
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image

from ..io import PipelineError
from . import layering, probe, timeline
from .assets import _crop_resize, _gray01, _open
from .clipread import KEEP_FRAMES, VideoFrames

FRAME_SUFFIXES = (".png", ".webp", ".tif", ".tiff", ".jpg", ".jpeg")
_SUPER = 4                      # 形を塗るときの拡大
_BEZIER_STEPS = 24


def channel_of(image, channel):
    """マスクにする値。channel が auto なら従来と同じ（assets._gray01）。"""
    if channel == "auto":
        return _gray01(image)
    if channel == "luma":
        return np.asarray(image.convert("L")).astype(np.float32) / 255.0
    if channel == "alpha" and "A" not in image.getbands() and not image.has_transparency_data:
        raise PipelineError("マスクの channel が alpha ですが、画像にアルファがありません")
    index = {"red": 0, "green": 1, "blue": 2, "alpha": 3}[channel]
    return np.asarray(image.convert("RGBA"))[..., index].astype(np.float32) / 255.0


class Frames:
    """連番のフォルダ。"""

    def __init__(self, folder, fps, offset, role):
        self.paths = sorted((p for p in folder.iterdir() if p.suffix.lower() in FRAME_SUFFIXES), key=layering.natural_key) if folder.is_dir() else []
        if not self.paths:
            raise PipelineError(f"連番のフォルダに画像がありません ({role}): {folder.name}")
        self.fps, self.offset, self.role, self.count = fps, offset, role, len(self.paths)
        self.size = _open(self.paths[0], role).size

    def index(self, t):
        return min(max(math.floor((t + self.offset) * self.fps + 0.5 + 1e-6), 0), self.count - 1)

    def image(self, t):
        return _open(self.paths[self.index(t)], self.role)

    def close(self):
        pass


class _Alpha:
    """動画のアルファだけを、番号で引く読み手。前へ順に読み、近くへ戻る分は持っておく（遠くへ戻るときは読み直す）。"""

    def __init__(self, path, size, decoder):
        self.path, self.size, self.decoder = path, size, decoder
        self.reader, self.next, self.kept = None, 0, OrderedDict()

    def get(self, index):
        if index not in self.kept:
            if self.reader is None or index < self.next:
                self.close()
                self.reader = probe.RawFrames(self.path, (self.size[1], self.size[0], 4), ["-map", "0:v:0", "-fps_mode", "passthrough"],
                                              "null", "rgba", "マスクの動画 ", self.decoder)
            while self.next <= index:
                self.kept[self.next] = self.reader.read()[..., 3].copy()
                self.next += 1
                while len(self.kept) > KEEP_FRAMES:
                    self.kept.popitem(last=False)
        return self.kept[index]

    def close(self):
        if self.reader is not None:
            self.reader.close()
        self.reader, self.next = None, 0
        self.kept.clear()


class Video(Frames):
    """動画。channel が alpha か、auto で透けた所が 1 コマでもあれば、全部のコマでアルファを使う（コマごとに明るさと入れ替わらない）。"""

    def __init__(self, path, fps, offset, role, channel):
        self.reader, self.alpha = VideoFrames(path), None
        try:
            self.fps, self.offset, self.role, self.count = fps or self.reader.fps, offset, role, self.reader.count
            self.size = (self.reader.width, self.reader.height)
            decoder = probe.alpha_decoder(path) if channel in ("auto", "alpha") else None
            if decoder is not None:
                self.alpha = _Alpha(path, self.size, decoder)
                if channel == "auto" and all(self.alpha.get(i).min() == 255 for i in range(self.count)):
                    self.alpha.close()
                    self.alpha = None
            elif channel == "alpha":
                raise PipelineError(f"マスクの channel が alpha ですが、動画にアルファがありません ({role}): {path.name}")
        except BaseException:
            self.close()
            raise

    def image(self, t):
        if self.alpha is None:
            return Image.fromarray(self.reader.get(self.index(t)))
        plane = Image.fromarray(self.alpha.get(self.index(t)))
        return Image.merge("LA", (plane, plane))          # auto でも alpha でも、アルファの値になる

    def close(self):
        if self.alpha is not None:
            self.alpha.close()
        self.reader.close()


def open_source(item, resolve, fps, role):
    """動画か連番の読み手。fps は連番に fps の指定が無いときの速さ（出力の fps）。"""
    if "video" in item:
        channel = "luma" if role == "depth" else item.get("channel", "auto")      # 深度は明るさで読む
        return Video(resolve(item["video"]), item["fps"], item["offset_s"], role, channel)
    return Frames(resolve(item["frames"]), item["fps"] or fps, item["offset_s"], role)


def outline(shape, t):
    """時刻 t の形の輪郭（正規化座標の点の列）。rect・ellipse は箱 [x0, y0, x1, y1] のまま返す。"""
    keys = shape["keys"]
    if shape["type"] in ("rect", "ellipse"):
        return np.array(timeline.interp(keys, t, ["box"])["box"], float)
    flat = [{"t": k["t"], "ease": k["ease"], "p": [v for row in k["points"] for v in row]} for k in keys]
    rows = np.array(timeline.interp(flat, t, ["p"])["p"], float).reshape(len(keys[0]["points"]), -1)
    if shape["type"] == "polygon":
        return rows
    u = np.linspace(0, 1, _BEZIER_STEPS, endpoint=False)[:, None]
    parts = []
    for here, there in zip(rows, np.roll(rows, -1, axis=0)):
        p0, p3 = here[:2], there[:2]
        p1, p2 = p0 + here[4:6], p3 + there[2:4]
        parts.append((1 - u) ** 3 * p0 + 3 * u * (1 - u) ** 2 * p1 + 3 * u ** 2 * (1 - u) * p2 + u ** 3 * p3)
    return np.concatenate(parts)


def fill(shape, t, box, target):
    """形を、板（box = 元画像の切り出し、target = (幅, 高さ)）の大きさで塗った float32 (H, W) 0..1。"""
    width, height = target
    canvas = np.zeros((height * _SUPER, width * _SUPER), np.uint8)
    scale = np.array([width / (box[2] - box[0]), height / (box[3] - box[1])]) * _SUPER
    line = outline(shape, t)
    if line.ndim == 1:
        (x0, y0), (x1, y1) = (line[:2] - box[:2]) * scale, (line[2:] - box[:2]) * scale
        if shape["type"] == "rect":
            points = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        else:
            angle = np.linspace(0, 2 * math.pi, 256, endpoint=False)
            points = np.stack([(x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(angle), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(angle)], axis=1)
    else:
        points = (line - np.array(box[:2])) * scale
    cv2.fillPoly(canvas, [np.round((points - 0.5) * 16).astype(np.int32)], 255, shift=4)
    return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def shaped(values, item, kpx):
    """ぼかし（feather_px）と反転を掛けた、板の大きさのマスク。"""
    values = np.clip(values, 0.0, 1.0)
    sigma = item["feather_px"] * kpx / 2.0
    if sigma >= 0.3:
        values = cv2.GaussianBlur(values, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(1 - values if item.get("invert") else values, dtype=np.float32)


def at(item, source, t, box, target, kpx):
    """時刻 t のマスク（板の大きさ）。source は動画・連番の読み手（shape なら None）。"""
    if source is None:
        return shaped(fill(item["shape"], t, box, target), item, kpx)
    return shaped(_crop_resize(channel_of(source.image(t), item.get("channel", "auto")), box, target), item, kpx)
