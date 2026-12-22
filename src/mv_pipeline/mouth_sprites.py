"""描いてある口の絵を、口の形の重みから選んで差し替える。絵は混ぜず、コマごとに 1 枚を選ぶ。"""
import math
from bisect import bisect_right
from dataclasses import dataclass

from .io import PipelineError, read_json
from .validate import require

SHAPES = ("A", "I", "U", "E", "O", "M", "rest")
# 足りない絵の代わり。A は必ず要る。
_INSTEAD = {"I": ("E", "A"), "E": ("I", "A"), "U": ("O", "A"), "O": ("U", "A"), "M": ("rest",), "rest": ("M",)}


@dataclass(frozen=True, slots=True)
class Cel:
    """口の絵。x・y は絵の中の口角の中点、width は track の基準幅に合わせる長さ（ともに画素）。"""
    image: object
    x: float
    y: float
    width: float


def _load(folder):
    from PIL import Image

    images = {}
    for shape in SHAPES:
        path = folder / f"{shape}.png"
        if path.is_file():
            with Image.open(path) as source:
                images[shape] = source.convert("RGBA")
    require("A" in images and ("M" in images or "rest" in images), f"{folder.name}: A.png と、閉じた口の M.png か rest.png が要ります")
    sizes = {image.size for image in images.values()}
    require(len(sizes) == 1, f"{folder.name}: 口の絵の大きさをそろえてください（{sorted(sizes)}）")
    width, height = sizes.pop()
    x, y, span = width / 2, height / 2, width
    settings = folder / "sprites.json"
    if settings.is_file():
        data = read_json(settings)
        try:
            (x, y), span = data["anchor"], data["width"]
            fine = all(type(v) in (int, float) and math.isfinite(v) for v in (x, y, span)) and 0 <= x <= width and 0 <= y <= height and span > 0
        except (KeyError, TypeError, ValueError):
            fine = False
        require(fine, f"{folder.name}/sprites.json は anchor [x, y]（絵の中の画素）と width（正の数）を書いてください")
    cels = {}
    for shape in SHAPES:
        found = next(s for s in (shape, *_INSTEAD.get(shape, ()), "A") if s in images)
        cels[shape] = Cel(images[found], x, y, span)
    return cels, sorted(set(SHAPES) - set(images))


class Sprites:
    """コマの順に pick を呼ぶ。行の expression があれば、その名前の下位フォルダの絵を使う。"""

    def __init__(self, folder, rows, *, hold=2, strength=1.0):
        require(strength == 1, "口の絵は大きさを変えずに選ぶので、--strength では弱められません。弱い口の絵は expression の下位フォルダに置いてください")
        require(folder.is_dir(), f"口の絵のフォルダがありません: {folder}")
        require(type(hold) is int and 1 <= hold <= 24, "--sprite-hold は 1〜24 コマの整数です")
        self.sets, self.missing = {}, {}
        spans = []
        for row in rows:
            name = row.get("expression")
            if row.get("mora"):
                require(name is None or (isinstance(name, str) and name and not set(name) & set("/\\:") and name not in (".", "..")),
                        "expression は口の絵の下位フォルダの名前です")
                spans.append((row["mora"][0][1], name))
        self._spans = sorted(spans, key=lambda span: span[0])
        for name in {None, *(name for _, name in spans)}:
            try:
                self.sets[name], self.missing[name or ""] = _load(folder / name if name else folder)
            except PipelineError:
                # 全部の行に表情があれば、直下の絵は無くてよい。
                if name is not None or not spans or any(n is None for _, n in spans):
                    raise
        self.hold = hold
        self._shape, self._age = "rest", hold
        self.used = {}

    def pick(self, weights, t):
        """いちばん重い形の絵。短いちらつきは hold コマ抑えるが、唇を閉じる M はすぐ出す。"""
        levels = {**weights, "rest": max(0.0, 1.0 - sum(weights.values()))}
        best = max(SHAPES, key=lambda shape: levels[shape])
        if best != self._shape and (self._age >= self.hold or best == "M"):
            self._shape, self._age = best, 0
        self._age += 1
        self.used[self._shape] = self.used.get(self._shape, 0) + 1
        at = bisect_right([start for start, _ in self._spans], t + 0.130) - 1
        name = self._spans[max(at, 0)][1] if self._spans else None
        return self.sets[name][self._shape]

    def summary(self):
        return {"frames": self.used, "substituted": {k: v for k, v in self.missing.items() if v}, "hold": self.hold}


def draw(frame, cel, pose):
    """絵を、口角の中点・幅・傾き・顔の向きに合わせて置く。yaw は幅、pitch は高さを余弦で縮める。"""
    from PIL import Image

    scale = pose.width / cel.width
    image, x, y = cel.image, cel.x, cel.y
    if scale < 1:   # 縮小は先に面積で平均し、下の変換では大きさを変えない
        size = [max(1, round(v * scale)) for v in image.size]
        x, y = x * size[0] / image.width, y * size[1] / image.height
        image, scale = image.resize(size, Image.Resampling.LANCZOS), 1
    wide, tall = scale * math.cos(math.radians(pose.yaw)), scale * math.cos(math.radians(pose.pitch))
    radius = math.ceil(math.hypot(max(x, image.width - x), max(y, image.height - y)) * scale) + 2
    left, top = max(0, int(pose.x) - radius), max(0, int(pose.y) - radius)
    right, bottom = min(frame.width, int(pose.x) + radius), min(frame.height, int(pose.y) + radius)
    if right <= left or bottom <= top:
        return
    c, s = math.cos(math.radians(pose.angle)), math.sin(math.radians(pose.angle))
    dx, dy = left - pose.x, top - pose.y
    inverse = (c / wide, -s / wide, x + (c * dx - s * dy) / wide, s / tall, c / tall, y + (s * dx + c * dy) / tall)
    tile = image.transform((right - left, bottom - top), Image.Transform.AFFINE, inverse, resample=Image.Resampling.BICUBIC)
    frame.alpha_composite(tile, (left, top))
