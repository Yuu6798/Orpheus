"""カット検出の正解付き合成素材（`mv inspect demo DIR --cuts`）。実作品の素材は使わない。

ショットは種から作った模様と図形で、静止・ゆっくりした移動・寄り・人物役の図形の動きのどれか。切り替えは 1 コマの切り替え（似た配色を含む）、
4〜24 コマの重なり、黒をはさむもの。余計な候補のもとになる所（全面の光・残る光・速い画面移動・1 秒ほどの移動・照明の切り替え）も、切り替えの無い所に入れる。

    clip.mp4 / cuts_truth.json（inspect-cuts-truth/0.1。frames は切り替えとして数えてよいコマ [開始, 終了)）
"""
import json

import cv2
import numpy as np

from .. import encode
from ..creation import demo_directory

TRUTH_SCHEMA = "inspect-cuts-truth/0.1"
DISTRACTORS = ("flash", "glow", "whip", "travel", "light", "none")


def _picture(rng, size, base):
    """画面より一回り大きい絵。base は配色のもと（似た配色のショットを作るため、隣と同じ値も使う）。"""
    width, height = size
    image = np.zeros((height, width, 3), np.float32) + base
    for cells, gain in ((4, 55), (9, 35), (28, 18)):
        noise = rng.normal(0, gain, (max(2, cells * height // width), cells, 3)).astype(np.float32)
        noise = 0.65 * noise.mean(axis=2, keepdims=True) + 0.35 * noise
        image += cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(rng.integers(3, 8))):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        color = tuple(float(v) for v in np.clip(base + rng.normal(0, 60, 3), 0, 255))
        if rng.random() < 0.5:
            cv2.circle(image, (x, y), int(rng.integers(width // 24, width // 7)), color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(image, (x, y), (x + int(rng.integers(width // 16, width // 4)), y + int(rng.integers(height // 12, height // 3))), color, -1)
    return np.clip(image, 0, 255)


class _Shot:
    def __init__(self, rng, size, base):
        self.size = size
        self.picture = _picture(rng, (int(size[0] * 1.8), int(size[1] * 1.8)), base)
        self.move = ("still", "pan", "push", "figure")[int(rng.integers(0, 4))]
        self.way = rng.normal(0, 1, 2)
        self.way /= max(1e-6, float(np.hypot(*self.way)))
        self.figure = tuple(float(v) for v in rng.integers(20, 236, 3))
        self.phase = float(rng.random()) * 6.28

    def draw(self, t, whip=0.0):
        """ショットの頭から t 秒の絵。whip は速い画面移動の量（画面の幅の割合）。"""
        width, height = self.size
        zoom = 1.0 + (0.05 * t if self.move == "push" else 0.0)
        drift = self.way * (0.045 * t if self.move == "pan" else 0.0)
        cx = self.picture.shape[1] / 2 + (drift[0] + whip) * width
        cy = self.picture.shape[0] / 2 + drift[1] * height
        matrix = np.array([[zoom, 0, width / 2 - zoom * cx], [0, zoom, height / 2 - zoom * cy]], np.float32)
        image = cv2.warpAffine(self.picture, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if self.move == "figure":
            x = width * (0.5 + 0.12 * np.sin(2.2 * t + self.phase))
            cv2.ellipse(image, (int(x), int(height * 0.62)), (int(width * 0.09), int(height * 0.3)), 0, 0, 360, self.figure, -1, cv2.LINE_AA)
            cv2.circle(image, (int(x), int(height * 0.25)), int(height * 0.09), self.figure, -1, cv2.LINE_AA)
        return image


def plan(seed, shots, fps):
    """[(ショットの長さ, 次への切り替えの種類, 重なりのコマ数, 邪魔の種類)]。"""
    rng = np.random.default_rng(seed)
    kinds = ["cut", "cut", "cut", "crossfade", "crossfade", "fade"]
    out = []
    for index in range(shots):
        kind = kinds[int(rng.integers(0, len(kinds)))] if index < shots - 1 else None
        mixed = 0 if kind in ("cut", None) else int(rng.choice([4, 8, 12, 24] if kind == "crossfade" else [6, 10]))
        length = int(rng.integers(int(1.4 * fps), int(3.0 * fps)))
        out.append((length, kind, mixed, DISTRACTORS[int(rng.integers(0, len(DISTRACTORS)))]))
    return out


def frames(seed, shots=14, size=(320, 180), fps=24):
    """(コマの列, 正解)。正解は [{"frame", "frames", "kind"}]。重なりは次のショットと時間を重ねる。"""
    rng = np.random.default_rng(seed + 1000)
    entries = plan(seed, shots, fps)
    base = rng.integers(50, 200, 3).astype(np.float32)
    pictures = []
    for _ in entries:
        if rng.random() < 0.5:                                         # 半分は前のショットに近い配色（色の差の小さい切り替え）
            base = np.clip(base + rng.normal(0, 8, 3), 30, 220)
        else:
            base = rng.integers(40, 210, 3).astype(np.float32)
        pictures.append(_Shot(rng, size, base))
    truth, images = [], []
    for index, (length, kind, mixed, extra) in enumerate(entries):
        shot = pictures[index]
        lead = entries[index - 1][2] if index and entries[index - 1][1] == "crossfade" else 0
        at = lead + int(0.35 * fps) + 6                                # 邪魔は切り替えから離す
        hold = length + mixed if kind == "crossfade" else length
        drawn = []
        for i in range(hold):
            whip = 0.0
            if extra == "whip" and at <= i:
                whip = 0.6 * min(1.0, (i - at) / 5.0)
            if extra == "travel" and at <= i:                          # 止まった所から 1 秒ほど動いて、また止まるカメラ
                part = min(1.0, (i - at) / (0.9 * fps))
                whip = 0.35 * part * part * (3 - 2 * part)
            image = shot.draw(i / fps, whip)
            if extra == "flash" and at <= i < at + 2:
                image = image * 0.25 + 255 * 0.75
            if extra == "glow" and at <= i:
                image = image + 170 * np.exp(-(i - at) / 4.0)
            if extra == "light" and at <= i:
                image = image * 0.62
            drawn.append(np.clip(image, 0, 255))
        start = len(images) - lead
        for i in range(lead):                                          # 前のショットの終わりと混ぜる
            weight = (i + 1) / (lead + 1)
            images[start + i] = images[start + i] * (1 - weight) + drawn[i] * weight
        images += drawn[lead:]
        end = len(images)
        if kind == "cut":
            truth.append({"frame": end, "frames": [end, end + 1], "kind": "cut"})
        elif kind == "crossfade":
            truth.append({"frame": end - mixed // 2, "frames": [end - mixed, end + 1], "kind": "crossfade", "length": mixed})
        elif kind == "fade":
            for i in range(mixed):
                images[end - mixed + i] = images[end - mixed + i] * (1 - (i + 1) / mixed)
            truth.append({"frame": end, "frames": [end - mixed, end + mixed + 1], "kind": "fade", "length": 2 * mixed})
        if index and entries[index - 1][1] == "fade":
            before = entries[index - 1][2]
            for i in range(before):
                images[start + i] = images[start + i] * (i / before)
    return [np.clip(image, 0, 255).astype(np.uint8) for image in images], truth


def create(directory, seed=0, shots=14, size=(320, 180), fps=24):
    directory = demo_directory(directory)
    images, truth = frames(seed, shots, size, fps)
    encode.write_video(directory / "clip.mp4", iter(images), size, fps, 20, len(images))
    record = {"schema_version": TRUTH_SCHEMA, "video": {"name": "clip.mp4", "frames": len(images), "fps": fps}, "seed": seed,
              "boundaries": truth}
    path = directory / "cuts_truth.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"clip": str(directory / "clip.mp4"), "truth": str(path), "frames": len(images), "fps": fps, "boundaries": len(truth),
            "next": f"uv run mv inspect cuts {(directory / 'clip.mp4').as_posix()} --method context --truth {path.as_posix()}"}
