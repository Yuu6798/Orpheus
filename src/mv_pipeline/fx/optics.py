"""レンズとシャッターの部品（fx-shot/0.7 の camera.focus・motion_blur・post）。どれも時刻と設定だけで決まり、線形の float32 に掛ける。

    被写界深度   camera.focus: 画素ごとに ぼけの半径 = max_px·clip((|深さ − focus| − range) / (1 − range), 0, 1)（1920 幅換算）。
                 半径を段階に分けてぼかした画を作り、画素ごとに隣の 2 段を混ぜる。ピントの合った所の色が奥のぼけへにじまないよう、
                 奥のぼけは手前の画素を除いて（重みつきで）平均する。1 枚の画と深さからの近似で、隠れた所は写らない
    モーションブラー motion_blur: シャッターの開いている間（shutter/360 コマ。時刻 t を中心）を samples 個に分け、線形で平均する
    光彩         post.bloom: 明るい所（threshold より上）を 3 つの幅でぼかして足す
    残像         post.echo: step_s ごとに前の時刻の画を count 枚、decay の比で弱めて重ねる
"""
import cv2
import numpy as np

from . import timeline

LEVELS = 6                      # 被写界深度の、ぼけの段の数（0 を含まない）
_BOX = ((0.25, 0.5), (0.5, 0.3), (1.0, 0.2))      # 光彩の (半径の比, 重み)


def _kernel(radius, shape):
    if shape == "gaussian":
        return None
    size = 2 * int(np.ceil(radius)) + 1
    grid = np.arange(size, dtype=np.float32) - size // 2
    distance = np.hypot(grid[None], grid[:, None])
    disc = np.clip(radius + 0.5 - distance, 0, 1)
    return disc / disc.sum()


def _blur(image, radius, shape):
    kernel = _kernel(radius, shape)
    if kernel is None:
        return cv2.GaussianBlur(image, (0, 0), max(radius / 2, 0.3), borderType=cv2.BORDER_REPLICATE)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def focus_at(focus, t):
    keys = focus["depth"]
    return timeline.interp_scalar(keys, t) if len(keys) > 1 else keys[0]["v"]


def defocus(image, depth, focus, t, width):
    """image（線形）に被写界深度を掛ける。depth は同じ大きさの 0..1（1 = 手前）。"""
    limit = focus["max_px"] * width / 1920.0
    if limit < 0.3:
        return image
    at = focus_at(focus, t)
    amount = np.clip((np.abs(depth - np.float32(at)) - focus["range"]) / max(1.0 - focus["range"], 1e-6), 0, 1).astype(np.float32)
    level = amount * np.float32(LEVELS)
    if float(level.max()) <= 1e-4:
        return image
    out = image.copy()
    for step in range(1, int(np.ceil(float(level.max()))) + 1):
        # この段の画: ぼけの小さい（ピントの合った）画素を除いて平均する。混ぜる相手がほとんど無い細い物は、足りない分を元の色で補う
        weight = np.clip(level - (step - 1.5), 0, 1)
        radius = limit * step / LEVELS
        spread = _blur(weight, radius, focus["shape"])
        lack = np.maximum(np.float32(1e-3) - spread, 0)[..., None]
        blurred = (_blur(image * weight[..., None], radius, focus["shape"]) + lack * image) / (spread[..., None] + lack)
        mix = np.clip(level - (step - 1), 0, 1)[..., None]
        out += (blurred - out) * mix
    return out


def defocus_layer(color, alpha, depth, focus, t, width):
    """乗算済みの色と不透明度の層（深さは 1 つの値 depth）を、同じ半径でぼかした (色, 不透明度)。"""
    away = (abs(depth - focus_at(focus, t)) - focus["range"]) / max(1.0 - focus["range"], 1e-6)
    radius = focus["max_px"] * width / 1920.0 * min(max(away, 0.0), 1.0)
    if radius < 0.3:
        return color, alpha
    return _blur(np.ascontiguousarray(color), radius, focus["shape"]), _blur(np.ascontiguousarray(alpha), radius, focus["shape"])


def shutter_times(blur, t, fps):
    """motion_blur の、平均する時刻の列（t を中心）。負の時刻は 0 に止める。"""
    count, span = blur["samples"], blur["shutter_deg"] / 360.0 / fps
    return [max(0.0, t + span * ((i + 0.5) / count - 0.5)) for i in range(count)]


def average(draw, times):
    total = draw(times[0]).astype(np.float32, copy=True)
    for t in times[1:]:
        total += draw(t)
    return total / np.float32(len(times))


def bloom(image, settings, width):
    bright = np.maximum(image - np.float32(settings["threshold"]), 0)
    if not bright.any():
        return image
    scale = min(1.0, 480 / width)            # 広いぼかしなので、縮めた大きさで計算する
    small = cv2.resize(bright, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bright
    glow = np.zeros_like(small)
    for ratio, weight in _BOX:
        sigma = max(0.3, settings["radius_px"] * width / 1920.0 * scale * ratio)
        glow += np.float32(weight) * cv2.GaussianBlur(small, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    if scale < 1:
        glow = cv2.resize(glow, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    tint = np.array(settings["color"], np.float32) / 255.0
    return image + glow * (np.float32(settings["strength"]) * tint)


def echo(draw, image, settings, t):
    """image（時刻 t の線形）に、前の時刻の画を重ねる。draw(t) は残像を掛ける前の線形の画。0 秒より前の画は重ねない。"""
    out, weight = image, 1.0
    if settings["mode"] == "mix":
        out, total = image.astype(np.float32, copy=True), 1.0
    for number in range(1, settings["count"] + 1):
        weight *= settings["decay"]
        before = t - number * settings["step_s"]
        if before < 0:
            break
        past = draw(before)
        if settings["mode"] == "lighten":
            out = np.maximum(out, past * np.float32(weight))
        elif settings["mode"] == "add":
            out = out + past * np.float32(weight)
        else:
            out += past * np.float32(weight)
            total += weight
    return out / np.float32(total) if settings["mode"] == "mix" else out
