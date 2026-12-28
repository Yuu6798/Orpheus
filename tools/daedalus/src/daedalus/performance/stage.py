"""Camera and two planes of weather. All spatial phases are functions of the index."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .acting import smooth


def window(value, t):
    if isinstance(value, list):
        if len(value) != 2:
            raise ValueError("expected a pair of camera endpoints")
        return value[0] + t * (value[1] - value[0])
    return value


def backdrop(image, shot, t, size, kick, snare):
    zoom = window(shot.get("zoom", 1), t)
    if not 1 <= zoom <= 10:
        raise ValueError("unsupported zoom")
    scale = max(size[0] / image.width, size[1] / image.height) * zoom
    width, height = np.asarray(size) / scale
    dx = (image.width - width) / 2 + window(shot.get("pan", 0), t) / scale
    dy = (image.height - height) / 2 + window(shot.get("tilt", 0), t) / scale
    x, y = np.clip([dx, dy], [0, 0], [image.width - width, image.height - height])
    plate = image.resize(size, Image.Resampling.BICUBIC, box=(x, y, x + width, y + height))
    strength = min(1, kick + 0.55 * snare)
    if strength > 0:
        plate = Image.blend(plate, Image.new("RGB", size, shot.get("light", "#c6abff")), strength * 0.19)
    return plate


def light(image, foreground, strength, ground):
    matte = foreground.getchannel("A")
    if ground is not None:
        x, y, width = ground
        shadow = Image.new("L", image.size)
        ImageDraw.Draw(shadow).ellipse((x - width, y - width * 0.086, x + width, y + width * 0.086), fill=164)
        image.paste(
            (15, 13, 43), (0, 0, *image.size), shadow.filter(ImageFilter.GaussianBlur(max(1, width * 0.049)))
        )
    blur = matte.filter(ImageFilter.GaussianBlur(image.height * (0.008 + 0.008 * strength)))
    fringe = ImageChops.subtract(blur, matte).point(lambda k: k * (0.42 + strength))
    image.paste((210, 174, 250), (0, 0, *image.size), fringe)
    image.paste(foreground, (0, 0), matte)
    rim = ImageChops.subtract(matte, blur).point(lambda k: k * (0.28 + 0.5 * strength))
    image.paste((255, 218, 255), (0, 0, *image.size), rim)


@lru_cache(maxsize=180)
def petal(length, index, angle, front):
    radius = 24
    tile = Image.new("RGBA", (radius * 2, radius * 2))
    draw = ImageDraw.Draw(tile)
    fill = [(255, 187, 224), (244, 159, 207), (255, 224, 238)][index]
    draw.polygon(
        [(4, 24), (11, 14), (23, 10), (38, 13), (45, 20), (38, 24), (43, 29), (30, 35), (17, 34)],
        fill=(*fill, 206 if front else 180),
    )
    draw.line([(9, 24), (21, 26), (36, 22)], fill=(255, 242, 249, 208), width=2)
    patch = tile.rotate(angle, Image.Resampling.BICUBIC)
    patch = patch.resize((length, length), Image.Resampling.LANCZOS)
    return patch.filter(ImageFilter.GaussianBlur(length * 0.075 if front else 0.3))


def petals(layer, time, front):
    w, h = layer.size
    for i in range(16 if front else 52):
        a = i + (127 if front else 0)
        phase = 2.399963 * a
        rate = 0.095 + 0.07 * ((a * 0.414214) % 1)
        y = ((a * 0.73173 + rate * time) % 1) * 1.2 - 0.1
        x = (a * 0.618034 + time * 0.041 + 0.07 * sin(phase + time * 0.93)) % 1.16 - 0.08
        length = max(4, round((0.037 if front else 0.014) * h * (1 + 0.35 * sin(phase))))
        tilt = int(round(12 * (phase + time * (1 + 0.4 * cos(i))) / (2 * pi))) % 12
        tile = petal(length, i % 3, tilt * 30, front)
        layer.alpha_composite(tile, (int(x * w) - length // 2, int(y * h) - length // 2))


def rain(layer, time, front):
    w, h = layer.size
    draw = ImageDraw.Draw(layer)
    for i in range(128 if front else 410):
        a = i + (545 if front else 0)
        speed = 2.1 + 0.85 * ((a * 0.33987) % 1)
        tick = a * 0.5283 + speed * time
        y = (tick % 1) * 1.16 - 0.1
        x = (a * 0.618034 - time * 0.26 + 0.013 * int(tick)) % 1.12 - 0.06
        length = h * (0.071 if front else 0.036) * speed / 3
        draw.line(
            (x * w, y * h, x * w - length * 0.22, y * h + length),
            fill=(198, 216, 255, int(25 + (i * 31) % 58)),
            width=2 if front else 1,
        )


def weather(image, kind, time, front, guard=None):
    if not kind:
        return 0
    if kind not in {"petals", "rain"}:
        raise ValueError("unknown weather")
    layer = Image.new("RGBA", image.size)
    if kind == "rain":
        rain(layer, time, front)
        layer = layer.filter(ImageFilter.GaussianBlur(1.05 if front else 0.42))
    else:
        petals(layer, time, front)
    hidden = 0
    if guard is not None:
        matte = layer.getchannel("A")
        eyes = guard.point(lambda x: 255 if x > 0 else 0)
        hidden = np.count_nonzero(np.asarray(ImageChops.multiply(eyes, matte)))
        if hidden:
            expanded = eyes.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(5))
            matte = ImageChops.subtract(matte, ImageChops.lighter(expanded, eyes))
            layer.putalpha(matte)
        if ImageChops.multiply(eyes, matte).getbbox():
            raise ValueError("foreground intersects protected eyes")
    image.paste(layer, (0, 0), layer)
    return int(hidden)


def finish(image, frame, plan):
    fade = plan.get("fade_in", 0)
    if frame < fade:
        return Image.blend(Image.new("RGB", image.size), image, float(smooth(frame / fade)))
    return image
