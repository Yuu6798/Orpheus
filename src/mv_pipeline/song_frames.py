"""Typeset lyrics to one transparent sequence, respecting the exported frame spans."""

from dataclasses import replace

from PIL import ImageFont

from .cli_commands._sequence import write_frames
from .cli_commands.lyric_motion import _painter
from .io import PipelineError
from .lyric_motion import Glyph, LyricMotion
from .sheet import find_font
from .validate import require

EM = 192
INK = (255, 250, 238)
ACCENT = (255, 218, 149)
OUTLINE = (15, 18, 36)


def _break(text, measure, available):
    if measure(text) <= available:
        return [text]
    # Prefer word boundaries. Japanese can break between ordinary characters.
    choices = []
    for i in range(1, len(text)):
        first, second = text[:i].rstrip(), text[i:].lstrip()
        if not first or not second or second[0] in "、。，．）」』？！!?.,;:" or first[-1] in "（「『":
            continue
        if first[-1].isascii() and second[0].isascii() and first[-1].isalnum() and second[0].isalnum() and not text[i].isspace():
            continue
        choices.append((max(measure(first), measure(second)), first, second))
    return list(min(choices)[1:]) if choices else [text]


def _arrange(line, font, size, anchor):
    width, height = size
    short = min(size)
    preferred = short * (.095 if height > width else .079)
    available = width * .84
    tracking = .055 * EM
    text = line["display"]
    require(len(text) <= 180, f"{line['id']} が長すぎます。歌詞を複数の行に分けてください")
    metrics = {c: (font.getlength(c) + tracking, font.getbbox(c, anchor="ls")) for c in set(text)}

    def measure(s):
        return sum(metrics[c][0] for c in s) - tracking

    rows = _break(text, measure, available * EM / (preferred * .74))
    pixels = min(preferred, available * EM / max(1, max(map(measure, rows))))
    require(pixels >= max(8, .043 * short), f"{line['id']} が画面に収まりません。歌詞を短い行に分けてください")
    middle = height * {"lower": .79, "center": .5, "upper": .21}[anchor]
    centers = []
    for i, row in enumerate(rows):
        x = (width - measure(row) * pixels / EM) / 2
        y = middle + ((i - (len(rows) - 1) / 2) * 1.35 + .34) * pixels
        for c in row:
            advance, (left, top, right, bottom) = metrics[c]
            if not c.isspace():
                centers.append((x + (left + right) * .5 * pixels / EM, y + (top + bottom) * .5 * pixels / EM))
            x += advance * pixels / EM
    return pixels, centers


def _make_line(line, font, size, fps, motion, anchor, bpm):
    pixels, centers = _arrange(line, font, size, anchor)
    a, b = line["start_frame"] / fps, line["end_frame"] / fps
    count = len(centers)
    step = min(.045, (b - a) * .28 / count, .55 / count)
    starts = [a + i * step for i in range(count)]
    phrase = LyricMotion(line["display"], starts, b + .24, 0, 0, 100, trail=False, bpm=bpm or 120,
                         mode="float" if motion == "still" else motion)

    def sample(t):
        if motion == "still":
            for i, (x, y) in enumerate(centers):
                yield Glyph(i, phrase.text[i], x, y, pixels, 0, 1), INK
            return
        for g in phrase.sample(t):
            x, y = centers[g.index]
            dx = g.x - (g.index - (count - 1) / 2) * 100
            fade = max(.42, min(1, (b - t) * 7))
            moving = replace(g, x=x + dx * pixels / 100, y=y + g.y * pixels / 115,
                             size=g.size * pixels / 100, opacity=g.opacity * fade)
            yield moving, ACCENT if t < starts[g.index] + .13 else INK

    return sample


def compose(props, font_path=None, motion="float", anchor="lower", bpm=None):
    size = props["width"], props["height"]
    fps = props["fps"]
    chars = {ch for row in props["lines"] for ch in row["display"] if not ch.isspace()}
    path = find_font(font_path) if font_path or any(not c.isascii() for c in chars) else None
    try:
        font = ImageFont.truetype(path, EM) if path else ImageFont.load_default(size=EM)
        paint = _painter(path, chars, stroke_width=10)
    except (OSError, ValueError) as exc:
        raise PipelineError(f"歌詞に合うフォントを --font で指定してください（{exc}）") from exc
    spans = [(row, _make_line(row, font, size, fps, motion, anchor, bpm)) for row in props["lines"]]
    # write_frames always invokes draw on the caller in ascending order.
    current = 0

    def draw(frame, index):
        nonlocal current
        while current < len(spans) and index >= spans[current][0]["end_frame"]:
            current += 1
        if current == len(spans) or index < spans[current][0]["start_frame"]:
            return
        for glyph, color in spans[current][1](index / fps):
            tile = paint(glyph, color, OUTLINE)
            if tile:
                image, x, y = tile
                frame.alpha_composite(image, (round(x), round(y)))

    def render(folder, cached=None):
        folder.mkdir()
        write_frames(folder, size, props["duration_frames"], draw, cached=cached)

    return render, path
