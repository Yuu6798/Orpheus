"""Typeset lyrics to one transparent sequence, respecting the exported frame spans."""

from dataclasses import replace
from itertools import accumulate

from PIL import Image, ImageFont

from ..caption_layout import split_caption as _break
from ..cli_commands._sequence import write_frames
from ..cli_commands.lyric_motion import _painter
from ..io import PipelineError
from ..lyric_motion import Glyph, LyricMotion
from ..sheet import find_font
from ..typesetting import graphemes
from ..validate import require
from . import typeset as song_typeset

EM = 192
INK = (255, 250, 238)
ACCENT = (255, 218, 149)
OUTLINE = (15, 18, 36)


def _seams(text):
    """見た目の 1 字の境目。結合文字や絵文字のつながりの途中を含まない。"""
    return list(accumulate(map(len, graphemes(text))))[:-1]


def _arrange(line, font, size, anchor, scale=1):
    width, height = size
    short = min(size)
    preferred = short * (.095 if height > width else .079) * scale
    available = width * .84
    tracking = .055 * EM
    text = line["display"]
    require(len(text) <= 180, f"{line['id']} が長すぎます。歌詞を複数の行に分けてください")
    metrics = {c: (font.getlength(c) + tracking, font.getbbox(c, anchor="ls")) for c in set(graphemes(text))}

    def measure(s):
        return sum(metrics[c][0] for c in graphemes(s)) - tracking

    rows = _break(text, measure, available * EM / (preferred * .74), splits=_seams(text))
    pixels = min(preferred, available * EM / max(1, max(map(measure, rows))))
    require(pixels >= max(8, .043 * short), f"{line['id']} が画面に収まりません。歌詞を短い行に分けてください")
    middle = height * {"lower": .79, "center": .5, "upper": .21}[anchor]
    centers = []
    for i, row in enumerate(rows):
        x = (width - measure(row) * pixels / EM) / 2
        y = middle + ((i - (len(rows) - 1) / 2) * 1.35 + .34) * pixels
        for c in graphemes(row):
            advance, (left, top, right, bottom) = metrics[c]
            if not c.isspace():
                centers.append((x + (left + right) * .5 * pixels / EM, y + (top + bottom) * .5 * pixels / EM))
            x += advance * pixels / EM
    return pixels, centers


def _set_line(line, font, size, fps, motion, anchor, bpm, options):
    """折り返し・縦書き・ルビ・語の時刻のどれかを選んだ行。動きは _make_line と同じで、色だけ歌に合わせて流せる。"""
    if song_typeset.wanted(options):
        pixels, placed = song_typeset.arrange(line, font, size, anchor, options)
    else:
        pixels, centers = _arrange(line, font, size, anchor, options.get("scale", 1))
        placed = [song_typeset.Placed(char, x, y, index=i) for i, (char, (x, y)) in
                  enumerate(zip(song_typeset.units(line["display"], options), centers, strict=True))]
    a, b = line["start_frame"] / fps, line["end_frame"] / fps
    count = max(p.index for p in placed) + 1
    step = min(.045, (b - a) * .28 / count, .55 / count)
    starts = [a + i * step for i in range(count)]
    spans = song_typeset.letter_spans(line["display"], line["words"], a, b, options) if line.get("words") else None
    phrase = None if motion == "still" else LyricMotion(
        line["display"], starts, b + .24, 0, 0, 100, trail=False, bpm=bpm or 120, mode=motion,
        units="vertical" if options.get("vertical") else "grapheme")

    def sample(t):
        moves = {g.index: g for g in phrase.sample(t)} if phrase else {}
        for p in placed:
            glyph = Glyph(p.index, p.char, p.x, p.y, pixels * p.scale, p.angle, 1)
            if phrase:
                g = moves.get(p.index)
                if g is None:
                    continue
                fade = max(.42, min(1, (b - t) * 7))
                glyph = replace(glyph, x=p.x + (g.x - (g.index - (count - 1) / 2) * 100) * pixels / 100, y=p.y + g.y * pixels / 115,
                                size=glyph.size * g.size / 100, angle=p.angle + g.angle, opacity=g.opacity * fade)
            if spans is None:
                yield glyph, INK if phrase is None or t >= starts[p.index] + .13 else ACCENT, 1
                continue
            begin, end = spans[p.index]
            sung = 1 if t >= end else 0 if t <= begin else (t - begin) / (end - begin)      # 長さ 0 の語もある
            if sung < 1:
                yield glyph, INK, 1
            if sung > 0:
                yield glyph, ACCENT, sung

    return sample


def _make_line(line, font, size, fps, motion, anchor, bpm, options):
    if any(options.values()) or song_typeset.units(line["display"], {}) != [c for c in line["display"] if not c.isspace()]:
        return _set_line(line, font, size, fps, motion, anchor, bpm, options)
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
                yield Glyph(i, phrase.text[i], x, y, pixels, 0, 1), INK, 1
            return
        for g in phrase.sample(t):
            x, y = centers[g.index]
            dx = g.x - (g.index - (count - 1) / 2) * 100
            fade = max(.42, min(1, (b - t) * 7))
            moving = replace(g, x=x + dx * pixels / 100, y=y + g.y * pixels / 115,
                             size=g.size * pixels / 100, opacity=g.opacity * fade)
            yield moving, ACCENT if t < starts[g.index] + .13 else INK, 1

    return sample


def _sung_part(image, fraction, vertical):
    """歌い終わった側だけを残す。横書きは左から、縦書きは上から。"""
    part = Image.new("RGBA", image.size)
    box = (0, 0, image.width, round(image.height * fraction)) if vertical else (0, 0, round(image.width * fraction), image.height)
    part.paste(image.crop(box), box)
    return part


class Layer:
    """歌詞の層。呼ぶと全コマを folder へ書き、draw は区間の試写（song_clip）が要るコマだけを同じ描き方で描く。"""

    def __init__(self, draw, size, count):
        self.draw, self.size, self.count = draw, size, count

    def __call__(self, folder, cached=None):
        folder.mkdir()
        write_frames(folder, self.size, self.count, self.draw, cached=cached)


def compose(props, font_path=None, motion="float", anchor="lower", bpm=None, options=None):
    """options は song_typeset の選択（wrap・vertical・ruby）と scale。行の words があれば、色を歌に合わせて流す。"""
    options = options or {}
    size = props["width"], props["height"]
    fps = props["fps"]
    chars = {ch for row in props["lines"] for ch in song_typeset.units(row["display"], options)}
    chars |= {ch for row in props["lines"] for *_, reading in row.get("ruby", ()) for ch in song_typeset.units(reading, options)}
    path = find_font(font_path) if font_path or any(not c.isascii() for c in chars) else None
    try:
        font = ImageFont.truetype(path, EM) if path else ImageFont.load_default(size=EM)
        paint = _painter(path, chars, stroke_width=10)
    except (OSError, ValueError) as exc:
        raise PipelineError(f"歌詞に合うフォントを、画面では「フォント」の欄、命令では --font で指定してください（{exc}）") from exc
    spans = [(row, _make_line(row, font, size, fps, motion, anchor, bpm, {**options, "words": bool(row.get("words"))}))
             for row in props["lines"]]
    # write_frames always invokes draw on the caller in ascending order.
    current = 0

    def draw(frame, index):
        nonlocal current
        while current < len(spans) and index >= spans[current][0]["end_frame"]:
            current += 1
        if current == len(spans) or index < spans[current][0]["start_frame"]:
            return
        for glyph, color, sung in spans[current][1](index / fps):
            tile = paint(glyph, color, OUTLINE)
            if tile:
                image, x, y = tile
                if sung < 1:
                    image = _sung_part(image, sung, options.get("vertical"))
                frame.alpha_composite(image, (round(x), round(y)))

    return Layer(draw, size, props["duration_frames"]), path
