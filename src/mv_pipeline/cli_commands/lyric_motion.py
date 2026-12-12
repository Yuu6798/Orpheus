"""Transparent RGBA frames driven by individually timed glyphs."""
from functools import lru_cache
from pathlib import Path
import math

from ..io import read_json
from ..lyric_motion import LyricMotion
from ._sequence import add_frame_args, new_sequence


def _lyric_motion_parser(commands):
    parser = commands.add_parser("lyric-motion", help="リリックモーション（文字別の透過連番）",
                                 description="歌詞を一文字ずつ歌い出しに合わせて動かし、透過PNG連番にする。")
    add_frame_args(parser)
    parser.add_argument("--size", required=True, nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="output canvas in pixels")
    parser.add_argument("--font", type=Path, help="local font file (required for non-ASCII lyrics)")


def _rgb(value):
    if isinstance(value, str) and len(value) == 7 and value.startswith("#"):
        try:
            color = bytes.fromhex(value[1:])
        except ValueError:
            pass
        else:
            if len(color) == 3:
                return tuple(color)
    raise ValueError("color must be #RRGGBB")


def _phrase(row, width, height):
    if not isinstance(row, dict):
        raise ValueError("expected a phrase object")
    options = dict(row)
    # Accept the same checked rows as lipsync. Never guess individual onsets.
    for k in ("mora", "kana", "start"):
        options.pop(k, None)
    end = options.pop("end", None)
    options.setdefault("stop", end)
    options.setdefault("x", width / 2)
    options.setdefault("y", height / 2)
    options.setdefault("size", height / 10)
    ink = options.pop("color", "#FFFFFF")
    echo = _rgb(options.pop("trail_color", "#00C4CF"))
    stroke = _rgb(options.pop("outline", "#101728"))
    try:
        motion = LyricMotion(**options)
    except TypeError as exc:
        raise ValueError(f"invalid motion options: {exc}") from exc
    if max(motion.sizes) > max(width, height):
        raise ValueError("size exceeds canvas")
    if isinstance(ink, list):
        if len(ink) != len(motion.text):
            raise ValueError("one color per non-space character required")
        colors = [_rgb(c) for c in ink]
    else:
        colors = [_rgb(ink)] * len(motion.text)
    return motion, colors, echo, stroke


def _painter(font_path, characters):
    from PIL import Image, ImageDraw, ImageFont

    em = 192
    font = ImageFont.truetype(str(font_path), em) if font_path else ImageFont.load_default(size=em)

    # A missing glyph often has a nonempty bounding box (the .notdef rectangle).
    missing = font.getmask(chr(0x10FFFF))
    for char in sorted(characters):
        mask = font.getmask(char)
        if not mask.getbbox() or (mask.size == missing.size and bytes(mask) == bytes(missing)):
            raise ValueError(f"font has no distinct glyph for {char!r} (U+{ord(char):04X})")

    @lru_cache(maxsize=256)
    def stamp(char, rgb, outline):
        left, top, right, bottom = font.getbbox(char, stroke_width=4)
        cel = Image.new("RGBA", (right - left + 2, bottom - top + 2))
        ImageDraw.Draw(cel).text((1 - left, 1 - top), char, fill=rgb, font=font,
                                 stroke_width=4, stroke_fill=outline)
        bbox = cel.getbbox()
        if not bbox:
            raise ValueError(f"no visible glyph: {char!r}")
        return cel.crop(bbox)

    def draw(canvas, glyph, color, outline):
        if glyph.size <= 1 or glyph.opacity < .008:
            return
        if not all(math.isfinite(k) for k in (glyph.size, glyph.angle, glyph.x, glyph.y, glyph.opacity)):
            raise ValueError("non-finite character transform")
        tile = stamp(glyph.char, color, outline)
        scale = glyph.size / em
        size = tuple(max(1, round(v * scale)) for v in tile.size)
        if max(size) > 8192:
            raise ValueError("rendered glyph too large")
        tile = tile.resize(size, Image.Resampling.LANCZOS)
        if glyph.angle:
            tile = tile.rotate(glyph.angle, Image.Resampling.BICUBIC, expand=True)
        if glyph.opacity < 1:
            tile.putalpha(tile.getchannel("A").point(lambda a: a * glyph.opacity))
        canvas.alpha_composite(tile, (round(glyph.x - tile.width / 2), round(glyph.y - tile.height / 2)))

    return draw


def lyric_motion_command(args):
    from PIL import Image

    width, height = args.size
    if not (0 < width <= 8192 and 0 < height <= 8192):
        raise ValueError("--size needs two sides in 1..8192")
    rows = read_json(args.timing)
    if not isinstance(rows, list) or not rows:
        raise ValueError("timing must be a non-empty array of phrases")
    phrases = []
    for i, row in enumerate(rows):
        try:
            phrase = _phrase(row, width, height)
            if not args.font and not phrase[0].text.isascii():
                raise ValueError("specify --font for non-ASCII lyrics")
            phrases.append(phrase)
        except ValueError as exc:
            raise ValueError(f"row {i}: {exc}") from exc
    draw = _painter(args.font, {c for motion, *_ in phrases for c in motion.text})
    with new_sequence(args) as output:
        for index in range(args.frames):
            t = index / args.fps
            canvas = Image.new("RGBA", (width, height))
            for motion, colors, echo, outline in phrases:
                for glyph in motion.sample(t):
                    draw(canvas, glyph, echo if glyph.trail else colors[glyph.index], outline)
            canvas.save(output / f"{index:06d}.png")
    return {"layer": str(args.out), "phrases": len(phrases), "frames": args.frames, "fps": args.fps,
            "size": [width, height], "glyphs": sum(len(p[0].text) for p in phrases)}
