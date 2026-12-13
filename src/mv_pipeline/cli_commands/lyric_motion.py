"""Transparent RGBA frames driven by individually timed glyphs."""
import math
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import cast

from ..io import atomic_json, read_json
from ..lyric_motion import LyricMotion
from ._sequence import add_frame_args, new_sequence, write_frames


def _lyric_motion_parser(commands):
    parser = commands.add_parser("lyric-motion", help="リリックモーション（文字別の透過連番）",
                                 description="歌詞を一文字ずつ歌い出しに合わせて動かし、透過PNG連番にする。")
    add_frame_args(parser)
    parser.add_argument("--size", required=True, nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="output canvas in pixels")
    parser.add_argument("--font", type=Path, help="local font file (required for non-ASCII lyrics)")
    parser.add_argument("--avoid-faces", type=Path,
                        help="reposition whole phrases using projected faces.json from mv gate faces")
    parser.add_argument("--face-margin", type=int,
                        help="gap from faces, canvas edges and other phrases in pixels (default 4%% of short side)")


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


def _painter(font_path, characters, *, stroke_width=4):
    from PIL import Image, ImageDraw, ImageFont

    em = 192
    font = ImageFont.truetype(str(font_path), em) if font_path else ImageFont.load_default(size=em)

    # A missing glyph often has a nonempty bounding box (the .notdef rectangle).
    def mask_bytes(mask) -> bytes:
        # Pillow exposes single-channel glyphs as an indexed sequence of bytes.
        return bytes(cast(Iterable[int], mask))

    missing = font.getmask(chr(0x10FFFF))
    for char in sorted(characters):
        mask = font.getmask(char)
        if not mask.getbbox() or (mask.size == missing.size and mask_bytes(mask) == mask_bytes(missing)):
            raise ValueError(f"font has no distinct glyph for {char!r} (U+{ord(char):04X})")

    @lru_cache(maxsize=256)
    def stamp(char, rgb, outline):
        left, top, right, bottom = font.getbbox(char, stroke_width=stroke_width)
        cel = Image.new("RGBA", (math.ceil(right - left) + 2, math.ceil(bottom - top) + 2))
        ImageDraw.Draw(cel).text((1 - left, 1 - top), char, fill=rgb, font=font,
                                 stroke_width=stroke_width, stroke_fill=outline)
        bbox = cel.getbbox()
        if not bbox:
            raise ValueError(f"no visible glyph: {char!r}")
        return cel.crop(bbox)

    @lru_cache(maxsize=128)
    def scaled(char, rgb, outline, size):
        return stamp(char, rgb, outline).resize(size, Image.Resampling.LANCZOS)

    def paint(glyph, color, outline):
        if glyph.size <= 1 or glyph.opacity < .008:
            return
        if not all(math.isfinite(k) for k in (glyph.size, glyph.angle, glyph.x, glyph.y, glyph.opacity)):
            raise ValueError("non-finite character transform")
        tile = stamp(glyph.char, color, outline)
        scale = glyph.size / em
        size = tuple(max(1, round(v * scale)) for v in tile.size)
        if max(size) > 8192:
            raise ValueError("rendered glyph too large")
        # Reuse repeated sizes during a held note. Cache at most 8 MiB of pixels.
        shared = size[0] * size[1] <= 128 * 128
        if shared:
            tile = scaled(glyph.char, color, outline, size)
        else:
            tile = tile.resize(size, Image.Resampling.LANCZOS)
        if glyph.angle:
            tile = tile.rotate(glyph.angle, Image.Resampling.BICUBIC, expand=True)
        if glyph.opacity < 1:
            if shared and not glyph.angle:
                tile = tile.copy()  # Changing opacity must not mutate the cached stamp.
            tile.putalpha(tile.getchannel("A").point(lambda a: a * glyph.opacity))
        return tile, glyph.x - tile.width / 2, glyph.y - tile.height / 2

    return paint


def _tiles(phrase, paint, t):
    motion, colors, echo, outline = phrase
    for glyph in motion.sample(t):
        tile = paint(glyph, echo if glyph.trail else colors[glyph.index], outline)
        if tile:
            yield tile


def _ink(phrase, paint, frames, fps):
    """Measure the actual glyphs, strokes, trails and motion before any canvas clipping."""
    bounds = ({}, {})
    for index in range(frames):
        rects = ([], [])
        for tile, x, y in _tiles(phrase, paint, index / fps):
            box = tile.getbbox()
            if box:
                a, b, c, d = box
                # Store both round-to-even outcomes relative to the same origin.
                # An offset of two pixels always preserves the rounding direction.
                for step in (0, 1):
                    u, v = round(x + step) - step, round(y + step) - step
                    rects[step].append((u + a, v + b, u + c, v + d))
        if rects[0]:
            for step in (0, 1):
                left, top, right, bottom = zip(*rects[step])
                bounds[step][index] = min(left), min(top), max(right), max(bottom)
    return bounds


def _fit(row, phrase, paint, obstacles, margin, args):
    """Try a translation, then the other writing direction if there is no space."""
    from ..lyric_layout import displacement, rounded_displacement

    motion = phrase[0]
    for vertical in (motion.vertical, not motion.vertical):
        candidate = row if vertical == motion.vertical else dict(row, vertical=vertical)
        layout = phrase if candidate is row else _phrase(candidate, *args.size)
        ink, odd = _ink(layout, paint, args.frames, args.fps)
        for gap in (margin, margin + 1):
            shift = rounded_displacement(ink, odd, obstacles, args.size, gap)
            if shift is None:
                break
            if shift == (0, 0):
                return candidate, layout, ink, shift
            dx, dy = shift
            placed = dict(candidate, x=motion.x + dx, y=motion.y + dy)
            final = _phrase(placed, *args.size)
            bounds, _ = _ink(final, paint, args.frames, args.fps)
            # Recheck the actual saved coordinates for floating-point drift.
            if displacement(bounds, obstacles, args.size, margin) == (0, 0):
                return placed, final, bounds, shift
    return None


def _layout(args, rows, phrases, paint):
    from ..lyric_layout import protected_boxes

    margin = round(.04 * min(args.size)) if args.face_margin is None else args.face_margin
    if not 0 <= margin * 2 < min(args.size):
        raise ValueError("--face-margin must be nonnegative and leave room inside the canvas")
    obstacles = protected_boxes(read_json(args.avoid_faces), args.size, args.frames, args.fps)
    result = {"protected_frames": len(obstacles), "margin": margin, "moves": []}
    adjusted, layouts = [], []
    for i, (row, phrase) in enumerate(zip(rows, phrases)):
        found = _fit(row, phrase, paint, obstacles, margin, args)
        if found is None:
            raise ValueError(f"row {i}: no free position for the entire phrase, try a smaller size or split the row")
        placed, final, bounds, (dx, dy) = found
        adjusted.append(placed)
        layouts.append(final)
        for frame, rect in bounds.items():
            obstacles[frame].append(rect)
        if placed is not row:
            result["moves"].append({"row": i, "dx": dx, "dy": dy, "vertical": final[0].vertical})
    return adjusted, layouts, result


def lyric_motion_command(args):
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
    if args.face_margin is not None and not args.avoid_faces:
        raise ValueError("--face-margin requires --avoid-faces")
    paint = _painter(args.font, {c for motion, *_ in phrases for c in motion.text})
    result = {"layer": str(args.out), "phrases": len(phrases), "frames": args.frames, "fps": args.fps,
              "size": [width, height], "glyphs": sum(len(p[0].text) for p in phrases)}
    with new_sequence(args) as output:
        if args.avoid_faces:
            adjusted, phrases, report = _layout(args, rows, phrases, paint)
            atomic_json(output / "timing.json", adjusted)
            result["layout"] = dict(report, timing=str(args.out / "timing.json"))

        def draw(canvas, index):
            t = index / args.fps
            for phrase in phrases:
                for tile, x, y in _tiles(phrase, paint, t):
                    canvas.alpha_composite(tile, (round(x), round(y)))

        write_frames(output, (width, height), args.frames, draw)
    return result
