"""Measure actual lyric ink and position it for a whole cut, including entry and exit."""
import math
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..caption_layout import check_glyphs, split_caption
from ..io import PipelineError
from ..validate import require
from .draft_input import POSITIONS


@dataclass(frozen=True)
class Glyph:
    image: Image.Image
    ink: tuple[int, int, int, int]
    min_ink_height: int


def _mask(text, font):
    left, top, right, bottom = font.getbbox(text)
    mask = Image.new("L", (max(1, right - left), max(1, bottom - top)))
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
    ink = mask.getbbox()
    return mask.crop(ink) if ink else None


def _glyph(line, load_font, size):
    width, height = size
    min_height = math.ceil(height * (0.12 if line.chorus else 0.08))
    stroke = max(1, round(height * 0.007))
    usable = width - 2 * (_side_margin(width) + stroke)
    text = line.text.expandtabs(4).splitlines()
    require(usable > 0, f"{line.id} の表示幅が足りません。画面の幅を広げてください")
    for points in range(min_height, 3 * min_height + 1):
        font = load_font(points)
        # Measure before rasterising: never allocate an arbitrarily wide intermediate mask.
        if len(text) == 1 and font.getlength(text[0]) > usable * 1.2:
            text = split_caption(text[0], font.getlength, usable)
        require(all(font.getlength(part) <= usable * 1.25 for part in text),
                f"{line.id} の幅が画面に収まりません。改行するか歌詞を分けてください")
        require(len(text) * min_height <= height, f"{line.id} の行数を減らしてください")
        masks = [(_mask(part, font) if part.strip() else None) for part in text]
        if all(not part.strip() or (mask is not None and mask.height >= min_height)
               for part, mask in zip(text, masks)):
            break
    else:
        raise PipelineError(f"{line.id} を十分な大きさで描けません。書体と文字を確認してください")
    glyph_width = max(mask.width for mask in masks if mask is not None)
    if usable < 1 or usable / glyph_width < 0.8:
        raise PipelineError(f"{line.id} の幅が画面に収まりません。歌詞を分けてください")
    fitted = []
    for mask in masks:
        if mask is not None and mask.width > usable:
            # Preserve the per-line height after a modest horizontal fit.
            mask = mask.resize((usable, mask.height), Image.Resampling.LANCZOS)
            ink = mask.getbbox()
            if not ink or ink[3] - ink[1] < min_height:
                raise PipelineError(f"{line.id} を必要な高さで描けません。歌詞を分けてください")
            mask = mask.crop(ink)
        fitted.append(mask)
    gap = max(stroke * 2, min_height // 4)
    heights = [mask.height if mask is not None else min_height // 2 for mask in fitted]
    caption_h = sum(heights) + gap * (len(fitted) - 1)
    if caption_h + 2 * stroke > height - 2 * (_margin(height) + _slide(height)):
        raise PipelineError(f"{line.id} の字幕が縦に収まりません。行数を減らしてください")
    caption_w = max(mask.width for mask in fitted if mask is not None)
    caption = Image.new("L", (caption_w + 2 * stroke, caption_h + 2 * stroke))
    y = stroke
    for row_height, mask in zip(heights, fitted):
        if mask is not None:
            caption.paste(mask, ((caption.width - mask.width) // 2, y))
        y += row_height + gap
    canvas = np.asarray(caption)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * stroke + 1, 2 * stroke + 1))
    outline = np.maximum(cv2.dilate(canvas, kernel), canvas)
    rgba = np.empty((*canvas.shape, 4), dtype=np.uint8)
    # Match the warm ink and dark outline used for song previews.
    color = (255, 220, 151) if line.chorus else (255, 250, 238)
    base = np.array((15, 18, 36), dtype=np.uint16)
    rgba[:, :, :3] = base + (np.asarray(color, dtype=np.uint16) - base) * canvas[:, :, None] // 255
    rgba[:, :, 3] = outline
    ink = caption.getbbox()
    if ink is None:
        raise PipelineError(f"{line.id} の文字を描けません。書体と文字を確認してください")
    return Glyph(Image.fromarray(rgba), ink, min(mask.height for mask in fitted if mask is not None))


def _margin(height):
    return max(2, round(height * 0.04))


def _side_margin(width):
    return max(2, round(width * 0.03))


def _slide(height):
    return max(1, round(height * 0.016))


def typesetter(plan):
    try:
        raw = plan.font.read_bytes()

        @lru_cache(maxsize=8)
        def font(points):
            return ImageFont.truetype(BytesIO(raw), points)

        check_glyphs(font(96), {c for line in plan.lines for c in line.text if not c.isspace()})
    except (ValueError, OSError) as exc:
        raise PipelineError(f"歌詞を表示できる書体を --font で指定してください: {plan.font.name} ({exc})") from exc

    @lru_cache(maxsize=2)
    def glyph(line):
        return _glyph(line, font, plan.size)

    return glyph


def _origin(placement, glyph, size):
    width, height = size
    w, h = glyph.image.size
    x = (width - w) // 2
    if placement.endswith("-left"):
        x = _side_margin(width)
    elif placement.endswith("-right"):
        x = width - _side_margin(width) - w
    return x, _margin(height) if placement.startswith("top") else height - _margin(height) - h


def _placement(cut, glyph, size):
    """Minimise overlap in the *output* frame. No implicit face detection."""
    width, height = size

    def overlap(placement):
        x, y = _origin(placement, glyph, size)
        bottom = y + glyph.image.height
        if placement.startswith("top"):
            bottom += _slide(height)
        else:
            y -= _slide(height)
        return sum(max(0, min(x + glyph.image.width, r * width) - max(x, l * width))
                   * max(0, min(bottom, b * height) - max(y, t * height))
                   for l, t, r, b in cut.avoid)

    chosen = cut.placement or (min(POSITIONS, key=overlap) if cut.avoid else "bottom")
    return chosen, overlap(chosen) > 0


def paint(frame, index, line, cut, glyph, plan, record):
    positions = record["cuts"]
    if cut.id not in positions:
        placement, conflict = _placement(cut, glyph, plan.size)
        positions[cut.id] = {"placement": placement, "overlaps_avoid": conflict}
    entry = positions[cut.id]
    x, y = _origin(entry["placement"], glyph, plan.size)
    # Keep full opacity throughout the requested interval. Ease the line in and out.
    edge = min(max(1, round(float(plan.fps) * .2)), max(1, (line.end - line.start) // 2))
    distance = min(index - line.start, line.end - index - 1)
    offset = round(_slide(plan.size[1]) * max(0, 1 - distance / edge) ** 2)
    y += offset if entry["placement"].startswith("top") else -offset
    region = frame[y:y + glyph.image.height, x:x + glyph.image.width]
    composed = Image.fromarray(region)
    composed.paste(glyph.image, (0, 0), glyph.image)
    region[:] = np.asarray(composed)
    record["ink_height_px"] = glyph.min_ink_height
    record["drawn_frames"] += 1
    if record["first_frame"] is None:
        record["first_frame"] = index
    record["last_frame"] = index
    box = [x + glyph.ink[0], y + glyph.ink[1], x + glyph.ink[2], y + glyph.ink[3]]
    if "ink_box" in entry:
        left, top, right, bottom = entry["ink_box"]
        box = [min(left, box[0]), min(top, box[1]), max(right, box[2]), max(bottom, box[3])]
    entry["ink_box"] = box
