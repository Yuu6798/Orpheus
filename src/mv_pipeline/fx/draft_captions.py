"""Measure actual lyric ink and position it across cuts, including entry and exit."""
import math
from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..caption_layout import split_caption
from ..io import PipelineError
from ..typesetting import require_script
from ..validate import require
from . import draft_typeset
from .draft_input import (
    PAIR_LEFT,
    PAIR_RIGHT,
    PAIRS,
    POSITIONS,
    THIRDS,
    VERTICAL,
    Cut,
    Line,
    Plan,
    project_source_boxes,
    review_font,
)
from .draft_vertical import vertical_mask


@dataclass(frozen=True)
class Glyph:
    image: Image.Image
    ink: tuple[int, int, int, int]
    min_ink_height: int
    mask: np.ndarray
    slide: int
    order: np.ndarray | None = None
    split: int = 0

    @cached_property
    def column_ends(self):
        # Flow changes the ink colour but keeps this exact alpha, including
        # the stroke. A shorter phrase has no ink below its own last row.
        alpha = self.image.getchannel("A")
        w, h = alpha.size
        ends = []
        for left, right in ((0, self.split), (self.split, w)):
            box = alpha.crop((left, 0, right, h)).getbbox()
            if box is None:
                raise PipelineError("左右分割の片方に表示できる文字がありません")
            ends.append(box[3])
        return ends


def _ink_color(line):
    return np.array((255, 220, 151) if line.chorus else (255, 250, 238), dtype=np.uint16)


def _shade(line):
    return np.array((224, 190, 135) if line.chorus else (220, 207, 230))


def _panel(region):
    """Keep a fifth of the plate inside the measured envelope, including entry and exit."""
    return cv2.convertScaleAbs(region, alpha=0.20, beta=12.0)


def _filled(mask, outline, color):
    rgba = np.empty((*mask.shape, 4), dtype=np.uint8)
    base = np.array((15, 18, 36), dtype=np.uint16)
    rgba[:, :, :3] = base + (color - base) * mask[:, :, None] // 255
    rgba[:, :, 3] = np.asarray(outline)
    return Image.fromarray(rgba)


def _needs_gap(text, font):
    return "\u3000" in text and (font.getmask("\u3000").getbbox() or font.getlength("\u3000") <= 0)


def _advance(text, font):
    if not _needs_gap(text, font):
        return font.getlength(text)
    parts = text.split("\u3000")
    return sum(font.getlength(s) for s in parts) + (len(parts) - 1) * font.size


def _spaced_mask(text, font):
    # Use one baseline across all runs, including ascenders, descenders and overhangs.
    x = 0.0
    runs = []
    for part in text.split("\u3000"):
        if part.strip():
            l, t, r, b = font.getbbox(part)
            runs.append((part, round(x), round(x) + l, t, round(x) + r, b))
        x += font.getlength(part) + font.size
    if not runs:
        return None
    left, top = min(row[2] for row in runs), min(row[3] for row in runs)
    right, bottom = max(row[4] for row in runs), max(row[5] for row in runs)
    mask = Image.new("L", (right - left, bottom - top))
    draw = ImageDraw.Draw(mask)
    for part, offset, *_ in runs:
        draw.text((offset - left, -top), part, font=font, fill=255)
    ink = mask.getbbox()
    return mask.crop(ink) if ink else None


def _mask(text, font):
    if _needs_gap(text, font):
        return _spaced_mask(text, font)
    left, top, right, bottom = font.getbbox(text)
    mask = Image.new("L", (max(1, right - left), max(1, bottom - top)))
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
    ink = mask.getbbox()
    return mask.crop(ink) if ink else None


def _glyph(line, load_font, size):
    width, height = size
    basis = width if (line.style or "").startswith("portrait") else height
    slide = _slide(basis)
    min_height = math.ceil(basis * (0.12 if line.chorus else 0.08))
    stroke = max(1, round(height * 0.007))
    usable = width - 2 * (_side_margin(width) + stroke)
    require(usable > 0, f"{line.id} の表示幅が足りません。画面の幅を広げてください")
    order = None
    split = 0
    require_script(line.text, line.id, whole_line=line.placement not in VERTICAL + PAIRS)
    if line.placement in VERTICAL + PAIRS:
        available = height - 2 * (_margin(height) + slide + stroke)
        if line.typeset:
            caption, ink_height, order, split = draft_typeset.vertical(
                line, load_font, _mask, min_height, stroke, usable, available, pair=line.placement in PAIRS)
        else:
            caption, ink_height, order, split = vertical_mask(
                line, _mask, load_font, min_height, stroke, usable, available, pair=line.placement in PAIRS
            )
    else:
        if line.style in THIRDS:
            require(not (line.typeset and line.typeset.ruby), f"{line.id}: third ではルビを使えません")
            # Wrap only at the existing phrase break. Keep the original height,
            # motion and horizontal fit limit. This never changes the source text.
            line = replace(line, text="\n".join(line.text.split()))
            usable = width // 3 - 2 * stroke
        if line.typeset:
            caption, ink_height = draft_typeset.horizontal(line, load_font, _mask, min_height, stroke, usable,
                                                           height - 2 * (_margin(height) + slide))
        else:
            caption, ink_height = _horizontal_mask(line, load_font, height, min_height, stroke, usable, slide)
    canvas = np.asarray(caption)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * stroke + 1, 2 * stroke + 1))
    outline = np.maximum(cv2.dilate(canvas, kernel), canvas)
    image = _filled(canvas, outline, _ink_color(line))
    ink = caption.getbbox()
    if ink is None:
        raise PipelineError(f"{line.id} の文字を描けません。書体と文字を確認してください")
    return Glyph(image, ink, ink_height, canvas, slide, order, split)


def _horizontal_mask(line, load_font, height, min_height, stroke, usable, slide):
    text = line.text.expandtabs(4).splitlines()
    for points in range(min_height, 3 * min_height + 1):
        font = load_font(points)
        # Measure before rasterising: never allocate an arbitrarily wide intermediate mask.
        if len(text) == 1 and _advance(text[0], font) > usable * 1.2:
            text = split_caption(text[0], lambda s, font=font: _advance(s, font), usable,
                                 prefer_phrases=(line.style or "").startswith("portrait"))
        require(all(_advance(part, font) <= usable * 1.25 for part in text),
                f"{line.id} の幅が画面に収まりません。改行するか歌詞を分けてください")
        require(len(text) * min_height <= height, f"{line.id} の行数を減らしてください")
        masks = [(_mask(part, font) if part.strip() else None) for part in text]
        if all(not part.strip() or (mask is not None and mask.height >= min_height)
               for part, mask in zip(text, masks, strict=True)):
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
    if caption_h + 2 * stroke > height - 2 * (_margin(height) + slide):
        raise PipelineError(f"{line.id} の字幕が縦に収まりません。行数を減らしてください")
    caption_w = max(mask.width for mask in fitted if mask is not None)
    caption = Image.new("L", (caption_w + 2 * stroke, caption_h + 2 * stroke))
    y = stroke
    for row_height, mask in zip(heights, fitted):
        if mask is not None:
            caption.paste(mask, ((caption.width - mask.width) // 2, y))
        y += row_height + gap
    return caption, min(mask.height for mask in fitted if mask is not None)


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

        if plan.font_review is None:
            review_font(plan.font, plan.lines)
    except (ValueError, OSError) as exc:
        raise PipelineError(f"歌詞を表示できる書体を --font で指定してください: {plan.font.name} ({exc})") from exc

    @lru_cache(maxsize=2)
    def glyph(line):
        return _glyph(line, font, plan.size)

    return glyph


def _origin(placement, glyph, plan):
    width, height = plan.size
    w, h = glyph.image.size
    if placement in PAIRS:
        margin = _margin(height) + (glyph.slide if plan.motion == "flow" else 0)
        return _side_margin(width), margin if placement.startswith("top") else height - margin - h
    if placement in VERTICAL:
        margin = _side_margin(width)
        return (margin if placement == "vertical-left" else width - w - margin), (height - h) // 2
    x = (width - w) // 2
    # Reserve the margin at the outside edge of the motion, even on a wide line.
    margin_x = _side_margin(width) + _travel(width, w) if plan.motion == "flow" else _side_margin(width)
    margin_y = _margin(height) + (glyph.slide if plan.motion == "flow" else 0)
    if placement.endswith("-left"):
        x = margin_x
    elif placement.endswith("-right"):
        x = width - margin_x - w
    return x, margin_y if placement.startswith("top") else height - margin_y - h


def _travel(width, caption_width):
    free = max(0, (width - caption_width) // 2 - _side_margin(width))
    return min(free, max(1, round(width * 0.022)))


def motion_box(placement, glyph, plan):
    """Conservative pixel bounds, including the outline and the complete travel in both directions."""
    width = plan.size[0]
    x, y = _origin(placement, glyph, plan)
    dx = _travel(width, glyph.image.width) if plan.motion == "flow" and placement not in VERTICAL + PAIRS else 0
    dy = glyph.slide
    left, right = x - dx, x + glyph.image.width + dx
    if placement in PAIRS:
        right = width - x
    top, bottom = y, y + glyph.image.height
    if plan.motion == "flow" or placement.startswith("top"):
        bottom += dy
    if plan.motion == "flow" or not placement.startswith("top"):
        top -= dy
    return left, top, right, bottom


def motion_regions(placement, glyph, plan):
    """The two groups have separate travel bounds. The space between them stays untouched."""
    left, top, right, bottom = motion_box(placement, glyph, plan)
    if placement not in PAIRS:
        return [(left, top, right, bottom)]
    split = glyph.split
    y = bottom - glyph.image.height
    a, b = glyph.column_ends
    return [(left, top, left + split, y + a), (right - (glyph.image.width - split), top, right, y + b)]


def _overlap(placement, boxes, glyph, plan):
    width, height = plan.size
    return sum(max(0, min(right, r * width) - max(left, l * width))
               * max(0, min(bottom, b * height) - max(top, t * height))
               for left, top, right, bottom in motion_regions(placement, glyph, plan)
               for l, t, r, b in boxes)


def effective_avoid_boxes(
    plan: Plan, cut_idx: int, line: Line | None = None,
) -> tuple[tuple[tuple[float, float, float, float], ...], tuple[tuple[float, float, float, float], ...]]:
    """Return (active_screen_boxes, outgoing_xfade_boxes) for cut_idx across line's visible span."""
    cut: Cut = plan.cuts[cut_idx]
    active = cut.avoid
    if cut.source_avoid:
        if cut.move == "hold":
            p0 = p1 = 0.0
        elif line is None:
            p0, p1 = 0.0, 1.0
        else:
            denom = max(1, cut.end - cut.start - 1)
            fa = max(cut.start, line.start)
            fb = max(fa + 1, min(cut.end, line.end))
            p0 = (fa - cut.start) / denom
            p1 = (fb - 1 - cut.start) / denom
        active = (*active, *project_source_boxes(cut.source_avoid, cut.source_size, plan.size, cut.move, p0, p1))
    fade: tuple[tuple[float, float, float, float], ...] = ()
    if line is not None and plan.motion == "flow" and cut.fade and cut_idx and line.start < cut.start + cut.fade:
        prev = plan.cuts[cut_idx - 1]
        fade = prev.avoid
        if prev.source_avoid:
            prev_p = 0.0 if prev.move == "hold" else 1.0
            fade = (
                *fade,
                *project_source_boxes(prev.source_avoid, prev.source_size, plan.size, prev.move, prev_p, prev_p),
            )
    return active, fade


def _choices(line):
    if line.placement in PAIRS:
        return PAIR_LEFT if line.placement in PAIR_LEFT else PAIR_RIGHT
    return VERTICAL if line.placement in VERTICAL else POSITIONS


def _line_cut_costs(line, glyph, plan):
    first = bisect_right(plan.cuts, line.start, key=lambda c: c.end)
    rows = []
    has_avoid = False
    for i in range(first, len(plan.cuts)):
        cut = plan.cuts[i]
        if cut.start >= line.end:
            break
        active, fade = effective_avoid_boxes(plan, i, line)
        boxes = (*active, *fade)
        if boxes:
            has_avoid = True
        costs = {p: _overlap(p, boxes, glyph, plan) for p in _choices(line)}
        rows.append((cut, costs))
    return rows, has_avoid


def safe_positions(line, glyph, plan) -> tuple[list[str], bool]:
    """Return placements that have zero avoid-box overlap across every cut touched by line."""
    rows, has_avoid = _line_cut_costs(line, glyph, plan)
    if not rows:
        return list(_choices(line)), False
    safe = [p for p in _choices(line) if all(costs[p] == 0 for _, costs in rows)]
    return safe, has_avoid


def positions(line, glyph, plan):
    """Keep one reading position across cuts when safe. Explicit line overrides beat cut overrides."""
    rows, _ = _line_cut_costs(line, glyph, plan)
    common = None
    if plan.motion == "flow":
        common = next((p for p in _choices(line)
                       if all(cut.placement or costs[p] == 0 for cut, costs in rows)), None)
    for cut, costs in rows:
        p = line.placement or cut.placement or common or min(POSITIONS, key=costs.__getitem__)
        yield cut.id, {"placement": p, "overlaps_avoid": costs[p] > 0}


def _flow(glyph, line, index, plan):
    """Ease into a stable baseline. A light sweep follows reading order without cutting glyphs apart."""
    age, left = index - line.start, line.end - 1 - index
    span = min(max(1, round(float(plan.fps) * 0.44)), (line.end - line.start) // 2)
    if not span or min(age, left) >= span:
        return glyph.image, 0, 0
    entering = age < span
    # Ease in from below and the left, then exit up and to the right.
    progress = min(age, left) / span
    travel = (1 - progress) ** 2 * (1 + 0.6 * progress)
    direction = 1 if entering else -1
    dx = 0 if glyph.order is not None else -direction * round(_travel(plan.size[0], glyph.image.width) * travel)
    dy = direction * round(glyph.slide * travel)
    # Only adjust the ink. A fully visible rim keeps both endpoints legible.
    steps = glyph.image.width if glyph.order is None else int(glyph.order.max()) + 1
    phase = np.linspace(0.0, 1.0, steps)
    if not entering:
        phase = 1.0 - phase
    u = np.clip((progress - phase * 0.38) / 0.62, 0.0, 1.0)
    blend = u * u * (3 - 2 * u)
    shade = _shade(line)
    rest = _ink_color(line)
    peak = np.array((255, 251, 233) if line.chorus else (255, 255, 255))
    color = shade + (rest - shade) * blend[:, None]
    color += (peak - color) * (4 * blend * (1 - blend))[:, None]
    palette = color.round().astype(np.uint16)
    image = _filled(glyph.mask, glyph.image.getchannel("A"), palette if glyph.order is None else palette[glyph.order])
    return image, dx, dy


def _paste(frame, image, x, y):
    region = frame[y:y + image.height, x:x + image.width]
    composed = Image.fromarray(np.ascontiguousarray(region))
    composed.paste(image, (0, 0), image)
    region[:] = np.asarray(composed)


def paint(frame, index, line, cut, glyph, plan, record):
    placements = record["cuts"]
    if not placements:
        placements.update(positions(line, glyph, plan))
    entry = placements[cut.id]
    if line.style:
        record["style"] = line.style
    if entry["placement"] in PAIRS and "motion_regions_px" not in entry:
        entry["motion_regions_px"] = [list(r) for r in motion_regions(entry["placement"], glyph, plan)]
    if (line.style or "").endswith("panel"):
        for l, t, r, b in motion_regions(entry["placement"], glyph, plan):
            frame[t:b, l:r] = _panel(frame[t:b, l:r])
    x, y = _origin(entry["placement"], glyph, plan)
    if cut.freeze_frame:
        image = glyph.image
    elif plan.motion == "flow":
        image, dx, dy = _flow(glyph, line, index, plan)
        x, y = x + dx, y + dy
    else:
        image = glyph.image
        edge = min(max(1, round(float(plan.fps) * .2)), max(1, (line.end - line.start) // 2))
        distance = min(index - line.start, line.end - index - 1)
        offset = round(glyph.slide * max(0, 1 - distance / edge) ** 2)
        y += offset if entry["placement"].startswith("top") else -offset
    gap = 0
    if entry["placement"] in PAIRS:
        # The vertical raster already orders the first phrase on the right and reserves
        # at least two stroke widths between columns. Split in that gutter after shading.
        split = glyph.split
        gap = plan.size[0] - 2 * x - image.width
        _paste(frame, image.crop((0, 0, split, image.height)), x, y)
        _paste(frame, image.crop((split, 0, image.width, image.height)), x + split + gap, y)
    else:
        _paste(frame, image, x, y)
    record["ink_height_px"] = glyph.min_ink_height
    record["drawn_frames"] += 1
    if record["first_frame"] is None:
        record["first_frame"] = index
    record["last_frame"] = index
    box = [x + glyph.ink[0], y + glyph.ink[1], x + gap + glyph.ink[2], y + glyph.ink[3]]
    if "ink_box" in entry:
        left, top, right, bottom = entry["ink_box"]
        box = [min(left, box[0]), min(top, box[1]), max(right, box[2]), max(bottom, box[3])]
    entry["ink_box"] = box
