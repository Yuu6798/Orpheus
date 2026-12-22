"""Compact, upright lyric columns for lines that cannot cross the subject's face.

Use the same glyph rasterizer on Pillow builds with or without libraqm. This is
a simple Japanese lyric layout, not general vertical OpenType shaping.
"""
import math

import numpy as np
from PIL import Image

from ..io import PipelineError
from ..validate import require

_ROTATE = "ー―—–…‥〜～「」『』（）()【】［］[]〈〉《》〔〕"
_SMALL = "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ"
_STOP = "、。，．,.｡､"
_NO_START = _STOP + _SMALL + "ー」』）)】］]〉》〕！？!?"
_NO_END = "「『（(【［[〈《〔"


def _columns(text, capacity):
    """Balance columns within each explicit break. Prefer standard kinsoku breaks."""
    columns = []
    for paragraph in text.splitlines():
        rest = paragraph.strip()
        while len(rest) > capacity:
            target = math.ceil(len(rest) / math.ceil(len(rest) / capacity))
            ends = [i for i in range(1, capacity + 1) if rest[i] not in _NO_START and rest[i - 1] not in _NO_END]
            end = min(ends, key=lambda i: (abs(i - target), -i)) if ends else target
            columns.append(rest[:end].rstrip())
            rest = rest[end:].lstrip()
        if rest:
            columns.append(rest)
    return columns


def vertical_mask(line, raster, load_font, min_height, stroke, usable_w, usable_h, *, pair=False):
    """Return alpha, ink height, per-pixel reading order and the gutter for split placement."""
    characters = sorted({c for c in line.text if not c.isspace()})
    # Judge the size by a full glyph, not by commas or the short bar in e.g. 一.
    for points in range(min_height, min(usable_h, 3 * min_height) + 1):
        font = load_font(points)
        masks = {}
        for char in characters:
            mask = raster(char, font)
            require(mask is not None, f"{line.id} の縦書きの文字を描けません")
            if char in _ROTATE:
                mask = mask.transpose(Image.Transpose.ROTATE_270)
            masks[char] = mask
        body = [m.height for c, m in masks.items() if c not in _STOP + _SMALL]
        if max(body or [m.height for m in masks.values()]) >= min_height:
            break
    else:
        raise PipelineError(f"{line.id} を十分な高さで縦書きにできません。横書きか別の書体を選んでください")
    cell = max(min_height, max(max(m.size) for m in masks.values()))
    spacing = max(1, round(cell * .09))
    gutter = max(2 * stroke, round(cell * .3))
    capacity = (usable_h + spacing) // (cell + spacing)
    require(capacity > 0, f"{line.id} の縦書きが画面に収まりません")
    if pair:
        columns = line.text.split()
        require(((len(columns) == 2 and not line.placement.endswith("-left"))
                 or (len(columns) == 3 and len(line.text.splitlines()) == 1))
                and max(map(len, columns)) <= capacity,
                f"{line.id} の左右分割は画面に収まる2句か、改行のない3句を空白で区切ってください")
    else:
        columns = _columns(line.text, capacity)
    widths = [cell] * len(columns)
    gaps = [gutter] * (len(columns) - 1)
    split = 0
    if pair:
        # Read from the right. Remove unused horizontal padding for a
        # third column without rescaling any ink or joining its outlines.
        first = 1
        if len(columns) == 3:
            widths = [max(masks[c].width for c in part) for part in columns]
            first = 1 if line.placement.endswith("-left") else 2
            gaps = [2 * stroke + max(1, round(cell * .06))] * 2
            gaps[first - 1] = 2 * stroke
        split = stroke + sum(widths[first:]) + sum(gaps[first:]) + gaps[first - 1] // 2
    width = sum(widths) + sum(gaps)
    height = max(map(len, columns)) * (cell + spacing) - spacing
    require(width <= usable_w, f"{line.id} の縦書きの列数を減らすか、歌詞を分けてください")
    mask = Image.new("L", (width + 2 * stroke, height + 2 * stroke))
    order = np.zeros((mask.height, mask.width), dtype=np.uint16)  # 256 字を超えても読む順が一巡しない
    index = 0
    x0 = stroke + width
    for col, (part, span) in enumerate(zip(columns, widths, strict=True)):
        x0 -= span + (gaps[col - 1] if col else 0)
        for row, char in enumerate(part):
            if char.isspace():
                continue
            tile = masks[char]
            y0 = stroke + row * (cell + spacing)
            dx, dy = (span - tile.width) // 2, (cell - tile.height) // 2
            if char in _STOP:
                dx, dy = span - tile.width, 0
            elif char in _SMALL:
                dx, dy = min(dx * 2, dx + cell // 12), max(0, dy - cell // 12)
            x, y = x0 + dx, y0 + dy
            mask.paste(tile, (x, y))
            order[y:y + tile.height, x:x + tile.width] = index
            index += 1
    return mask, max(m.height for m in masks.values()), order, split
