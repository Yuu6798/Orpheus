"""lyrics.json の typeset を書いた行だけの字組み。横の圧縮をせず、禁則・文節・ルビ・縦書きの向きを扱う。

    {"typeset": {"wrap": "phrase"}, "lines": [{"id": "L1", "text": "｜永遠《とわ》の空", "typeset": {"ruby": "aozora"}, …}]}

ファイル全体の typeset に、行の typeset の欄を重ねる。どちらも無い行は、以前の字組みのまま。
"""
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from ..io import PipelineError
from ..typesetting import NO_END, NO_START, break_lines, find_ruby, parse_ruby, slice_ruby, vertical_units
from ..validate import require

RUBY = 0.5          # ルビの大きさ（本文比）
_KEYS = {"wrap", "combine", "ruby"}


@dataclass(frozen=True)
class Typeset:
    wrap: str = "phrase"
    combine: int = 2
    ruby: tuple[tuple[int, int, str], ...] = ()

    def ruby_text(self):
        return "".join(reading for *_, reading in self.ruby)


def read(text, key, common, own):
    """(記法を外した本文, Typeset)。どちらの設定も無ければ (text, None)。"""
    if common is None and own is None:
        return text, None
    for value, where in ((common, "typeset"), (own, f"{key}.typeset")):
        require(value is None or (isinstance(value, dict) and set(value) <= _KEYS),
                f"{where} には {', '.join(sorted(_KEYS))} だけを指定してください")
    options = {**(common or {}), **(own or {})}
    wrap, combine, ruby = options.get("wrap", "phrase"), options.get("combine", 2), options.get("ruby")
    require(wrap in ("phrase", "char"), f"{key}.typeset.wrap は phrase か char にしてください")
    require(type(combine) is int and 1 <= combine <= 4, f"{key}.typeset.combine（縦中横の字数）は 1〜4 にしてください")
    marks: tuple[tuple[int, int, str], ...] = ()
    if ruby == "aozora":
        text, marks = parse_ruby(text)
    elif isinstance(ruby, list):
        marks = find_ruby(text, ruby)
    elif ruby is not None:
        raise PipelineError(f'{key}.typeset.ruby は "aozora" か [["親文字", "ルビ"], …] にしてください')
    require(all(len(text[a:b].split()) == 1 for a, b, _ in marks), f"{key}: ルビの親文字は空白や改行をまたげません")
    return text, Typeset(wrap, combine, marks)


def _draw(text, font):
    """(インクだけの字, 行頭からインクまでの横のずれ)。"""
    left, top, right, bottom = font.getbbox(text)
    mask = Image.new("L", (max(1, right - left), max(1, bottom - top)))
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255)
    ink = mask.getbbox()
    if ink is None:
        raise PipelineError(f"「{text}」の文字を描けません。書体と文字を確認してください")
    return mask.crop(ink), left + ink[0]


def _ruby_font(reading, load_font, points, room):
    """親文字の幅に、左右へルビ半字ずつのはみ出しを足した幅まで。入らなければ字を小さくする（つぶさない）。"""
    for size in range(max(6, round(points * RUBY)), 5, -1):
        font = load_font(size)
        if font.getlength(reading) <= room + size:
            return font
    raise PipelineError(f"ルビ「{reading}」が親文字の幅に収まりません。親文字の範囲を広げてください")


def _pieces(text, settings, measure, limit, max_lines=None, keep=lambda paragraph: ()):
    """明示の改行を保って折り返し、(行の本文, 行に掛かるルビ) を返す。"""
    out, position = [], 0
    for paragraph in text.splitlines():
        start = text.index(paragraph, position)
        position = start + len(paragraph)
        body = paragraph.strip()
        if not body:
            continue
        offset = start + paragraph.index(body)
        marks = slice_ruby(settings.ruby, offset, offset + len(body))
        ranges = [(a, b) for a, b, _ in marks] + list(keep(body))
        cursor = 0
        for row in break_lines(body, measure, limit, prefer=settings.wrap, keep=ranges, max_lines=max_lines):
            begin = body.index(row, cursor)
            cursor = begin + len(row)
            out.append((row, slice_ruby(marks, begin, cursor)))
    return out


def horizontal(line, load_font, raster, min_height, stroke, usable, room):
    """横書き。(字, 本文の字高の最小)。usable に収まるよう折り返し、room（高さ）を超えたら止める。"""
    settings = line.typeset
    text = line.text.expandtabs(4)
    for points in range(min_height, 3 * min_height + 1):
        font = load_font(points)

        def width(s, font=font):
            box = font.getbbox(s)
            return max(font.getlength(s), box[2] - box[0])

        rows = _pieces(text, settings, width, usable)
        drawn = [_draw(row, font) if marks else (raster(row, font), 0) for row, marks in rows]
        if all(mask is not None and mask.height >= min_height for mask, _ in drawn):
            break
    else:
        raise PipelineError(f"{line.id} を十分な大きさで描けません。書体と文字を確認してください")
    gap = max(stroke * 2, min_height // 4)
    images = []
    for (row, marks), (mask, shift) in zip(rows, drawn, strict=True):
        if not marks:
            images.append(mask)
            continue
        tops = []
        for a, b, reading in marks:
            left, right = font.getlength(row[:a]) - shift, font.getlength(row[:b]) - shift
            tile, _ = _draw(reading, _ruby_font(reading, load_font, points, right - left))
            tops.append([(left + right - tile.width) / 2, tile])
        for before, after in zip(tops, tops[1:]):
            require(before[0] + before[1].width <= after[0] + 1, f"{line.id}: 隣のルビと重なります。親文字の範囲を分け直してください")
        band = max(tile.height for _, tile in tops) + max(1, 2 * stroke)
        x0 = min(0, *(math.floor(x) for x, _ in tops))
        x1 = max(mask.width, *(math.ceil(x) + tile.width for x, tile in tops))
        require(x1 - x0 <= usable, f"{line.id}: ルビが画面の幅に収まりません。歌詞を分けてください")
        image = Image.new("L", (x1 - x0, band + mask.height))
        image.paste(mask, (-x0, band))
        for x, tile in tops:
            image.paste(tile, (round(x) - x0, band - max(1, 2 * stroke) - tile.height))
        images.append(image)
    height = sum(image.height for image in images) + gap * (len(images) - 1)
    require(height + 2 * stroke <= room, f"{line.id} の字幕が縦に収まりません（{len(images)} 行）。歌詞を分けてください")
    caption = Image.new("L", (max(image.width for image in images) + 2 * stroke, height + 2 * stroke))
    y = stroke
    for image in images:
        caption.paste(image, ((caption.width - image.width) // 2, y))
        y += image.height + gap
    return caption, min(mask.height for mask, _ in drawn)


def _tile(unit, raster, load_font, points, cell):
    font = load_font(points)
    mask = raster(unit.text, font)
    if mask is None:
        raise PipelineError(f"縦書きの「{unit.text}」を描けません")
    if unit.kind == "combine":        # 縦中横は 1 字の幅に入る大きさの字で描く（横につぶさない）
        while mask.width > cell and points > 6:
            points -= 1
            mask = raster(unit.text, load_font(points))
    return mask.transpose(Image.Transpose.ROTATE_270) if unit.kind in ("turn", "side") else mask


def _place(unit, tile, cell):
    """1 マスの中での位置（左, 上）。"""
    dx, dy = (cell - tile.width) // 2, (cell - tile.height) // 2
    if unit.kind == "corner":
        return cell - tile.width, 0
    if unit.kind == "small":
        return min(dx * 2, dx + cell // 12), max(0, dy - cell // 12)
    if unit.kind == "turn" and unit.text in NO_END:
        return dx, cell - tile.height          # 始め括弧は次の字に寄せる
    if unit.kind == "turn" and unit.text in NO_START and unit.text not in "ー〜～：；:;":
        return dx, 0                           # 終わり括弧は前の字に寄せる
    return dx, dy


def vertical(line, load_font, raster, min_height, stroke, usable_w, usable_h, *, pair=False):
    """縦書き。(字, 字高, 読む順, 左右分割の位置)。draft_vertical.vertical_mask と同じ形を返す。"""
    settings = line.typeset
    units = [u for u in vertical_units(line.text.replace("\n", " "), combine=settings.combine) if u.kind != "space"]
    for points in range(min_height, min(usable_h, 3 * min_height) + 1):
        font = load_font(points)
        body = [raster(u.text, font) for u in units if u.kind in ("upright", "side", "combine")]
        if max((m.height for m in body if m is not None), default=min_height) >= min_height:
            break
    else:
        raise PipelineError(f"{line.id} を十分な高さで縦書きにできません。横書きか別の書体を選んでください")
    single = [raster(u.text, font) for u in units if u.kind not in ("side", "combine")]
    cell = max([min_height, *(max(m.size) for m in single if m is not None)])
    spacing = max(1, round(cell * .09))
    band = round(cell * (RUBY + .1)) if settings.ruby else 0

    def advance(unit):
        if unit.kind == "side":
            return _tile(unit, raster, load_font, points, cell).height + 2 * spacing
        return cell // 2 if unit.kind == "space" and unit.text != "\u3000" else cell

    def length(s):
        found = vertical_units(s, combine=settings.combine)
        return sum(map(advance, found)) + spacing * (len(found) - 1)

    def whole(paragraph):
        return [(u.start, u.start + len(u.text)) for u in vertical_units(paragraph, combine=settings.combine) if len(u.text) > 1]

    if pair:
        require(not settings.ruby, f"{line.id}: 左右分割ではルビを使えません")
        texts = line.text.split()
        require(((len(texts) == 2 and not line.placement.endswith("-left"))
                 or (len(texts) == 3 and len(line.text.splitlines()) == 1)) and max(map(length, texts)) <= usable_h,
                f"{line.id} の左右分割は画面に収まる2句か、改行のない3句を空白で区切ってください")
        columns = [(text, ()) for text in texts]
    else:
        columns = _pieces(line.text, settings, length, usable_h, keep=whole)
    gutter = max(2 * stroke, round(cell * .3))
    width = len(columns) * (cell + band) + (len(columns) - 1) * gutter
    require(width <= usable_w, f"{line.id} の縦書きの列数を減らすか、歌詞を分けてください（{len(columns)} 列）")
    height = max(length(text) for text, _ in columns)
    mask = Image.new("L", (width + 2 * stroke, height + 2 * stroke))
    order = np.zeros((mask.height, mask.width), dtype=np.uint16)
    index, ink, x0 = 0, [], stroke + width - band - cell
    for text, marks in columns:
        y, spans = stroke, {}
        for unit in vertical_units(text, combine=settings.combine):
            step = advance(unit)
            if unit.kind != "space":
                tile = _tile(unit, raster, load_font, points, cell)
                if unit.kind == "side":
                    dx, dy = (cell - tile.width) // 2, spacing
                else:
                    dx, dy = _place(unit, tile, cell)
                x, top = x0 + dx, y + dy
                require(0 <= x and x + tile.width <= mask.width and top + tile.height <= mask.height,
                        f"{line.id} の縦書きの「{unit.text}」が列に収まりません")
                mask.paste(tile, (x, top))
                order[top:top + tile.height, x:x + tile.width] = index
                if unit.kind in ("upright", "combine"):
                    ink.append(tile.height)
                for place in range(unit.start, unit.start + len(unit.text)):
                    spans[place] = (y, y + step, index)
                index += 1
            y += step + spacing
        for a, b, reading in marks:
            _vertical_ruby(mask, order, reading, load_font, raster, points, (x0 + cell, band),
                           spans[a][0], spans[b - 1][1], spans[a][2], stroke, line.id)
        x0 -= cell + band + gutter
    split = 0
    if pair:       # 1 列目（右）と残り、または 2 列目までと最後の列の間で分ける
        rest = len(columns) - (2 if len(columns) == 3 and not line.placement.endswith("-left") else 1)
        split = stroke + rest * cell + (rest - 1) * gutter + gutter // 2
    return mask, max(ink or [cell]), order, split


def _vertical_ruby(mask, order, reading, load_font, raster, points, side, top, bottom, index, stroke, key):
    """親文字の右側に、上下の中央をそろえて 1 字ずつ立てる。"""
    x, band = side
    size = max(6, round(points * RUBY))
    while True:
        tiles = [(u, _tile(u, raster, load_font, size, size)) for u in vertical_units(reading, combine=1)]
        step = max(max(t.size) for _, t in tiles)
        need = step * len(tiles)
        if (need <= bottom - top + step and step <= band) or size <= 6:
            break
        size -= 1
    require(need <= bottom - top + step, f"{key}: ルビ「{reading}」が親文字の長さに収まりません。親文字の範囲を広げてください")
    y = round((top + bottom - need) / 2)
    y = min(max(stroke, y), mask.height - stroke - need)
    for unit, tile in tiles:
        dx, dy = _place(unit, tile, step)
        at = min(x + max(1, stroke // 2) + dx, mask.width - tile.width), y + dy
        mask.paste(tile, at)
        order[at[1]:at[1] + tile.height, at[0]:at[0] + tile.width] = index
        y += step
