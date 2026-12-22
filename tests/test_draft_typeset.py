"""fx draft の typeset（圧縮しない字組み・ルビ・縦書きの向き）と、縦書きの読む順。"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("cv2")

from mv_pipeline.fx import draft_captions, draft_typeset  # noqa: E402
from mv_pipeline.fx.draft_input import Line  # noqa: E402
from mv_pipeline.fx.draft_vertical import vertical_mask  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402

JAPANESE = next((path for path in map(Path, (
    "C:/Windows/Fonts/YuGothB.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")) if path.exists()), None)


class Blocks:
    """どの環境でも同じ字形になる代役の書体。字ごとに、右上だけ欠けた四角（向きが分かる）。ASCII は半分の幅。"""

    def __init__(self, size):
        self.size = size

    def advance(self, char):
        return self.size // 2 if char.isascii() else self.size

    def getlength(self, text):
        return sum(map(self.advance, text))

    def getbbox(self, text, **_):
        return 0, 0, int(self.getlength(text)), self.size


class Draw:
    def __init__(self, mask):
        self.mask = mask

    def text(self, xy, text, font, fill):
        x, y = xy
        draw = ImageDraw.ImageDraw(self.mask)
        for char in text:
            wide = font.advance(char)
            if not char.isspace():
                draw.rectangle((x + 1, y, x + wide - 2, y + font.size - 1), fill=fill)
                draw.rectangle((x + wide // 2, y, x + wide, y + font.size // 2), fill=0)
            x += wide


@pytest.fixture
def blocks(monkeypatch):
    real = ImageDraw.Draw
    monkeypatch.setattr(ImageDraw, "Draw", lambda mask: Draw(mask) if mask.mode == "L" else real(mask))
    return lru_cache(maxsize=None)(Blocks)


def glyph(text, load, placement="bottom", size=(960, 540), **options):
    text, settings = draft_typeset.read(text, "L1", options, None)
    line = Line("L1", text, 0, 2, 0, 48, False, placement, typeset=settings)
    return draft_captions._glyph(line, load, size)


def test_reading_order_does_not_wrap_after_256_letters(blocks):
    line = Line("L1", "\n".join("あ" * 30 for _ in range(10)), 0, 2, 0, 48, False, "vertical-right")
    _, _, order, _ = vertical_mask(line, draft_captions._mask, blocks, 8, 1, 1000, 2000)
    assert order.max() == 299 and len(np.unique(order)) == 300


def test_unset_typeset_keeps_the_text_and_the_old_path():
    assert draft_typeset.read("｜空《そら》", "L1", None, None) == ("｜空《そら》", None)


def test_horizontal_text_is_not_squeezed(blocks):
    text = "あいうえおかきくけこさしすせそたちつてとなに"
    plain = draft_captions._glyph(Line("L1", text, 0, 2, 0, 48, False, "bottom"), blocks, (960, 540))
    open_set = glyph(text, blocks)
    assert plain.image.height < open_set.image.height      # 以前は 1 段に横へ縮めて入れる
    assert open_set.image.width <= 960


def test_overflow_is_an_error_not_a_squeeze(blocks):
    with pytest.raises(PipelineError, match="縦に収まりません"):
        glyph("あ" * 170, blocks)


@pytest.mark.parametrize("placement", ["bottom", "vertical-right"])
def test_ruby_adds_ink_beside_the_base_only(blocks, placement):
    plain, marked = glyph("空と海", blocks, placement), glyph("空《そら》と海", blocks, placement, ruby="aozora")
    axis = 0 if placement == "bottom" else 1
    assert marked.image.size[1 - axis] > plain.image.size[1 - axis]      # 横書きは上へ、縦書きは右へ広がる
    with pytest.raises(PipelineError, match="収まりません"):
        glyph("空《そらそらそらそらそら》と海", blocks, placement, ruby="aozora")


def test_vertical_turns_and_combines(blocks):
    load, raster = blocks, draft_captions._mask
    text, settings = draft_typeset.read("ー12AB", "L1", {}, None)
    line = Line("L1", text, 0, 2, 0, 48, False, "vertical-right", typeset=settings)
    mask, _, order, _ = draft_typeset.vertical(line, load, raster, 40, 2, 400, 500)
    tiles = [np.argwhere((order == k) & (np.asarray(mask) > 0)) for k in range(3)]
    assert order.max() == 2                           # ー・縦中横の 12・横倒しの AB の 3 単位
    boxes = [(*tile.min(0), *tile.max(0)) for tile in tiles]
    assert boxes[1][3] - boxes[1][1] <= 40 + 2        # 12 は 1 字の幅
    # 代役の字は右上が欠ける。90 度回すと欠けは右下へ移る
    y0, x0, y1, x1 = boxes[0]
    assert not np.asarray(mask)[y1 - 5, x1 - 5] and np.asarray(mask)[y0 + 5, x1 - 5]


def test_column_break_obeys_the_rules(blocks):
    text = "あいうえおかきくけ。こさしすせそ"
    out, settings = draft_typeset.read(text, "L1", {"wrap": "char"}, None)
    line = Line("L1", out, 0, 2, 0, 48, False, "vertical-right", typeset=settings)
    _, _, order, _ = draft_typeset.vertical(line, blocks, draft_captions._mask, 40, 2, 400, 9 * 44)
    columns = {}
    for k in range(len(text)):
        columns.setdefault(int(np.argwhere(order == k)[:, 1].min()) // 46, []).append(text[k])
    assert len(columns) == 2 and not any(column[0] == "。" for column in columns.values())


def test_right_to_left_lyrics_stop_before_drawing(blocks):
    for options in ({}, None):
        line = Line("L1", "שלום", 0, 2, 0, 48, False, "vertical-right",
                    typeset=draft_typeset.Typeset() if options is not None else None)
        with pytest.raises(PipelineError, match="右から左"):
            draft_captions._glyph(line, blocks, (960, 540))


@pytest.mark.parametrize("bad", [{"wrap": "x"}, {"combine": 9}, {"ruby": 1}, {"other": 1}, []])
def test_bad_settings(bad):
    with pytest.raises(PipelineError):
        draft_typeset.read("空", "L1", bad, None)


@pytest.mark.skipif(JAPANESE is None, reason="日本語の書体が無い")
def test_real_font_draws_ruby_smaller_than_the_base():
    load = lru_cache(maxsize=None)(lambda size: ImageFont.truetype(str(JAPANESE), size))
    line_text, settings = draft_typeset.read("｜永遠《とわ》の空", "L1", {"ruby": "aozora"}, None)
    line = Line("L1", line_text, 0, 2, 0, 48, False, "bottom", typeset=settings)
    mask, ink = draft_typeset.horizontal(line, load, draft_captions._mask, 60, 2, 900, 400)
    rows = np.asarray(mask).any(1)
    gap = np.flatnonzero(~rows[4:-4])
    assert ink >= 60 and len(gap) and gap[0] < 60 * .7
    assert isinstance(mask, Image.Image)
