"""Exercise a broken space without distributing a font."""

import pytest
from PIL import ImageFont

from mv_pipeline.caption_layout import gap_note, glyph_audit, require_glyphs


class BrokenSpace:
    def __init__(self):
        self.font = ImageFont.load_default(size=42)
        self.size = self.font.size

    def __getattr__(self, name):
        return getattr(self.font, name)

    def getmask(self, s, *args, **kwargs):
        return self.font.getmask("X" if s in ("\u3000", "\u2009", "\U0010ffff") else s, *args, **kwargs)


def test_source_positions_include_tabs_breaks_and_invisible_spacers():
    f = BrokenSpace()
    report = glyph_audit(f, [("a", "g\t\nA　 A"), ("b", "ab\u2009X")])
    assert report["transparent_em"] == [{"line": "a", "column": 5, "code": "U+3000", "reason": "transparent_em"}]
    assert "1 箇所" in gap_note(report)
    assert [x["code"] for x in report["missing"]] == ["U+2009", "U+0058"]
    with pytest.raises(ValueError, match="b の 3 文字目.*U\\+2009.*b の 4 文字目"):
        require_glyphs(report)


def test_gap_advance_and_ink_use_same_baseline():
    pytest.importorskip("cv2")
    from mv_pipeline.fx.draft_captions import _advance, _mask

    f = BrokenSpace()
    expected = f.getlength("A") + 2 * f.size + f.getlength("g")
    assert _advance("A　　g", f) == expected
    mask = _mask("A　　g", f)
    assert mask.tobytes() == _mask("　A　　g　", f).tobytes()
    left = _mask("A", f)
    right = _mask("g", f)
    assert mask.width >= left.width + right.width + 2 * f.size - 1
    assert mask.height > max(left.height, right.height)
    assert not mask.crop((left.width, 0, mask.width - right.width, mask.height)).getbbox()
    assert _mask("　　", f) is None
    from PIL import Image, ImageDraw

    ref = Image.new("L", (250, 100))
    ImageDraw.Draw(ref).text((10, 10), "A g", font=f.font, fill=255)
    assert _mask("A g", f.font).tobytes() == ref.crop(ref.getbbox()).tobytes()
    assert _advance("A g", f) == f.font.getlength("A g")
