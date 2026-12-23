"""Shared checks for missing glyphs and a balanced two-line caption."""
from collections.abc import Iterable
from typing import cast


def _glyph_problems(font, characters, *, draft=False):
    """Check the painted mask. A font can map a space to an inked .notdef box."""
    # A missing glyph often has a nonempty bounding box (the .notdef rectangle).
    def mask_bytes(mask) -> bytes:
        # Pillow exposes single-channel glyphs as an indexed sequence of bytes.
        return bytes(cast(Iterable[int], mask))

    missing = font.getmask(chr(0x10FFFF))
    for char in sorted(characters):
        mask = font.getmask(char)
        if draft and char.isspace():
            if mask.getbbox() or font.getlength(char) <= 0:
                yield char, "transparent_em" if char == "\u3000" else "unsupported_space"
        elif not mask.getbbox() or (mask.size == missing.size and mask_bytes(mask) == mask_bytes(missing)):
            yield char, "missing"


def check_glyphs(font, characters):
    for char, _ in _glyph_problems(font, characters):
        raise ValueError(f"font has no distinct glyph for {char!r} ({' '.join(f'U+{ord(c):04X}' for c in char)})")


def glyph_audit(font, lines):
    """Report positions in the source string, before line wrapping or tab expansion."""
    lines = list(lines)
    chars = {c for _, text in lines for c in text if c.splitlines() == [c]}
    if any("\t" in text for _, text in lines):
        chars.discard("\t")
        chars.add(" ")
    problems = dict(_glyph_problems(font, chars, draft=True))
    report: dict = {"checked": len(chars), "missing": [], "transparent_em": []}
    for key, text in lines:
        for column, c in enumerate(text, 1):
            actual = " " if c == "\t" else c
            reason = problems.get(actual)
            if reason:
                entry = {"line": key, "column": column, "code": f"U+{ord(actual):04X}", "reason": reason}
                report["transparent_em" if reason == "transparent_em" else "missing"].append(entry)
    return report


def require_glyphs(report):
    if missing := report["missing"]:
        where = "、".join(f"{r['line']} の {r['column']} 文字目 ({r['code']})" for r in missing[:5])
        raise ValueError(f"字形または空白幅が不正です。{len(missing)} 箇所。{where}")


def gap_note(report):
    if not report or not report["transparent_em"]:
        return ""
    count = len(report["transparent_em"])
    return f"全角空白 U+3000 を {count} 箇所検出。折り返し・左右分割の区切りを除き、横書きは 1 字幅の透明な余白、縦書きは空きマスで表示。原文は維持。"


def split_caption(text, measure, available, *, prefer_phrases=False, splits=None):
    """splits は分けてよい位置（結合文字を切り離さない呼び手が渡す）。省くとコードポイントの境目すべて。"""
    if measure(text) <= available:
        return [text]
    # Prefer word boundaries. Japanese can break between ordinary characters.
    choices = []
    for i in range(1, len(text)) if splits is None else splits:
        first, second = text[:i].rstrip(), text[i:].lstrip()
        if not first or not second or second[0] in "、。，．）」』？！!?.,;:" or first[-1] in "（「『":
            continue
        if first[-1].isascii() and second[0].isascii() and first[-1].isalnum() and second[0].isalnum() and not text[i].isspace():
            continue
        width = max(measure(first), measure(second))
        # Only the compact portrait fallback opts into phrase-first wrapping.
        # Do not turn a fitting line into one that would need extra squeezing.
        priority = 0
        if prefer_phrases:
            if second[0] in "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶー":
                priority = 2
            elif width > available or not (text[i].isspace() or text[i - 1].isspace()):
                priority = 1
            if width > available * 1.25:
                priority = 3
        choices.append((priority, width, first, second))
    return list(min(choices)[2:]) if choices else [text]
