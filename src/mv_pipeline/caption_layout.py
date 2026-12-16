"""Shared checks for missing glyphs and a balanced two-line caption."""
from collections.abc import Iterable
from typing import cast


def check_glyphs(font, characters):
    # A missing glyph often has a nonempty bounding box (the .notdef rectangle).
    def mask_bytes(mask) -> bytes:
        # Pillow exposes single-channel glyphs as an indexed sequence of bytes.
        return bytes(cast(Iterable[int], mask))

    missing = font.getmask(chr(0x10FFFF))
    for char in sorted(characters):
        mask = font.getmask(char)
        if not mask.getbbox() or (mask.size == missing.size and mask_bytes(mask) == mask_bytes(missing)):
            raise ValueError(f"font has no distinct glyph for {char!r} (U+{ord(char):04X})")


def split_caption(text, measure, available):
    if measure(text) <= available:
        return [text]
    # Prefer word boundaries. Japanese can break between ordinary characters.
    choices = []
    for i in range(1, len(text)):
        first, second = text[:i].rstrip(), text[i:].lstrip()
        if not first or not second or second[0] in "、。，．）」』？！!?.,;:" or first[-1] in "（「『":
            continue
        if first[-1].isascii() and second[0].isascii() and first[-1].isalnum() and second[0].isalnum() and not text[i].isspace():
            continue
        choices.append((max(measure(first), measure(second)), first, second))
    return list(min(choices)[1:]) if choices else [text]
