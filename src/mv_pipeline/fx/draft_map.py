"""Preview the space occupied by a moving line without obscuring the background."""
from dataclasses import replace

from PIL import ImageDraw

from ..io import PipelineError
from .draft_captions import motion_box
from .draft_input import VERTICAL

HORIZONTAL_COLOR = (100, 242, 223)
VERTICAL_COLOR = (255, 199, 91)


def options(line, plan, glyph_fn, placements):
    """Measure alternatives, without rejecting a valid layout when the other direction cannot fit."""
    current = set(placements)
    boxes = {}
    unavailable = []
    for positions in (("bottom", "top"), VERTICAL):
        vertical = positions == VERTICAL
        choices = list(positions)
        if not vertical:
            choices += sorted(current.difference(VERTICAL, positions))
        # Reuse the validated glyph for the actual orientation, including custom corner placements.
        if (line.placement in VERTICAL) == vertical:
            glyph = glyph_fn(line)
        else:
            try:
                glyph = glyph_fn(replace(line, placement=positions[0]))
            except PipelineError as exc:
                unavailable.append({"positions": choices, "reason": str(exc)})
                continue
        for position in choices:
            boxes[position] = list(motion_box(position, glyph, plan))
    return {"boxes_px": boxes, "unavailable": unavailable}


def draw_map(tile, size, boxes, selected):
    """Map half-open source bounds outwards onto the thumbnail. Leave the interior visible."""
    width, height = size
    tw, th = tile.size
    draw = ImageDraw.Draw(tile)
    for name in sorted(boxes, key=lambda key: key == selected):
        left, top, right, bottom = boxes[name]
        x0, y0 = left * tw // width, top * th // height
        x1, y1 = (right * tw - 1) // width, (bottom * th - 1) // height
        color = VERTICAL_COLOR if name in VERTICAL else HORIZONTAL_COLOR
        stroke = 2 if name == selected else 1
        draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline=(11, 18, 30), width=stroke + 2)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=stroke)
