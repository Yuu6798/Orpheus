"""Preview the space occupied by a moving line without obscuring the background."""
from dataclasses import replace

from PIL import ImageDraw

from ..io import PipelineError
from .draft_captions import motion_box, motion_regions
from .draft_input import PAIR_LEFT, PAIR_RIGHT, PAIRS, VERTICAL

HORIZONTAL_COLOR = (100, 242, 223)
VERTICAL_COLOR = (255, 199, 91)


def options(line, plan, glyph_fn, placements, *, allow_unavailable=False, horizontal_only=False, pairs_only=False):
    """Measure alternatives, without rejecting a valid layout when the other direction cannot fit."""
    current = set(placements)
    boxes = {}
    unavailable = []
    groups = () if pairs_only else (("bottom", "top"), VERTICAL)
    for positions in groups:
        vertical = positions == VERTICAL
        if vertical and horizontal_only:
            continue
        choices = list(positions)
        if not vertical:
            choices += sorted(current.difference(VERTICAL, PAIRS, positions))
        # Reuse the validated glyph for the actual orientation, including custom corner placements.
        requested = line.placement not in PAIRS and (line.placement in VERTICAL) == vertical
        try:
            glyph = glyph_fn(line if requested else replace(line, placement=positions[0]))
        except PipelineError as exc:
            if requested and not allow_unavailable:
                raise
            unavailable.append({"positions": choices, "reason": str(exc)})
            continue
        for position in choices:
            boxes[position] = list(motion_box(position, glyph, plan))
    pairs = {}
    for group in (PAIR_RIGHT, PAIR_LEFT):
        if not current.intersection(group):
            continue
        try:
            glyph = glyph_fn(replace(line, placement=group[0]))
            for name in group:
                pairs[name] = [list(r) for r in motion_regions(name, glyph, plan)]
        except PipelineError as exc:
            if line.placement in group:
                raise
            unavailable.append({"positions": list(group), "reason": str(exc)})
    return {"boxes_px": boxes, "unavailable": unavailable, **({"pair_boxes_px": pairs} if pairs else {})}


def draw_map(tile, size, boxes, selected, pairs=None):
    """Map half-open source bounds outwards onto the thumbnail. Leave the interior visible."""
    width, height = size
    tw, th = tile.size
    draw = ImageDraw.Draw(tile)
    regions = [*boxes.items(), *((key, box) for key, parts in (pairs or {}).items() if key == selected for box in parts)]
    for name, (left, top, right, bottom) in sorted(regions, key=lambda item: item[0] == selected):
        x0, y0 = left * tw // width, top * th // height
        x1, y1 = (right * tw - 1) // width, (bottom * th - 1) // height
        color = VERTICAL_COLOR if name in VERTICAL + PAIRS else HORIZONTAL_COLOR
        stroke = 2 if name == selected else 1
        draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline=(11, 18, 30), width=stroke + 2)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=stroke)
