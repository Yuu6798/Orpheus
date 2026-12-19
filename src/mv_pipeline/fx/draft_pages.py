"""Write the four standard alternatives plus any selected nonstandard layout."""
from dataclasses import replace

from PIL import Image, ImageDraw, ImageFont

from .draft_captions import paint
from .draft_input import PAIRS, VERTICAL
from .draft_review import fit_label, label_id

POSITIONS = ("bottom", "top", *VERTICAL)
ROWS = 6
PAGE_NAMES = tuple(f"layout.{page:02d}.jpg" for page in range(1, 7))


def page_sizes(samples):
    """Start at six rows. Keep up to two extra cuts of a line on the same page."""
    keys = [key for _, _, key in samples if key is not None]
    sizes = []
    first = 0
    while first < len(keys):
        end = min(first + ROWS, len(keys))
        while end < min(first + ROWS + 2, len(keys)) and keys[end] == keys[end - 1]:
            end += 1
        sizes.append(end - first)
        first = end
    return sizes


def page_names(samples):
    return PAGE_NAMES[:len(page_sizes(samples))]


def _resize(painted, size):
    return Image.fromarray(painted).resize(size, Image.Resampling.LANCZOS)


class PlacementPages:
    """Share the placement map's typesetter and retain at most one row of alternatives."""

    def __init__(self, plan, folder, samples, glyph, pool=None):
        self.pool = pool
        self.plan = plan
        self.folder = folder
        self.glyph = glyph
        self.sizes = page_sizes(samples)
        # A transient corner chosen by the legacy per-cut fallback is not a
        # saved line choice. Keep its four-column comparison byte-for-byte.
        selected = {line.id for line in plan.lines if line.placement and line.placement not in POSITIONS}
        keys = iter(key for _, _, key in samples if key is not None)
        self.extra = [not selected.isdisjoint([next(keys) for _ in range(n)]) for n in self.sizes]
        self.pages: list[dict] = []
        self.row = 0
        self.font = ImageFont.load_default(size=14)
        width, height = plan.size
        scale = min(416 / width, 288 / height)
        self.size = max(1, round(width * scale)), max(1, round(height * scale))
        self.cell = max(236, self.size[0] + 8)
        self.row_height = self.size[1] + 32
        self.records: dict = {}

    def add(self, frame, item, cut_idx, line_idx, choices):
        if self.row == 0:
            page = len(self.pages)
            self.pages.append({"file": PAGE_NAMES[page], "rows": []})
            size = ((len(POSITIONS) + self.extra[page]) * self.cell, self.sizes[page] * self.row_height)
            self.image = Image.new("RGB", size, (19, 20, 30))
        y = self.row * self.row_height + 3
        line = self.plan.lines[line_idx]
        cut = self.plan.cuts[cut_idx]
        tag = f"#{item['tile']:02d} {label_id(cut.id, 'C', cut_idx)} {label_id(line.id, 'L', line_idx)}"
        draw = ImageDraw.Draw(self.image)
        overlaps = []
        pending = []
        chosen = item["placement"]
        extra = self.extra[len(self.pages) - 1]
        positions = (*POSITIONS, chosen) if extra and chosen not in POSITIONS else POSITIONS
        for col, pos in enumerate(positions):
            x = col * self.cell
            caption = f"{pos}  {tag}"
            warning = False
            if pos in choices or pos in PAIRS:
                if col == len(POSITIONS):
                    caption = f"Selected {pos}"
                    if pending:
                        # Bound in-flight full-size copies to the original four.
                        tile, position = pending.pop(0)
                        self.image.paste(tile.result(), position)
                option = replace(line, placement=pos)
                key = pos if pos in PAIRS else VERTICAL[0] if pos in VERTICAL else "bottom"
                glyph = self.glyph(replace(line, placement=key))
                record = self.records.setdefault((line.id, pos), {
                    "cuts": {}, "drawn_frames": 0, "first_frame": None,
                })
                painted = frame.copy()
                paint(painted, item["frame"], option, cut, glyph, self.plan, record)
                position = (x + (self.cell - self.size[0]) // 2, y)
                if self.pool is None:
                    self.image.paste(_resize(painted, self.size), position)
                else:
                    pending.append((self.pool.submit(_resize, painted, self.size), position))
                if record["cuts"][cut.id]["overlaps_avoid"]:
                    overlaps.append(pos)
                    warning, caption = True, "! " + caption
            else:
                warning, caption = True, "N/A " + caption
            color = (255, 160, 130) if warning else (228, 233, 247)
            draw.text((x + 5, y + self.size[1] + 4), fit_label(caption, self.font, self.cell - 10), fill=color, font=self.font)
        # Only independent copies are resized concurrently. Mutate the page on the caller thread.
        for tile, position in pending:
            self.image.paste(tile.result(), position)
        if extra and chosen in POSITIONS:
            # Reuse the exact thumbnail, without another typeset or background read.
            left = POSITIONS.index(chosen) * self.cell
            crop = self.image.crop((left, y, left + self.cell, y + self.size[1]))
            self.image.paste(crop, (len(POSITIONS) * self.cell, y))
            color = (255, 160, 130) if chosen in overlaps else (228, 233, 247)
            draw.text((len(POSITIONS) * self.cell + 5, y + self.size[1] + 4),
                      ("! " if chosen in overlaps else "") + f"Selected {chosen}", fill=color, font=self.font)
        self.pages[-1]["rows"].append({
            "tile": item["tile"], "line": line.id, "overlaps_avoid": overlaps,
            **({"selected_column": chosen} if extra else {}),
        })
        self.row += 1
        if self.row == self.sizes[len(self.pages) - 1]:
            self.image.save(self.folder / self.pages[-1]["file"], quality=92)
            self.image.close()
            self.row = 0
