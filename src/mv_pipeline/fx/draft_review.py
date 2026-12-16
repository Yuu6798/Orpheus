"""Lyric and cut samples for previews and post-encode verification. No acceptance decision."""
import math
import tempfile
from bisect import bisect_right
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import media, process
from ..io import PipelineError, sha256
from ..validate import require
from .draft_files import CUT_SHEET, LYRIC_SHEET
from .draft_input import Plan, requested_line_ids

MAX_CUTS = 36
MAX_LINES = 36


def _audio_comparison(original: Path, encoded: Path):
    """Compare the common decoded span in bounded stereo blocks. AAC may pad the last packet."""
    frames = 0
    aa = bb = ab = 0.0
    with ExitStack() as stack:
        readers = []
        for path in (original, encoded):
            log = stack.enter_context(tempfile.TemporaryFile())
            cmd = [media.ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                   "-map", "0:a:0", "-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1"]
            readers.append((stack.enter_context(process.Stream(cmd, stderr=log)), log))
        while True:
            blocks = [reader.read(48000 * 8) for reader, _ in readers]
            if not any(blocks):
                break
            n = min(map(len, blocks))
            if not n:
                continue
            require(n % 8 == 0, "音声をステレオのサンプル単位で復号できません")
            a, b = (np.frombuffer(block, dtype="<f4", count=n // 4) for block in blocks)
            aa += float(np.sum(a * a, dtype=np.float64))
            bb += float(np.sum(b * b, dtype=np.float64))
            ab += float(np.sum(a * b, dtype=np.float64))
            frames += n // 8
        for reader, log in readers:
            if reader.wait():
                log.seek(0)
                raise PipelineError(f"音声の照合に失敗しました: {log.read(512).decode('utf-8', 'replace')}")
    require(frames and math.isfinite(aa + bb + ab), "原音と動画の音声を照合できません")
    norm = math.sqrt(aa * bb)
    return {"sample_rate": 48000, "compared_samples_per_channel": frames,
            "zero_lag_correlation": round(ab / norm, 6) if norm > 1e-8 else None,
            "rms_ratio": round(math.sqrt(bb / aa), 6) if aa > 1e-8 else None}


def label_id(key: str, prefix: str, index: int) -> str:
    # Reserve @ for generated aliases; a real L01 must not look like the first unnamed line.
    if key.isascii() and key.isprintable() and not key.startswith("@") and key != "-" and len(key) <= 12:
        return key
    return f"@{prefix}{index + 1:02d}"


def fit_label(text, font, width):
    """Bound the footer to its own tile even on narrow, portrait-format sheets."""
    text = text.replace("\r", " ").replace("\n", " ")[:128]
    if font.getbbox(text)[2] <= width:
        return text
    for n in range(len(text) - 1, -1, -1):
        value = text[:n].rstrip() + "..."
        if font.getbbox(value)[2] <= width:
            return value
    return ""


def _cut_points(cut):
    yield cut.start, "IN"
    if cut.fade:
        if cut.fade > 1:
            yield cut.start + cut.fade // 2, "MIX"
        yield cut.start + cut.fade - 1, "FADE"
        yield cut.start + cut.fade, "CLEAR"
    yield cut.end - 1, "END"


class CutSheet:
    """One labelled tile per distinct frame, from up to 36 whole cuts."""

    def __init__(self, plan: Plan):
        total = len(plan.cuts)
        chosen = np.linspace(0, total - 1, min(total, MAX_CUTS), dtype=int)
        self.samples: dict[int, dict[str, Any]] = {}
        for i in chosen:
            cut = plan.cuts[i]
            for frame, point in _cut_points(cut):
                sample = self.samples.setdefault(frame, {
                    "frame": frame, "cut": cut.id, "number": int(i) + 1, "points": [], "tile": len(self.samples) + 1,
                })
                sample["points"].append(point)
        self.skipped = total - len(chosen)
        width, height = plan.size
        factor = min(300 / width, 240 / height)
        tw, th = max(1, round(width * factor)), max(1, round(height * factor))
        count = len(self.samples)
        self.columns = min(count, 8, math.ceil(math.sqrt(count * (th + 28) / max(212, tw + 8))))
        self.tile = tw, th
        self.cell = cw, ch = max(212, tw + 8), th + 28
        self.image = Image.new("RGB", (cw * self.columns, ch * math.ceil(count / self.columns)), (19, 20, 30))
        self.font = ImageFont.load_default(size=14)
        self.draw = ImageDraw.Draw(self.image)

    def add(self, index, frame):
        if index not in self.samples:
            return
        sample = self.samples[index]
        cw, ch = self.cell
        row, col = divmod(sample["tile"] - 1, self.columns)
        x, y = col * cw, row * ch
        tw, th = self.tile
        tile = Image.fromarray(frame).resize(self.tile, Image.Resampling.LANCZOS)
        self.image.paste(tile, (x + (cw - tw) // 2, y + 4))
        label = f"@C{sample['number']:02d}  f{index}  {'+'.join(sample['points'])}"
        color = (160, 224, 218) if sample["number"] % 2 else (246, 215, 165)
        self.draw.text((x + 6, y + th + 6), fit_label(label, self.font, cw - 12), font=self.font, fill=color)


class ReviewSheets:
    """Use the same lyric grid before encoding and during verified decode."""

    def __init__(self, plan: Plan, overview, *, show_lines=None, cut_sheet=False):
        if show_lines is None:
            indices = range(len(plan.lines))
        else:
            wanted = requested_line_ids(plan, show_lines)
            indices = [i for i, line in enumerate(plan.lines) if line.id in wanted]
        count = min(len(indices), MAX_LINES)
        selected = [indices[i] for i in np.linspace(0, len(indices) - 1, count, dtype=int)]
        width, height = plan.size
        scale = min(416 / width, 270 / height)
        tw, th = max(1, round(width * scale)), max(1, round(height * scale))
        cell_w, cell_h = max(tw + 10, 220), th + 32
        image = Image.new("RGB", (3 * cell_w, count * cell_h), (19, 20, 30))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=14)
        slots: dict[int, list[tuple[int, int, str]]] = {}
        samples = []
        for row, i in enumerate(selected):
            line = plan.lines[i]
            # A one-frame line still needs three labelled cells, but only one input frame.
            frames = [line.start, (line.start + line.end - 1) // 2, line.end - 1]
            samples.append({"line": line.id, "frames": frames})
            for col, index in enumerate(frames):
                slots.setdefault(index, []).append((row, col, label_id(line.id, "L", int(i))))
        self.plan, self.overview = plan, overview
        self.image, self.draw, self.font = image, draw, font
        self.tile, self.cell = (tw, th), (cell_w, cell_h)
        self.slots, self.samples = slots, samples
        self.boundaries = CutSheet(plan) if cut_sheet else None
        picks = set(slots)
        if overview is not None:
            picks.update(overview.samples)
        if self.boundaries is not None:
            picks.update(self.boundaries.samples)
        self.picks = sorted(picks)

    def add(self, index, frame):
        plan, overview, slots = self.plan, self.overview, self.slots
        image, draw, font = self.image, self.draw, self.font
        tw, th = self.tile
        cell_w, cell_h = self.cell
        if self.boundaries is not None:
            self.boundaries.add(index, frame)
        if overview is not None and index in overview.samples:
            overview.add(index, frame, plan.fps)
        if index in slots:
            tile = Image.fromarray(frame).resize((tw, th), Image.Resampling.LANCZOS)
            cut_i = bisect_right(plan.cuts, index, key=lambda cut: cut.end)
            cut_tag = label_id(plan.cuts[cut_i].id, "C", cut_i)
            for row, col, line_tag in slots[index]:
                x, y = col * cell_w, row * cell_h + 5
                image.paste(tile, (x + (cell_w - tw) // 2, y))
                stage = ("IN", "MID", "OUT")[col]
                note = fit_label(f"{line_tag}  {stage}  /  {cut_tag}  f{index}", font, cell_w - 12)
                draw.text((x + 6, y + th + 5), note,
                          font=font, fill=(160, 224, 218) if col != 1 else (232, 235, 248))


class MotionSheet:
    """Feed only distinct pre-encode frames into the lyric grid via the sparse renderer."""

    def __init__(self, plan: Plan, show_lines):
        self.grid = ReviewSheets(plan, None, show_lines=show_lines)
        self.image = self.grid.image
        self.samples = {}
        for index, slots in self.grid.slots.items():
            # The other labelled cells for a one- or two-frame line reuse the first sample.
            row, col, _ = slots[0]
            cut = bisect_right(plan.cuts, index, key=lambda c: c.end)
            self.samples[index] = (row * 3 + col, cut)

    def add(self, index, frame, fps):
        self.grid.add(index, frame)


def collect(plan: Plan, video: Path, sheets: ReviewSheets, drawn: dict):
    sheet = video.with_name(LYRIC_SHEET)
    sheets.image.save(sheet, quality=93, subsampling=0)
    samples = sheets.samples
    sampled = {item["line"] for item in samples}
    heights = {line.id: drawn[line.id]["ink_height_px"] for line in plan.lines}
    result: dict[str, Any] = {
        "source": "decoded_mp4", "lyrics_sheet": LYRIC_SHEET, "lyrics_sha256": sha256(sheet),
        "lyric_samples": samples, "unsampled_lines": [line.id for line in plan.lines if line.id not in sampled],
        "min_ink_height_px": {
            label: min((heights[line.id] for line in plan.lines if line.chorus == chorus), default=None)
            for label, chorus in (("normal", False), ("chorus", True))
        },
        "audio": _audio_comparison(plan.audio, video),
    }
    if sheets.boundaries is not None:
        cuts = video.with_name(CUT_SHEET)
        sheets.boundaries.image.save(cuts, quality=92, subsampling=0)
        result.update(cut_sheet=CUT_SHEET, cuts_sha256=sha256(cuts),
                      cut_samples=list(sheets.boundaries.samples.values()), unsampled_cuts=sheets.boundaries.skipped)
    return result
