"""Single-pass lyric draft with a cheap, non-encoding layout preview."""
import os
import tempfile
import time
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import encode
from ..caption_layout import gap_note
from ..io import PipelineError, atomic_json, sha256
from ..runner import project_lock
from ..validate import require
from .draft_captions import (
    effective_avoid_boxes,
    motion_box,
    motion_regions,
    paint,
    positions,
    safe_positions,
    typesetter,
)
from .draft_cues import cue_list
from .draft_files import CUT_SHEET, EVIDENCE, LYRIC_SHEET, OUTPUTS, PREVIEW, REPORT, SHEET, VIDEO, _publish
from .draft_input import (
    PAIRS,
    VERTICAL,
    Plan,
    camera_matrix,
    prepare,
    prepare_candidates,
    requested_line_ids,
    review_font,
    verify_inputs,
)
from .draft_map import draw_map, options
from .draft_pages import PAGE_NAMES, PlacementPages, page_names
from .draft_review import MotionSheet, ReviewSheets, collect, fit_label, label_id
from .draft_summary import review_notes
from .probe import check_video


def _plate(cut, expected, frame_idx=None):
    from .draft_media import MediaBank, load_still

    if getattr(cut, "kind", "image") == "video":
        class _Plan:
            inputs = {cut.image: expected}

        bank = MediaBank(_Plan())
        try:
            index = cut.start if frame_idx is None else frame_idx
            return bank.frame(cut, index).copy()
        finally:
            bank.close()
    return load_still(cut, expected)


def _camera(plate, size, move, progress):
    source_h, source_w = plate.shape[:2]
    scale, tx, ty = camera_matrix((source_w, source_h), size, move, progress)
    matrix = np.array(((scale, 0.0, tx), (0.0, scale, ty)))
    return cv2.warpAffine(plate, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _draw_guides(
    frame: np.ndarray, avoid_boxes: Sequence[tuple[float, float, float, float]], show_grid: bool,
    fade_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> np.ndarray:
    """Overlay output-screen 0..1 coordinate ticks and avoid boxes on a preview copy only."""
    if not show_grid and not avoid_boxes and not fade_boxes:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    if show_grid:
        for step in (0.2, 0.4, 0.6, 0.8):
            gx = min(w - 1, max(0, round(w * step)))
            gy = min(h - 1, max(0, round(h * step)))
            out[0:h:4, gx] = (120, 230, 220)
            out[2:h:4, gx] = (20, 30, 45)
            out[gy, 0:w:4] = (120, 230, 220)
            out[gy, 2:w:4] = (20, 30, 45)
    for left, top, right, bottom in fade_boxes:
        x0, y0 = max(0, round(left * w)), max(0, round(top * h))
        x1, y1 = min(w - 1, round(right * w)), min(h - 1, round(bottom * h))
        cv2.rectangle(out, (x0, y0), (x1, y1), (245, 195, 75), max(1, round(min(w, h) * 0.003)))
    for left, top, right, bottom in avoid_boxes:
        x0, y0 = max(0, round(left * w)), max(0, round(top * h))
        x1, y1 = min(w - 1, round(right * w)), min(h - 1, round(bottom * h))
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 132, 96), max(1, round(min(w, h) * 0.004)))
    if show_grid:
        pil = Image.fromarray(out)
        draw = ImageDraw.Draw(pil)
        font = ImageFont.load_default(size=max(10, round(min(w, h) * 0.026)))
        for step in (0.2, 0.4, 0.6, 0.8):
            gx = min(w - 24, max(2, round(w * step) + 3))
            gy = min(h - 16, max(2, round(h * step) + 2))
            tag = f"{step:.1f}"
            draw.text((gx + 1, 3), tag, fill=(15, 20, 30), font=font)
            draw.text((gx, 2), tag, fill=(140, 245, 230), font=font)
            draw.text((4, gy + 1), tag, fill=(15, 20, 30), font=font)
            draw.text((3, gy), tag, fill=(140, 245, 230), font=font)
        out = np.asarray(pil)
    return out


def _cut_line_samples(plan: Plan, show_lines: Sequence[str] | None = None) -> list[tuple[int, int, str | None]]:
    """Sample every (cut, lyric line) span plus lyric-free cuts, capped evenly to 36 frames."""
    segments: list[tuple[int, int, str | None]] = []
    seen_frames: set[int] = set()
    for cut_idx, cut in enumerate(plan.cuts):
        matched = False
        first = bisect_right(plan.lines, cut.start, key=lambda ln: ln.end)
        for line in plan.lines[first:]:
            if line.start >= cut.end:
                break
            a = max(cut.start + cut.fade, line.start)
            b = min(cut.end, line.end)
            if a >= b:
                a, b = max(cut.start, line.start), min(cut.end, line.end)
            if a < b:
                matched = True
                frame_idx = (a + b - 1) // 2
                if frame_idx not in seen_frames:
                    seen_frames.add(frame_idx)
                    segments.append((frame_idx, cut_idx, line.id))
        if not matched:
            frame_idx = (cut.start + cut.fade + cut.end - 1) // 2
            if frame_idx not in seen_frames:
                seen_frames.add(frame_idx)
                segments.append((frame_idx, cut_idx, None))
    if show_lines is not None:
        # Filter before subsampling so even the shortest omitted line can be inspected.
        wanted = requested_line_ids(plan, show_lines)
        segments = [row for row in segments if row[2] in wanted]
    segments.sort(key=lambda item: item[0])
    if len(segments) <= 36:
        return segments
    chosen = np.linspace(0, len(segments) - 1, 36, dtype=int)
    return [segments[int(i)] for i in chosen]


def _tile_size(size, *, detail=False, candidates=0):
    """Give a short selection more space, keeping a full comparison under 1740 px wide."""
    width, height = size
    max_w = 608 if detail else 352
    if candidates:
        max_w = min(max_w, 1680 // candidates)
    max_h = 380 if detail else (280 if candidates else 300)
    ratio = min(max_w / width, max_h / height)
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def _background_at(plan: Plan, cut_idx: int, frame_idx: int, plate_cache) -> np.ndarray:
    """Render exact background frame at frame_idx (including xfade from previous cut) without full-stream decode."""
    from .draft_media import MediaBank

    bank = plate_cache if isinstance(plate_cache, MediaBank) else None
    cut = plan.cuts[cut_idx]
    # Samples advance in time. Only an active dissolve can still need the previous plate.
    needed = {cut.image}
    if cut_idx and frame_idx < cut.start + cut.fade:
        needed.add(plan.cuts[cut_idx - 1].image)
    if bank is not None:
        bank.retain(needed)
        plate = bank.frame(cut, frame_idx)
    else:
        for path in plate_cache.keys() - needed:
            del plate_cache[path]
        if cut.image not in plate_cache or cut.kind == "video":
            plate_cache[cut.image] = _plate(cut, plan.inputs[cut.image], frame_idx)
        plate = plate_cache[cut.image]
    local = frame_idx - cut.start
    progress = 0.0 if cut.move == "hold" else local / max(1, cut.end - cut.start - 1)
    frame = _camera(plate, plan.size, cut.move, progress)
    if local < cut.fade:
        if cut_idx == 0:
            raise PipelineError(f"{cut.id} の xfade に使う前のカットがありません")
        prev_cut = plan.cuts[cut_idx - 1]
        prev_index = prev_cut.end - 1
        if bank is not None:
            prev_plate = bank.frame(prev_cut, prev_index)
        else:
            if prev_cut.image not in plate_cache or prev_cut.kind == "video":
                plate_cache[prev_cut.image] = _plate(prev_cut, plan.inputs[prev_cut.image], prev_index)
            prev_plate = plate_cache[prev_cut.image]
        prev_progress = 0.0 if prev_cut.move == "hold" else 1.0
        prev_frame = _camera(prev_plate, plan.size, prev_cut.move, prev_progress)
        alpha = local / cut.fade
        frame = cv2.addWeighted(prev_frame, 1 - alpha, frame, alpha, 0)
    return frame


def _summarize_lines(plan: Plan, drawn: dict[str, dict[str, Any]], glyph_fn, maps=None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in plan.lines:
        glyph = glyph_fn(line)
        cuts_map = drawn[line.id]["cuts"]
        if not cuts_map:
            cuts_map.update(positions(line, glyph, plan))
        placements = [loc["placement"] for loc in cuts_map.values()]
        if maps is not None and line.id in maps:
            maps[line.id] = options(line, plan, glyph_fn, placements)
        unique = list(dict.fromkeys(placements))
        overlaps = any(loc["overlaps_avoid"] for loc in cuts_map.values())
        safe, has_avoid = safe_positions(line, glyph, plan)
        chosen_pos = (
            unique[0] if len(unique) == 1 else {cid: loc["placement"] for cid, loc in cuts_map.items()}
        )
        entry: dict[str, Any] = {
            "id": line.id,
            "frames": [line.start, line.end],
            "cuts": list(cuts_map),
            "placement": chosen_pos,
            "overlaps_avoid": overlaps,
            "ink_height_px": glyph.min_ink_height,
            **({"style": line.style} if line.style else {}),
            "motion_boxes_px": {p: list(motion_box(p, glyph, plan)) for p in unique},
        }
        if has_avoid:
            entry["safe_placements"] = safe
        if line.placement in PAIRS:
            entry["motion_regions_px"] = [list(r) for r in motion_regions(line.placement, glyph, plan)]
        rows.append(entry)
    return rows


def _sampled_metadata(
    plan: Plan, samples_map: dict[int, tuple[int, int]], drawn: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    items: list[dict[str, Any]] = []
    seen_lines: set[str] = set()
    for frame_idx, (slot, cut_i) in sorted(samples_map.items(), key=lambda kv: kv[1][0]):
        cut = plan.cuts[cut_i]
        active = next((ln for ln in plan.lines if ln.start <= frame_idx < ln.end), None)
        placement = None
        if active is not None:
            seen_lines.add(active.id)
            placement = drawn[active.id]["cuts"].get(cut.id, {}).get("placement")
        items.append({
            "tile": slot + 1,
            "cut": cut.id,
            "frame": frame_idx,
            "at_s": round(float(frame_idx / plan.fps), 3),
            "line": None if active is None else active.id,
            "placement": placement,
        })
    unsampled = [line.id for line in plan.lines if line.id not in seen_lines]
    return items, unsampled


class _Sheet:
    """Up to 36 review frames covering all (cut, lyric) spans when <= 36."""
    def __init__(self, plan, show_lines=None):
        rows = _cut_line_samples(plan, show_lines)
        count = len(rows)
        self.samples = {frame_idx: (slot, cut_idx) for slot, (frame_idx, cut_idx, _) in enumerate(rows)}
        names = {line.id: label_id(line.id, "L", i) for i, line in enumerate(plan.lines)}
        self.labels = {frame: (label_id(plan.cuts[i].id, "C", i), names.get(key, "-"))
                       for frame, i, key in rows}
        detail = bool(show_lines and count <= 8)
        self.width, self.height = _tile_size(plan.size, detail=detail)
        self.cell = max(228, self.width + 8)
        self.cols = min(2 if detail else 4, count)
        self.image = Image.new("RGB", (self.cols * self.cell, ((count + self.cols - 1) // self.cols)
                                      * (self.height + 32)), (19, 20, 30))
        self.font = ImageFont.load_default(size=14)

    def add(self, index, frame, fps):
        slot, _ = self.samples[index]
        x = (slot % self.cols) * self.cell + 4
        y = (slot // self.cols) * (self.height + 32) + 4
        tile = Image.fromarray(frame).resize((self.width, self.height), Image.Resampling.LANCZOS)
        self.image.paste(tile, (x + (self.cell - self.width - 8) // 2, y))
        cut_tag, line_tag = self.labels[index]
        label = f"{cut_tag}  /  {line_tag}    {index / float(fps):.2f}s    f{index}"
        label = fit_label(label, self.font, self.cell - 12)
        ImageDraw.Draw(self.image).text((x + 2, y + self.height + 5), label, fill=(228, 233, 247), font=self.font)


def _frame_stream(plan, sheet, drawn, preview, glyph=None):
    from .draft_media import MediaBank

    if glyph is None:
        glyph = typesetter(plan)
    previous = None
    active = 0
    samples = sorted(sheet.samples) if sheet is not None else []
    bank = MediaBank(plan)
    try:
        yield from _frame_stream_bank(plan, sheet, drawn, preview, glyph, bank, previous, active, samples)
    finally:
        bank.close()


def _frame_stream_bank(plan, sheet, drawn, preview, glyph, bank, previous, active, samples):
    for cut_i, cut in enumerate(plan.cuts):
        if preview:
            picked = list(samples[bisect_left(samples, cut.start):bisect_left(samples, cut.end)])
            if cut_i + 1 < len(plan.cuts):
                nxt = plan.cuts[cut_i + 1]
                nxt_pos = bisect_left(samples, nxt.start)
                if nxt.fade and nxt_pos < len(samples) and samples[nxt_pos] < nxt.start + nxt.fade:
                    if not picked or picked[-1] != cut.end - 1:
                        picked.append(cut.end - 1)
            indices = picked
        else:
            indices = range(cut.start, cut.end)
        if not indices:
            continue
        # The previous cut's last warped frame is already kept in `previous` for xfade.
        bank.retain({cut.image})
        still_hold = cut.kind != "video" and cut.move == "hold" and not cut.freeze_frame
        hold = None
        if still_hold:
            hold = _camera(bank.frame(cut, cut.start), plan.size, cut.move, 0)
        for index in indices:
            local = index - cut.start
            progress = local / max(1, cut.end - cut.start - 1)
            if hold is not None:
                frame = hold
            else:
                plate = bank.frame(cut, index)
                move_progress = 0.0 if cut.move == "hold" else progress
                frame = _camera(plate, plan.size, cut.move, move_progress)
            if local < cut.fade:
                if previous is None:
                    raise PipelineError(f"{cut.id} の xfade に使う前のカットがありません")
                alpha = local / cut.fade
                frame = cv2.addWeighted(previous, 1 - alpha, frame, alpha, 0)
            # Never blend a subtitle from the old cut into the next background.
            if index == cut.end - 1:
                previous = frame
            if preview and index not in sheet.samples:
                continue
            while active < len(plan.lines) and plan.lines[active].end <= index:
                active += 1
            if active < len(plan.lines) and plan.lines[active].start <= index:
                line = plan.lines[active]
                if frame is hold or frame is previous:
                    frame = frame.copy()
                paint(frame, index, line, cut, glyph(line), plan, drawn[line.id])
            if sheet is not None and index in sheet.samples:
                sheet.add(index, frame, plan.fps)
            yield frame
    if preview:
        # A short line or a skipped cut can be absent from every thumbnail.
        for line in plan.lines:
            if not drawn[line.id]["cuts"]:
                drawn[line.id]["cuts"].update(positions(line, glyph(line), plan))


def _targets(plan, out, names, force, extra_inputs=()):
    require(not out.is_relative_to(plan.material), "出力先は素材フォルダーの外に指定してください")
    # A new MP4 must never appear next to another version's review sheets.
    if VIDEO in names and LYRIC_SHEET not in names:
        require(not (out / LYRIC_SHEET).exists() and not (out / LYRIC_SHEET).is_symlink(),
                f"{LYRIC_SHEET} が残っています。別の出力先か --review --force で一覧も更新してください")
    if VIDEO in names and CUT_SHEET not in names:
        require(not (out / CUT_SHEET).exists() and not (out / CUT_SHEET).is_symlink(),
                f"{CUT_SHEET} が残っています。別の出力先か --review --cut-sheet --force で一覧も更新してください")
    if PREVIEW in names:
        for page in PAGE_NAMES:
            if page not in names:
                require(not (out / page).exists() and not (out / page).is_symlink(),
                        f"{page} が残っています。以前の比較画像と混ざらないように別の出力先を指定してください")
    protected = set(plan.inputs) | set(extra_inputs)
    for name in (*names, ".lock"):
        p = out / name
        require(not p.is_symlink(), f"リンクを出力先には使えません: {p}")
        require(p not in protected, f"出力先が入力と重なります: {p}")
        if p.exists():
            require(p.is_file() and p.stat().st_nlink == 1, f"通常ファイルを指定してください: {p}")
            require(force or name == ".lock", f"出力が既にあります: {p}。別の出力先か --force を指定してください")


def _verify(video, plan, drawn, sheets=None):
    check = check_video(video, width=plan.size[0], height=plan.size[1], fps=float(plan.fps), frames=plan.frames,
                        audio=True, audio_s=plan.samples / plan.rate, bt709=True,
                        sample_frames=sheets.picks if sheets else (), on_frame=sheets.add if sheets else None)
    if not check["pass"]:
        raise PipelineError("下書きの検査に失敗しました: " + "、".join(check["failures"]))
    audio = check["audio"]
    require(check["video"]["codec"] == "h264" and (audio["codec"], audio["sample_rate"], audio["channels"]) == ("aac", 48_000, 2),
            "下書きの映像は H.264、音声は 48 kHz ステレオ AAC が必要です")
    for line in plan.lines:
        row = drawn[line.id]
        require((row["first_frame"], row["last_frame"], row["drawn_frames"]) ==
                (line.start, line.end - 1, line.end - line.start), f"{line.id} の字幕の描画区間を確認できません")
    return check


def _anchor(placement):
    return placement if placement in VERTICAL + PAIRS else placement.split("-")[0]


def _layout_review(plan, drawn):
    """Locate layout changes, without judging the placement or the length of a pause."""
    warnings = [f"{key}: 字幕が指定した保護領域に掛かります（{cut_id}）"
                for key, row in drawn.items() for cut_id, loc in row["cuts"].items() if loc["overlaps_avoid"]]
    moved = [key for key, row in drawn.items() if len({loc["placement"] for loc in row["cuts"].values()}) > 1]
    if moved:
        warnings.append("同じ歌詞行の途中で位置が変わります。line_placements で行全体に指定できます（"
                        + ", ".join(moved) + "）")
    starts = {cut.id: cut.start for cut in plan.cuts}
    changes = []
    previous = None
    for line in plan.lines:
        for cut_id, loc in drawn[line.id]["cuts"].items():
            placement = loc["placement"]
            if previous is not None:
                before, origin = previous
                same = before.id == line.id
                # Horizontal alignment alone does not interrupt the reading direction.
                if (same and origin != placement) or _anchor(origin) != _anchor(placement):
                    frame = max(line.start, starts[cut_id])
                    changes.append({"kind": "within_line" if same else "between_lines",
                                    "frame": frame, "at_s": round(float(frame / plan.fps), 6),
                                    "blank_frames": 0 if same else line.start - before.end,
                                    "previous_line": before.id, "line": line.id, "from": origin, "to": placement})
            previous = line, placement
    return warnings, moved, changes


def _encode(staged, out, plan, crf, audio_bitrate, frames, drawn, sheet, started, review, encode_preset, cut_sheet):
    audio = {"path": plan.audio, "start": 0.0, "duration": plan.samples / plan.rate,
             "fade_in": 0, "fade_out": 0, "bitrate": audio_bitrate}
    render_log = encode.write_video(staged / VIDEO, frames, plan.size, float(plan.fps), crf, plan.frames, audio,
                                    preset=encode_preset)
    verify_started = time.monotonic()
    sheets = ReviewSheets(plan, sheet, cut_sheet=cut_sheet) if review else None
    check = _verify(staged / VIDEO, plan, drawn, sheets)
    verify_seconds = round(time.monotonic() - verify_started, 3)
    review_data = collect(plan, staged / VIDEO, sheets, drawn) if sheets else None
    sheet.image.save(staged / SHEET, quality=92)
    warnings, moved, changes = _layout_review(plan, drawn)
    report = {"tools": ["Orpheus mv fx draft", "OpenCV", "Pillow", "FFmpeg"],
              "skipped": ["自動処理の対象外（目視・試聴で確認） 歌唱との同期、字形の正しさ、読みやすさ、顔との重なり"],
              "notes": [f"映像 {plan.frames} コマと音声が復号でき、{len(plan.lines)} 行の字幕を指定区間に描きました。",
                        "カットは最も近いコマ、歌詞は開始以上・終了未満のコマです。",
                        "字幕と背景を合成して音付きで一度に書き出しました。下書きの採否は未決です。", *warnings]}
    if review_data:
        audio_check = review_data["audio"]
        correlation = audio_check["zero_lag_correlation"]
        if audio_check["rms_ratio"] == 0:
            warnings.append("原音に音があり、動画の照合区間は無音です。音声を確認してください")
        if correlation is not None and correlation <= 0.85:
            warnings.append("音源と動画の音声の相関が低いため、時間位置や音源の違いを確認してください")
        if review_data["unsampled_lines"]:
            warnings.append(f"出入りの一覧に収まらない行が {len(review_data['unsampled_lines'])} 件あります")
        if review_data.get("unsampled_cuts"):
            warnings.append(f"切り替えの一覧に収まらないカットが {review_data['unsampled_cuts']} 件あります")
        report["notes"] = [*review_notes(plan, check, drawn, review_data, audio_bitrate), *warnings]
    freezes = [cut.id for cut in plan.cuts if cut.freeze_frame]
    if freezes:
        report["notes"].append(f"字幕を含めて全画面を静止したカットは {len(freezes)} 件です。")
    if note := gap_note(plan.font_review):
        report["notes"].append(note)
    atomic_json(staged / REPORT, report)
    evidence = {
        "schema_version": "orpheus-fx-draft/0.1", "video": str(out / VIDEO), "report": str(out / REPORT),
        "evidence": str(out / EVIDENCE), "sheet": str(out / SHEET), "sample_frames": sorted(sheet.samples),
        "video_sha256": sha256(staged / VIDEO), "report_sha256": sha256(staged / REPORT),
        "sheet_sha256": sha256(staged / SHEET),
        "technical_pass": True, "human_review": "pending", "warnings": warnings,
        "font_review": plan.font_review, "frozen_cuts": freezes,
        "lyric_motion": plan.motion, "repositioned_lines": moved, "review_points": changes,
        "frames": plan.frames, "fps": float(plan.fps), "size": list(plan.size),
        "crf": crf, "audio_bitrate": audio_bitrate, "encode_preset": encode_preset,
        "seconds": round(time.monotonic() - started, 3),
        "timing_scope": "through staged video verification and review sheet",
        "encode_seconds": render_log["seconds"], "verify_seconds": verify_seconds, "verification": check,
        "inputs": {str(p): digest for p, digest in plan.inputs.items()}, "audio_source_samples": plan.samples,
        "audio_source_rate": plan.rate, "audio_source_channels": plan.channels, "lyrics": list(drawn.values()),
        "lyrics_evidence": "Pre-encode frames and glyph bounds. No OCR, face detection or audio alignment assessment.",
        "cuts": [{"id": c.id, "image": c.image.relative_to(plan.material).as_posix(), "start_frame": c.start,
                  "end_frame_exclusive": c.end, "move": c.move, "xfade_frames": c.fade,
                  "kind": c.kind, "source_frames": c.source_frames,
                  **({"source_avoid_origin": c.source_avoid_origin} if c.source_avoid else {})}
                 for c in plan.cuts],
    }
    if review_data:
        evidence["review"] = review_data
    atomic_json(staged / EVIDENCE, evidence)
    return evidence


def _placement_pool(plan, enabled):
    # Bound memory to four placement alternatives and a single background lookahead.
    workers = min(os.cpu_count() or 1, 5) if enabled else 0
    if workers < 2 or plan.size[0] * plan.size[1] > 1920 * 1080:
        return nullcontext()
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(max_workers=workers)


def _sheet_backgrounds(plan, rows, pool=None):
    """Access the plate cache sequentially, at most one sample ahead of painting."""
    from .draft_media import MediaBank

    cache = MediaBank(plan)

    def background(row):
        frame, cut, _ = row
        return _background_at(plan, cut, frame, cache)

    try:
        if pool is None or len(rows) < 2:
            for row in rows:
                yield row, background(row)
            return

        pending = pool.submit(background, rows[0])
        for i, row in enumerate(rows):
            frame = pending.result()
            if i + 1 < len(rows):
                pending = pool.submit(background, rows[i + 1])
            yield row, frame
    finally:
        cache.close()


def _render_guided_sheet(
    plan: Plan, staged_preview: Path, show_lines=None, *, guides=True, placement_map=False, placement_pages=False,
    pool=None,
) -> dict[str, Any]:
    """Check every line. Show either painted lyrics or alternative bounds over the same cut samples."""
    glyph_fn = typesetter(plan)
    drawn: dict[str, dict[str, Any]] = {
        line.id: {"id": line.id, "start_s": line.start_s, "end_s": line.end_s,
                  "first_frame": None, "last_frame": None, "drawn_frames": 0, "cuts": {}}
        for line in plan.lines
    }
    rows = _cut_line_samples(plan, show_lines)
    # Build each orientation once per line while its bitmap is still in the two-entry cache.
    maps: dict[str, dict] = {key: {} for _, _, key in rows if key is not None} if placement_map else {}
    summaries = _summarize_lines(plan, drawn, glyph_fn, maps)
    pages = PlacementPages(plan, staged_preview.parent, rows, glyph_fn, pool) if placement_pages else None
    detail = bool(show_lines and len(rows) <= 8)
    tw, th = _tile_size(plan.size, detail=detail)
    cols = min(2 if detail else 4, len(rows))
    grid_rows = (len(rows) + cols - 1) // cols
    cell = max(228, tw + 8)
    sheet_im = Image.new("RGB", (cols * cell, grid_rows * (th + 34)), (19, 20, 30))
    font = ImageFont.load_default(size=13)
    draw = ImageDraw.Draw(sheet_im)
    line_map = {line.id: (idx, line) for idx, line in enumerate(plan.lines)}
    sampled_items: list[dict[str, Any]] = []
    seen_lines: set[str] = set()
    backgrounds = _sheet_backgrounds(plan, rows, pool)
    for slot, ((frame_idx, cut_idx, line_id), frame) in enumerate(backgrounds):
        cut = plan.cuts[cut_idx]
        placement = None
        overlaps = False
        line_tag = "-"
        line_obj = None
        if line_id is not None:
            seen_lines.add(line_id)
            line_idx, line_obj = line_map[line_id]
            if not placement_map:
                frame = frame.copy()
                paint(frame, frame_idx, line_obj, cut, glyph_fn(line_obj), plan, drawn[line_id])
            loc = drawn[line_id]["cuts"][cut.id]
            placement = loc["placement"]
            overlaps = bool(loc["overlaps_avoid"])
            line_tag = f"{label_id(line_id, 'L', line_idx)}:{placement}"
        active_avoid, fade_avoid = effective_avoid_boxes(plan, cut_idx, line_obj)
        guided = _draw_guides(frame, active_avoid, show_grid=guides, fade_boxes=fade_avoid)
        tile = Image.fromarray(guided).resize((tw, th), Image.Resampling.LANCZOS)
        if placement_map and line_id is not None:
            draw_map(tile, plan.size, maps[line_id]["boxes_px"], placement, maps[line_id].get("pair_boxes_px"))
        x = (slot % cols) * cell + 4
        y = (slot // cols) * (th + 34) + 4
        sheet_im.paste(tile, (x + (cell - tw - 8) // 2, y))
        cut_tag = label_id(cut.id, "C", cut_idx)
        flag = "! " if overlaps else ""
        label = f"{flag}#{slot + 1:02d} {cut_tag} {line_tag} {frame_idx / float(plan.fps):.2f}s f{frame_idx}"
        label = fit_label(label, font, cell - 12)
        draw.text((x + 2, y + th + 6), label, fill=(255, 160, 130) if overlaps else (228, 233, 247), font=font)
        sampled_items.append({
            "tile": slot + 1, "cut": cut.id, "frame": frame_idx,
            "at_s": round(float(frame_idx / plan.fps), 3), "line": line_id, "placement": placement,
        })
        if pages is not None and line_id is not None:
            pages.add(frame, sampled_items[-1], cut_idx, line_map[line_id][0], maps[line_id]["boxes_px"])
    sheet_im.save(staged_preview, quality=92)
    warnings, _, changes = _layout_review(plan, drawn)
    return {
        "sampled_cuts": len({r[1] for r in rows}),
        "cuts": len(plan.cuts),
        "encoded": False,
        "guides": guides,
        **({"placement_map": maps} if placement_map else {}),
        **({"placement_pages": pages.pages} if pages is not None else {}),
        "checked_lines": len(plan.lines),
        "sample_frames": [r[0] for r in rows],
        "sampled_items": sampled_items,
        "unsampled_lines": [ln.id for ln in plan.lines if ln.id not in seen_lines],
        "line_layouts": summaries,
        "warning_count": len(warnings),
        "warnings": warnings[:6],
        "review_point_count": len(changes),
        "review_points": changes[:6],
    }


def _render_comparison(
    candidates: list[tuple[str, Plan]], staged_preview: Path, guides: bool, show_lines=None,
) -> dict[str, Any]:
    """Evaluate 1..6 layout candidates across all lyric lines in a single background pass."""
    base_plan = candidates[0][1]
    rows = _cut_line_samples(base_plan, show_lines)
    cols = len(candidates)
    tw, th = _tile_size(base_plan.size, detail=bool(show_lines and len(rows) <= 8), candidates=cols)
    header_h = 34
    cell = max(228, tw + 8)
    sheet_im = Image.new("RGB", (cols * cell + 4, header_h + len(rows) * (th + 34)), (16, 18, 28))
    draw = ImageDraw.Draw(sheet_im)
    font = ImageFont.load_default(size=13)

    # All candidates share one input, font and canvas. Only the writing direction
    # changes the glyph bitmap. Keep the placement and protection records separate.
    shared = typesetter(base_plan)

    def glyph(line):
        if line.placement in PAIRS:
            return shared(line)
        return shared(replace(line, placement="vertical-right" if line.placement in VERTICAL else None))

    line_index = {line.id: i for i, line in enumerate(base_plan.lines)}
    drawns: list[dict[str, dict[str, Any]]] = []
    for col_i, (label, c_plan) in enumerate(candidates):
        gx = col_i * cell + 8
        head = label if label.isascii() else f"cand-{col_i + 1}"
        header = fit_label(f"[{col_i + 1}] {head} ({c_plan.motion})", font, cell - 12)
        draw.text((gx, 9), header, fill=(130, 236, 212), font=font)
        c_drawn: dict[str, dict[str, Any]] = {
            ln.id: {"id": ln.id, "start_s": ln.start_s, "end_s": ln.end_s,
                    "first_frame": None, "last_frame": None, "drawn_frames": 0, "cuts": {}}
            for ln in c_plan.lines
        }
        drawns.append(c_drawn)

    from .draft_media import MediaBank

    plate_cache = MediaBank(base_plan)
    try:
        for row_i, (frame_idx, cut_idx, line_id) in enumerate(rows):
            bg = _background_at(base_plan, cut_idx, frame_idx, plate_cache)
            y = header_h + row_i * (th + 34) + 2
            for col_i, (_, c_plan) in enumerate(candidates):
                cut = c_plan.cuts[cut_idx]
                frame = bg.copy()
                placement = "-"
                overlaps = False
                l_tag = "-"
                line_obj = None
                if line_id is not None:
                    l_idx = line_index[line_id]
                    line_obj = c_plan.lines[l_idx]
                    paint(frame, frame_idx, line_obj, cut, glyph(line_obj), c_plan, drawns[col_i][line_id])
                    loc = drawns[col_i][line_id]["cuts"][cut.id]
                    placement = loc["placement"]
                    overlaps = bool(loc["overlaps_avoid"])
                    l_tag = label_id(line_id, "L", l_idx)
                active_avoid, fade_avoid = effective_avoid_boxes(c_plan, cut_idx, line_obj)
                vis = _draw_guides(frame, active_avoid, show_grid=guides, fade_boxes=fade_avoid)
                tile = Image.fromarray(vis).resize((tw, th), Image.Resampling.LANCZOS)
                x = col_i * cell + 6
                sheet_im.paste(tile, (x + (cell - tw - 8) // 2, y))
                c_tag = label_id(cut.id, "C", cut_idx)
                flag = "! " if overlaps else ""
                caption = f"{flag}#{row_i + 1:02d} {c_tag} {l_tag}:{placement} {frame_idx / float(c_plan.fps):.2f}s"
                draw.text((x + 2, y + th + 5), fit_label(caption, font, cell - 12),
                          fill=(255, 160, 130) if overlaps else (228, 233, 247), font=font)
    finally:
        plate_cache.close()

    sheet_im.save(staged_preview, quality=92)
    # paint() plans every cut of a sampled line. Still check lines with no tile,
    # in row order so horizontal and vertical candidates can share cached glyphs.
    for index, ln in enumerate(base_plan.lines):
        for (_, c_plan), c_drawn in zip(candidates, drawns):
            if not c_drawn[ln.id]["cuts"]:
                current = c_plan.lines[index]
                c_drawn[ln.id]["cuts"].update(positions(current, glyph(current), c_plan))
    summaries: list[dict[str, Any]] = []
    for (label, c_plan), c_drawn in zip(candidates, drawns):
        warns, moved, changes = _layout_review(c_plan, c_drawn)
        overlaps_cnt = sum(1 for row in c_drawn.values() for loc in row["cuts"].values() if loc["overlaps_avoid"])
        within_cnt = sum(1 for c in changes if c["kind"] == "within_line")
        between_cnt = sum(1 for c in changes if c["kind"] == "between_lines")
        line_map_out: dict[str, Any] = {}
        for ln in c_plan.lines:
            p_list = list(dict.fromkeys(loc["placement"] for loc in c_drawn[ln.id]["cuts"].values()))
            line_map_out[ln.id] = p_list[0] if len(p_list) == 1 else {
                cid: loc["placement"] for cid, loc in c_drawn[ln.id]["cuts"].items()
            }
        summaries.append({
            "candidate": label,
            "lyric_motion": c_plan.motion,
            "warning_count": len(warns),
            "avoid_overlap_count": overlaps_cnt,
            "repositioned_lines": moved,
            "within_line_count": within_cnt,
            "between_lines_count": between_cnt,
            "review_point_count": len(changes),
            "line_placements": line_map_out,
            "warnings": warns[:6],
            "review_points": changes[:6],
        })
    seen_lines = {r[2] for r in rows}
    return {
        "sampled_cuts": len({r[1] for r in rows}),
        "sampled_segments": len(rows),
        "unsampled_lines": [ln.id for ln in base_plan.lines if ln.id not in seen_lines],
        "sampled_items": [
            {"tile": slot, "cut": base_plan.cuts[cut_i].id, "frame": index, "line": key}
            for slot, (index, cut_i, key) in enumerate(rows, start=1)
        ],
        "sample_frames": [r[0] for r in rows],
        "cuts": len(base_plan.cuts),
        "encoded": False,
        "compared": True,
        "guides": bool(guides),
        "checked_lines": len(base_plan.lines),
        "warning_count": summaries[0]["warning_count"],
        "review_point_count": summaries[0]["review_point_count"],
        "candidates": summaries,
    }


def render(
    material, out, *, font=None, layout=None, crf=17, audio_bitrate="192k", sheet_only=False, force=False,
    motion="flow", compare_layouts=None, guides=False, review=False, place_lines=None, show_lines=None,
    encode_preset="medium", placement_map=False, placement_pages=False, show_cues=False, motion_sheet=False,
    cut_sheet=False, auto_place=False, min_contrast=None, caption_rescue=None,
):
    """Stage and verify privately, then replace only the named outputs under a project lock."""
    started = time.monotonic()
    require(type(crf) is int and 0 <= crf <= 51, "--crf は 0〜51 の整数にしてください")
    require(encode_preset in encode.VIDEO_PRESETS,
            f"--encode-preset は {', '.join(encode.VIDEO_PRESETS)} から指定してください")
    require(audio_bitrate in encode.AUDIO_BITRATES,
            f"--audio-bitrate は {', '.join(encode.AUDIO_BITRATES)} から指定してください")
    require(not motion_sheet or (sheet_only and not (review or placement_map or placement_pages or guides)
                                 and compare_layouts is None),
            "--motion-sheet は --sheet-only と一緒に使い、配置図・候補比較・目盛り・--review とは別に指定してください")
    require(compare_layouts is None or sheet_only, "--compare-layouts は --sheet-only と一緒に指定してください")
    require(show_lines is None or sheet_only, "--show-lines は --sheet-only と一緒に指定してください")
    require(not show_cues or sheet_only, "--show-cues は --sheet-only と一緒に指定してください")
    require(not guides or sheet_only, "--guides は --sheet-only と一緒に指定してください")
    require(not placement_pages or (sheet_only and compare_layouts is None),
            "--placement-pages は --sheet-only と一緒に使い、--compare-layouts とは別に指定してください")
    placement_map = placement_map or placement_pages
    require(not placement_map or (sheet_only and compare_layouts is None),
            "--placement-map は --sheet-only と一緒に使い、--compare-layouts とは別に指定してください")
    out = Path(out).resolve()
    require(not cut_sheet or review, "--cut-sheet は動画の書き出し時に --review と一緒に指定してください")
    require(not (review and sheet_only), "--review は動画を書き出す際に指定してください")
    names = (PREVIEW,) if sheet_only else OUTPUTS
    if review:
        names = (*names, LYRIC_SHEET)
    if cut_sheet:
        names = (*names, CUT_SHEET)
    require(min_contrast is None or auto_place, "--min-contrast には --auto-place が必要です")
    require(caption_rescue is None or auto_place, "--caption-rescue には --auto-place が必要です")
    if auto_place:
        from . import draft_placement
        require(compare_layouts is None, "--auto-place と --compare-layouts は別に指定してください")
        names = (*names, draft_placement.LAYOUT, draft_placement.REPORT)

    if compare_layouts is not None:
        require(not place_lines, "--place-lines は候補比較の後に使ってください")
        candidates = prepare_candidates(material, compare_layouts, font=font, layout=layout, motion=motion)
        base_plan = candidates[0][1]
        all_inputs = {p: digest for _, cp in candidates for p, digest in cp.inputs.items()}
        _targets(base_plan, out, names, force, all_inputs)
        font_review = review_font(base_plan.font, base_plan.lines)
        candidates = [(label, replace(p, font_review=font_review)) for label, p in candidates]
        base_plan = candidates[0][1]
        with project_lock(out), tempfile.TemporaryDirectory(prefix=".draft-", dir=out) as directory:
            staged = Path(directory)
            result = {"sheet": str(out / PREVIEW), **_render_comparison(candidates, staged / PREVIEW, guides, show_lines)}
            result["font_review"] = base_plan.font_review
            if show_lines:
                result["show_lines"] = list(dict.fromkeys(show_lines))
            if show_cues:
                result["cue_list"] = cue_list(base_plan, show_lines)
            verify_inputs(all_inputs)
            _targets(base_plan, out, names, force, all_inputs)
            _publish(staged, out, names)
            return result

    plan = prepare(material, font=font, layout=layout, motion=motion, place_lines=place_lines)
    if placement_pages:
        names = (*names, *page_names(_cut_line_samples(plan, show_lines)))
    _targets(plan, out, names, force)
    plan = replace(plan, font_review=review_font(plan.font, plan.lines))
    with project_lock(out), tempfile.TemporaryDirectory(prefix=".draft-", dir=out) as directory:
        staged = Path(directory)
        placement = None
        if auto_place:
            plan, placement = draft_placement.apply(plan, staged, layout=layout,
                                                   threshold=4.5 if min_contrast is None else min_contrast,
                                                   rescue=caption_rescue)
        if sheet_only and (guides or placement_map):
            with _placement_pool(plan, placement_pages) as pool:
                preview = _render_guided_sheet(
                    plan, staged / PREVIEW, show_lines, guides=guides, placement_map=placement_map,
                    placement_pages=placement_pages, pool=pool,
                )
            result = {"sheet": str(out / PREVIEW), **preview}
        elif sheet_only:
            sheet = MotionSheet(plan, show_lines) if motion_sheet else _Sheet(plan, show_lines)
            drawn: dict[str, dict[str, Any]] = {
                line.id: {"id": line.id, "start_s": line.start_s, "end_s": line.end_s,
                          "first_frame": None, "last_frame": None, "drawn_frames": 0, "cuts": {}}
                for line in plan.lines
            }
            glyph_fn = typesetter(plan)
            for _ in _frame_stream(plan, sheet, drawn, True, glyph_fn):
                pass
            verify_inputs(plan.inputs)
            if isinstance(sheet, MotionSheet):
                sheet.image.save(staged / PREVIEW, quality=93, subsampling=0)
            else:
                sheet.image.save(staged / PREVIEW, quality=92)
            warnings, _, changes = _layout_review(plan, drawn)
            sampled_items, unsampled_lines = _sampled_metadata(plan, sheet.samples, drawn)
            sampled_cuts = len({cut_i for _, cut_i in sheet.samples.values()})
            result = {"sheet": str(out / PREVIEW), "sampled_cuts": sampled_cuts, "cuts": len(plan.cuts),
                      "encoded": False, "checked_lines": len(plan.lines),
                      "sample_frames": sorted(sheet.samples), "sampled_items": sampled_items,
                      "unsampled_lines": unsampled_lines, "line_layouts": _summarize_lines(plan, drawn, glyph_fn),
                      "warning_count": len(warnings), "warnings": warnings[:6],
                      "review_point_count": len(changes), "review_points": changes[:6]}
            if isinstance(sheet, MotionSheet):
                result["motion_samples"] = sheet.grid.samples
        else:
            sheet = _Sheet(plan)
            drawn = {
                line.id: {"id": line.id, "start_s": line.start_s, "end_s": line.end_s,
                          "first_frame": None, "last_frame": None, "drawn_frames": 0, "cuts": {}}
                for line in plan.lines
            }
            frames = _frame_stream(plan, None if review else sheet, drawn, False)
            result = _encode(staged, out, plan, crf, audio_bitrate, frames, drawn, sheet, started,
                             review, encode_preset, cut_sheet)
        if placement:
            result["auto_placement"] = placement
            if placement.get("estimated_cuts"):
                note = "自動推定の保護枠を使いました。人の確認前の推定です。"
                warnings = result.get("warnings")
                if isinstance(warnings, list):
                    result["warnings"] = [*warnings, note]
                    count = result.get("warning_count", 0)
                    result["warning_count"] = (count if isinstance(count, int) else 0) + 1
            if not sheet_only:
                atomic_json(staged / EVIDENCE, result)
        verify_inputs(plan.inputs)
        if sheet_only:
            if show_lines:
                result["show_lines"] = list(dict.fromkeys(show_lines))
            if show_cues:
                result["cue_list"] = cue_list(plan, show_lines)
            result["font_review"] = plan.font_review
            result["size"] = list(plan.size)
            result["fps"] = float(plan.fps)
            result["frames"] = plan.frames
            result["xfades"] = sum(cut.fade > 0 for cut in plan.cuts)
            result["moves"] = sorted({cut.move for cut in plan.cuts})
            result["lyric_motion"] = plan.motion
        _targets(plan, out, names, force)
        _publish(staged, out, names)
        return result
