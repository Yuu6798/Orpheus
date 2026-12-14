"""Single-pass lyric draft with a cheap, non-encoding layout preview."""
import hashlib
import os
import shutil
import tempfile
import time
from bisect import bisect_left
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .. import encode
from ..io import PipelineError, atomic_json, sha256
from ..runner import project_lock
from ..validate import require
from .draft_captions import paint, positions, typesetter
from .draft_input import fingerprint, prepare
from .probe import check_video

VIDEO = "draft.mp4"
REPORT = "report.json"
EVIDENCE = "draft.evidence.json"
SHEET = "draft.jpg"
PREVIEW = "layout.jpg"
OUTPUTS = (VIDEO, SHEET, REPORT, EVIDENCE)


def _plate(cut, expected):
    try:
        content = cut.image.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise PipelineError(f"{cut.id}: 描画中に入力画像が変わりました: {cut.image}")
        with Image.open(BytesIO(content)) as image:
            image = ImageOps.exif_transpose(image)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                plate = Image.new("RGB", rgba.size, "black")
                plate.paste(rgba, mask=rgba.getchannel("A"))
                return np.array(plate)
            return np.array(image.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise PipelineError(f"{cut.id}: 画像を開けません {cut.image}: {error}") from error


def _camera(plate, size, move, progress):
    width, height = size
    source_h, source_w = plate.shape[:2]
    center_x, center_y = (source_w - 1) / 2, (source_h - 1) / 2
    scale = max(width / source_w, height / source_h)
    if move in ("push_in", "pull_out"):
        scale *= 1 + 0.07 * (progress if move == "push_in" else 1 - progress)
    elif move in ("pan_left", "pan_right"):
        scale = max(scale, width / (source_w * 0.95))
        center_x += source_w * 0.05 * (progress - 0.5) * (1 if move == "pan_right" else -1)
    elif move in ("pan_up", "pan_down"):
        scale = max(scale, height / (source_h * 0.95))
        center_y += source_h * 0.05 * (progress - 0.5) * (1 if move == "pan_down" else -1)
    matrix = np.array(((scale, 0.0, (width - 1) / 2 - scale * center_x),
                       (0.0, scale, (height - 1) / 2 - scale * center_y)))
    return cv2.warpAffine(plate, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _sample(cut, lines):
    """Prefer the longest visible lyric span after the transition."""
    start = cut.start + cut.fade
    a, b = max(((max(start, line.start), min(cut.end, line.end)) for line in lines),
               key=lambda span: span[1] - span[0])
    if a >= b:
        a, b = start, cut.end
    return (a + b - 1) // 2


class _Sheet:
    """Up to 36 review frames. Never keep all full-resolution frames in memory."""
    def __init__(self, plan):
        count = min(36, len(plan.cuts))
        chosen = np.linspace(0, len(plan.cuts) - 1, count, dtype=int)
        self.samples = {_sample(plan.cuts[i], plan.lines): (slot, int(i)) for slot, i in enumerate(chosen)}
        width, height = plan.size
        ratio = min(352 / width, 300 / height)
        self.width, self.height = round(width * ratio), round(height * ratio)
        self.cols = min(4, count)
        self.image = Image.new("RGB", (self.cols * (self.width + 8), ((count + self.cols - 1) // self.cols)
                                      * (self.height + 32)), (19, 20, 30))
        self.font = ImageFont.load_default(size=14)

    def add(self, index, frame, fps):
        slot, number = self.samples[index]
        x = (slot % self.cols) * (self.width + 8) + 4
        y = (slot // self.cols) * (self.height + 32) + 4
        tile = Image.fromarray(frame).resize((self.width, self.height), Image.Resampling.LANCZOS)
        self.image.paste(tile, (x, y))
        label = f"#{number + 1:02d}    {index / float(fps):.2f} s    /    f{index}"
        ImageDraw.Draw(self.image).text((x + 2, y + self.height + 5), label, fill=(228, 233, 247), font=self.font)


def _frame_stream(plan, sheet, drawn, preview):
    glyph = typesetter(plan)
    previous = None
    active = 0
    samples = sorted(sheet.samples)
    for cut in plan.cuts:
        indices = (samples[bisect_left(samples, cut.start):bisect_left(samples, cut.end)]
                   if preview else range(cut.start, cut.end))
        if not indices:
            continue
        plate = _plate(cut, plan.inputs[cut.image])
        hold = _camera(plate, plan.size, cut.move, 0) if cut.move == "hold" else None
        for index in indices:
            local = index - cut.start
            progress = local / max(1, cut.end - cut.start - 1)
            frame = hold if hold is not None else _camera(plate, plan.size, cut.move, progress)
            if local < cut.fade:
                if previous is None:
                    raise PipelineError(f"{cut.id} の xfade に使う前のカットがありません")
                alpha = local / cut.fade
                frame = cv2.addWeighted(previous, 1 - alpha, frame, alpha, 0)
            # Never blend a subtitle from the old cut into the next background.
            if index == cut.end - 1:
                previous = frame
            while active < len(plan.lines) and plan.lines[active].end <= index:
                active += 1
            if active < len(plan.lines) and plan.lines[active].start <= index:
                line = plan.lines[active]
                if frame is hold or frame is previous:
                    frame = frame.copy()
                paint(frame, index, line, cut, glyph(line), plan, drawn[line.id])
            if index in sheet.samples:
                sheet.add(index, frame, plan.fps)
            yield frame
    if preview:
        # A short line or a skipped cut can be absent from every thumbnail.
        for line in plan.lines:
            if not drawn[line.id]["cuts"]:
                drawn[line.id]["cuts"].update(positions(line, glyph(line), plan))


def _targets(plan, out, names, force):
    require(not out.is_relative_to(plan.material), "出力先は素材フォルダーの外に指定してください")
    for name in (*names, ".lock"):
        p = out / name
        require(not p.is_symlink(), f"リンクを出力先には使えません: {p}")
        require(p not in plan.inputs, f"出力先が入力と重なります: {p}")
        if p.exists():
            require(p.is_file() and p.stat().st_nlink == 1, f"通常ファイルを指定してください: {p}")
            require(force or name == ".lock", f"出力が既にあります: {p}。別の出力先か --force を指定してください")


def _publish(staged, out, names=OUTPUTS):
    backup = staged / "previous"
    backup.mkdir()
    for name in names:
        if (out / name).exists():
            shutil.copy2(out / name, backup / name)
    published = []
    try:
        for name in names:
            os.replace(staged / name, out / name)
            published.append(name)
    except OSError:
        for name in reversed(published):
            if (backup / name).exists():
                os.replace(backup / name, out / name)
            else:
                (out / name).unlink()
        raise


def _verify(video, plan, drawn):
    check = check_video(video, width=plan.size[0], height=plan.size[1], fps=float(plan.fps), frames=plan.frames,
                        audio=True, audio_s=plan.samples / plan.rate, bt709=True)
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
                # Across lines only a change of vertical anchor is reported.
                if (same and origin != placement) or origin.startswith("top") != placement.startswith("top"):
                    frame = max(line.start, starts[cut_id])
                    changes.append({"kind": "within_line" if same else "between_lines",
                                    "frame": frame, "at_s": round(float(frame / plan.fps), 6),
                                    "blank_frames": 0 if same else line.start - before.end,
                                    "previous_line": before.id, "line": line.id, "from": origin, "to": placement})
            previous = line, placement
    return warnings, moved, changes


def _encode(staged, out, plan, crf, frames, drawn, sheet, started):
    audio = {"path": plan.audio, "start": 0.0, "duration": plan.samples / plan.rate, "fade_in": 0, "fade_out": 0}
    render_log = encode.write_video(staged / VIDEO, frames, plan.size, float(plan.fps), crf, plan.frames, audio)
    verify_started = time.monotonic()
    check = _verify(staged / VIDEO, plan, drawn)
    verify_seconds = round(time.monotonic() - verify_started, 3)
    sheet.image.save(staged / SHEET, quality=92)
    warnings, moved, changes = _layout_review(plan, drawn)
    report = {"tools": ["Orpheus mv fx draft", "OpenCV", "Pillow", "FFmpeg"],
              "skipped": ["歌唱との同期、字形の正しさ、読みやすさ、顔との重なりの目視・試聴確認"],
              "notes": [f"映像 {plan.frames} コマと音声が復号でき、{len(plan.lines)} 行の字幕を指定区間に描きました。",
                        "カットは最も近いコマ、歌詞は開始以上・終了未満のコマです。",
                        "字幕と背景を合成して音付きで一度に書き出しました。下書きの採否は未決です。", *warnings]}
    atomic_json(staged / REPORT, report)
    evidence = {
        "schema_version": "orpheus-fx-draft/0.1", "video": str(out / VIDEO), "report": str(out / REPORT),
        "evidence": str(out / EVIDENCE), "sheet": str(out / SHEET), "sample_frames": sorted(sheet.samples),
        "video_sha256": sha256(staged / VIDEO), "report_sha256": sha256(staged / REPORT), "sheet_sha256": sha256(staged / SHEET),
        "technical_pass": True, "human_review": "pending", "warnings": warnings,
        "lyric_motion": plan.motion, "repositioned_lines": moved, "review_points": changes,
        "frames": plan.frames, "fps": float(plan.fps), "size": list(plan.size), "crf": crf,
        "seconds": round(time.monotonic() - started, 3), "timing_scope": "through staged video verification and review sheet",
        "encode_seconds": render_log["seconds"], "verify_seconds": verify_seconds, "verification": check,
        "inputs": {str(p): digest for p, digest in plan.inputs.items()}, "audio_source_samples": plan.samples,
        "audio_source_rate": plan.rate, "audio_source_channels": plan.channels, "lyrics": list(drawn.values()),
        "lyrics_evidence": "Pre-encode frames and glyph bounds. No OCR, face detection or audio alignment assessment.",
        "cuts": [{"id": c.id, "image": c.image.relative_to(plan.material).as_posix(), "start_frame": c.start,
                  "end_frame_exclusive": c.end, "move": c.move, "xfade_frames": c.fade} for c in plan.cuts],
    }
    atomic_json(staged / EVIDENCE, evidence)
    return evidence


def render(material, out, *, font=None, layout=None, crf=17, sheet_only=False, force=False, motion="flow"):
    """Stage and verify privately, then replace only the named outputs under a project lock."""
    started = time.monotonic()
    require(type(crf) is int and 0 <= crf <= 51, "--crf は 0〜51 の整数にしてください")
    plan = prepare(material, font=font, layout=layout, motion=motion)
    out = Path(out).resolve()
    names = (PREVIEW,) if sheet_only else OUTPUTS
    _targets(plan, out, names, force)
    with project_lock(out), tempfile.TemporaryDirectory(prefix=".draft-", dir=out) as directory:
        staged = Path(directory)
        sheet = _Sheet(plan)
        drawn = {line.id: {"id": line.id, "start_s": line.start_s, "end_s": line.end_s,
                           "first_frame": None, "last_frame": None, "drawn_frames": 0, "cuts": {}}
                 for line in plan.lines}
        frames = _frame_stream(plan, sheet, drawn, sheet_only)
        if sheet_only:
            for _ in frames:
                pass
            sheet.image.save(staged / PREVIEW, quality=92)
            warnings, _, changes = _layout_review(plan, drawn)
            result = {"sheet": str(out / PREVIEW), "sampled_cuts": len(sheet.samples), "cuts": len(plan.cuts),
                      "encoded": False, "checked_lines": len(plan.lines),
                      "warning_count": len(warnings), "warnings": warnings[:6],
                      "review_point_count": len(changes), "review_points": changes[:6]}
        else:
            result = _encode(staged, out, plan, crf, frames, drawn, sheet, started)
        for path, digest in plan.inputs.items():
            require(fingerprint(path) == digest, f"描画中に入力が変わりました: {path}")
        _targets(plan, out, names, force)
        _publish(staged, out, names)
        return result
