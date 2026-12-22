"""Read a cut list and confirmed captions. Calculate all frame spans before encoding."""
import math
import os
import wave
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import islice
from pathlib import Path

from PIL import Image, ImageFont, ImageOps

from ..caption_layout import glyph_audit, require_glyphs
from ..io import PipelineError, read_json_file, safe_path, sha256
from ..validate import require
from . import draft_typeset
from .coordinates import project_edge
from .draft_typeset import Typeset

ZOOM_DELTA = 0.07
PAN_TRAVEL = 0.05
MOVES = ("hold", "push_in", "pull_out", "pan_left", "pan_right", "pan_up", "pan_down")
POSITIONS = ("bottom", "top", "bottom-left", "bottom-right", "top-left", "top-right")
VERTICAL = ("vertical-right", "vertical-left")
PAIR_RIGHT = ("top-pair", "bottom-pair")
PAIR_LEFT = ("top-pair-left", "bottom-pair-left")
PAIRS = PAIR_RIGHT + PAIR_LEFT
THIRDS = ("third", "third-panel")
CAPTION_STYLES = ("portrait", "panel", "portrait-panel", *THIRDS)


@dataclass(frozen=True)
class Cut:
    id: str
    image: Path
    start: int
    end: int
    move: str
    fade: int
    placement: str | None
    avoid: tuple[tuple[float, float, float, float], ...]
    source_avoid: tuple[tuple[float, float, float, float], ...] = ()
    source_size: tuple[int, int] = (0, 0)
    focus: str = field(default="", repr=False, compare=False)
    # Keep the validated source values. A rounded frame does not identify a unique time.
    source_seconds: tuple[float, float] | None = field(default=None, repr=False, compare=False)
    freeze_frame: bool = False
    kind: str = "image"
    source_frames: int = 1
    source_fps: float | None = None
    matrix: str | None = None
    estimated_boxes: tuple[tuple[float, float, float, float], ...] = ()

    @property
    def source_avoid_origin(self) -> str:
        if not self.estimated_boxes:
            return "input" if self.source_avoid else "none"
        return "mixed" if set(self.source_avoid) - set(self.estimated_boxes) else "automatic_estimate"

    def estimate_record(self) -> dict:
        return {"kind": "automatic_estimate", "confirmed": False, "boxes": [list(b) for b in self.estimated_boxes]}


def camera_matrix(
    source_size: tuple[int, int], size: tuple[int, int], move: str, progress: float,
) -> tuple[float, float, float]:
    """Return (scale, tx, ty) mapping post-EXIF source pixel (sx, sy) to output pixel (scale*sx+tx, scale*sy+ty)."""
    width, height = size
    source_w, source_h = source_size
    center_x, center_y = (source_w - 1) / 2, (source_h - 1) / 2
    scale = max(width / source_w, height / source_h)
    if move in ("push_in", "pull_out"):
        scale *= 1 + ZOOM_DELTA * (progress if move == "push_in" else 1 - progress)
    elif move in ("pan_left", "pan_right"):
        scale = max(scale, width / (source_w * (1 - PAN_TRAVEL)))
        center_x += source_w * PAN_TRAVEL * (progress - 0.5) * (1 if move == "pan_right" else -1)
    elif move in ("pan_up", "pan_down"):
        scale = max(scale, height / (source_h * (1 - PAN_TRAVEL)))
        center_y += source_h * PAN_TRAVEL * (progress - 0.5) * (1 if move == "pan_down" else -1)
    return scale, (width - 1) / 2 - scale * center_x, (height - 1) / 2 - scale * center_y


def project_source_boxes(
    boxes: Sequence[tuple[float, float, float, float]],
    source_size: tuple[int, int],
    size: tuple[int, int],
    move: str,
    progress_start: float,
    progress_end: float,
) -> tuple[tuple[float, float, float, float], ...]:
    """Project source-image 0..1 boxes through camera crop and motion over [progress_start, progress_end]."""
    if not boxes or source_size[0] <= 0 or source_size[1] <= 0:
        return ()
    width, height = size
    source_w, source_h = source_size
    s0, tx0, ty0 = camera_matrix(source_size, size, move, progress_start)
    s1, tx1, ty1 = camera_matrix(source_size, size, move, progress_end)

    def x(u):
        return project_edge(u, source_w, width, s0, tx0), project_edge(u, source_w, width, s1, tx1)

    def y(v):
        return project_edge(v, source_h, height, s0, ty0), project_edge(v, source_h, height, s1, ty1)

    projected: list[tuple[float, float, float, float]] = []
    for sl, st, sr, sb in boxes:
        ox0, oy0 = min(x(sl)), min(y(st))
        ox1, oy1 = max(x(sr)), max(y(sb))
        left, top = max(0.0, min(1.0, ox0)), max(0.0, min(1.0, oy0))
        right, bottom = max(0.0, min(1.0, ox1)), max(0.0, min(1.0, oy1))
        if left < right and top < bottom:
            projected.append((round(left, 6), round(top, 6), round(right, 6), round(bottom, 6)))
    return tuple(dict.fromkeys(projected))


@dataclass(frozen=True)
class Line:
    id: str
    text: str
    start_s: float
    end_s: float
    start: int
    end: int
    chorus: bool
    placement: str | None = None
    style: str | None = None
    section: str | None = None
    typeset: Typeset | None = None


@dataclass(frozen=True)
class Plan:
    material: Path
    audio: Path
    font: Path
    size: tuple[int, int]
    fps: Fraction
    frames: int
    samples: int
    rate: int
    channels: int
    cuts: list[Cut]
    lines: list[Line]
    inputs: dict[Path, str]
    motion: str = "flow"
    cue_notes: tuple[tuple[str, str], ...] = field(default=(), repr=False, compare=False)
    font_review: dict | None = field(default=None, repr=False, compare=False)


def requested_line_ids(plan: Plan, show_lines) -> set[str]:
    wanted = set(show_lines)
    require(bool(wanted), "--show-lines には歌詞行 ID を指定してください")
    missing = wanted.difference(line.id for line in plan.lines)
    require(not missing, "--show-lines に未知の歌詞行があります: " + ", ".join(sorted(missing)))
    return wanted


def _cue_notes(source, data):
    notes = data.get("notes", [])
    if isinstance(notes, str):
        notes = [notes]
    if not isinstance(notes, list):
        return ((source, "（文字列以外は省略）"),)
    rows = [(source, text) for text in notes[:4] if isinstance(text, str)]
    if len(rows) < len(notes):
        rows.append((source, f"（ほか{len(notes) - len(rows)}件省略）"))
    return tuple(rows)


def _json(path):
    value = read_json_file(path, f"入力がありません: {path}", f"JSON を読めません: {path}")
    require(isinstance(value, dict), f"{path.name} は JSON オブジェクトで指定してください")
    return value


def _seconds(value, field):
    require(type(value) in (int, float) and value >= 0 and (type(value) is int or math.isfinite(value)),
            f"{field} は 0 以上の有限の数値で指定してください")
    return Fraction(str(value))


def check_placement(auto, threshold, rescue, panel_section, panel_gap_s):
    require(threshold is None or auto, "--min-contrast には --auto-place が必要です")
    require(rescue is None or auto, "--caption-rescue には --auto-place が必要です")
    require(rescue in (None, "fit", "panel", "fit-panel"), "--caption-rescue の指定を確認してください")
    if panel_section or panel_gap_s is not None:
        require(rescue in ("panel", "fit-panel"),
                "暗帯の統一には --auto-place と --caption-rescue panel または fit-panel が必要です")
    if panel_gap_s is not None:
        require(not panel_section, "--panel-section と --panel-gap-s は別々に指定してください")
        _seconds(panel_gap_s, "--panel-gap-s")


def _rows(data, field):
    rows = data.get(field)
    require(isinstance(rows, list) and rows, f"{field} は 1 件以上の配列で指定してください")
    seen = set()
    for index, row in enumerate(rows):
        key = row.get("id") if isinstance(row, dict) else None
        require(isinstance(key, str) and key.strip() and key not in seen,
                f"{field}[{index}].id は空でない一意の文字列にしてください")
        seen.add(key)
        yield key, row


def _audio(path):
    try:
        with wave.open(str(path)) as stream:
            samples, rate, channels = stream.getnframes(), stream.getframerate(), stream.getnchannels()
            require(samples > 0 and rate > 0 and channels > 0, "audio.wav に有効な PCM 音声がありません")
            stream.setpos(samples - 1)
            require(len(stream.readframes(1)) == stream.getsampwidth() * channels, f"WAV が途中で切れています: {path}")
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        raise PipelineError(f"PCM WAV を読み込めません: {path} ({exc})") from exc
    return samples, rate, channels


def _layout(path):
    if path is None:
        return {}, {}, {}, {}, {}, {}
    data = _json(path)
    allowed = {"placements", "line_placements", "avoid", "source_avoid", "line_styles"}
    require(set(data) & allowed and set(data) <= allowed | {"estimated_source_avoid"}
            and all(isinstance(group, dict) for group in data.values()),
            "--layout には placements、line_placements、avoid、source_avoid、line_styles のいずれかを持つ JSON を指定してください")
    for group, choices in (("placements", POSITIONS), ("line_placements", POSITIONS + VERTICAL + PAIRS)):
        for key, position in data.get(group, {}).items():
            require(position in choices, f"{key} の字幕位置を確認してください: {', '.join(choices)}")
    styles = data.get("line_styles", {})
    for key, position in data.get("line_placements", {}).items():
        if position in PAIRS:
            require(styles.get(key) in ("portrait", "portrait-panel"),
                    f"{key} の左右分割は portrait または portrait-panel で指定してください")
    for key, style in styles.items():
        require(key in data.get("line_placements", {}) and style in CAPTION_STYLES,
                f"{key} の line_styles には行ごとの位置指定と {' / '.join(CAPTION_STYLES)} のいずれかが必要です")
    # Only the coordinates still present in this layout retain their estimated origin.
    source = data.get("source_avoid", {})
    estimates = {}
    for key, record in data.get("estimated_source_avoid", {}).items():
        require(isinstance(record, dict) and record.get("kind") == "automatic_estimate"
                and record.get("confirmed") is False, f"{key}.estimated_source_avoid は未確認の自動推定枠に限ります")
        current = set(_boxes(source.get(key, []), key, "source_avoid"))
        matching = [b for b in _boxes(record.get("boxes"), key, "estimated_source_avoid") if b in current]
        if matching:
            estimates[key] = matching
    return (
        data.get("placements", {}),
        data.get("line_placements", {}),
        data.get("avoid", {}),
        source,
        styles,
        estimates,
    )


def _boxes(boxes, key, field="avoid"):
    require(isinstance(boxes, list), f"{key}.{field} は矩形の配列にしてください")
    for box in boxes:
        require(isinstance(box, list) and len(box) == 4
                and all(type(v) in (int, float) and math.isfinite(v) for v in box)
                and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1,
                f"{key}.{field} は [左, 上, 右, 下] を 0〜1 の比率で指定してください")
        yield (float(box[0]), float(box[1]), float(box[2]), float(box[3]))


def draft_plate(image):
    """Match the lyric preview's post-EXIF coordinates and black matte."""
    # Pillow copies even when EXIF or convert("RGB") would do nothing.
    # Only read this plate during the lifetime of the open source.
    image.load()
    if image.getexif().get(0x0112, 1) != 1:
        image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        plate = Image.new("RGB", rgba.size, "black")
        plate.paste(rgba, mask=rgba.getchannel("A"))
        return plate
    return image if image.mode == "RGB" else image.convert("RGB")


def _image_size(path: Path, key: str, *, oriented=True) -> tuple[int, int]:
    from .draft_media import media_size

    return media_size(path, key, oriented=oriented)


def _cuts(data, material, fps, frames, placements, extra_boxes, extra_source_boxes=None, estimates=None):
    extra_source = extra_source_boxes or {}
    cuts = []
    rows = list(_rows(data, "cuts"))
    unknown = (set(placements) | set(extra_boxes) | set(extra_source)) - {key for key, _ in rows}
    require(not unknown, f"配置に未知のカットがあります: {', '.join(sorted(unknown))}")
    starts = [_seconds(row.get("start_s"), f"{key}.start_s") for key, row in rows]
    require(starts[0] == 0, "最初のカットは 0 秒から始めてください")
    boundaries = [round(s * fps) for s in starts] + [frames]
    size_cache: dict[Path, tuple[int, int]] = {}
    video_cache: dict[Path, dict] = {}
    from .draft_media import describe_video, is_video

    for (key, row), start, end in zip(rows, boundaries, boundaries[1:]):
        require(start < end, f"{key}.start_s は音声の範囲内で、1 コマ以上の間隔を空けてください")
        move, transition = row.get("move", "hold"), row.get("in", "cut")
        require(move in MOVES, f"{key}.move を確認してください: {', '.join(MOVES)}")
        require(transition in ("cut", "xfade"), f"{key}.in は cut または xfade にしてください")
        length = _seconds(row.get("in_dur_s", 0), f"{key}.in_dur_s")
        fade = round(length * fps)
        if transition == "cut":
            require(not length, f"{key} の cut では in_dur_s は 0 にしてください")
        else:
            require(cuts and 1 <= fade < end - start,
                    f"{key} の xfade は 2 カット目以降で 1 コマ以上、カットの長さ未満にしてください")
        require(move == "hold" or end - start >= 2, f"{key} の動きには 2 コマ以上必要です")
        image = safe_path(material, row.get("image"))
        require(image.is_file(), f"{key} の背景がありません: {image}")
        placement = placements.get(key, row.get("placement"))
        require(placement is None or placement in POSITIONS,
                f"{key} の字幕位置を確認してください: {', '.join(POSITIONS)}")
        boxes = tuple(_boxes(row.get("avoid", []), key, "avoid"))
        if key in extra_boxes:
            # A sidecar can only add protection. Overlapping input sources may repeat a rectangle.
            boxes = tuple(dict.fromkeys((*boxes, *_boxes(extra_boxes[key], key, "avoid"))))
        src_boxes = tuple(_boxes(row.get("source_avoid", []), key, "source_avoid"))
        if key in extra_source:
            src_boxes = tuple(dict.fromkeys((*src_boxes, *_boxes(extra_source[key], key, "source_avoid"))))
        kind = "video" if is_video(image) else "image"
        source_frames, source_fps, matrix = 1, None, None
        if kind == "video":
            if image not in video_cache:
                video_cache[image] = describe_video(image, key, fps=fps)
            info = video_cache[image]
            src_size = info["size"]
            source_frames, source_fps, matrix = info["frames"], info["fps"], info["matrix"]
            size_cache[image] = src_size
        else:
            if image not in size_cache:
                size_cache[image] = _image_size(image, key)
            src_size = size_cache[image]
        freeze = row.get("freeze_frame", False)
        require(type(freeze) is bool and (not freeze or (move == "hold" and not fade)),
                f"{key}: freeze_frame には hold と cut が必要です")
        focus = row.get("focus")
        estimated = tuple(dict.fromkeys((estimates or {}).get(key, ())))
        cuts.append(Cut(key, image, start, end, move, fade, placement, boxes, src_boxes, src_size,
                        focus=focus if isinstance(focus, str) else "", freeze_frame=freeze,
                        source_seconds=(row["start_s"], row.get("in_dur_s", 0)),
                        kind=kind, source_frames=source_frames, source_fps=source_fps, matrix=matrix,
                        estimated_boxes=estimated))
    return cuts


def _lines(data, fps, frames, duration, placements, styles=None):
    lines = []
    for key, row in _rows(data, "lines"):
        text = row.get("text")
        require(isinstance(text, str) and text.strip() and len(text) <= 180,
                f"{key}.text は空でない 180 文字以内の歌詞にしてください")
        text, typeset = draft_typeset.read(text, key, data.get("typeset"), row.get("typeset"))
        start_s = _seconds(row.get("start_s"), f"{key}.start_s")
        end_s = _seconds(row.get("end_s"), f"{key}.end_s")
        require(start_s < end_s <= duration + Fraction(1, 1_000_000),
                f"{key} は音声の範囲内で開始より後に終了してください")
        # t = frame / fps. Keep the exact half-open interval even at fractional frame rates.
        start = math.ceil(start_s * fps)
        end = min(math.ceil(end_s * fps), frames)
        require(start < end, f"{key} の区間内に表示できるコマがありません")
        section = row.get("section")
        lines.append(Line(key, text, float(start_s), float(end_s), start, end,
                          section == "chorus", placements.get(key), (styles or {}).get(key),
                          (section.strip() or None) if isinstance(section, str) else None, typeset))
    unknown = set(placements) - {line.id for line in lines}
    require(not unknown, f"配置に未知の歌詞行があります: {', '.join(sorted(unknown))}")
    lines.sort(key=lambda line: line.start)
    for previous, current in zip(lines, lines[1:]):
        require(current.start >= previous.end, f"歌詞の表示区間が重なっています: {previous.id} / {current.id}")
    return lines


def _font_path(material, font):
    if font is not None:
        return Path(font).resolve()
    folder = safe_path(material, "fonts")
    options = [f for f in folder.glob("*") if f.is_file() and f.suffix.lower() in (".ttf", ".ttc", ".otf")]
    require(len(options) == 1, "書体を --font で指定するか、fonts/ に書体を 1 つ置いてください")
    return safe_path(material, "fonts/" + options[0].name)


def fingerprint(path):
    try:
        require(path.is_file(), f"入力ファイルがありません: {path}")
        return sha256(path)
    except OSError as exc:
        raise PipelineError(f"入力を読めません: {path} ({exc})") from exc


def _fingerprints(paths: Collection[Path]) -> Iterator[tuple[Path, str]]:
    """Read long image sequences in bounded batches, reporting results and errors in input order."""
    workers = min(4, os.cpu_count() or 1) if len(paths) >= 64 else 1
    if workers == 1:
        for path in paths:
            yield path, fingerprint(path)
        return
    remaining = iter(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(remaining, 64)):
            yield from zip(batch, pool.map(fingerprint, batch), strict=True)


def verify_inputs(inputs: Mapping[Path, str]) -> None:
    for path, digest in _fingerprints(inputs):
        require(digest == inputs[path], f"描画中に入力が変わりました: {path}")


def review_font(path, lines):
    try:
        font = ImageFont.truetype(str(path), 96)
        report = glyph_audit(font, [(line.id, line.text) for line in lines]
                             + [(f"{line.id} のルビ", line.typeset.ruby_text()) for line in lines
                                if line.typeset and line.typeset.ruby])
        require_glyphs(report)
        return report
    except (ValueError, OSError) as exc:
        raise PipelineError(f"歌詞を表示できる書体を --font で指定してください: {path.name} ({exc})") from exc


def _build_plan(
    material, data, lyrics_data, audio_meta, font, inputs, cut_positions, line_positions, extra_boxes, motion,
    extra_source_boxes=None, styles=None, estimates=None,
):
    size = data.get("size")
    require(isinstance(size, list) and len(size) == 2 and all(type(v) is int and 16 <= v <= 4096 and v % 2 == 0 for v in size),
            "cuts.json の size は幅と高さを 16〜4096 の偶数で指定してください")
    fps = _seconds(data.get("fps"), "fps")
    require(1 <= fps <= 120, "fps は 1〜120 で指定してください")
    audio, samples, rate, channels = audio_meta
    duration = Fraction(samples, rate)
    frames = round(duration * fps)
    require(frames > 0 and ("frames" not in data or (type(data["frames"]) is int and data["frames"] == frames)),
            f"音声にコマ数を合わせてください。計算値は {frames} コマです")
    if "duration_s" in data:
        require(abs(_seconds(data["duration_s"], "duration_s") - duration) <= 1 / (2 * fps),
                "cuts.json の duration_s が WAV の尺と一致しません")
    cuts = _cuts(data, material, fps, frames, cut_positions, extra_boxes, extra_source_boxes, estimates)
    lines = _lines(lyrics_data, fps, frames, duration, line_positions, styles)
    require(size[1] >= size[0] or not any((line.style or "").startswith("portrait") for line in lines),
            "portrait の字高は縦画面と正方形でのみ指定できます")
    for line in lines:
        if line.style in THIRDS:
            require(size[0] >= size[1] and line.placement in POSITIONS
                    and len(line.text.splitlines()) == 1 and len(line.text.split()) == 2,
                    f"{line.id} の third は横長か正方形の横書きで、改行せず空白で区切った2句に使います")
    for cut in cuts:
        if cut.freeze_frame:
            for line in lines:
                if line.start < cut.end and line.end > cut.start:
                    require(line.start <= cut.start and line.end >= cut.end,
                            f"{cut.id}: 全画面静止の途中に字幕 {line.id} の出入りがあります")
    plan_inputs = dict(inputs)
    plan_inputs.update(_fingerprints(sorted({c.image for c in cuts} - set(plan_inputs))))
    return Plan(material, audio, font, (size[0], size[1]), fps, frames, samples, rate, channels, cuts, lines,
                plan_inputs, motion, _cue_notes("cuts", data) + _cue_notes("lyrics", lyrics_data))


def _place_lines(groups):
    placements = {}
    for group in groups or ():
        require(isinstance(group, (list, tuple)) and len(group) >= 2 and group[0] in POSITIONS + VERTICAL,
                "--place-lines は位置名と歌詞行 ID を指定してください: " + ", ".join(POSITIONS + VERTICAL))
        for line_id in group[1:]:
            require(isinstance(line_id, str) and line_id.strip(), "--place-lines に歌詞行 ID が必要です")
            require(line_id not in placements, f"--place-lines に同じ行が複数あります: {line_id}")
            placements[line_id] = group[0]
    return placements


def _reorient(styles, changes):
    """Thirds wrap horizontal ink. A vertical override retains only its backing."""
    adjusted = styles.copy()
    for key, position in changes.items():
        if position in VERTICAL and adjusted.get(key) in THIRDS:
            if adjusted.pop(key) == "third-panel":
                adjusted[key] = "panel"
    return adjusted


def prepare(material, *, font=None, layout=None, motion="flow", place_lines=None):
    require(motion in ("flow", "slide"), "--lyric-motion は flow または slide にしてください")
    material = Path(material).resolve()
    font = _font_path(material, font)
    layout = Path(layout).resolve() if layout is not None else None
    cuts_path, lyrics, audio = (safe_path(material, name) for name in ("cuts.json", "lyrics.json", "audio.wav"))
    paths = {cuts_path, lyrics, audio, font}
    if layout:
        paths.add(layout)
    inputs = {p: fingerprint(p) for p in sorted(paths)}
    data = _json(cuts_path)
    lyrics_data = _json(lyrics)
    samples, rate, channels = _audio(audio)
    cut_positions, line_positions, extra_boxes, extra_source, styles, estimates = _layout(layout)
    changes = _place_lines(place_lines)
    if changes:
        line_positions.update(changes)
        styles = _reorient(styles, changes)
    return _build_plan(material, data, lyrics_data, (audio, samples, rate, channels), font, inputs,
                       cut_positions, line_positions, extra_boxes, motion, extra_source, styles, estimates)


def _merge_avoid(base_boxes, extra_boxes, field="avoid"):
    merged = dict(base_boxes)
    for key, rows in extra_boxes.items():
        if key in merged:
            require(isinstance(merged[key], list) and isinstance(rows, list), f"{key}.{field} は矩形の配列にしてください")
            merged[key] = [*merged[key], *rows]
        else:
            merged[key] = rows
    return merged


def prepare_candidates(material, candidates: Sequence[str | Path], *, font=None, layout=None, motion="flow"):
    """Build multiple candidate Plans while fingerprinting shared material and audio once."""
    require(motion in ("flow", "slide"), "--lyric-motion は flow または slide にしてください")
    require(isinstance(candidates, Sequence) and 1 <= len(candidates) <= 6,
            "--compare-layouts は 1〜6 件の配置候補を指定してください")
    material = Path(material).resolve()
    font_path = _font_path(material, font)
    base_layout = Path(layout).resolve() if layout is not None else None
    cuts_path, lyrics, audio = (safe_path(material, name) for name in ("cuts.json", "lyrics.json", "audio.wav"))
    paths = {cuts_path, lyrics, audio, font_path}
    if base_layout:
        paths.add(base_layout)
    base_inputs = {p: fingerprint(p) for p in sorted(paths)}
    data = _json(cuts_path)
    lyrics_data = _json(lyrics)
    audio_meta = (audio, *_audio(audio))
    base_cuts, base_lines, base_avoid, base_src_avoid, base_styles, base_estimates = _layout(base_layout)
    line_ids = [key for key, _ in _rows(lyrics_data, "lines")]

    built: list[tuple[str, Plan]] = []
    used_labels: dict[str, int] = {}
    for raw_spec in candidates:
        text = str(raw_spec).strip()
        require(bool(text), "--compare-layouts に空の候補は指定できません")
        cand_inputs = dict(base_inputs)
        cand_motion = motion
        styles = base_styles
        src_avoid = base_src_avoid
        estimates = base_estimates
        if text == "auto":
            label = "auto"
            styles = {}
            c_pos, l_pos, avoid = {}, {}, base_avoid
        elif text in ("flow", "slide"):
            label = text
            cand_motion = text
            c_pos, l_pos, avoid = base_cuts, base_lines, base_avoid
        elif text in POSITIONS + VERTICAL:
            label = text
            c_pos, l_pos, avoid = {}, {key: text for key in line_ids}, base_avoid
            styles = _reorient(styles, l_pos)
        else:
            cand_path = Path(text).resolve()
            require(cand_path.is_file(),
                    f"配置候補が見つかりません: {text}（auto / flow / slide / {', '.join(POSITIONS + VERTICAL)} または JSON ファイル）")
            cand_inputs[cand_path] = fingerprint(cand_path)
            c_raw, l_raw, a_raw, sa_raw, s_raw, e_raw = _layout(cand_path)
            styles = {**{k: v for k, v in base_styles.items() if k not in l_raw}, **s_raw}
            c_pos = {**base_cuts, **c_raw}
            l_pos = {**base_lines, **l_raw}
            avoid = _merge_avoid(base_avoid, a_raw, "avoid")
            src_avoid = _merge_avoid(base_src_avoid, sa_raw, "source_avoid")
            estimates = _merge_avoid(base_estimates, e_raw, "estimated_source_avoid")
            label = cand_path.stem or cand_path.name
        count = used_labels.get(label, 0) + 1
        used_labels[label] = count
        unique_label = label if count == 1 else f"{label}#{count}"
        plan = _build_plan(material, data, lyrics_data, audio_meta, font_path, cand_inputs,
                           c_pos, l_pos, avoid, cand_motion, src_avoid, styles, estimates)
        built.append((unique_label, plan))
    return built
