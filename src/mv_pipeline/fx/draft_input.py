"""Read a cut list and confirmed captions. Calculate all frame spans before encoding."""
import math
import wave
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..io import PipelineError, read_json_file, safe_path, sha256
from ..validate import require

MOVES = ("hold", "push_in", "pull_out", "pan_left", "pan_right", "pan_up", "pan_down")
POSITIONS = ("bottom", "top", "bottom-left", "bottom-right", "top-left", "top-right")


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


def _json(path):
    value = read_json_file(path, f"入力がありません: {path}", f"JSON を読めません: {path}")
    require(isinstance(value, dict), f"{path.name} は JSON オブジェクトで指定してください")
    return value


def _seconds(value, field):
    require(type(value) in (int, float) and value >= 0 and (type(value) is int or math.isfinite(value)),
            f"{field} は 0 以上の有限の数値で指定してください")
    return Fraction(str(value))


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
        return {}, {}, {}
    data = _json(path)
    require(data and set(data) <= {"placements", "line_placements", "avoid"}
            and all(isinstance(group, dict) for group in data.values()),
            "--layout には placements、line_placements、avoid のいずれかを持つ JSON を指定してください")
    for group in (data.get("placements", {}), data.get("line_placements", {})):
        for key, position in group.items():
            require(position in POSITIONS, f"{key} の字幕位置を確認してください: {', '.join(POSITIONS)}")
    return data.get("placements", {}), data.get("line_placements", {}), data.get("avoid", {})


def _boxes(boxes, key):
    require(isinstance(boxes, list), f"{key}.avoid は矩形の配列にしてください")
    for box in boxes:
        require(isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) for v in box)
                and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1,
                f"{key}.avoid は画面内の [左, 上, 右, 下] を 0〜1 の比率で指定してください")
        yield tuple(box)


def _cuts(data, material, fps, frames, placements, extra_boxes):
    cuts = []
    rows = list(_rows(data, "cuts"))
    unknown = (set(placements) | set(extra_boxes)) - {key for key, _ in rows}
    require(not unknown, f"配置に未知のカットがあります: {', '.join(sorted(unknown))}")
    starts = [_seconds(row.get("start_s"), f"{key}.start_s") for key, row in rows]
    require(starts[0] == 0, "最初のカットは 0 秒から始めてください")
    boundaries = [round(s * fps) for s in starts] + [frames]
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
        require(image.is_file(), f"{key} の画像がありません: {image}")
        placement = placements.get(key, row.get("placement"))
        require(placement is None or placement in POSITIONS,
                f"{key} の字幕位置を確認してください: {', '.join(POSITIONS)}")
        boxes = tuple(_boxes(row.get("avoid", []), key))
        if key in extra_boxes:
            # A sidecar can only add protection. Overlapping input sources may repeat a rectangle.
            boxes = tuple(dict.fromkeys((*boxes, *_boxes(extra_boxes[key], key))))
        cuts.append(Cut(key, image, start, end, move, fade, placement, boxes))
    return cuts


def _lines(data, fps, frames, duration, placements):
    lines = []
    for key, row in _rows(data, "lines"):
        text = row.get("text")
        require(isinstance(text, str) and text.strip() and len(text) <= 180,
                f"{key}.text は空でない 180 文字以内の歌詞にしてください")
        start_s = _seconds(row.get("start_s"), f"{key}.start_s")
        end_s = _seconds(row.get("end_s"), f"{key}.end_s")
        require(start_s < end_s <= duration + Fraction(1, 1_000_000),
                f"{key} は音声の範囲内で開始より後に終了してください")
        # t = frame / fps. Keep the exact half-open interval even at fractional frame rates.
        start = math.ceil(start_s * fps)
        end = min(math.ceil(end_s * fps), frames)
        require(start < end, f"{key} の区間内に表示できるコマがありません")
        lines.append(Line(key, text, float(start_s), float(end_s), start, end,
                          row.get("section") == "chorus", placements.get(key)))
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


def prepare(material, *, font=None, layout=None, motion="flow"):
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
    size = data.get("size")
    require(isinstance(size, list) and len(size) == 2 and all(type(v) is int and 16 <= v <= 4096 and v % 2 == 0 for v in size),
            "cuts.json の size は幅と高さを 16〜4096 の偶数で指定してください")
    fps = _seconds(data.get("fps"), "fps")
    require(1 <= fps <= 120, "fps は 1〜120 で指定してください")
    samples, rate, channels = _audio(audio)
    duration = Fraction(samples, rate)
    frames = round(duration * fps)
    require(frames > 0 and ("frames" not in data or (type(data["frames"]) is int and data["frames"] == frames)),
            f"音声にコマ数を合わせてください。計算値は {frames} コマです")
    if "duration_s" in data:
        require(abs(_seconds(data["duration_s"], "duration_s") - duration) <= 1 / (2 * fps),
                "cuts.json の duration_s が WAV の尺と一致しません")
    cut_positions, line_positions, extra_boxes = _layout(layout)
    cuts = _cuts(data, material, fps, frames, cut_positions, extra_boxes)
    lines = _lines(_json(lyrics), fps, frames, duration, line_positions)
    inputs.update({p: fingerprint(p) for p in sorted({c.image for c in cuts} - paths)})
    return Plan(material, audio, font, tuple(size), fps, frames, samples, rate, channels, cuts, lines, inputs, motion)
