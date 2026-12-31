"""Read-only song revisions. Reuse only validated, local artifacts in a new project."""

import hashlib
import json
import re
import shutil
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import PIL
from PIL import Image, features

from .. import fx, validate
from ..fx import runs, sequence_render, sequence_spec
from ..io import PipelineError, atomic_json, read_json, safe_path, sha256
from ..validate import require


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _style(settings, size, fps, font):
    # Include the glyph sampling, typesetting and PNG pipeline, not just the CLI version.
    files = ["song/frames.py", "lyric_motion.py", "cli_commands/lyric_motion.py", "cli_commands/_sequence.py",
             "dance/cues.py", "song/typeset.py", "typesetting.py"]
    engine = [sha256(Path(__file__).parents[1] / file) for file in files]
    return _digest([engine, PIL.__version__, sys.platform, sys.version_info[:3], features.version("freetype2"),
                    features.version("raqm"), sha256(font) if font else None, settings, size, fps])


def settings(args, bpm, font):
    chosen = {key: value for key in ("wrap", "vertical", "karaoke") if (value := getattr(args, key, None))}
    chosen.update({key: True for key in ("ruby", "harmony_lyrics") if getattr(args, key, None)})
    return {"motion": args.motion, "anchor": args.anchor, "bpm": bpm,
            "custom_font_sha256": sha256(font) if args.font else None, **chosen}


def inherit(args):
    """Take the media and defaults, never the previous run's approval or output paths."""
    base = args.from_project.resolve()
    require((base / "result.json").is_file(), f"--from には mv song の出力フォルダーを指定してください: {base}")
    result = read_json(safe_path(base, "result.json"))
    timeline = read_json(safe_path(base, "timeline.json"))
    require(isinstance(result, dict) and result.get("technical_pass") is True and isinstance(timeline, dict)
            and isinstance(timeline.get("shots"), list) and timeline["shots"], "前の動画または画像一覧を確認できません")
    previous = result.get("settings", {})
    require(isinstance(previous, dict), "前の設定を読み取れません")
    project = safe_path(base, "lyrics")
    analysis = read_json(safe_path(project, "analysis.json"))
    config = read_json(safe_path(project, "project.json"))
    require(isinstance(config, dict) and all(k in config for k in ("source_audio", "width", "height", "fps")),
            "前の素材情報が見つかりません。音源と画像から新しく試写してください")
    validate.analysis(analysis, project)
    args.audio = safe_path(project, config["source_audio"])
    if args.lyrics is None:
        args.lyrics = safe_path(base, "timings.json")
    args.still_hashes = None
    if not args.image:
        args.image = [safe_path(base, f"shots/{i + 1:03d}/image.png") for i in range(len(timeline["shots"]))]
        args.still_hashes = still_hashes(base, len(args.image))
    args.size = args.size or f"{config['width']}x{config['height']}"
    args.fps = config["fps"] if args.fps is None else args.fps
    args.motion = args.motion or previous.get("motion", "float")
    args.anchor = args.anchor or previous.get("anchor", "lower")
    for key in ("wrap", "vertical", "karaoke"):
        if getattr(args, key, None) is None:
            setattr(args, key, previous.get(key))
    for key, name in (("ruby", "ruby.json"), ("harmony_lyrics", "harmony-timings.json")):
        if getattr(args, key, None) is None and previous.get(key):
            setattr(args, key, safe_path(base, name))
    args.word_times = safe_path(base, "word-times.json") if previous.get("karaoke") else None
    if args.bpm is None:
        beats = timeline.get("beats") or {}
        require(isinstance(beats, dict), "前のテンポを確認できません。--bpm を指定してください")
        args.bpm = previous.get("bpm", beats.get("bpm"))
    if args.font is None and previous.get("custom_font_sha256"):
        raise PipelineError("前回はフォントの指定がありました。今回使う書体を --font で指定してください")
    return base


def _manifest(base):
    source = read_json(safe_path(base, "fx-evidence.json"))["timeline_run"]
    require(re.fullmatch(r"fx_runs/[0-9A-Za-z_-]+", source), "前の試写のタイムラインを参照できません。試写フォルダーの fx-evidence.json と fx_runs を確認してください。")
    directory = safe_path(base, source)
    manifest = read_json(safe_path(directory, "manifest.json"))
    require(manifest["run_id"] == directory.name and manifest["kind"] == "timeline", "前の試写の描画記録がフォルダーと一致しません。試写のファイル一式を確認してください。")
    return directory, manifest


def still_hashes(base, count):
    """Only the numbered shots we inherited, never paths supplied by the cache."""
    try:
        _, manifest = _manifest(base)
        shots = manifest["shots"]
        if (manifest["technical_pass"] is not True or manifest["libraries"]["pillow"] != PIL.__version__
                or not isinstance(shots, list) or len(shots) != count):
            return None
        return [row["assets"]["base"] if row["spec"] == f"shots/{i:03d}/shot.json" else None
                for i, row in enumerate(shots, 1)]
    except (OSError, KeyError, TypeError, ValueError, PipelineError):
        return None


def normalized_png(source, digest):
    """Copy only verified plain RGB output. Other files go through the normal image loader."""
    if not isinstance(digest, str):
        return None
    try:
        size = source.stat().st_size
        if not 0 < size <= 64 * 1024 * 1024:
            return None
        with source.open("rb") as stream:
            data = stream.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            return None
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.mode != "RGB" or image.info or getattr(image, "is_animated", False):
                return None
            image.verify()
        return data
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def _background(base, root):
    # Import only the 4 named files of the selected background, not the old project.
    # The regular fx cache will also check its complete key and the copied output.
    directory, manifest = _manifest(base)
    key = manifest["key"]
    if (manifest.get("hooks") or manifest.get("grid") or manifest.get("faces")
            or manifest["engine"]["fingerprint"] != fx.fingerprint()
            or set(manifest["variants"]) != {"timeline"}):
        return
    variant = manifest["variants"]["timeline"]
    if variant["path"] != "timeline.mp4" or variant["timeline_json"] != "timeline.json":
        return
    digest = sha256(root / "timeline.json")
    if digest != manifest["timeline"]["sha256"] or digest != sha256(safe_path(directory, "fx_timeline.json")):
        return
    timeline = sequence_spec.load_timeline(root / "timeline.json")
    data = timeline.data["output"]
    if manifest["shots"] != sequence_render._shot_records(timeline):
        return
    if read_json(safe_path(directory, "timeline.json")) != sequence_render.timeline_record(timeline, [data["width"], data["height"]]):
        return
    index = {"schema_version": "fx-index/0.1", "runs": {key: {"run_id": directory.name,
                                                              "finished_at": manifest.get("finished_at")}}}
    if not runs.reusable(directory.parent, index, key):
        return
    with TemporaryDirectory(dir=root) as temp:
        target = Path(temp) / "fx_runs" / directory.name
        target.mkdir(parents=True)
        for name in ("fx_timeline.json", "timeline.json", "timeline.mp4", "manifest.json"):
            shutil.copyfile(safe_path(directory, name), target / name)
        atomic_json(target.parent / "index.json", index)
        target.parent.rename(root / "fx_runs")


def seed(base, stage):
    if base is None:
        return
    try:
        _background(base, stage)
    except (OSError, KeyError, AttributeError, TypeError, ValueError, PipelineError):
        # An incomplete old cache is never required to use the original inputs.
        # A failed copy stays inside the temporary folder.
        return


def _span_keys(props):
    keys = [None] * props["duration_frames"]
    for row in props["lines"]:
        begin, end = row["start_frame"], row["end_frame"]
        require(0 <= begin < end <= len(keys), "再利用する歌詞のコマ範囲が不正です。台本の時刻と映像の長さを確認してください。")
        key = (begin, end, row["display"])
        for i in range(begin, end):
            keys[i] = key
    return keys


class FrameCache:
    """Use an unchanged frame only if its original measured bytes are still there."""

    def __init__(self, base, props, options, font):
        self.used = 0
        self._files = {}
        self.signature = _style(options, [props["width"], props["height"]], props["fps"], font)
        if base is None:
            return
        try:
            record = read_json(safe_path(base, "result.json"))["frame_cache"]
            if (record["signature"] != self.signature or sha256(safe_path(base, "props.json")) != record["props"]
                    or sha256(safe_path(base, "lyric-timeline.json")) != record["measurement"]):
                return
            old = read_json(base / "props.json")
            if old["duration_frames"] != props["duration_frames"]:
                return
            measured = read_json(base / "lyric-timeline.json")["measured"]
            digests = measured["sources"]["frames"][0]["sha256"]
            if len(digests) != props["duration_frames"]:
                return
            self._base = base
            self._files = {i: digests[i] for i, (a, b) in enumerate(zip(_span_keys(old), _span_keys(props))) if a == b}
        except (OSError, IndexError, KeyError, TypeError, ValueError, PipelineError):
            return

    def record(self, root):
        return {"signature": self.signature, "props": sha256(root / "props.json"),
                "measurement": sha256(root / "lyric-timeline.json")}

    def __call__(self, index):
        if index in self._files:
            try:
                data = safe_path(self._base, f"frames/{index:06d}.png").read_bytes()
            except (OSError, PipelineError):
                return None
            if hashlib.sha256(data).hexdigest() == self._files[index]:
                self.used += 1
                return data
        return None
