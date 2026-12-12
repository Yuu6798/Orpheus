"""Build a local lyric video with the existing fx, overlay, deliver, gate and workflow tools."""

import math
from pathlib import Path

from PIL import Image, ImageOps

from . import deliver, sheet, song_frames, song_input, song_review, song_revision, workflow
from .creation import demo_directory, project_build
from .fx import overlay, quick, sequence_new, sequence_render
from .gate import frames_timeline, lines
from .io import PipelineError, atomic_json, read_json
from .runner import project_lock
from .validate import require


def _image(path):
    try:
        with Image.open(path) as im:
            require(not getattr(im, "is_animated", False), f"静止画を指定してください: {path}")
            im = ImageOps.exif_transpose(im)
            if im.has_transparency_data:
                rgba = im.convert("RGBA")
                base = Image.new("RGB", rgba.size, (15, 18, 36))
                base.paste(rgba, mask=rgba.getchannel("A"))
                return base
            return im.convert("RGB")
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        raise PipelineError(f"画像が読み込めません: {path}（{exc}）") from exc


def _timeline(root, images, props, bpm):
    fps, frames = props["fps"], props["duration_frames"]
    size = props["width"], props["height"]
    require(frames >= fps, "1 秒以上の音源を指定してください")
    require(frames >= len(images) * fps / 2, "画像 1 枚に 0.5 秒以上の長さが必要です。画像を減らしてください")
    duration = frames / fps
    starts = [round(i * frames / len(images)) / fps for i in range(len(images))]
    blend = min(.45, duration / len(images) * .22)
    specs = []
    for i, (source, start, end) in enumerate(zip(images, starts, starts[1:] + [duration])):
        image = _image(source)
        folder = root / "shots" / f"{i + 1:03d}"
        folder.mkdir(parents=True)
        image.save(folder / "image.png")
        seconds = end - start + (blend if i + 1 < len(images) else 0)
        count = max(1, round(seconds / 9))
        keys = []
        for j in range(count + 1):
            push = (j + i) % 2
            keys.append({"t": seconds * j / count, "zoom": 1.015 + .085 * push,
                         "center": [.5 + .018 * push * (-1 if i % 2 else 1), .5 - .018 * push]})
        spec = {"schema_version": "fx-shot/0.3", "output": {"width": size[0], "height": size[1], "fps": fps, "crf": 16},
                "duration_s": seconds, "seed": 7, "assets": {"base": "image.png"},
                "camera": {"frame": "source", "clamp": True, "plate": "full", "curve": "smooth", "keys": keys}}
        path = folder / "shot.json"
        atomic_json(path, spec)
        specs.append(path)
    out = root / "timeline.json"
    data, _ = sequence_new.build(specs, out, ",".join(map(str, starts)), duration, transition=f"xfade:{blend}", crf=15)
    data["look"] = {"vignette": {"amount": .18}}
    if bpm:
        data["beats"] = {"bpm": bpm, "offset_s": 0, "beats_per_bar": 4, "count": math.floor(duration * bpm / 60) + 1}
    atomic_json(out, data)
    (root / "shots.txt").write_text(sequence_render.plan_text(out), encoding="utf-8")


def _check(root, props, rendered, overlaid, delivered, reviewed, audio):
    measured = read_json(root / "lyric-timeline.json")
    background = read_json(rendered["timeline"])
    for key in ("clips", "seams", "flashes", "seam_info", "flash_info", "beats", "interval"):
        if key in background:
            measured[key] = background[key]
    atomic_json(root / "gate-timeline.json", measured)
    table = [{"text": line["text"], "start": line["start_frame"] / props["fps"]} for line in props["lines"]]
    atomic_json(root / "lines.json", table)
    lines.make_table(root / "lines.json", root / "line-check")
    evidence = {
        "schema_version": "orpheus-fx-evidence/0.1", "audio": audio.relative_to(root).as_posix(),
        "timeline_run": Path(rendered["run_dir"]).relative_to(root).as_posix(),
        "overlay_run": Path(overlaid["run_dir"]).relative_to(root).as_posix(),
        "deliver": Path(delivered["record"]).relative_to(root).as_posix(), "lyrics_project": "lyrics",
    }
    if reviewed:
        atomic_json(root / "confirmed.json", table)
        name = Path(delivered["master"]).name
        atomic_json(root / "gate.json", {"timeline": "gate-timeline.json", "measured_lines": "line-check/lines_measured.json",
                    "confirmed": "confirmed.json", "video": name, "master": name, "lyric_layer": "band", "tail": {}})
        evidence["gate_config"] = "gate.json"
    atomic_json(root / "fx-evidence.json", evidence)
    return workflow.check(root / "workflow.json", out=root / "checks")


def run(args, progress):
    root = demo_directory(args.project, project=True).resolve()
    with project_lock(root):
        demo_directory(root, project=True)
        return _build(root, args, progress)


def _build(root, args, progress):
    reviewed = args.reviewed or args.demo
    bpm = 120 if args.demo else args.bpm
    if bpm and int(bpm) == bpm:
        bpm = int(bpm)
    progress("1/5  素材と時刻を確認")
    with project_build(root) as stage:
        audio, lyrics, images = args.audio, args.lyrics, args.image
        size = quick.parse_size(args.size)
        if args.demo:
            from .song_demo import fixtures
            audio, lyrics, images = fixtures(stage, size or (1280, 720))
        if size is None:
            w, h = _image(images[0]).size
            size = (720, 1280) if h > w else (1280, 720)
        require(min(size) >= 144 and max(size) <= 4096, "画面の幅と高さは 144〜4096 の偶数にしてください")
        props, timing = song_input.prepare(stage, audio, lyrics, args.fps, size, reviewed)
        draw, font = song_frames.compose(props, args.font, args.motion, args.anchor, bpm)
        _timeline(stage, images, props, bpm)
        options = song_revision.settings(args, bpm, font)
        cache = song_revision.FrameCache(args.from_project, props, options, font)
        song_revision.seed(args.from_project, stage)
    plan = workflow.create_plan(root / "timeline.json", "fx-timeline", lyrics=True)
    if not bpm:
        workflow.omit(plan["plan"], "beats", "歌詞行の時刻に合わせる構成。BPM の指定がなく拍の照合は省略。")
    progress(f"2/5  歌詞 {len(props['lines'])} 行を {props['duration_frames']} コマに描画")
    total = props["duration_frames"]
    every = max(1, min(args.fps, round(total / 20)))

    def reuse(index):
        if index and index % every == 0:
            progress(f"[lyrics] {index}/{total} コマ")
        return cache(index)

    draw(root / "frames", cached=reuse)
    progress(f"[lyrics] {total}/{total} コマ")
    report = frames_timeline.write([root / "frames"], root / "props.json", "band", root / "lyric-timeline.json",
                                   split_on_gaps=True)
    require(not report["unseen_lines"] and not report["differing"], f"歌詞の実表示と時刻が合いません: {report}")
    atomic_json(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1",
                "layers": [{"path": "frames", "first_frame": 0, "missing": "error"}]})
    progress("3/5  背景を描画")
    rendered = sequence_render.render_run(root / "timeline.json", out=root / "fx_runs", progress=progress)
    require(rendered["technical_pass"], f"背景の技術検査に失敗しました: {rendered['run_dir']}")
    progress("4/5  歌詞を合成し、音声付きの動画を書き出し")
    overlaid = overlay.run_overlay(Path(rendered["video"]), [], layers_file=root / "layers.json",
                                   out=root / "overlay_runs", crf=18, progress=progress)
    require(overlaid["technical_pass"], f"合成動画の技術検査に失敗しました: {overlaid['run_dir']}")
    video = root / ("master.mp4" if reviewed else "preview.mp4")
    audio = root / "lyrics/work/audio/clip.wav"
    delivered = deliver.join([Path(overlaid["output"])], video, audio=audio)
    require(delivered["technical_pass"], f"音声付き動画の技術検査に失敗しました: {delivered['failures']}")
    progress("5/5  一覧画像を作成し、出力を照合")
    spans = props["lines"]
    count = min(8, len(spans))
    cells = [spans[round(i * (len(spans) - 1) / max(1, count - 1))] for i in range(count)]
    at = [(row["start_frame"] + row["end_frame"] - 1) / (2 * args.fps) for row in cells]
    sheet.build(video, root / "sheet.jpg", at=at, columns=min(count, 3 if count in (5, 6) else 4), cell_width=360)
    check = _check(root, props, rendered, overlaid, delivered, reviewed, audio)
    result = {"project": str(root), "video": str(video), "sheet": str(root / "sheet.jpg"), "sha256": delivered["sha256"],
              "size": list(size), "fps": args.fps, "frames": delivered["frames"], "lines": len(spans),
              "timings": str(root / "timings.json"), "timing": timing, "font": font,
              "settings": options, "frame_cache": cache.record(root),
              "reuse": {"background": rendered["reused"], "lyric_frames": cache.used},
              "review": "synthetic_fixture" if args.demo else "user_confirmed" if reviewed else "unreviewed",
              "technical_pass": True, "accepted": False, "workflow": check["overall"], "omitted": check["omitted"],
              "workflow_report": str(root / "checks/workflow_report.json")}
    result["review_page"] = song_review.write(root, result)
    if not reviewed:
        result["next"] = ("試写版です。review.html で音を聴き、時刻表を保存してください。"
                          "次は別の出力先で --lyrics に保存した JSON を渡し、時刻を確認したら --reviewed を付けてください。")
    atomic_json(root / "result.json", result)
    require(check["overall"] != "failed" and (not reviewed or check["requirements_met"]),
            f"制作工程の確認が必要です（{check['overall']}）: {result['workflow_report']}")
    return result
