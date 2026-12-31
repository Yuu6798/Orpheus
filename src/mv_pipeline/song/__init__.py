"""Build a local lyric video with the existing fx, overlay, deliver, gate and workflow tools."""

import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from .. import workflow
from ..creation import demo_directory, project_build
from ..io import PipelineError, atomic_json, input_error, read_json
from ..runner import project_lock
from ..validate import input_file, require
from . import input as song_input
from . import typeset as song_typeset
from .performance import StageTimes


def _image(path):
    from PIL import Image, ImageOps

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
        raise input_error(f"画像が読み込めません。--image のファイルを確認してください（{path}）。詳細: {exc}", id="image", path=path,
                          code="PIPELINE_ERROR") from exc


def _write_shots(images, specs, progress, still_hashes=None):
    """元の順に向きと透過を処理しながら、直前の画像を PNG に保存する。"""
    from PIL import Image

    from . import revision as song_revision

    workers = min(3, len(images), (os.cpu_count() or 1) - 1)
    pending = deque()
    reused = 0
    remaining = 64 * 1024 * 1024  # 読み込み中の 1 枚に加えて保持する RGB キャンバスの概算

    def save(image, dest):
        try:
            image.save(dest)
        finally:
            image.close()

    def finish():
        job, charge, count = pending.popleft()
        job.result()
        progress(f"[stills] {count}/{len(images)} 枚")
        return charge

    if workers > 1:
        Image.preinit()
    progress(f"[stills] 0/{len(images)} 枚")
    with ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        for count, (source, spec) in enumerate(zip(images, specs, strict=True), 1):
            if pending and len(pending) == workers:
                remaining += finish()
            dest = spec.with_name("image.png")
            if still_hashes:
                data = song_revision.normalized_png(source, still_hashes[count - 1])
                if data is not None:
                    while pending:
                        remaining += finish()
                    dest.write_bytes(data)
                    del data
                    reused += 1
                    progress(f"[stills] {count}/{len(images)} 枚")
                    continue
            try:
                image = _image(source)
            except PipelineError:
                while pending:
                    finish()
                raise
            charge = image.width * image.height * 4
            parallel = pool is not None and charge >= 256 * 256 * 4
            try:
                while pending and (not parallel or remaining < charge):
                    remaining += finish()
                if parallel and charge <= remaining:
                    pending.append((pool.submit(save, image, dest), charge, count))
                    remaining -= charge
                    continue
            except BaseException:
                image.close()
                raise
            save(image, dest)
            progress(f"[stills] {count}/{len(images)} 枚")
        while pending:
            finish()
    return reused


def _timeline(root, images, props, bpm, progress, still_hashes=None):
    from ..fx import sequence_new, sequence_render

    fps, frames = props["fps"], props["duration_frames"]
    size = props["width"], props["height"]
    require(frames >= fps, "1 秒以上の音源を指定してください")
    require(frames >= len(images) * fps / 2, "画像 1 枚に 0.5 秒以上の長さが必要です。画像を減らしてください")
    duration = frames / fps
    starts = [round(i * frames / len(images)) / fps for i in range(len(images))]
    blend = min(.45, duration / len(images) * .22)
    specs = []
    for i, (start, end) in enumerate(zip(starts, starts[1:] + [duration])):
        folder = root / "shots" / f"{i + 1:03d}"
        folder.mkdir(parents=True)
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
    reused = _write_shots(images, specs, progress, still_hashes)
    out = root / "timeline.json"
    data, _ = sequence_new.build(specs, out, ",".join(map(str, starts)), duration, transition=f"xfade:{blend}", crf=15)
    data["look"] = {"vignette": {"amount": .18}}
    if bpm:
        data["beats"] = {"bpm": bpm, "offset_s": 0, "beats_per_bar": 4, "count": math.floor(duration * bpm / 60) + 1}
    atomic_json(out, data)
    (root / "shots.txt").write_text(sequence_render.plan_text(out), encoding="utf-8")
    return reused


def _check(root, props, rendered, overlaid, delivered, reviewed, audio):
    from ..gate import lines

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


OPPOSITE = {"lower": "upper", "upper": "lower", "center": "upper", "right": "left", "left": "right"}


def _typeset(args, stage, props):
    """選んだ字組みだけを返す。何も選ばなければ空で、描画は以前のまま。"""
    options = {key: value for key in ("wrap", "vertical") if (value := getattr(args, key, None))}
    if ruby := getattr(args, "ruby", None):
        rules = song_typeset.ruby_rules(ruby)
        for number, line in enumerate(props["lines"], 1):
            line["ruby"] = song_typeset.ruby_marks(line["display"], rules, number)
        lost = song_typeset.unused_rules([line["display"] for line in props["lines"]], rules)
        require(not lost, "--ruby の親文字が歌詞に見つかりません: " + "、".join(
            f"{rule[0]}（{rule[2]} 行目）" if len(rule) == 3 else rule[0] for rule in lost[:8]))
        require(any(line["ruby"] for line in props["lines"]), "--ruby の親文字を歌詞の字の区切りに合わせられません")
        atomic_json(stage / "ruby.json", rules)
        options["ruby"] = True
    return options


def _harmony(args, stage, props, duration, bpm, options, notes):
    """反対側に小さく置く、もう一方のパートの描画。"""
    from . import frames as song_frames

    path = getattr(args, "harmony_lyrics", None)
    if path is None:
        return None
    second = song_input.harmony(stage, path, {**props, "lines": []}, duration, props["sources"]["audio_sha256"], notes)
    side = {**{key: value for key, value in options.items() if key != "ruby"}, "scale": .8}
    if side.get("vertical"):
        side["vertical"] = OPPOSITE.get(side["vertical"]) if side["vertical"] != "center" else "left"
    draw, _ = song_frames.compose(second, args.font, args.motion, OPPOSITE[args.anchor], bpm, side)
    return draw


def run(args, progress):
    from .runtime import require_ffmpeg
    require_ffmpeg(finishing=args.reviewed or args.demo)
    root = demo_directory(args.project, project=True).resolve()
    with project_lock(root):
        demo_directory(root, project=True)
        return _build(root, args, progress)


def _build(root, args, progress):
    from .. import deliver, sheet
    from ..fx import overlay, quick_layout, sequence_render
    from ..gate import frames_timeline
    from . import frames as song_frames
    from . import review as song_review
    from . import revision as song_revision

    times = StageTimes()
    reviewed = args.reviewed or args.demo
    bpm = 120 if args.demo else args.bpm
    if bpm and int(bpm) == bpm:
        bpm = int(bpm)
    progress("1/5  素材と時刻を確認")
    with project_build(root) as stage:
        audio, lyrics, images = args.audio, args.lyrics, args.image
        size = quick_layout.parse_size(args.size)
        if args.demo:
            from .demo import fixtures
            audio, lyrics, images = fixtures(stage, size or (1280, 720))
        for image in images:
            input_file(image, "image", "画像", missing_code="PIPELINE_ERROR")
        if size is None:
            w, h = _image(images[0]).size
            size = (720, 1280) if h > w else (1280, 720)
        require(min(size) >= 144 and max(size) <= 4096, "画面の幅と高さは 144〜4096 の偶数にしてください")
        karaoke = bool(getattr(args, "karaoke", None))
        props, timing = song_input.prepare(stage, audio, lyrics, args.fps, size, reviewed, karaoke=karaoke,
                                           word_times=getattr(args, "word_times", None))
        typeset = _typeset(args, stage, props)
        draw, font = song_frames.compose(props, args.font, args.motion, args.anchor, bpm, typeset)
        harmony_notes: list[str] = []
        draw_harmony = _harmony(args, stage, props, timing["audio_seconds"], bpm, typeset, harmony_notes)
        times.mark("inputs", "素材と時刻")
        reused_stills = _timeline(stage, images, props, bpm, progress, getattr(args, "still_hashes", None))
        times.mark("stills", "静止画と構成")
        options = song_revision.settings(args, bpm, font)
        # 行ごとのルビと語の時刻は、前のコマの照合の対象に無い。使うときは描き直す
        cache = song_revision.FrameCache(None if karaoke or typeset.get("ruby") else args.from_project, props, options, font)
        song_revision.seed(args.from_project, stage)
    plan = workflow.create_plan(root / "timeline.json", "fx-timeline", lyrics=True)
    if not bpm:
        workflow.omit(plan["plan"], "beats", "歌詞行の時刻に合わせる構成。BPM の指定がなく拍の照合は省略。")
    times.mark("plan", "再利用の準備と計画")
    progress(f"2/5  歌詞 {len(props['lines'])} 行を {props['duration_frames']} コマに描画")
    total = props["duration_frames"]
    every = max(1, min(args.fps, round(total / 20)))

    def reuse(index):
        if index and index % every == 0:
            progress(f"[lyrics] {index}/{total} コマ")
        return cache(index)

    draw(root / "frames", cached=reuse)
    progress(f"[lyrics] {total}/{total} コマ")
    times.mark("lyrics", "歌詞の描画とコピー")

    progress(f"[lyrics check] 0/{total} コマ")

    def on_read(done):
        if done and (done % every == 0 or done == total):
            progress(f"[lyrics check] {done}/{total} コマ")

    report = frames_timeline.write([root / "frames"], root / "props.json", "band", root / "lyric-timeline.json",
                                   split_on_gaps=True, on_split_read=on_read)
    require(not report["unseen_lines"] and not report["differing"], f"歌詞の実表示と時刻が合いません: {report}")
    layers = [{"path": "frames", "first_frame": 0, "missing": "error"}]
    if draw_harmony:
        draw_harmony(root / "harmony-frames")
        second = frames_timeline.write([root / "harmony-frames"], root / "harmony-props.json", "back", root / "harmony-timeline.json",
                                       split_on_gaps=True)
        require(not second["unseen_lines"] and not second["differing"], f"ハモリの実表示と時刻が合いません: {second}")
        layers.insert(0, {"path": "harmony-frames", "first_frame": 0, "missing": "error"})
    atomic_json(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1", "layers": layers})
    times.mark("lyric_check", "歌詞の照合")
    progress("3/5  背景を描画")
    rendered = sequence_render.render_run(root / "timeline.json", out=root / "fx_runs", progress=progress)
    require(rendered["technical_pass"], f"背景の技術検査に失敗しました: {rendered['run_dir']}")
    times.mark("background", "背景")
    progress("4/5  歌詞を合成し、音声付きの動画を書き出し")
    overlaid = overlay.run_overlay(Path(rendered["video"]), [], layers_file=root / "layers.json",
                                   out=root / "overlay_runs", crf=18, progress=progress)
    require(overlaid["technical_pass"], f"合成動画の技術検査に失敗しました: {overlaid['run_dir']}")
    times.mark("overlay", "映像の合成")
    video = root / ("master.mp4" if reviewed else "preview.mp4")
    audio = root / "lyrics/work/audio/clip.wav"
    delivered = deliver.join([Path(overlaid["output"])], video, audio=audio, progress=progress)
    require(delivered["technical_pass"], f"音声付き動画の技術検査に失敗しました: {delivered['failures']}")
    times.mark("deliver", "音声付き動画の出力")
    progress("5/5  一覧画像を作成")
    spans = props["lines"]
    count = min(8, len(spans))
    cells = [spans[round(i * (len(spans) - 1) / max(1, count - 1))] for i in range(count)]
    at = [(row["start_frame"] + row["end_frame"] - 1) / (2 * args.fps) for row in cells]
    sheet.build(video, root / "sheet.jpg", at=at, columns=min(count, 3 if count in (5, 6) else 4), cell_width=360)
    times.mark("sheet", "一覧画像")
    progress("[finish] 2/3 時刻と書き出し結果を照合")
    check = _check(root, props, rendered, overlaid, delivered, reviewed, audio)
    result = {"project": str(root), "video": str(video), "sheet": str(root / "sheet.jpg"), "sha256": delivered["sha256"],
              "size": list(size), "fps": args.fps, "frames": delivered["frames"], "lines": len(spans),
              "timings": str(root / "timings.json"), "timing": timing, "font": font,
              "settings": options, "frame_cache": cache.record(root),
              "reuse": {"background": rendered["reused"], "lyric_frames": cache.used},
              "reused_stills": reused_stills,
              "review": "synthetic_fixture" if args.demo else "user_confirmed" if reviewed else "unreviewed",
              "technical_pass": True, "accepted": False, "workflow": check["overall"], "omitted": check["omitted"],
              "workflow_report": str(root / "checks/workflow_report.json")}
    times.mark("workflow", "工程と再利用情報の照合")
    progress("[finish] 3/3 試写ページを保存")
    result["review_page"] = song_review.write(root, result)
    times.mark("review_page", "試写ページ")
    result["performance"] = times.report()
    if draw_harmony:
        result["harmony"] = {"timings": str(root / "harmony-timings.json"), "lines": second["lines"], "review": "unreviewed",
                             **({"notes": harmony_notes} if harmony_notes else {})}
    if not reviewed:
        result["next"] = ("試写版です。review.html で音を聴き、時刻表を保存してください。"
                          "次は別の出力先で --lyrics に保存した JSON を渡し、時刻を確認したら --reviewed を付けてください。")
    atomic_json(root / "result.json", result)
    require(check["overall"] != "failed" and (not reviewed or check["requirements_met"]),
            f"制作工程の確認が必要です（{check['overall']}）: {result['workflow_report']}")
    return result
