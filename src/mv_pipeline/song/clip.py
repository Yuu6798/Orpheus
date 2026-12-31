"""`mv song` の出力の一部だけを、直した時刻表で描き直す短い試写。背景は描き直さず、歌詞の無い映像をそのまま使う。"""

import math
from argparse import Namespace
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from .. import encode, song
from ..cli_commands._sequence import new_directory
from ..fx import overlay, probe
from ..io import atomic_json, read_json, safe_path, sha256
from ..validate import require
from . import frames as song_frames
from . import input as song_input
from . import revision as song_revision

LONGEST = 60


def _background(base):
    evidence = read_json(safe_path(base, "fx-evidence.json"))
    require(isinstance(evidence, dict) and isinstance(evidence.get("timeline_run"), str), "前の動画の背景の記録を読めません")
    run = safe_path(base, evidence["timeline_run"])
    manifest = read_json(safe_path(run, "manifest.json"))
    try:
        video = safe_path(run, manifest["variants"]["timeline"]["path"])
        expected = manifest["variants"]["timeline"].get("sha256")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("前の動画の背景の記録を読めません") from exc
    require(video.is_file(), "歌詞の無い背景の動画がありません。`mv song --from` で全体を書き出してください")
    require(expected is None or sha256(video) == expected, "背景の動画が記録と違います。`mv song --from` で全体を書き出してください")
    return video


def run(project, lyrics, span, out, *, font=None, progress=lambda _: None):
    """全体を書き出したときと同じ番号のコマの絵を、span（秒）の分だけ動画にする。"""
    start, stop = span
    require(math.isfinite(start) and math.isfinite(stop) and 0 <= start < stop, "--range には 0 以上の開始と、それより後の終了を秒で指定してください")
    require(stop - start <= LONGEST, f"区間は {LONGEST} 秒までにしてください。長く確かめるときは `mv song --from` を使います")
    settings = dict.fromkeys(("audio", "image", "size", "fps", "motion", "anchor", "bpm", "wrap", "vertical", "karaoke", "ruby", "harmony_lyrics"))
    args = Namespace(**settings, from_project=Path(project), lyrics=lyrics, font=font)
    progress("1/3  前の動画と時刻表を確認")
    base = song_revision.inherit(args)
    for key in ("wrap", "vertical"):
        if getattr(args, key) == "off":
            setattr(args, key, None)
    video = _background(base)
    width, height = (int(v) for v in args.size.split("x"))
    size = width, height
    with new_directory(Path(out)) as root:
        work = root / "work"
        work.mkdir()
        props, timing = song_input.prepare(work, args.audio, args.lyrics, args.fps, size, False, karaoke=bool(args.karaoke),
                                           word_times=args.word_times)
        options = song._typeset(args, work, props)
        layers = [song_frames.compose(props, args.font, args.motion, args.anchor, args.bpm, options)[0]]
        notes = list(timing.get("notes", []))
        if second := song._harmony(args, work, props, timing["audio_seconds"], args.bpm, options, notes):
            layers.insert(0, second)
        total = props["duration_frames"]
        first = math.floor(math.nextafter(start * args.fps, math.inf))
        count = min(total, math.ceil(math.nextafter(stop * args.fps, 0))) - first
        require(count > 0, f"--range が曲の長さ（{total / args.fps:.3f} 秒）の外です")
        source = probe.inspect(video)["video"]
        require((source["width"], source["height"], source["fps"]) == (*size, args.fps), "背景の動画の寸法か fps が、前の設定と違います")
        progress(f"2/3  {count} コマに歌詞を重ねて描画")

        def frames():
            every = max(1, count // 20)
            with closing(overlay._VideoReader(video, size, "rgb24", source["matrix"], first)) as reader:
                for i in range(first, first + count):
                    if (i - first) % every == 0:
                        progress(f"[clip] {i - first}/{count} コマ")
                    under = reader.read()
                    for layer in layers:
                        with closing(Image.new("RGBA", size)) as canvas:
                            layer.draw(canvas, i)
                            under = overlay.composite(under, np.asarray(canvas))
                    yield under

        begin, seconds = first / args.fps, count / args.fps
        sound = {"path": work / "lyrics/work/audio/clip.wav", "start": begin, "duration": seconds,
                 "length": min(seconds, timing["audio_seconds"] - begin), "fade_in": 0, "fade_out": 0, "pad": True}
        clip = root / "preview.mp4"
        with closing(frames()) as stream:
            encode.write_video(clip, stream, size, args.fps, 18, count, sound)
        progress("3/3  映像と音声を照合")
        checks = probe.check_video(clip, width=size[0], height=size[1], fps=args.fps, frames=count, audio=True, audio_s=seconds, bt709=True)
        require(checks["pass"], f"試写動画の技術検査に失敗しました（{checks['failures']}）")
        _tidy(work)
        result = {"video": str(Path(out) / "preview.mp4"), "sha256": sha256(clip), "size": list(size), "fps": args.fps, "frames": count,
                  "range": {"first_frame": first, "start_s": begin, "seconds": seconds, "total_frames": total},
                  "lyrics_sha256": sha256(args.lyrics), "background_sha256": sha256(video),
                  "review": "unreviewed", "technical_pass": True, "accepted": False}
        if notes:
            result["notes"] = notes
        atomic_json(root / "result.json", result)
    return result


def _tidy(work):
    """元の音源と歌詞の複製は残さない。この試写だけのフォルダーなので、作ったものを全部消す。"""
    import shutil

    shutil.rmtree(work)
