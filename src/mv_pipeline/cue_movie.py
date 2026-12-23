"""Stream one checked cue sheet to a preview. No intermediate PNG sequences."""

import math
import wave
from contextlib import closing

import numpy as np
from PIL import Image

from . import cue_base, encode, media
from .cli_commands._sequence import new_directory
from .cli_commands.cue_editor import _check
from .cli_commands.lipsync import _place
from .cli_commands.lyric_motion import _painter, _phrase, _tiles
from .fx import overlay, probe
from .io import PipelineError, atomic_json, read_json, sha256
from .lipsync import LipSync
from .mouth_sprites import Sprites
from .mouth_track import MouthPose, MouthTrack
from .sheet import find_font
from .song_runtime import require_ffmpeg
from .validate import require


def _seconds(path):
    """Use the actual PCM sample count. A forged or truncated tail must not lead to a long render."""
    try:
        with media.pcm_wav(path) as pcm, wave.open(str(pcm), "rb") as audio:
            count, rate = audio.getnframes(), audio.getframerate()
            channels, width = audio.getnchannels(), audio.getsampwidth()
            require(channels in (1, 2) and width in (2, 3, 4) and 1 <= rate <= 384000 and count > 0,
                    "モノラルかステレオの 16・24・32 bit PCM WAV を指定してください")
            audio.setpos(count - 1)
            require(len(audio.readframes(1)) == channels * width, "WAV の末尾まで読み取れません")
            return count / rate
    except (EOFError, wave.Error, OSError) as exc:
        raise PipelineError("音源を読み取れません。WAV・FLAC・MP3 などの音声ファイルを指定してください（WAV は 16・24・32 bit PCM）") from exc


# Generated previews often differ by about one frame after muxing. Larger gaps stay errors.
LENGTH_TOLERANCE_FRAMES = 1


def _clock(args, base, end):
    fps = args.fps if args.fps is not None else base["fps"]
    require(1 <= fps <= 240, "1 秒あたりのコマ数を 1〜240 の範囲で指定してください")
    audio_s = _seconds(args.audio) if args.audio else None
    # Floating point products just above an integer must not add a blank frame.
    wanted = max(1, math.ceil(math.nextafter((audio_s or end) * fps, 0)))
    adjust = None
    if args.frames is not None:
        require(1 <= args.frames <= 86400 * fps, "コマ数は 1 コマ以上、86400 秒以内で指定してください")
        if base["frames"] is not None:
            require(args.frames == base["frames"], "指定したコマ数と背景動画のコマ数が違います")
        frames = args.frames
    elif base["frames"] is not None:
        frames = base["frames"]
        if audio_s is not None:
            delta = wanted - frames
            if delta and abs(delta) <= LENGTH_TOLERANCE_FRAMES:
                output = max(frames, wanted)
                adjust = {
                    "video_frames": frames,
                    "audio_frames": wanted,
                    "output_frames": output,
                    "held_frames": max(0, output - frames),
                    "video_seconds": frames / fps,
                    "audio_seconds": audio_s,
                    "tolerance_frames": LENGTH_TOLERANCE_FRAMES,
                    "method": "hold_last_frame" if output > frames else "keep_video_pad_audio",
                }
                frames = output
    else:
        frames = wanted
    require(1 <= frames <= 86400 * fps, "書き出す範囲は 1 コマ以上、86400 秒以内にしてください")
    duration = frames / fps
    if audio_s is not None:
        require(frames == wanted or (adjust is not None and frames == adjust["output_frames"] and frames >= wanted),
                "音源に合わせて動画の長さを確認してください。音源の終わりを含む最後のコマまでが必要です。"
                f"（音源 {audio_s:.6f} 秒、映像 {duration:.6f} 秒）")
    limit = audio_s if audio_s is not None else duration
    require(end <= limit + 1e-8, f"台本の最後（{end:.6f} 秒）が音源または映像の終わり（{limit:.6f} 秒）を超えています")
    return fps, frames, audio_s, adjust


def _pose(args, size, fps, frames, notes):
    if not notes:
        require(not (args.mouth or args.mouth_track or args.strength != 1),
                "発音のない台本では口の位置や強さを指定できません")
        return None
    require(0 <= args.strength <= 1, "発音の強さは 0〜1 で指定してください")
    if args.mouth_track:
        track = MouthTrack(read_json(args.mouth_track), frames=frames, fps=fps)
        require(track.size == size, "口の位置の台本と背景の寸法が違います")
        return track.sample
    require(args.mouth, "発音があります。口の位置と幅を --mouth X Y WIDTH または --mouth-track で指定してください")
    x, y, width = args.mouth
    require(0 <= x < size[0] and 0 <= y < size[1] and 4 <= width <= max(size),
            "口角の中点は背景の内側、口の幅は 4 ピクセル以上で背景の長辺以内にしてください")
    pose = MouthPose(x, y, width, 0)
    return lambda index: pose


def _letters(rows, size, font):
    phrases = [_phrase(row, *size) for row in rows if "glyphs" in row]
    if not phrases:
        require(not font, "文字のない台本ではフォントを指定できません")
        return [], None, None
    chars = {c for motion, *_ in phrases for c in motion.text}
    local = any(not c.isascii() for c in chars)
    path = find_font(font) if font or local else None
    require(not local or path, "日本語などの文字を表示できるフォントが見つかりません。文字を収録したフォント（.ttf・.ttc・.otf）を、"
            "画面では「フォント」の欄、命令では --font で指定してください")
    try:
        return phrases, _painter(path, chars), path
    except (ValueError, OSError) as exc:
        raise PipelineError(f"歌詞を表示できるフォントを指定してください（{exc}）") from exc


def _slice(args, frames, fps):
    """--range の秒を、全編と同じコマの番号の範囲にする。省けば全編。"""
    if getattr(args, "range", None) is None:
        return 0, frames
    start, stop = args.range
    require(math.isfinite(start) and math.isfinite(stop) and 0 <= start < stop, "--range には 0 以上の開始と、それより後の終了を秒で指定してください")
    first = math.floor(math.nextafter(start * fps, math.inf))
    last = min(frames, math.ceil(math.nextafter(stop * fps, 0)))
    require(first < last, f"--range が映像の長さ（{frames / fps:.3f} 秒）の外です")
    return first, last - first


def _part_of_base(base, first, count):
    """途中から count コマ。動画は先頭から復号して読み飛ばすので、コマの番号は全編と同じ。"""
    if base["frames"] is None:
        yield from overlay._base_frames(base, count)
        return
    start = min(first, base["frames"] - 1)          # 足りない 1 コマは、全編と同じく最終コマを保つ
    reader = overlay._VideoReader(base["path"], base["size"], "rgb24", base.get("matrix"), start)
    frame = None
    try:
        for index in range(first, first + count):
            if index < base["frames"]:
                frame = reader.read()
            elif frame is None:
                frame = reader.read()
            yield frame
    finally:
        reader.close()


def _held_base_frames(base, frames):
    """Read the base, then hold the last decoded frame when a 1-frame pad was recorded."""
    available = base["frames"]
    if available is None or frames <= available:
        with closing(overlay._base_frames(base, frames)) as stream:
            yield from stream
        return
    last = None
    with closing(overlay._base_frames(base, available)) as stream:
        for frame in stream:
            last = frame
            yield frame
    if last is None:
        raise PipelineError("背景動画の最終コマを読めません")
    held = last.copy()
    for _ in range(frames - available):
        yield held.copy()


def _preview(base, frames, fps, voice, pose_at, strength, phrases, paint, progress, sprites=None, first=None):
    """Match the separate PNG layers, including rounding after each blend."""
    size = tuple(base["size"])
    every = max(1, min(round(fps), frames // 40))
    unseen = set(range(len(phrases)))
    if first is not None:      # 区間の試写では、区間の中で終わる文字列だけを確かめる
        unseen = {i for i, (motion, *_) in enumerate(phrases) if first / fps <= motion.glyphs[0] and motion.stop <= (first + frames) / fps}
    if sprites and first:      # 口の絵の「続けて出す最小のコマ数」は、直前までの選び方で決まる
        for i in range(first):
            sprites.pick(voice.weights(i / fps, strength=strength), i / fps)
        sprites.used = {}
    source = _held_base_frames(base, frames) if first is None else _part_of_base(base, first, frames)
    with closing(source) as stream:
        for i, under in enumerate(stream, first or 0):
            if (i - (first or 0)) % every == 0:
                progress(f"[cue movie] {i - (first or 0)}/{frames} コマ")
            t = i / fps
            pose = pose_at(i) if pose_at else None
            weights = voice.weights(t, strength=strength) if pose_at else None
            cel = sprites.pick(weights, t) if sprites else None
            if pose is not None:
                with closing(Image.new("RGBA", size)) as mouth:
                    _place(mouth, weights, pose, cel)
                    under = overlay.composite(under, np.asarray(mouth))
            if phrases:
                with closing(Image.new("RGBA", size)) as layer:
                    for index, phrase in enumerate(phrases):
                        for tile, x, y in _tiles(phrase, paint, t):
                            left, top = round(x), round(y)
                            layer.alpha_composite(tile, (left, top))
                            if index in unseen:
                                box = tile.getbbox()
                                if (box and left + box[0] < size[0] and top + box[1] < size[1]
                                        and left + box[2] > 0 and top + box[3] > 0):
                                    unseen.remove(index)
                    under = overlay.composite(under, np.asarray(layer))
            yield under
    require(not unseen, "描画範囲に現れない文字列があります。文字の位置・時刻を確認してください"
            f"（文字列 {sorted(i + 1 for i in unseen)}）")
    progress(f"[cue movie] {frames}/{frames} コマ")


def run(args, progress):
    progress("1/5  発音と文字の台本を確認")
    if args.fps is not None:
        require(1 <= args.fps <= 240, "1 秒あたりのコマ数を 1〜240 の範囲で指定してください")
    rows = read_json(args.timing)
    if isinstance(rows, list) and rows and all(isinstance(r, dict) and "mora" not in r and "glyphs" not in r for r in rows):
        raise PipelineError("行ごとの時刻は「前の試写」に使います。ここでは発音か文字を含む cues.edited.json を選んでください")
    letters, count = _check(rows)
    notes = [note for row in rows for note in row.get("mora", ())]
    end = max([n[2] for n in notes] + [r.get("stop", r.get("end")) for r in rows if "glyphs" in r])
    with new_directory(args.out) as root:
        progress("2/5  背景と音源の長さを確認")
        require_ffmpeg(finishing=False)
        image = args.base.suffix.lower() in overlay.IMAGE_SUFFIXES
        source, adjusted = args.base, None
        if getattr(args, "prepare_base", False):
            source, adjusted = cue_base.prepare(args.base, root, positioned=any(letters))
            if adjusted:
                progress(f"[cue movie] 背景を整えました（{cue_base.describe(adjusted)}）")
        base = overlay.describe_base(source, 24 if image and args.fps is None else args.fps)
        size = tuple(base["size"])
        require(all(2 <= d <= 8192 and d % 2 == 0 for d in size),
                "背景の幅と高さには 2〜8192 の偶数が必要です")
        if image:
            with Image.open(source) as still:
                require(not getattr(still, "is_animated", False), "背景には静止画または固定 fps の動画を指定してください")
                if still.has_transparency_data:
                    require(still.convert("RGBA").getchannel("A").getextrema()[0] == 255,
                            "透過部分のある背景は、不透明な静止画にしてから指定してください")
                require(still.getexif().get(274, 1) == 1, "背景の回転情報を画像に反映してから指定してください")
        fps, total, audio_s, length_adjust = _clock(args, base, end)
        first, frames = _slice(args, total, fps)
        partial = getattr(args, "range", None) is not None
        progress("3/5  口の位置と文字を準備")
        pose_at = _pose(args, size, fps, total, notes)
        phrases, paint, font = _letters(rows, size, args.font)
        sprites = None
        if folder := getattr(args, "sprites", None):
            require(pose_at, "口の絵を使うには、発音のある台本と口の位置が必要です")
            sprites = Sprites(folder, [row for row in rows if row.get("mora")], hold=args.sprite_hold,
                              strength=args.strength)
        sound = None
        if args.audio:
            sound = {"path": args.audio.resolve(), "start": 0, "duration": frames / fps, "length": audio_s,
                     "fade_in": 0, "fade_out": 0, "pad": True}
            if partial:
                sound.update(start=first / fps, length=max(1 / 48000, min(frames / fps, audio_s - first / fps)))
        video = root / "preview.mp4"
        progress("4/5  口形と文字を映像に合成")
        stream = _preview(base, frames, fps, LipSync(notes), pose_at, args.strength, phrases, paint, progress, sprites,
                          first if partial else None)
        with closing(stream):
            encode.write_video(video, stream, size, fps, overlay.DEFAULT_CRF, frames, sound)
        progress("5/5  試写動画の映像と音声を照合")
        checks = probe.check_video(video, width=size[0], height=size[1], fps=fps, frames=frames,
                                   audio=bool(sound), audio_s=frames / fps if sound else None, bt709=True)
        require(checks["pass"], f"試写動画の技術検査に失敗しました（{checks['failures']}）")
        atomic_json(root / "cues.json", rows)
        result = {
            "project": str(args.out), "video": str(args.out / video.name), "sha256": sha256(video),
            "size": list(size), "fps": fps, "frames": frames, "audio": bool(sound), "audio_seconds": audio_s,
            "rows": len(rows), "mora": count, "glyphs": sum(map(len, letters)), "font": font,
            "mouth": args.mouth, "mouth_track": bool(args.mouth_track), "strength": args.strength,
            "base_sha256": base["sha256"], "review": "unreviewed", "technical_pass": True, "accepted": False,
            "length_adjust": length_adjust, **({"sprites": sprites.summary()} if sprites else {}),
            **({"range": {"first_frame": first, "start_s": first / fps, "seconds": frames / fps, "total_frames": total}} if partial else {}),
            **({"base_adjust": adjusted} if adjusted else {}),
        }
        atomic_json(root / "result.json", result)
        progress("[finish] 3/3 試写版を保存")
    return result
