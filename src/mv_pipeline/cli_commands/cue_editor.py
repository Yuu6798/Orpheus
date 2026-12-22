"""Build a local editor for separately timed mora and glyphs."""
import json
import math
import wave
from pathlib import Path

from ..io import read_json
from ..lipsync import LipSync
from ..media import pcm_wav
from ._sequence import new_directory
from .lyric_motion import _phrase


def _cue_editor_parser(commands):
    parser = commands.add_parser("cue-editor", help="発音と文字の時刻を聴きながら別々に編集",
                                 description="発音と文字の時刻を別々に動かせるローカルの編集画面を作る。")
    parser.add_argument("timing", type=Path, help="歌詞の glyphs または発音の mora を含む台本の JSON")
    parser.add_argument("--fps", type=float, default=24, help="1コマ移動の基準（既定 24）")
    parser.add_argument("--audio", type=Path, help="試聴用に音声を出力先へコピーする（16・24・32 bit PCM WAV。MP3・FLAC などは WAV に直して入れる）")
    parser.add_argument("--out", type=Path, required=True, help="新しい出力フォルダー")


def _check(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("歌詞の glyphs または発音の mora を含む台本の配列を指定してください")
    notes, glyphs = [], []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("mora", []), list):
            raise ValueError(f"{i} 行目の mora は配列で指定してください")
        if "glyphs" not in row and not row.get("mora"):
            raise ValueError(f"{i} 行目に glyphs または mora が必要です")
        notes.extend(row.get("mora", []))
        if "glyphs" in row:
            # The actual canvas dimensions and font are checked at render time.
            try:
                motion, *_ = _phrase(row, 8192, 8192)
            except ValueError as exc:
                raise ValueError(f"{i} 行目の文字設定を確認してください。{exc}") from exc
            glyphs.append(list(motion.text))
        else:
            glyphs.append([])
    LipSync(notes)
    times = (v for _, a, b in notes for v in (a, b))
    if any(t > 86400 for t in times) or any(
        row.get("stop", row.get("end")) > 86400 for row in rows if "glyphs" in row
    ):
        raise ValueError("編集する時刻は 86400 秒以内で指定してください")
    return glyphs, len(notes)


def _copy_audio(source, dest, checkpoint):
    """Keep only PCM data. Downsample the envelope as we copy the audio in chunks."""
    import numpy as np

    peaks = []
    try:
        with wave.open(str(source), "rb") as track:
            channels, width = track.getnchannels(), track.getsampwidth()
            rate, count = track.getframerate(), track.getnframes()
            if (channels not in (1, 2) or width not in (2, 3, 4) or not 1 <= rate <= 384000
                    or not 0 < count * channels * width <= 0xffffffff - 36):
                raise ValueError("音源にはモノラルまたはステレオの 16・24・32 bit PCM WAV を指定してください")
            # Limit the graph to 100 bins per second and 180,000 bins per song.
            stride = max(math.ceil(rate / 100), math.ceil(count / 180000))
            remaining = count
            with wave.open(str(dest), "wb") as clip:
                clip.setparams(track.getparams())
                while remaining:
                    if checkpoint:
                        checkpoint()
                    n = min(remaining, stride * max(1, 65536 // stride))
                    chunk = track.readframes(n)
                    if len(chunk) != n * channels * width:
                        raise ValueError("音源の末尾まで読み取れません")
                    clip.writeframesraw(chunk)
                    # Fold from the signed high byte so 24-bit PCM and the most
                    # negative sample in each format have the correct magnitude.
                    octets = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, width)
                    amplitude = octets[:, -1].view(np.int8).astype(np.int64)
                    for byte in range(width - 2, -1, -1):
                        amplitude = (amplitude << 8) + octets[:, byte]
                    absolute = np.abs(amplitude)
                    peaks.extend(np.maximum.reduceat(absolute, np.arange(0, n * channels, stride * channels)).tolist())
                    remaining -= n
    except (EOFError, wave.Error) as exc:
        raise ValueError("音源を 16・24・32 bit PCM WAV で開けません") from exc
    scale = max(1, max(peaks))
    return {"duration": count / rate, "interval": stride / rate,
            "peaks": [round(value * 100 / scale) for value in peaks]}


def cue_editor_command(args, *, checkpoint=None):
    if not math.isfinite(args.fps) or not 1 <= args.fps <= 240:
        raise ValueError("--fps は 1〜240 の有限の数値で指定してください")
    rows = read_json(args.timing)
    letters, count = _check(rows)
    with new_directory(args.out) as root:
        audio = None
        if args.audio:
            with pcm_wav(args.audio) as pcm:
                audio = _copy_audio(pcm, root / "audio.wav", checkpoint)
        data = {"rows": rows, "letters": letters, "fps": args.fps, "audio": audio}
        public = Path(__file__).resolve().parents[1]
        template = (public / "cue_editor.html").read_text(encoding="utf-8")
        script = (public / "cue_editor.mjs").read_text(encoding="utf-8")
        payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        page = template.replace("/* ORPHEUS_SCRIPT */", script).replace("__ORPHEUS_DATA__", payload.replace("<", "\\u003c"))
        (root / "edit.html").write_text(page, encoding="utf-8", newline="\n")
        if checkpoint:
            checkpoint()
    return {"editor": str(args.out / "edit.html"), "rows": len(rows), "fps": args.fps,
            "glyphs": sum(map(len, letters)), "mora": count, "audio_copied": audio is not None}
