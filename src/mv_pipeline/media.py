import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from .io import PipelineError, input_error, run, run_captured
from .validate import require


def ffmpeg():
    from .ffmpeg_runtime import resolve_ffmpeg
    resolution = resolve_ffmpeg(probe=True)
    if resolution["path"] is None:
        raise input_error(f"FFmpeg を使用できません。実行ファイルの場所を確認してください（{resolution['error']}）", id="ffmpeg",
                          kind="dependency", status="blocked", code="DEPENDENCY_ERROR",
                          evidence=resolution)
    return resolution["path"]


def video_packets(path):
    """最初の映像の time base と各パケットの (pts, 長さ)。B フレームのある映像では表示順とは限らない。"""
    result = run_captured([ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
                           "-c", "copy", "-f", "framecrc", "-"])
    base = re.search(r"^#tb 0: (\d+)/(\d+)", result.stdout, re.MULTILINE)
    try:
        packets = [(int(row[2]), int(row[3])) for line in result.stdout.splitlines()
                   if line and not line.startswith("#") for row in [line.split(",")]]
        if (result.returncode or base is None or not packets or int(base[1]) == 0
                or max(t + n for t, n in packets) <= min(t for t, _ in packets)):
            raise ValueError
        return Fraction(int(base[1]), int(base[2])), packets
    except (ValueError, IndexError, ZeroDivisionError):
        raise PipelineError(f"{Path(path).name} の映像の時刻を読み取れません: {result.stderr.strip()[-300:]}") from None


def constant_frame_rate(path):
    """1 コマ 1 パケットで一定間隔の動画の (コマ数, fps)。表示用に丸められた fps は使わない。"""
    unit, packets = video_packets(path)
    times = sorted(t for t, _ in packets)
    span = max(t + length for t, length in packets) - times[0]
    # 1 ms など粗い time base で丸められる一定 fps も受け付ける。半コマのずれは許さない。
    step = span / len(times)
    if (any(b <= a for a, b in zip(times, times[1:]))
            or any(abs((t - times[0]) - i * step) > min(1, step * 0.49) for i, t in enumerate(times))):
        raise PipelineError("一定 fps の動画が必要です。mv fx clips の normalize_bt709 で一定 fps に揃えてください")
    return len(times), float(len(times) / (unit * span))


def node():
    return os.environ.get("ORPHEUS_NODE") or shutil.which("node") or "node"


def normalize(source, output, start, duration):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.wav")
    args = [ffmpeg(), "-y", "-i", source, "-ss", str(start)]
    if duration is not None:
        args += ["-t", str(duration)]
    args += ["-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", temporary]
    run(args, output.parent / "normalize.log")
    with wave.open(str(temporary)) as stream:
        require(stream.getnframes() > 0, "切り出した区間に音声がありません。開始時刻と長さを確認してください。", id="range", kind="argument",
                evidence={"start_s": start, "duration_s": duration})
        metadata = {"sample_rate": stream.getframerate(), "sample_count": stream.getnframes(),
                    "duration_s": stream.getnframes() / stream.getframerate()}
    os.replace(temporary, output)
    return metadata


def _plain_pcm_header(path):
    """FFmpeg が書いた WAV の見出しの種別を、拡張形式から普通の PCM に直す。音のデータは変えない。

    FFmpeg は 24 bit の PCM を拡張形式（0xFFFE）で書くが、Python 3.11 の wave はそれを読めない（3.12 から読める）。
    """
    with open(path, "r+b") as stream:
        head = stream.read(60)
        # 位置 20 が種別、44 からの 16 byte が中身の種類（先頭の 2 byte が 1 なら整数の PCM）
        if head[12:16] == b"fmt " and head[20:22] == b"\xfe\xff" and head[44:46] == b"\x01\x00":
            stream.seek(20)
            stream.write(b"\x01\x00")


def decode_wav(source: str | Path, target: str | Path, codec: str) -> subprocess.CompletedProcess:
    """音源を FFmpeg で WAV にする（失敗の扱いは呼ぶ側）。途中の壊れも失敗にし、元のタグは入れない（同じ音なら同じバイトになる）。"""
    done = run_captured([ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(source), "-map", "0:a:0", "-vn",
                         "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", codec, "-f", "wav", str(target)],
                        binary=True)
    if done.returncode == 0 and Path(target).is_file():
        _plain_pcm_header(target)
    return done


@contextmanager
def pcm_wav(path):
    """標準の wave で読める PCM の WAV のパス。MP3・FLAC・M4A などは、終わるまでの間だけ一時の WAV（24 bit）にする。

    WAV はそのまま渡す（値も時刻も変わらない）。音として読めないものもそのまま渡し、以前と同じ案内を呼ぶ側に任せる。サンプリング周波数と
    チャンネル数は変えない。圧縮した音源は頭の余白の扱いで元の WAV と数十 ms ずれることがあるので、元の WAV があるならそれを使う。
    """
    path = Path(path)
    try:
        with wave.open(str(path), "rb"):
            pass
        direct = True
    except (wave.Error, EOFError):
        direct = False
    if direct:
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="orpheus-audio-") as folder:
        target = Path(folder) / "decoded.wav"
        yield target if decode_wav(path, target, "pcm_s24le").returncode == 0 and target.is_file() else path


def _seconds(value):
    return f"{float(value):.6f}"


def _ffmpeg_probe(path):
    """FFmpeg だけで調べた映像と音声の構造。ffprobe の JSON と同じ欄の名前と型にする（数値の多くは文字列）。

    コマ数・開始・長さは表示の丸めた値ではなく、復号せずに読んだ全パケットの時刻から求める。AAC の先頭に付く無音のように
    捨てる印（F の 0x4）の付いたパケットは開始に数えない。
    """
    result = run_captured([ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v?", "-map", "0:a?",
                           "-c", "copy", "-f", "framecrc", "-"], default_timeout=120)
    headers: dict[int, dict[str, str]] = {}
    packets: dict[int, list[tuple[int, int, bool]]] = {}
    try:
        for line in result.stdout.splitlines():
            if found := re.match(r"#(\w+) (\d+):\s*(.*)", line):
                headers.setdefault(int(found[2]), {})[found[1]] = found[3].strip()
            elif line and not line.startswith("#"):
                row = line.split(",")
                flags = re.search(r"\bF=0x([0-9A-Fa-f]+)", line)
                packets.setdefault(int(row[0]), []).append((int(row[2]), int(row[3]), bool(flags and int(flags[1], 16) & 4)))
        if result.returncode or not headers:
            raise ValueError
        streams = [_stream_record(index, headers[index], packets.get(index, [])) for index in sorted(headers)]
    except (KeyError, ValueError, IndexError, ZeroDivisionError):
        raise input_error(f"{Path(path).name} の映像と音声を読み取れません: {result.stderr.strip()[-300:] or '対応する流れがありません'}",
                          id="media", path=path) from None
    pixels = run_captured([ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)], default_timeout=120).stderr
    formats = re.findall(r"Stream #0:\d+[^\n]*?: Video: [^\n]*?, ([a-z0-9]+)(?:\([^)]*\))?, \d+x\d+", pixels)
    for stream, pixel in zip((s for s in streams if s["codec_type"] == "video"), formats):
        stream["pix_fmt"] = pixel
    return {"streams": streams, "format": {"filename": str(path)}, "probed_with": "ffmpeg"}


def _stream_record(index, header, packets):
    kind, unit = header["media_type"], Fraction(header["tb"])
    record = {"index": index, "codec_name": header["codec_id"], "codec_type": kind, "time_base": header["tb"]}
    if packets:
        kept = [p for p in packets if not p[2]] or packets
        start = min(t for t, _, _ in kept)
        length = (max(t + n for t, n, _ in kept) - start) * unit
        record.update(start_time=_seconds(start * unit), duration=_seconds(length), nb_frames=str(len(packets)))
        if kind == "video" and length > 0:
            rate = Fraction(len(packets)) / length
            record["avg_frame_rate"] = f"{rate.numerator}/{rate.denominator}"
    if kind == "video":
        width, height = header["dimensions"].split("x")
        record.update(width=int(width), height=int(height))
    elif kind == "audio":
        layout = header.get("channel_layout_name", "")
        channels = {"mono": 1, "stereo": 2}.get(layout)
        if channels is None:
            found = re.match(r"(\d+)(?: channels|\.(\d+))", layout)
            channels = int(found[1]) + int(found[2] or 0) if found else None
        record.update(sample_rate=header["sample_rate"], channels=channels, channel_layout=layout)
    return record


def probe(path):
    """映像と音声の構造。既定は fx と同じく FFmpeg だけを使う。ORPHEUS_FFPROBE を指定したときだけ、その ffprobe の結果を返す。"""
    configured = os.environ.get("ORPHEUS_FFPROBE")
    if not configured:
        return _ffmpeg_probe(path)
    return json.loads(run([configured, "-v", "error", "-show_streams", "-show_format", "-of", "json", path], default_timeout=120))


def verify_video(path, audio_path, render):
    import numpy as np
    info = probe(path)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    audios = [s for s in info["streams"] if s["codec_type"] == "audio"]
    require(len(videos) == len(audios) == 1, "動画には映像と音声のストリームが 1 本ずつ必要です。")
    video, audio = videos[0], audios[0]
    require((video["width"], video["height"]) == (render["width"], render["height"]), "書き出した映像の幅か高さが設定と一致しません。")
    numerator, denominator = map(int, video["avg_frame_rate"].split("/"))
    require(math.isclose(numerator / denominator, render["fps"]), "書き出した映像のフレームレートが設定と一致しません。")
    require(int(video["nb_frames"]) == render["duration_frames"], "書き出した映像のコマ数が設定と一致しません。")
    require(audio["channels"] == 2, "書き出した音声がステレオではありません。")
    # AAC stores 1024-sample packets. Record the actual sample rate and tolerance.
    tolerance = 1 / render["fps"] + 1024 / int(audio["sample_rate"])
    expected = render["duration_frames"] / render["fps"]
    require(abs(float(audio["duration"]) - expected) <= tolerance, "書き出した音声の長さが設定と一致しません。")
    require(abs(float(video.get("start_time", 0))) < tolerance and abs(float(audio.get("start_time", 0))) < tolerance, "書き出した映像または音声の開始時刻が 0 秒からずれています。")
    run([ffmpeg(), "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], Path(path).with_suffix(".decode.log"))
    with tempfile.TemporaryDirectory() as folder:
        decoded = Path(folder) / "decoded.wav"
        run([ffmpeg(), "-y", "-v", "error", "-i", path, "-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", decoded])
        def samples(p):
            with wave.open(str(p)) as stream:
                return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(float).reshape(-1, 2) / 32768
        original, encoded = samples(audio_path), samples(decoded)
        length = min(len(original), len(encoded))
        require(abs(len(original) - len(encoded)) / 48000 <= tolerance, "動画から読み取った音声の長さが元の音源と一致しません。")
        dropouts = []
        energy_ratios = []
        for start in range(0, length, 12000):
            end = min(length, start + 12000)
            before = float(np.sqrt(np.mean(original[start:end] ** 2)))
            after = float(np.sqrt(np.mean(encoded[start:end] ** 2)))
            if before > 0.001:
                energy_ratios.append(after / before)
                if after < before * 0.05:
                    dropouts.append(start / 48000)
        require(not dropouts, f"元の音源にあった音が抜けています。該当区間を確認してください（{dropouts}）")
        # A zero-lag correlation tests placement without requiring lossy PCM equality.
        flat_a, flat_b = original[:length].ravel(), encoded[:length].ravel()
        norm = float(np.linalg.norm(flat_a) * np.linalg.norm(flat_b))
        correlation = float(np.dot(flat_a, flat_b) / norm) if norm > 1e-8 else None
        require(correlation is None or correlation > 0.85, f"音源の取り違えか音ずれが疑われます（相関係数 {correlation}）。")
    return {"technical_pass": True, "accepted": False, "human_review": "pending", "streams": info["streams"],
            "duration_tolerance_s": tolerance, "audio_correlation": correlation,
            "dropout_times_s": dropouts, "min_energy_ratio": min(energy_ratios, default=None)}
