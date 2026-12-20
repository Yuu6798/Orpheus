import json
import math
import os
import re
import shutil
import tempfile
import wave
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from .io import REPO, PipelineError, input_error, run, run_captured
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


@lru_cache(maxsize=8)
def _ffprobe_cached(env_ffprobe, env_node, env_path):
    configured = env_ffprobe or shutil.which("ffprobe")
    if configured:
        return configured, False
    # Remotion ships a pinned platform-specific ffprobe binary.
    if not (REPO / "renderer/tool-path.mjs").is_file():
        raise input_error("ffprobe が必要です。PATH に追加するか、ORPHEUS_FFPROBE に実行ファイルを指定してください。",
                          id="ffprobe", kind="dependency", status="missing", code="DEPENDENCY_ERROR")
    return run([node(), REPO / "renderer/tool-path.mjs", "ffprobe"], cwd=REPO, default_timeout=30).strip(), True


def _probe_selection():
    return _ffprobe_cached(os.environ.get("ORPHEUS_FFPROBE"), os.environ.get("ORPHEUS_NODE"), os.environ.get("PATH"))


def ffprobe():
    return _probe_selection()[0]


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
        require(stream.getnframes() > 0, "切り出した区間に音声がありません。開始時刻と長さを確認してください。")
        metadata = {"sample_rate": stream.getframerate(), "sample_count": stream.getnframes(),
                    "duration_s": stream.getnframes() / stream.getframerate()}
    os.replace(temporary, output)
    return metadata


def probe(path):
    from orpheus_catalog.runtime import remotion_probe_env

    executable, remotion = _probe_selection()
    env = remotion_probe_env(executable) if remotion else {}
    args = [executable, "-v", "error", "-show_streams", "-show_format", "-of", "json", path]
    return json.loads(run(args, default_timeout=120, extra_env=env))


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
