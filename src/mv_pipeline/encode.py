"""BT.709 の H.264 書き出しと音の切り出し（ffmpeg）。cv2 を使わない共通の部品。

fx・dance・overlay・timeline・clips の書き出しと、`mv deliver` が同じ書式（libx264 / bt709 / tv / yuv420p / AAC 192k・48kHz）で書く。

    write_video(out, frames, size, fps, crf, n_frames, audio=None, log_path=None)   任意のフレーム列を書く（一時名 → 成功時だけ置き換え）
    ffmpeg_command(out, size, fps, crf, n_frames, audio=None)                       その ffmpeg の引数
    audio_filter(audio)                                                             音のフェードと詰め（afade・apad）

ほかの形式（10 bit・HEVC・AV1・ProRes・DNxHR・アルファ・EXR・ハードウェア）は encode_formats.resolve の結果を output に渡したときだけ使う。

ffmpeg は media.ffmpeg()（ORPHEUS_FFMPEG、実行可能な imageio-ffmpeg 同梱版、PATH の順）。fx の指紋（fx.fingerprint）はこのファイルも含む。
fx/render.py からも同じ名前で使える（以前の置き場所）。
"""
import os
import shlex
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import media, process
from .io import PipelineError

FADE_IN_S = 0.02
FADE_OUT_S = 0.25
AUDIO_BITRATES = ("128k", "192k", "256k", "320k")
VIDEO_PRESETS = ("medium", "fast", "faster")


def ffmpeg_command(out_path, size, fps, crf, n_frames, audio=None, preset="medium"):
    if preset not in VIDEO_PRESETS:
        raise PipelineError(f"映像の圧縮設定は {', '.join(VIDEO_PRESETS)} から指定してください")
    width, height = size
    # :g の既定 6 桁では 24000/1001 が 23.976 になる。整数表記は保ち、小数は往復できる桁で渡す。
    rate = str(float(fps)).removesuffix(".0")
    # -thread_queue_size は付けない。FFmpeg 9.1 で出力（mux）専用のオプションになり、入力 pipe:0 の前に置くと
    # 「cannot be applied to input url pipe:0」で書き出しが止まる（9.0 までは入力にも付けられた。付けても外しても書く中身は同じ）
    command = [media.ffmpeg(), "-y", "-hide_banner", "-nostdin", "-loglevel", "warning",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-framerate", rate, "-i", "pipe:0"]
    if audio and audio.get("silent"):
        command += ["-f", "lavfi", "-t", f"{audio['duration']:.6f}", "-i", "anullsrc=r=48000:cl=stereo"]
    elif audio:
        command += ["-ss", f"{audio['start']:.6f}", "-t", f"{audio.get('length', audio['duration']):.6f}", "-i", str(audio["path"])]
    command += ["-map", "0:v:0"] + (["-map", "1:a:0"] if audio else [])
    # ffmpeg 7.1（imageio-ffmpeg 同梱の Windows 版など）はフレームの色属性が出力オプションより優先されるため、setparams でも付ける
    command += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                "-sws_flags", "accurate_rnd+full_chroma_int",
                "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    if sys.platform == "win32":
        # 同じ RGB を pipe に送る間隔だけで x264 の結果が揺れた（Windows 同梱 9.0.2）。
        # スレッド数や特定の命令セットを固定せず、CPU 依存の近似計算を避ける。
        command += ["-x264-params", "cpu-independent=1"]
    if audio:
        bitrate = str(audio.get("bitrate", "192k"))
        if bitrate not in AUDIO_BITRATES:
            raise PipelineError(f"音声ビットレートは {', '.join(AUDIO_BITRATES)} から指定してください: {bitrate}")
        command += ["-af", audio_filter(audio), "-c:a", "aac", "-b:a", bitrate, "-ar", "48000", "-ac", "2"]
    command += ["-frames:v", str(n_frames), "-movflags", "+faststart", str(out_path)]
    return command


def audio_filter(audio):
    """音声のフィルタ。length・fade_in・fade_out・pad・silent は dance だけが使う（無ければ fx の既定どおり全区間に掛ける）。"""
    if audio.get("silent"):
        return "anull"
    length = audio.get("length", audio["duration"])
    fade_in = min(audio.get("fade_in", FADE_IN_S), length / 2)
    fade_out = min(audio.get("fade_out", FADE_OUT_S), length / 2)
    steps = [f"afade=t=in:st=0:d={fade_in:.4f}"] if fade_in > 0 else []
    steps += [f"afade=t=out:st={length - fade_out:.4f}:d={fade_out:.4f}"] if fade_out > 0 else []
    steps += [f"apad=whole_dur={audio['duration']:.6f}"] if audio.get("pad") else []
    return ",".join(steps) or "anull"


def partial_path(out_path):
    """write_video が書き出しの間に使う一時ファイル（<stem>.part<suffix>）。書き終えると out_path へ移し、失敗すると消す。"""
    out_path = Path(out_path)
    return out_path.with_name(f"{out_path.stem}.part{out_path.suffix}")


def _open_log(log_path):
    """ffmpeg の警告の書き先。log_path が無ければ、失敗の説明に使う一時ファイル。"""
    if not log_path:
        return tempfile.TemporaryFile()
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    return open(log_path, "a+b")


def _discard(partial):
    if partial.is_dir():
        shutil.rmtree(partial, ignore_errors=True)
    elif partial.exists():
        partial.unlink()


def _install(partial, out_path):
    """書き終えたものを最終名にする。連番のフォルダ（exr）は、前のフォルダを退けてから置き換える。"""
    if partial.is_dir() and out_path.is_dir():
        shutil.rmtree(out_path)
    os.replace(partial, out_path)


def write_video(out_path, frames, size, fps, crf, n_frames, audio=None, log_path=None, *, preset="medium", output=None):
    """フレーム列 (uint8 H×W×3) を n_frames ちょうど書く。-shortest は使わない。

    audio: None または {"path", "start", "duration"}（audio_for が作る）。dance は length・fade_in・fade_out・pad・silent も渡す。
    output: encode_formats.resolve の結果。None（既定）なら H.264 8 bit BT.709。渡したときは、表示の値 0..255 の float32 と、
    アルファのある形式では (H, W, 4) のコマも受ける。
    一時名 (<stem>.part<suffix>) に書き、ffmpeg が成功し枚数が揃ったときだけ out_path へ置き換える。
    戻り値: {"frames", "command", "seconds"}。ffmpeg の警告と実行行は log_path に追記する。
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(out_path)
    if output is None:
        command = ffmpeg_command(partial, size, fps, crf, n_frames, audio, preset)
    else:
        command = output.command(partial, size, fps, crf, n_frames, audio, preset)
        _discard(partial)
        if output.name == "exr":
            partial.mkdir()
    started = time.monotonic()
    written = 0
    error = None
    try:
        with _open_log(log_path) as log:
            log.write(f"$ {shlex.join(command)}\n".encode())
            log.flush()
            with process.Stream(command, stderr=log, writing=True, log_path=log_path) as proc:
                for image in frames:
                    if output is None:
                        if image.shape != (size[1], size[0], 3) or image.dtype != np.uint8:
                            raise PipelineError(f"frame {written}: expected uint8 {size[1]}x{size[0]}x3, got {image.dtype} {image.shape}")
                        buf = image if image.flags.c_contiguous else np.ascontiguousarray(image)
                    else:
                        if image.shape[:2] != (size[1], size[0]):
                            raise PipelineError(f"frame {written}: expected {size[1]}x{size[0]}, got {image.dtype} {image.shape}")
                        buf = output.pack(image)
                    try:
                        proc.write(buf.data)
                    except OSError as exc:
                        # Windows ではパイプの書き込み先が閉じたときに OSError(22) になる場合もある。
                        error = f"ffmpeg へ {written + 1} 枚目を送れませんでした（{exc}）"
                        break
                    written += 1
                try:
                    code = proc.wait()
                except OSError as exc:
                    # 小さな動画では最後の flush で初めて切断に気付くことがある。
                    error = error or f"ffmpeg への送信を完了できませんでした（{exc}）"
                    code = None
            if error is None and code != 0:
                error = f"ffmpeg が終了コード {code} で失敗しました"
            if error is None and written != n_frames:
                error = f"フレーム数が合いません（{written} 枚 / 期待 {n_frames} 枚）"
            if error:
                log.flush()
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - 2500))
                tail = log.read().decode("utf-8", "replace")
                raise PipelineError(f"{error}。ffmpeg の出力:\n{tail}")
        _install(partial, out_path)
    finally:
        _discard(partial)
    return {"frames": written, "command": command, "seconds": round(time.monotonic() - started, 3)}
