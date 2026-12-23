"""動画の構造検査（technical_pass）。ffmpeg だけを使い、ffprobe には依存しない。

CI の runner や Windows の PATH には ffprobe が無いことが多く、ffmpeg は imageio-ffmpeg 同梱版へ
フォールバックできる（media.ffmpeg）。そのため `ffmpeg -i`（ストリーム行の読み取り）と
`ffmpeg -progress`（全復号のフレーム数と尺）で同じ情報を取る。

    check_video(path, width=…, height=…, fps=…, frames=…, audio=…, audio_s=…, bt709=True)
        -> {"pass": bool, "failures": [理由…], "decode_ok", "frames", "video": {…}, "audio": {…} | None}

これは**構造検査**であり、絵の良し悪し・同期精度・作品としての採用を判定しない（accept とは別物）。
"""
import math
import re
import tempfile
from pathlib import Path

import numpy as np

from .. import media, process
from ..io import PipelineError, RecoveryError, run_captured

_VIDEO = re.compile(r"Stream #\d+:\d+[^\n]*?: Video: (?P<codec>[\w-]+)[^\n]*?, (?P<pix>[a-z0-9]+)"
                    r"(?:\((?P<tags>[^)]*)\))?, (?P<w>\d+)x(?P<h>\d+)")
_AUDIO = re.compile(r"Stream #\d+:\d+[^\n]*?: Audio: (?P<codec>[\w-]+)[^\n]*?, (?P<rate>\d+) Hz, (?P<layout>[^,\n]+)")
_FPS = re.compile(r"(?P<fps>\d+(?:\.\d+)?) fps")
_TBR = re.compile(r"(?P<fps>\d+(?:\.\d+)?) tbr")
_FIELD_ORDER = {"progressive", "tt", "bb", "tb", "bt"}
_CHANNELS = {"mono": 1, "stereo": 2}


def _color(tags):
    """`yuv420p(tv, bt709, progressive)` の括弧内 → {range, matrix, primaries, transfer}。

    行列・原色・伝達特性が同じなら ffmpeg は 1 語（bt709）で、違えば `bt709/unknown/unknown` で表示する。
    """
    out = {"range": None, "matrix": None, "primaries": None, "transfer": None}
    for token in (t.strip() for t in (tags or "").split(",")):
        if token in ("tv", "pc"):
            out["range"] = token
        elif token and token not in _FIELD_ORDER and out["matrix"] is None:
            parts = token.split("/")
            out["matrix"] = parts[0]
            out["primaries"] = parts[1] if len(parts) > 1 else parts[0]
            out["transfer"] = parts[2] if len(parts) > 2 else parts[0]
    return out


def _channels(layout):
    layout = layout.strip()
    if layout in _CHANNELS:
        return _CHANNELS[layout]
    match = re.match(r"(\d+) channels", layout)
    if match:
        return int(match.group(1))
    match = re.match(r"(\d+)\.(\d+)", layout)  # 5.1 など
    return int(match.group(1)) + int(match.group(2)) if match else None


def _ffmpeg(arguments):
    argv = [media.ffmpeg(), "-hide_banner", "-nostdin", *arguments]
    if arguments[:1] == ["-i"]:
        return run_captured(argv, default_timeout=120)
    return run_captured(argv)


def inspect(path, *, decoded_size=False):
    """ストリームの構造。decoded_size は先頭映像の自動回転を反映した復号後の寸法を返す。"""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"動画が見つかりません: {path.name}")
    args = ["-i", str(path)]
    if decoded_size:
        args.extend(["-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"])
    result = _ffmpeg(args)
    text = result.stderr  # 出力先なしの -i は終了コード 1 で、構造だけを stderr に出す
    displayed = None
    if decoded_size:
        # Read FFmpeg's output dimensions, not the encoded size or a version-specific rotation tag.
        text, _, output = text.rpartition("\nOutput #0,")
        displayed = _VIDEO.search(output)
        if result.returncode or not text or not displayed:
            raise PipelineError(f"復号後の動画サイズを確認できません。回転を画素に反映して書き出してください: {path.name}")
    video, audio = _VIDEO.search(text), _AUDIO.search(text)
    if not video:
        streams = [ln.strip() for ln in text.splitlines() if "Stream #" in ln]
        raise PipelineError(f"映像ストリームを読み取れません ({path.name}): {'; '.join(streams) or text.strip()[-300:]}")
    line = text[video.start():text.find("\n", video.start())]
    rate = _FPS.search(line) or _TBR.search(line)
    size = displayed or video
    info = {"video": {"codec": video["codec"], "pix_fmt": video["pix"], "width": int(size["w"]),
                      "height": int(size["h"]), "fps": float(rate["fps"]) if rate else None,
                      **_color(video["tags"])},
            "audio": None}
    if audio:
        info["audio"] = {"codec": audio["codec"], "sample_rate": int(audio["rate"]), "channels": _channels(audio["layout"])}
    return info


def alpha_decoder(path):
    """動画にアルファがあれば、アルファごと復号するために -i の前に付ける引数の並び（要らなければ空）。無ければ None。

    VP8・VP9 のアルファは別の流れに入っていて、ffmpeg の既定の復号器は黙って捨てる（pix_fmt にも出ない）。libvpx なら読める。"""
    from .overlay import has_alpha_pix_fmt
    video = inspect(path)["video"]
    if has_alpha_pix_fmt(video["pix_fmt"]):
        return []
    library = {"vp8": "libvpx", "vp9": "libvpx-vp9"}.get(video["codec"])
    if library and re.search(r"alpha_mode\s*:\s*1\b", _ffmpeg(["-i", str(path)]).stderr, re.IGNORECASE):
        return ["-c:v", library]
    return None


def media_seconds(path):
    """ファイルの尺（秒）。ffmpeg の情報の出力から読む。読めなければ None。"""
    found = re.search(r"Duration: (\d+):(\d+):([\d.]+)", _ffmpeg(["-i", str(path)]).stderr)
    return int(found[1]) * 3600 + int(found[2]) * 60 + float(found[3]) if found else None


def decode(path, stream):
    """stream ('v' | 'a') の最初のストリームを全復号する。{"ok", "frames", "seconds", "error"}。"""
    result = _ffmpeg(["-v", "error", "-xerror", "-progress", "pipe:1", "-nostats", "-i", str(path),
                      "-map", f"0:{stream}:0", "-f", "null", "-"])
    return _decode_status(result.stdout, result.stderr, result.returncode)


def _decode_status(progress, stderr, returncode):
    values = dict(line.split("=", 1) for line in progress.splitlines() if "=" in line)
    error = stderr.strip()
    ok = returncode == 0 and not error
    try:
        frames = int(values.get("frame", "0"))
        seconds = int(values.get("out_time_us", "0")) / 1e6
    except ValueError:
        frames, seconds, ok = 0, 0.0, False
    return {"ok": ok, "frames": frames, "seconds": seconds,
            "error": None if ok else (error[-400:] or f"ffmpeg が終了コード {returncode} で失敗しました")}


class RawFrames:
    """動画を ffmpeg で復号し、rawvideo を 1 コマずつ uint8 の shape（高さ, 幅, チャンネル）で読む。fx の compare（グリッド）と
    overlay（土台とレイヤー）の読み手の共通の部分。options は -i の後ろで -vf の前の引数、vf と pix_fmt は復号した絵の直し方と形、
    lead は読めなかったときの文言の頭、decoder は -i の前の引数（復号器の指定）。"""

    def __init__(self, path, shape, options, vf, pix_fmt, lead="", decoder=()):
        self.path, self.shape, self.lead = Path(path), shape, lead
        self.bytes_per_frame = shape[0] * shape[1] * shape[2]
        argv = [media.ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", *decoder, "-i", str(path), "-an", *options,
                "-vf", vf, "-pix_fmt", pix_fmt, "-f", "rawvideo", "pipe:1"]
        self.errors = tempfile.TemporaryFile()  # noqa: SIM115 （close() で閉じる）
        try:
            self.proc = process.Stream(argv, stderr=self.errors)
        except BaseException:
            self.errors.close()
            raise

    def read(self):
        data = self.proc.read(self.bytes_per_frame)
        while data is not None and len(data) < self.bytes_per_frame:
            more = self.proc.read(self.bytes_per_frame - len(data))
            if not more:
                break
            data += more
        if data is None or len(data) != self.bytes_per_frame:
            self.errors.seek(0)
            detail = self.errors.read()[-400:].decode("utf-8", "replace")
            raise PipelineError(f"{self.lead}{self.path.name} を復号できませんでした: {detail or '途中で終わりました'}")
        return np.frombuffer(data, dtype=np.uint8).reshape(self.shape)

    def close(self):
        try:
            self.proc.close()
        finally:
            self.errors.close()


def _select_expression(indices):
    # FFmpeg 9 rejects a flat chain of 101 eq() terms. Review sheets can request
    # 36 cut frames plus 3 frames for each of 36 lines. Limit expression depth
    # without dropping picks or running another decoder.
    if len(indices) <= 32:
        return "+".join(f"eq(n\\,{i})" for i in indices)
    mid = len(indices) // 2
    return f"({_select_expression(indices[:mid])})+({_select_expression(indices[mid:])})"


def _sampled_decode(path, width, height, picks, on_frame):
    """Count *every* frame on output 0 while tapping a few RGB samples on output 1."""
    indices = sorted(set(picks))
    if not all(type(i) is int and i >= 0 for i in indices) or on_frame is None:
        raise ValueError("抜粋には 0 以上のコマ番号と受取用の関数が必要です")
    select = _select_expression(indices)
    # Progress reports the first video output. Keep the null sink first and unfiltered.
    # A separate progress file avoids mixing text into RGB or masking decoder errors.
    with tempfile.TemporaryDirectory(prefix="orpheus-decode-") as tmp:
        progress = Path(tmp) / "progress.txt"
        options = ["-xerror", "-progress", str(progress), "-nostats", "-map", "0:v:0", "-f", "null", "-",
                   "-map", "0:v:0", "-fps_mode", "passthrough"]
        raw = RawFrames(path, (height, width, 3), options, f"select={select}", "rgb24")
        try:
            for index in indices:
                try:
                    frame = raw.read()
                except RecoveryError:
                    raise
                except PipelineError as error:
                    return {"ok": False, "frames": 0, "seconds": 0.0, "error": str(error)[:400]}
                on_frame(index, frame)
            if raw.proc.read(1):
                return {"ok": False, "frames": 0, "seconds": 0.0, "error": "指定外のコマを受け取りました"}
            status = raw.proc.wait()
            raw.errors.seek(0)
            errors = raw.errors.read(400).decode("utf-8", "replace")
            data = progress.read_text(encoding="utf-8") if progress.exists() else ""
            if not data.rstrip().endswith("progress=end"):
                errors = errors or "全編の復号完了を確認できません"
            return _decode_status(data, errors, status)
        finally:
            raw.close()


def check_video(path, *, width=None, height=None, fps=None, frames=None, audio=None, audio_s=None, bt709=False,
                fps_unreadable_ok=False, sample_frames=(), on_frame=None, color=None):
    """動画の構造検査。指定した項目だけを照合し、動画の不備は `failures` に集める。処理の時間切れは例外で伝える。

    fps:     期待 fps。動画から fps を読めないときは不合格。fps_unreadable_ok=True なら、読めないときだけ
             fps の照合を省く（読めた fps は従来どおり照合する。legacy が --fps 指定で期待枚数だけ照合するのに使う）。
    frames:  期待フレーム数。整数なら一致、(最小, 最大) ならその範囲（legacy の `-shortest` 許容）。
    audio:   True なら音声ストリームが必須、False なら不要、None なら問わない。
    audio_s: 復号した音声の尺（秒）の期待値。許容 = 1 フレーム + AAC の 1 パケット (1024 サンプル)。
    sample_frames: 抜粋するコマ番号。指定寸法と映像が一致した場合だけ on_frame(番号, RGB) を呼ぶ。
    bt709:   True なら fx の出力契約（bt709・tv・yuv420p のタグ）を要求する。
    color:   既定以外の形式（encode_formats.expected）の {pix_fmt, range, matrix, primaries, transfer}。渡すと bt709 の代わりに照合する。
    """
    failures = []
    try:
        info = inspect(path)
    except RecoveryError:  # 時間切れを動画の破損として記録しない。
        raise
    except PipelineError as error:  # 壊れた動画は例外でなく不合格として記録する（manifest に残す）
        return {"pass": False, "failures": [str(error)[:400]], "decode_ok": False, "frames": 0, "video": None, "audio": None}
    video, sound = info["video"], info["audio"]
    if sample_frames and (video["width"], video["height"]) == (width, height):
        run = _sampled_decode(path, width, height, sample_frames, on_frame)
    else:
        run = decode(path, "v")
    if not run["ok"]:
        failures.append(f"復号エラー: {run['error']}")
    if (width is not None and video["width"] != width) or (height is not None and video["height"] != height):
        failures.append(f"寸法が違います: {video['width']}x{video['height']}（期待 {width}x{height}）")
    if fps is not None and not (video["fps"] is None and fps_unreadable_ok) and (
            video["fps"] is None or not math.isclose(video["fps"], fps, rel_tol=2e-3)):
        failures.append(f"fps が違います: {video['fps']}（期待 {fps:g}）")
    if frames is not None:
        low, high = (frames, frames) if isinstance(frames, int) else frames
        if not low <= run["frames"] <= high:
            wanted = str(low) if low == high else f"{low}〜{high}"
            failures.append(f"フレーム数が違います: {run['frames']}（期待 {wanted}）")
    if color is not None:
        wrong = {key: video[key] for key, value in color.items() if video[key] != value}
        if wrong:
            failures.append(f"画素の形か色タグが {color} と違います: {wrong}")
    elif bt709 and (video["pix_fmt"], video["range"], video["matrix"], video["primaries"], video["transfer"]) != (
            "yuv420p", "tv", "bt709", "bt709", "bt709"):
        failures.append(f"色タグが bt709/tv/yuv420p ではありません: {video['pix_fmt']} {video['range']} "
                        f"{video['matrix']}/{video['primaries']}/{video['transfer']}")
    audio_report = None
    if audio is True and not sound:
        failures.append("音声ストリームがありません")
    elif audio is False and sound:
        failures.append("想定外の音声ストリームがあります")
    if sound:
        audio_report = dict(sound)
        sound_run = decode(path, "a")
        audio_report["decoded_s"] = round(sound_run["seconds"], 4)
        if not sound_run["ok"]:
            failures.append(f"音声の復号エラー: {sound_run['error']}")
        if audio_s is not None:
            tolerance = (1.0 / fps if fps else 1.0 / 24) + 1024 / sound["sample_rate"]
            audio_report["expected_s"] = round(audio_s, 4)
            audio_report["tolerance_s"] = round(tolerance, 4)
            if abs(sound_run["seconds"] - audio_s) > tolerance:
                failures.append(f"音声の尺が違います: {sound_run['seconds']:.3f} 秒（期待 {audio_s:.3f}±{tolerance:.3f}）")
    return {"pass": not failures, "failures": failures, "decode_ok": run["ok"], "frames": run["frames"],
            "video": video, "audio": audio_report}
