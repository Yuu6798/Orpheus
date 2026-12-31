"""Check FFmpeg features used by the local lyric-video path, without touching any media."""
import re
import subprocess

from ..io import input_error


def _features(binary, kind, timeout):
    result = subprocess.run([str(binary), "-hide_banner", "-nostdin", "-" + kind], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        return None
    found = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1] == "=":
            continue
        flags, names = parts[:2]
        if kind == "formats":
            if flags in {"D", "E", "DE"}:
                for flag in flags:
                    found.update(f"{flag}:{name}" for name in names.split(","))
        elif re.fullmatch(r"[A-Z.]{2,8}", flags):
            found.add(names)
    return found or None


def check_ffmpeg(binary, *, finishing=True, timeout=3.0):
    """Check compiled-in names only. Never substitute another executable."""
    required = {
        "formats": {"D:rawvideo", "D:mov", "D:wav", "D:concat",
                    "E:rawvideo", "E:wav", "E:mp4", "E:ipod", "E:framecrc", "E:null"},
        "encoders": {"libx264", "rawvideo", "aac", "pcm_s16le"},
        "decoders": {"h264", "rawvideo", "aac", "pcm_s16le"},
        "filters": {"format", "scale", "setparams", "afade", "aresample"},
    }
    if finishing:  # gate tail reads mono PCM floats for a checked render.
        required["formats"].add("E:f32le")
        required["encoders"].add("pcm_f32le")
    missing, unknown = [], []
    for kind, features in required.items():
        try:
            enabled = _features(binary, kind, timeout)
        except (OSError, subprocess.TimeoutExpired):
            enabled = None
        if enabled is None:
            unknown.append(kind)
        elif absent := features - enabled:
            missing.append(f"{kind} ({', '.join(sorted(absent))})")
    if missing:
        return "fail", ("選択中の FFmpeg に必要な機能がありません。"
                        + "、".join(missing) + "。ORPHEUS_FFMPEG の指定を解除するか、対応版を指定してください。")
    if unknown:
        return "unknown", "FFmpeg の機能一覧を取得できません。" + "、".join(unknown)
    return "pass", "歌詞付き MV に必要な FFmpeg の形式・符号化・復号・フィルターの登録を確認しました。"


def require_ffmpeg(*, finishing, strict=False):
    from ..media import ffmpeg

    binary = ffmpeg()
    state, reason = check_ffmpeg(binary, finishing=finishing)
    if state == "fail" or (strict and state != "pass"):
        raise input_error(reason, id="ffmpeg", kind="dependency", status="blocked", code="DEPENDENCY_ERROR",
                          evidence={"path": str(binary), "status": state})
