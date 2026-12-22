"""圧縮した音源（FLAC・MP3・M4A・Opus・動画の音など）を PCM の WAV にそろえる（`mv audio wav` と、grid・hits・gate の声の道具の読み込み）。

    mv audio wav SOURCE --out song.wav [--bits 24] [--force]

ほかの道具（歌詞付き MV の下書きや story など）には PCM の WAV だけを受け取るものがある。最初に一度この命令で WAV にし、後の工程は全部その
WAV を使えば、道具ごとに復号の仕方が違って時刻がずれることがない。サンプリング周波数とチャンネル数は変えない。

- soundfile（libsndfile）で読める音源（WAV・FLAC・OGG・MP3）は、grid・hits・声の道具では今までどおり直接読む（値が変わらない）。
  読めないもの（M4A など。soundfile が無いときも）だけ、FFmpeg で一時の WAV（32 ビット浮動小数）に直してから読む。
- MP3・AAC・Opus は、圧縮で頭に余分な標本が付く。FFmpeg は記録があれば取り除くが、記録の無いファイルでは数十 ms 遅れることがある。元の WAV が
  あるなら、それを使う。
"""
import contextlib
import tempfile
import wave
from pathlib import Path

from ..io import PipelineError, run_captured, sha256
from . import files

CODECS = {16: "pcm_s16le", 24: "pcm_s24le", 32: "pcm_s32le"}


def _convert(source, target, codec):
    from .. import media
    result = run_captured([media.ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(source), "-map", "0:a:0", "-vn",
                           "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", codec, "-f", "wav", str(target)], binary=True)
    if result.returncode != 0 or not Path(target).is_file():
        message = result.stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise PipelineError(f"音源を読めません（{Path(source).name}）: {message or 'FFmpeg が失敗しました'}")
    media._plain_pcm_header(target)     # 24・32 bit の見出しは、そのままでは Python 3.11 の wave が読めない


def _soundfile():
    try:
        import soundfile
    except (ModuleNotFoundError, OSError):       # 無い、または libsndfile を読み込めない
        return None
    return soundfile


def _direct(path):
    """直接読める形式か。soundfile があればそれで、無ければ標準の wave で確かめる。"""
    soundfile = _soundfile()
    try:
        if soundfile is not None:
            soundfile.info(str(path))
        else:
            with wave.open(str(path), "rb"):
                pass
    except (RuntimeError, wave.Error, EOFError):
        return False
    return True


@contextlib.contextmanager
def readable(path):
    """soundfile（無ければ標準の wave）で読める音源のパス。読めない形式なら、終わるまでの間だけ一時の WAV にする。"""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"音源が見つかりません: {path}")
    if _direct(path):
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="orpheus-audio-") as folder:
        target = Path(folder) / "decoded.wav"
        _convert(path, target, "pcm_f32le" if _soundfile() is not None else "pcm_s32le")     # 標準の wave は浮動小数の WAV を読めない
        yield target


def run(source, out, bits=24, force=False):
    """`mv audio wav`。"""
    path, _, _, inputs = files.source(source, ".wav")
    out = Path(out)
    if bits not in CODECS:
        raise PipelineError(f"--bits は {'・'.join(map(str, CODECS))} のどれかにしてください: {bits!r}")
    if out.suffix.lower() != ".wav":
        raise PipelineError(f"--out は .wav にしてください: {out}")
    files.refuse_inputs(out, inputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as folder:
        temporary = Path(folder) / "decoded.wav"
        _convert(path, temporary, CODECS[bits])
        with wave.open(str(temporary), "rb") as stream:
            rate, channels, count = stream.getframerate(), stream.getnchannels(), stream.getnframes()
        if not count:
            raise PipelineError(f"音がありません: {path.name}")
        digest, state = sha256(temporary), "written"
        if out.exists():
            if sha256(out) == digest:
                state = "unchanged"
            elif not force:
                raise PipelineError(f"{out} は中身の違うファイルとして既にあります。置き換えるなら --force を付けてください")
        if state == "written":
            temporary.replace(out)
    return {"out": str(out), "state": state, "sha256": digest, "source_sha256": sha256(path), "sample_rate": rate, "channels": channels,
            "bits": bits, "samples": count, "duration_s": count / rate}
