"""書き出しの形式（既定の H.264 8 bit BT.709 以外）。encode.write_video に output=resolve(...) を渡したときだけ使う。

    output = resolve({"format": "hevc-10", "encoder": "auto", "color": "pq"})   既定と同じ指定なら None（従来の経路のまま）
    output.command(...)                    ffmpeg の引数
    output.pack(image)                     1 コマ（表示の値の uint8 か 0..255 の float32 か 16 bit の uint16。(H, W, 3) か、アルファつきの (H, W, 4) straight）→ pipe へ書くバイト列
    expected(output)                       probe.check_video の color に渡す画素の形と色のタグ
    survey()                               この PC で実際に符号化できた形式とハードウェア（mv fx encoders）

色: 入力は fx・dance の表示の値（sRGB で符号化した BT.709 の原色）。color ごとの変換は次だけで、SDR の絵を HDR の入れ物へ写すもの
（白 = 203 cd/m²、BT.2408 の基準白。0..1 を超える輝度は engine が持たないので、明るい所が伸びるわけではない）:

    bt709   そのまま（従来と同じ印）。10 bit 以上の形式では float のまま 16 bit に丸めて渡す
    p3      BT.709 → Display P3（D65）の原色へ。伝達は sRGB、行列は BT.709
    pq      線形へ戻し、BT.2020 の原色へ直し、白を 203 cd/m² として SMPTE ST 2084（HDR10）
    hlg     同じ絵を、1000 cd/m² の表示を仮定した BT.2100 HLG（白が 75% の信号になる）

exr は連番のフォルダ（000001.exr …。線形の half float。音は入らない）。ハードウェアは一覧に名前があるだけでは使えないので、
小さな絵を実際に符号化して確かめ、使えなければ理由つきで止める（黙ってソフトウェアへ切り替えない。auto だけが使えるものを選ぶ）。
"""
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import media
from .io import PipelineError

DEFAULT = {"format": "h264", "encoder": "software", "color": "bt709"}
COLORS = ("bt709", "p3", "pq", "hlg")
HARDWARE = ("nvenc", "amf", "qsv", "videotoolbox")
SDR_WHITE_NITS = 203.0            # encode_colors と同じ値
_TAGS = {"bt709": ("bt709", "bt709", "bt709"), "p3": ("bt709", "smpte432", "iec61966-2-1"),          # 行列・原色・伝達
         "pq": ("bt2020nc", "bt2020", "smpte2084"), "hlg": ("bt2020nc", "bt2020", "arib-std-b67")}


@dataclass(frozen=True)
class Format:
    codec: str            # libx264 など（ffmpeg の名前）
    family: str           # h264・hevc・av1・prores・dnxhr・vp9・ffv1・exr
    pix_fmt: str
    depth: int
    suffix: str
    options: tuple = ()
    alpha: bool = False
    hdr: bool = False     # pq・hlg・p3 で書ける形式か（印を入れられるもの）
    audio: tuple = ("-c:a", "pcm_s24le")


_X265 = ("-tag:v", "hvc1")
_AAC = ("-c:a", "aac", "-b:a", "192k")
FORMATS = {
    "h264": Format("libx264", "h264", "yuv420p", 8, ".mp4", audio=_AAC),
    "h264-10": Format("libx264", "h264", "yuv420p10le", 10, ".mp4", audio=_AAC),
    "h264-422-10": Format("libx264", "h264", "yuv422p10le", 10, ".mp4", audio=_AAC),
    "h264-444": Format("libx264", "h264", "yuv444p", 8, ".mp4", audio=_AAC),
    "hevc": Format("libx265", "hevc", "yuv420p", 8, ".mp4", _X265, audio=_AAC),
    "hevc-10": Format("libx265", "hevc", "yuv420p10le", 10, ".mp4", _X265, hdr=True, audio=_AAC),
    "hevc-422-10": Format("libx265", "hevc", "yuv422p10le", 10, ".mp4", _X265, hdr=True, audio=_AAC),
    "av1": Format("libaom-av1", "av1", "yuv420p", 8, ".mp4", ("-cpu-used", "6", "-row-mt", "1"), audio=_AAC),
    "av1-10": Format("libaom-av1", "av1", "yuv420p10le", 10, ".mp4", ("-cpu-used", "6", "-row-mt", "1"), hdr=True, audio=_AAC),
    "prores-hq": Format("prores_ks", "prores", "yuv422p10le", 10, ".mov", ("-profile:v", "3", "-vendor", "apl0")),
    "prores-4444": Format("prores_ks", "prores", "yuva444p10le", 10, ".mov", ("-profile:v", "4", "-vendor", "apl0", "-alpha_bits", "16"), alpha=True),
    "dnxhr-hqx": Format("dnxhd", "dnxhr", "yuv422p10le", 10, ".mov", ("-profile:v", "dnxhr_hqx")),
    "dnxhr-444": Format("dnxhd", "dnxhr", "yuv444p10le", 10, ".mov", ("-profile:v", "dnxhr_444")),
    "vp9-alpha": Format("libvpx-vp9", "vp9", "yuva420p", 8, ".webm", ("-b:v", "0", "-row-mt", "1", "-auto-alt-ref", "0"), alpha=True,
                        audio=("-c:a", "libopus", "-b:a", "192k")),
    "ffv1": Format("ffv1", "ffv1", "gbrp16le", 16, ".mkv", ("-level", "3", "-g", "1", "-slices", "4"), audio=("-c:a", "flac")),
    "exr": Format("exr", "exr", "gbrpf32le", 32, "", ("-format", "half", "-compression", "zip1"), alpha=False),
}
_HARDWARE_PIX = {8: "nv12", 10: "p010le"}      # ハードウェアは 4:2:0 だけを使う


def _quality(encoder, crf):
    """crf に当たる品質の指定。目盛りは符号化器ごとに違うので、同じ数でも同じ画質にはならない。"""
    if encoder == "nvenc":
        return ["-rc", "vbr", "-cq", str(crf), "-b:v", "0", "-preset", "p6"]
    if encoder == "amf":
        return ["-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf), "-quality", "quality"]
    if encoder == "qsv":
        return ["-global_quality", str(max(1, crf)), "-preset", "slower"]
    return ["-q:v", str(max(1, min(100, round(100 - crf * 100 / 51))))]


@dataclass(frozen=True)
class Output:
    name: str
    form: Format
    encoder: str          # software か HARDWARE のどれか（auto は resolve が決める）
    color: str

    @property
    def codec(self):
        return self.form.codec if self.encoder == "software" else f"{self.form.family}_{self.encoder}"

    @property
    def pix_fmt(self):
        return self.form.pix_fmt if self.encoder == "software" else _HARDWARE_PIX[self.form.depth]

    @property
    def deep(self):
        """8 bit を超える形式か（呼び出し側が float の画を渡す意味があるか）。"""
        return self.form.depth > 8

    def record(self):
        return {"format": self.name, "encoder": self.encoder, "color": self.color, "codec": self.codec, "pix_fmt": self.pix_fmt}

    def target(self, path):
        """書き出し先の拡張子を形式のものにした Path（exr はフォルダ）。"""
        path = Path(path)
        return path.with_suffix(self.form.suffix)

    def command(self, out_path, size, fps, crf, n_frames, audio=None, preset="medium"):
        from .encode import audio_filter
        width, height = size
        raw = "gbrpf32le" if self.name == "exr" else ("rgba64le" if self.form.alpha else "rgb48le")
        rate = str(float(fps)).removesuffix(".0")
        command = [media.ffmpeg(), "-y", "-hide_banner", "-nostdin", "-loglevel", "warning", "-f", "rawvideo", "-pix_fmt", raw,
                   "-s", f"{width}x{height}", "-framerate", rate, "-i", "pipe:0"]
        if self.name == "exr":
            if audio:
                raise PipelineError("format exr は音を入れられません。音は別に渡してください（audio を外すか、ほかの形式にしてください）")
            return [*command, "-map", "0:v:0", "-c:v", "exr", *self.form.options, "-pix_fmt", "gbrpf32le", "-frames:v", str(n_frames),
                    str(Path(out_path) / "%06d.exr")]
        if audio and audio.get("silent"):
            command += ["-f", "lavfi", "-t", f"{audio['duration']:.6f}", "-i", "anullsrc=r=48000:cl=stereo"]
        elif audio:
            command += ["-ss", f"{audio['start']:.6f}", "-t", f"{audio.get('length', audio['duration']):.6f}", "-i", str(audio["path"])]
        matrix, primaries, transfer = _TAGS[self.color]
        command += ["-map", "0:v:0"] + (["-map", "1:a:0"] if audio else [])
        steps = ["format=gbrp16le"] if self.name == "ffv1" else [
            f"scale=out_color_matrix={'bt2020' if matrix == 'bt2020nc' else matrix}:out_range=tv", f"format={self.pix_fmt}",
            f"setparams=color_primaries={primaries}:color_trc={transfer}:colorspace={matrix}:range=tv"]
        command += ["-vf", ",".join(steps), "-sws_flags", "accurate_rnd+full_chroma_int+full_chroma_inp", "-c:v", self.codec]
        command += self._rate(crf, preset)
        if self.name != "ffv1":
            command += ["-colorspace", matrix, "-color_primaries", primaries, "-color_trc", transfer, "-color_range", "tv"]
        if audio:
            command += ["-af", audio_filter(audio), *self.form.audio, "-ar", "48000", "-ac", "2"]
        command += ["-frames:v", str(n_frames)]
        if self.form.suffix in (".mp4", ".mov"):
            command += ["-movflags", "+faststart+write_colr"]
        else:
            command += ["-fflags", "+bitexact"]       # Matroska の乱数の ID を入れず、同じコマなら同じファイルにする
        return [*command, str(out_path)]

    def _rate(self, crf, preset):
        if self.encoder != "software":
            return [*self.form.options, *_quality(self.encoder, crf)]
        family = self.form.family
        if family == "h264":
            # Windows の x264 は、送る間隔で結果が揺れるため、既定の経路と同じく CPU に依らない計算にする
            return ["-preset", preset, "-crf", str(crf), "-x264-params", "cpu-independent=1"]
        if family == "hevc":
            matrix, primaries, transfer = _TAGS[self.color]
            params = ["log-level=error", f"colorprim={primaries}", f"transfer={transfer}", f"colormatrix={matrix}", "range=limited"]
            if self.color == "pq":
                # 原色は BT.2020 の入れ物、最大輝度は白 = 203 cd/m²（この絵で最も明るい値）。平均の最大は測らないので 0（不明）
                params += ["hdr10=1", "repeat-headers=1", f"max-cll={int(SDR_WHITE_NITS)}\\,0",
                           "master-display=G(8500\\,39850)B(6550\\,2300)R(35400\\,14600)WP(15635\\,16450)L(10000000\\,50)"]
            return ["-preset", preset, "-crf", str(crf), *self.form.options, "-x265-params", ":".join(params)]
        if family in ("av1", "vp9"):
            return ["-crf", str(crf), *(["-b:v", "0"] if family == "av1" else []), *self.form.options]
        return list(self.form.options)       # prores・dnxhr・ffv1 は profile が品質を決める（crf は使わない）

    def pack(self, image):
        import numpy as np

        from .encode_colors import convert, decode
        channels = 4 if self.form.alpha else 3
        if image.ndim != 3 or image.shape[2] not in ((3, 4) if self.form.alpha else (3,)):
            raise PipelineError(f"format {self.name} に渡す画は {channels} チャンネルにしてください（{image.shape}）")
        rgb = image[..., :3].astype(np.float32) / np.float32(65535.0 if image.dtype == np.uint16 else 255.0)
        if self.name == "exr":
            linear = decode(np.clip(rgb, 0.0, None))
            return np.ascontiguousarray(np.stack([linear[..., 1], linear[..., 2], linear[..., 0]])).astype("<f4", copy=False)
        coded = convert(np.clip(rgb, 0.0, 1.0), self.color)
        out = np.empty((*image.shape[:2], channels), dtype="<u2")
        out[..., :3] = (np.clip(coded, 0.0, 1.0) * np.float32(65535.0) + np.float32(0.5)).astype(np.uint16)
        if self.form.alpha:
            out[..., 3] = 65535 if image.shape[2] == 3 else (
                image[..., 3] if image.dtype == np.uint16 else (image[..., 3].astype(np.float32) * np.float32(257.0) + np.float32(0.5)).astype(np.uint16))
        return out


# ---- 選択と確認 ---------------------------------------------------------------

def add_arguments(parser):
    """書き出しの形式の引数（fx timeline render・fx render・dance render・overlay で共通）。"""
    parser.add_argument("--format", choices=list(FORMATS), help="output format (default h264: 8-bit BT.709 yuv420p; the others are optional)")
    parser.add_argument("--encoder", choices=["software", "auto", *HARDWARE],
                        help="software (default), auto (first hardware encoder that works here, else software) or one hardware family")
    parser.add_argument("--color", choices=COLORS, help="bt709 (default), p3, pq (HDR10 container) or hlg; needs hevc-10, hevc-422-10 or av1-10")


def check(settings):
    """組み合わせの誤りを止め、既定値を埋めた {format, encoder, color} を返す（ffmpeg は呼ばない）。"""
    settings = {**DEFAULT, **{k: v for k, v in (settings or {}).items() if v is not None}}
    unknown = set(settings) - set(DEFAULT)
    if unknown or settings["format"] not in FORMATS or settings["color"] not in COLORS or \
            settings["encoder"] not in ("software", "auto", *HARDWARE):
        raise PipelineError(f"書き出しの形式を確認してください: {settings}（format は {', '.join(FORMATS)}）")
    form = FORMATS[settings["format"]]
    if settings["color"] != "bt709" and not form.hdr:
        usable = ", ".join(name for name, item in FORMATS.items() if item.hdr)
        raise PipelineError(f"color {settings['color']} は {usable} の形式で使います（{settings['format']} は BT.709 だけ）")
    if settings["encoder"] not in ("software", "auto") and not _hardware_capable(form):
        raise PipelineError(f"format {settings['format']} はハードウェアの符号化に対応していません（h264・hevc・hevc-10・av1・av1-10 の 4:2:0 だけ）")
    return settings


def _hardware_capable(form):
    return form.family in ("h264", "hevc", "av1") and form.pix_fmt in ("yuv420p", "yuv420p10le") and (form.family, form.depth) != ("h264", 10)


def resolve(settings):
    """設定 → Output。既定（h264・software・bt709）なら None（従来の経路のまま）。"""
    settings = check(settings)
    if settings == DEFAULT:
        return None
    form, encoder = FORMATS[settings["format"]], settings["encoder"]
    if encoder == "auto":
        encoder = next((name for name in HARDWARE if _hardware_capable(form)
                        and trial(f"{form.family}_{name}", _HARDWARE_PIX[form.depth]) is None), "software")
        if encoder == "software" and settings["format"] == "h264" and settings["color"] == "bt709":
            return None
    output = Output(settings["format"], form, encoder, settings["color"])
    problem = trial(output.codec, output.pix_fmt)
    if problem is not None:
        raise PipelineError(f"この PC の ffmpeg では {output.codec} を使えません（{problem}）。mv fx encoders で使えるものを確かめるか、"
                            f"--encoder software にしてください")
    return output


@lru_cache(maxsize=64)
def _trial(executable, codec, pix_fmt):
    command = [executable, "-hide_banner", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x384:r=24:d=0.25",
               "-pix_fmt", pix_fmt, "-c:v", codec]
    if codec == "dnxhd":
        command += ["-profile:v", "dnxhr_444" if "444" in pix_fmt else "dnxhr_hqx"]
    if codec == "libaom-av1":
        command += ["-cpu-used", "8"]
    try:
        result = subprocess.run([*command, "-f", "null", "-"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)[:200]
    if result.returncode == 0:
        return None
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    return (lines[0] if lines else f"終了コード {result.returncode}")[:240]


def trial(codec, pix_fmt):
    """小さな絵を実際に符号化してみて、できれば None、できなければ理由。結果は同じ ffmpeg の間だけ覚える。"""
    return _trial(media.ffmpeg(), codec, pix_fmt)


def expected(output):
    """check_video の color に渡す、形式ごとの画素の形とタグ（復号して見える名前）。"""
    if output is None:
        return None
    matrix, primaries, transfer = _TAGS[output.color]
    pix = {"nv12": "yuv420p", "p010le": "yuv420p10le", "yuva444p10le": "yuva444p12le", "yuva420p": "yuv420p"}.get(output.pix_fmt, output.pix_fmt)
    if output.name == "ffv1":
        return {"pix_fmt": "gbrp16le"}
    # DNxHR の映像の流れは行列だけを持つ。残りの印は入れ物（colr）に書く
    return {"pix_fmt": pix, "range": "tv", "matrix": matrix, "primaries": primaries, "transfer": transfer}


def survey():
    """形式ごと・ハードウェアごとに、この PC で実際に符号化できたか。"""
    formats = {}
    for name, form in FORMATS.items():
        entry = {"codec": form.codec, "pix_fmt": form.pix_fmt, "suffix": form.suffix or "folder", "alpha": form.alpha,
                 "color": list(COLORS) if form.hdr else ["bt709"], "problem": trial(form.codec, form.pix_fmt)}
        if _hardware_capable(form):
            entry["hardware"] = {hw: trial(f"{form.family}_{hw}", _HARDWARE_PIX[form.depth]) or "ok" for hw in HARDWARE}
        formats[name] = {"usable": entry["problem"] is None, **entry}
    return {"ffmpeg": media.ffmpeg(), "formats": formats}
