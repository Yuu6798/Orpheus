"""透過レイヤーの重ね合わせ（`mv overlay`。実験的。FX-LYRIC-1）。

    mv overlay --base 画像か動画 --layer 連番のフォルダか透過動画 [--layer …] [--audio 音] [--out DIR] [--fps 30] [--crf 18]
    mv overlay --base 画像か動画 --layers layers.json [--frames N] …     # レイヤーごとの設定（fx-overlay-layers/0.1）

layers.json（fx_overlay_layers.schema.json）では、レイヤーごとに次を決められる:
- first_frame / missing: 曲全体の番号で書いた連番から区間を取り出す（出力の 0 コマ目 = 番号 first_frame）。無いコマは止めるか透明。
- alpha（straight / premultiplied）・resize・opacity。
- image + start_s / end_s / fade_in_s / fade_out_s: 1 枚の透過画像を時刻を決めて重ねる（題字のカード。smoothstep で出入り）。
- style: 色づけ（tint × 輝度）・影・光彩・後光。表示用の値（sRGB の 0..255）の float の上で 後光 → 影 → 光彩 → 本体 の順に掛け、
  最後に 1 回だけ四捨五入する（実制作の重ねの式と同じ式・同じ順。長さは出力の短い辺を 1080 としたときの画素）。
  style・opacity・premultiplied・image の無いレイヤーだけのコマは、0.1 と同じ式（レイヤーごとに uint8 へ丸める）でバイト単位で同じ。

土台（1 枚の画像か動画）の上に、透過レイヤー（PNG 連番のフォルダか、アルファつきの動画）を指定した順に重ね、
fx の共通の書き出し（render.write_video。BT.709・tv・yuv420p の式と印）で H.264 にする。ffmpeg の引数は写さない。

- 重ね方: straight α（半透明の画素は光の色、アルファが 0 の画素は色を持たない）を前提に、sRGB の 8 bit の値のまま
  out = layer × α + under × (1 − α) で重ねる（線形化しない。Remotion の PNG 連番と同じ前提）。
- コマ数・fps・寸法が合わないものはエラー（勝手に合わせない）。土台が画像なら --fps が要り、コマ数はレイヤーから決まる。
- run（<out>/<run_id>/）に overlay.mp4・manifest.json・render.log を残し、index.json（台帳）に key → run_id を登録する。
  key は土台・各レイヤーの全コマ・音声の sha256 と設定から作る。同じ入力で成功済みなら再利用する（--force で作り直す）。
  manifest の overlay の欄は fx_overlay.schema.json（fx-overlay/0.2。contracts/ の外）で検証してから書く。
- 土台なし（transparent）: 背景を透明のまま、アルファつきの形式（prores-4444・vp9-alpha）へ書く。同じ重ねを黒と白の上で計算し、
  その差からアルファを、黒の上の値から色を求める（別の画の上に straight α で重ねると、直に重ねたものと同じになる。光彩のように
  下の画を明るくする仕上げは、下の画に依らない 1 つのアルファで近似する。黒の上は同じで、明るい画の上では足した光の分まで暗くなり得る）。
- 最後に probe.check_video（technical_pass）を通す。通らなければ run は failed。

書き出しは fx の render（cv2 を import する）にあるので fx extra が要る。style と resize も cv2 を使う。
"""
import hashlib
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import SpooledTemporaryFile

import numpy as np
from PIL import Image

from ..io import PipelineError, schema_lines, sha256
from . import probe, runs
from .codeprint import drawing
from .layering import (  # noqa: F401
    LAYERS_SCHEMA_PATH,
    LAYERS_VERSION,
    PLAIN,
    STYLE_DEFAULTS,
    apply_layer,
    apply_prepared,
    entry_options,
    natural_key,
    prepare_layer,
    validate_entries,
)
from .layering import check_fit as _check_fit
from .layering import fit as _fit
from .layering import frame_number as _frame_number
from .layering import has_alpha as _has_alpha
from .layering import normalize_style as _normalize_style
from .layering import opacity as _opacity
from .layering import read_rgba as _rgba

SCHEMA_VERSION = "fx-overlay/0.2"
SCHEMA_PATH = Path(__file__).with_name("fx_overlay.schema.json")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
FRAME_SUFFIXES = (".png", ".webp", ".tif", ".tiff")
DEFAULT_CRF = 18
_SPOOL_LIMIT = 4 * 1024 * 1024


# ---- 入力 -----------------------------------------------------------------------

def _is_image(path):
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def _image_size(path):
    with Image.open(path) as image:
        return image.size


def transparent_base(size, fps):
    """土台なし（背景は透明のまま）の土台の記録。"""
    if fps is None:
        raise PipelineError("--transparent のときは --fps を指定してください")
    return {"kind": "transparent", "path": "", "sha256": hashlib.sha256(b"").hexdigest(), "size": [int(v) for v in size], "fps": float(fps), "frames": None}


def describe_base(path, fps=None):
    """土台の {kind, path, sha256, size, fps, frames}。動画なら fps とコマ数は動画から、画像なら fps は引数（必須）。"""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"--base が見つかりません: {path}")
    if _is_image(path):
        if fps is None:
            raise PipelineError("--base が画像のときは --fps を指定してください（コマ数はレイヤーから決まります）")
        width, height = _image_size(path)
        return {"kind": "image", "path": str(path), "sha256": sha256(path), "size": [width, height], "fps": float(fps), "frames": None}
    info = probe.inspect(path)["video"]
    decoded = probe.decode(path, "v")
    if not decoded["ok"]:
        raise PipelineError(f"--base の動画を復号できません: {decoded['error']}")
    # 縦に撮った動画は、回転の情報を反映した寸法で読む。記録された寸法のまま読むと、コマの並びが崩れる
    info = probe.inspect(path, decoded_size=True)["video"]
    if info["fps"] is None:
        raise PipelineError(f"--base の動画から fps を読めません: {path.name}")
    if fps is not None and abs(float(fps) - info["fps"]) > 1e-3:
        raise PipelineError(f"--fps {fps:g} が --base の fps {info['fps']:g} と違います（土台が動画のときは動画の fps を使います）")
    return {"kind": "video", "path": str(path), "sha256": sha256(path), "size": [info["width"], info["height"]],
            "fps": float(info["fps"]), "frames": decoded["frames"], "matrix": info["matrix"]}


ALPHA_PIX_FMT_PREFIXES = ("rgba", "bgra", "argb", "abgr", "yuva", "gbrap", "ya")   # ffmpeg のアルファつき pix_fmt（gray など名前に a を含むだけのものは除く）


def has_alpha_pix_fmt(pix_fmt):
    return bool(pix_fmt) and pix_fmt.startswith(ALPHA_PIX_FMT_PREFIXES)


def describe_layer(path, options=None):
    """レイヤーの {kind, path, size, frames, sha256 | files, options}。

    連番: options の first_frame が無ければ並びの順の全コマ（各コマの名前と sha256。0.1 と同じ）。first_frame があれば
    ファイル名の最後の番号で引くので、使うコマ（出力のコマ数が決まった後に select_frames で選ぶ）だけを記録する。
    動画は全体の sha256。1 枚の画像（options の image）は、その sha256。"""
    options = {**PLAIN, **(options or {})}
    path = Path(path)
    if options.get("image"):
        if not path.is_file():
            raise PipelineError(f"レイヤーの画像が見つかりません: {path}")
        with Image.open(path) as image:
            if not _has_alpha(image):
                raise PipelineError(f"レイヤーの画像にアルファがありません（{image.mode}）: {path.name}。透過の PNG にしてください")
            size = list(image.size)
        return {"kind": "image", "path": str(path), "sha256": sha256(path), "size": size, "frames": None, "options": _record_options(options)}
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.is_file() and p.suffix.lower() in FRAME_SUFFIXES), key=natural_key)
        if not files:
            raise PipelineError(f"--layer のフォルダに連番（{'/'.join(FRAME_SUFFIXES)}）がありません: {path}")
        with Image.open(files[0]) as image:
            width, height = image.size
            if not _has_alpha(image):
                raise PipelineError(f"--layer の連番にアルファがありません（{image.mode}）: {files[0].name}。透過の PNG にしてください")
        layer = {"kind": "frames", "path": str(path), "size": [width, height], "frames": len(files), "options": _record_options(options)}
        if options["first_frame"] is None:
            layer["files"] = [{"name": p.name, "sha256": sha256(p)} for p in files]
        else:
            numbers = {}
            for p in files:
                number = _frame_number(p)
                if number in numbers:
                    raise PipelineError(f"連番の番号が重なっています: {numbers[number].name} と {p.name}（{number}）")
                numbers[number] = p
            layer["numbered"], layer["frames"] = numbers, None
        return layer
    if not path.is_file():
        raise PipelineError(f"--layer が見つかりません: {path}")
    if _is_image(path):
        raise PipelineError(f"--layer に 1 枚の画像は渡せません（連番のフォルダか透過動画にしてください。"
                            f"時刻を決めて重ねるなら --layers の image）: {path.name}")
    info = probe.inspect(path)["video"]
    decoded = probe.decode(path, "v")
    if not decoded["ok"]:
        raise PipelineError(f"--layer の動画を復号できません: {decoded['error']}")
    if not has_alpha_pix_fmt(info["pix_fmt"]):
        raise PipelineError(f"--layer の動画にアルファがありません（pix_fmt {info['pix_fmt']}）: {path.name}")
    layer = {"kind": "video", "path": str(path), "sha256": sha256(path), "size": [info["width"], info["height"]],
             "frames": decoded["frames"], "fps": info["fps"], "matrix": info["matrix"], "options": _record_options(options)}
    if options["first_frame"] is not None:
        layer["available"], layer["frames"] = decoded["frames"], None
    return layer


def _record_options(options):
    """記録に残すレイヤーの設定（style は既定値を埋めた形）。"""
    keep = {k: options[k] for k in ("first_frame", "missing", "alpha", "resize", "resize_space", "opacity") if k in options}
    for key in ("start_s", "end_s", "fade_in_s", "fade_out_s"):
        if options.get("image"):
            keep[key] = float(options.get(key, 0.0))
    keep["style"] = _normalize_style(options.get("style"))
    return keep


def select_frames(layer, n_frames):
    """first_frame の連番・動画で、出力の n_frames コマに使うコマを決める（無いコマは missing に従う）。"""
    options = layer["options"]
    first = options["first_frame"]
    if first is None or layer["kind"] == "image":
        return layer
    wanted = range(first, first + n_frames)
    if layer["kind"] == "frames":
        numbers = layer.pop("numbered")
        missing = [n for n in wanted if n not in numbers]
        layer["files"] = [{"name": numbers[n].name, "sha256": sha256(numbers[n]), "number": n} for n in wanted if n in numbers]
    else:
        missing = [n for n in wanted if n >= layer["available"]]
    if missing and options["missing"] == "error":
        raise PipelineError(f"{Path(layer['path']).name} に、番号 {missing[0]}〜{missing[-1]} のうち {len(missing)} コマがありません"
                            f"（first_frame {first}。無いコマを透明にするなら missing: \"transparent\"）")
    layer["frames"], layer["missing_frames"] = n_frames, len(missing)
    return layer


@lru_cache(maxsize=1)
def _layers_validator():
    import jsonschema

    from .layering import _layers_schema_cached
    return jsonschema.Draft202012Validator(_layers_schema_cached())


def load_layers(path):
    """`--layers` の設定を読んで検証し、[(パス, 設定)] を返す（素材パスは設定ファイルのあるディレクトリ基準）。"""
    from ..io import read_json_file, safe_path
    path = Path(path)
    raw = read_json_file(path, f"--layers が見つかりません: {path}", f"--layers が JSON として読めません ({path.name})")
    if not isinstance(raw, dict) or raw.get("schema_version") != LAYERS_VERSION:
        raise PipelineError(f"--layers の schema_version は {LAYERS_VERSION!r} にしてください")
    errors = sorted(_layers_validator().iter_errors(raw), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise PipelineError("--layers の設定が正しくありません:\n" + "\n".join(schema_lines(errors)))
    base_dir = path.resolve().parent
    return [(safe_path(base_dir, item.get("path") or item["image"]), entry_options(item, f"layers[{index}]"))
            for index, item in enumerate(raw["layers"])]


def describe_audio(path):
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"--audio が見つかりません: {path}")
    return {"path": str(path), "sha256": sha256(path)}


def resolve(base, layers, fps, frames=None):
    """コマ数・fps・寸法の食い違いを止め、(size, fps, n_frames) を返す。

    コマ数は土台の動画か、並びの順で読むレイヤー（first_frame の無い連番・動画）から決まり、すべて一致すること。
    どちらも無ければ frames（`--frames`）が要る。first_frame のレイヤーと 1 枚の画像はコマ数を決めない。"""
    size = base["size"]
    counts = {f"layer[{i}]": layer["frames"] for i, layer in enumerate(layers)
              if layer["kind"] != "image" and layer["options"]["first_frame"] is None}
    if base["frames"] is not None:
        counts["base"] = base["frames"]
    if frames is not None:
        if base["frames"] is not None:
            raise PipelineError("--frames は土台が画像のときだけ使えます（動画の土台はそのコマ数）")
        counts["--frames"] = int(frames)
    if not counts:
        raise PipelineError("コマ数が決まりません: 土台が画像で、並びの順で読むレイヤーも無いときは --frames を指定してください")
    if len(set(counts.values())) != 1:
        raise PipelineError("コマ数が合いません: " + ", ".join(f"{name} {count}" for name, count in counts.items()))
    for i, layer in enumerate(layers):
        _check_fit(layer["size"], size, layer["options"], f"layer[{i}]")
        if layer.get("fps") is not None and abs(layer["fps"] - fps) > 1e-3:
            raise PipelineError(f"fps が合いません: base {fps:g} / layer[{i}] {layer['fps']:g}")
    return size, fps, next(iter(counts.values()))


# ---- 読み出し ---------------------------------------------------------------------

class _VideoReader(probe.RawFrames):
    """動画を rgb24（土台）か rgba（レイヤー）で 1 コマずつ読む。寸法は変えない。

    コマは復号順にそのまま（-fps_mode passthrough。probe.decode の数え方と同じ）。タグが bt709 の動画は行列を指定して読む
    （dance / inspection と同じ。指定しないと swscale の既定の BT.601 で色が変わる）。"""

    def __init__(self, path, size, pix_fmt, matrix=None, start=0, *, first_video=False):
        width, height = size
        channels = 4 if pix_fmt == "rgba" else 3
        scale = ((f"trim=start_frame={int(start)}," if start else "")      # first_frame: 復号順の start コマ目から
                 + "scale=iw:ih:flags=bicubic+accurate_rnd+full_chroma_int" + (":in_color_matrix=bt709" if matrix == "bt709" else ""))
        mapping = ["-map", "0:v:0"] if first_video else []
        super().__init__(path, (height, width, channels), [*mapping, "-fps_mode", "passthrough"], scale, pix_fmt)


def _base_frames(base, n_frames, first=0):
    if base["kind"] == "image":
        with Image.open(base["path"]) as image:
            still = np.asarray(image.convert("RGB"), dtype=np.uint8)
        for _ in range(n_frames):
            yield still
        return
    if base["kind"] == "transparent":
        for _ in range(n_frames):
            yield np.zeros((base["size"][1], base["size"][0], 3), np.uint8)
        return
    reader = _VideoReader(base["path"], base["size"], "rgb24", base.get("matrix"), start=first)
    try:
        for _ in range(n_frames):
            yield reader.read()
    finally:
        reader.close()


def _read_frame(folder, item, size, options, *, clear_digest=None):
    name = item["name"]
    # 合成に使うバイト列そのものを照合する。大きなファイルはメモリに全て保持しない。
    digest = hashlib.sha256()
    with SpooledTemporaryFile(max_size=_SPOOL_LIMIT) as snapshot:
        with (folder / name).open("rb") as source:
            for block in iter(lambda: source.read(256 * 1024), b""):
                digest.update(block)
                snapshot.write(block)
        if digest.hexdigest() != item["sha256"]:
            raise PipelineError(f"連番のコマが入力の記録と違います: {name}。画像を確認してから再実行してください")
        # 記録が同じでも必ず実ファイルを照合してから、全透明なら展開を省く。
        if clear_digest is not None and item["sha256"] == clear_digest:
            return None
        snapshot.seek(0)
        try:
            return _rgba(snapshot, size, options, f"連番のコマ {name}")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise PipelineError(f"連番のコマを読み込めません: {name}。画像を確認してください") from exc


def _prefetch_limit(size):
    pixels = size[0] * size[1]
    if pixels < 256 * 256:
        return 1
    # 展開中の画像と配列、照合用のデータを見積もる。複数レイヤーや拡縮には使わない。
    budget = (96 * 1024 * 1024) // (16 * pixels + _SPOOL_LIMIT)
    return max(1, min(4, os.cpu_count() or 1, budget))


class _SequenceReader:
    """連番の番号解決と読み込み。直列で読む間だけ、検証済みの全透明な画像のハッシュを 1 件覚える。"""

    def __init__(self, layer, size, *, skip_clear=False):
        self.folder = Path(layer["path"])
        self.size = size
        self.options = layer["options"]
        self.first = self.options["first_frame"]
        self.files = layer["files"]
        self.by_number = {} if self.first is None else {item["number"]: item for item in self.files}
        self.skip_clear = skip_clear and plain(layer) and not self.options["resize"]
        self.clear_digest: str | None = None

    def read(self, index):
        item = self.files[index] if self.first is None else self.by_number.get(self.first + index)
        if item is None:
            return None
        if self.clear_digest is not None:
            return _read_frame(self.folder, item, self.size, self.options, clear_digest=self.clear_digest)
        rgba = _read_frame(self.folder, item, self.size, self.options)
        if self.skip_clear and not rgba[..., 3].any():
            self.clear_digest = item["sha256"]
            return None
        return rgba


def _sequence_frames(layer, n_frames, size, prefetch, skip_clear, first=0):
    workers = min(n_frames, _prefetch_limit(size)) if prefetch and not layer["options"]["resize"] else 1
    if workers <= 1 or any(not item["name"].lower().endswith(".png") for item in layer["files"]):
        reader = _SequenceReader(layer, size, skip_clear=skip_clear)
        for index in range(first, first + n_frames):
            yield reader.read(index)
        return
    reader = _SequenceReader(layer, size)
    Image.preinit()
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index in range(first, first + n_frames):
            pending.append(pool.submit(reader.read, index))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _layer_frames(layer, n_frames, size=None, *, prefetch=False, skip_clear=False, skip=0):
    """レイヤーのコマ（uint8 RGBA）を、出力の skip コマ目から n_frames 枚返す。欠番は None。skip_clear なら全透明のコマも None にできる。"""
    size = size or layer["size"]
    options = layer["options"]
    first = options["first_frame"]
    if layer["kind"] == "image":
        still = _rgba(layer["path"], size, options)
        for _ in range(n_frames):
            yield still
        return
    if layer["kind"] == "frames":
        yield from _sequence_frames(layer, n_frames, size, prefetch, skip_clear, skip)
        return
    available = layer["frames"] if first is None else layer["available"] - first
    reader = _VideoReader(layer["path"], layer["size"], "rgba", layer.get("matrix"), start=(first or 0) + skip)
    try:
        for index in range(skip, skip + n_frames):
            yield _fit(reader.read(), size, options) if index < available else None
    finally:
        reader.close()


def composite(under, rgba):
    """straight α で rgba を under（uint8 RGB）に重ねる。sRGB の値のまま混ぜ、四捨五入して uint8。"""
    a_u8 = rgba[..., 3]
    rows = np.flatnonzero(a_u8.any(axis=1))
    if rows.size == 0:
        return under.copy()
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    cols = np.flatnonzero(a_u8[y0:y1].any(axis=0))
    if cols.size == 0:
        return under.copy()
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    out = under.copy()
    alpha = a_u8[y0:y1, x0:x1, None].astype(np.float32) / 255.0
    mixed = rgba[y0:y1, x0:x1, :3].astype(np.float32) * alpha + under[y0:y1, x0:x1].astype(np.float32) * (1.0 - alpha)
    out[y0:y1, x0:x1] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out


def plain(layer):
    """0.1 と同じ式（straight α・不透明度 1・仕上げなし。レイヤーごとに uint8 へ丸める）で重ねるレイヤーか。"""
    options = layer["options"]
    return layer["kind"] != "image" and options["style"] is None and options["alpha"] == "straight" and options["opacity"] == 1.0


def opacity_at(layer, index, fps):
    """index コマ目（時刻 index/fps）の不透明度。1 枚の画像は start_s ≤ t < end_s の間だけで、出入りは smoothstep。"""
    return _opacity(layer["kind"], layer["options"], index / fps if layer["kind"] == "image" else 0.0)


def _transparent(active, shape):
    """重ねるものだけの (H, W, 4)（uint16、straight α）。黒の上 B = α·色、白の上 W = B + 255·(1 − α) から α と色を解く。

    光彩（glow）は下を隠さずに光だけを足すので、この式では α が 0 になり、色に入り切らない光が消える。足した光が黒の上でそのまま残る、
    いちばん小さい α（B の最大の成分 ÷ 255）まで上げる。黒の上は元と同じ、明るい土台の上では上げた α の分だけ暗くなる。"""
    black, white = np.zeros(shape, np.float32), np.full(shape, 255, np.float32)
    for item, opacity in active:
        black, white = apply_prepared(black, item, opacity, inplace=True), apply_prepared(white, item, opacity, inplace=True)
    alpha = np.clip(1.0 - (white - black).mean(-1, keepdims=True) / 255.0, 0.0, 1.0)
    if any(item is not None and item.glow is not None for item, _ in active):
        alpha = np.maximum(alpha, np.clip(black.max(-1, keepdims=True) / 255.0, 0.0, 1.0))
    alpha = np.where(alpha < 1.0 / 65535.0, np.float32(0), alpha)
    color = np.clip(black / np.maximum(alpha, np.float32(1.0 / 65535.0)), 0, 255) * (alpha > 0)
    return (np.concatenate([color / 255.0, alpha], -1) * np.float32(65535.0) + np.float32(0.5)).astype(np.uint16)


def frames(base, layers, n_frames, progress=None, first=0):
    """合成したコマを first コマ目から順に返す（n_frames は全体のコマ数）。仕上げ・不透明度・premultiplied・画像のレイヤーが無ければ 0.1 と同じ式で、
    あれば表示用の値の float で全部のレイヤーを重ねてから 1 回だけ四捨五入する。

    1 枚の画像（image）レイヤーは描画前に仕上げと有効範囲（ROI）を 1 回だけ事前計算して使い回す。"""
    size, fps = base["size"], base.get("fps")         # fps は 1 枚の画像のレイヤーの時刻にだけ使う
    clear = base["kind"] == "transparent"
    simple = not clear and all(plain(layer) for layer in layers)
    scale = min(size) / 1080.0                       # 長さは出力の短い辺を 1080 としたときの画素
    prepared = [None] * len(layers)
    sources = []
    for i, layer in enumerate(layers):
        if not simple and layer["kind"] == "image":
            still = _rgba(layer["path"], size, layer["options"])
            prepared[i] = prepare_layer(still, layer["options"], scale)
            sources.append(None)
        else:
            sources.append(_layer_frames(layer, n_frames - first, size, prefetch=len(layers) == 1, skip_clear=simple, skip=first))
    under_frames = _base_frames(base, n_frames - first, first)
    try:
        for index, under in enumerate(under_frames, first):
            if simple:
                image = under
                for source in sources:
                    assert source is not None  # plain() excludes still images.
                    rgba = next(source)
                    if rgba is None:
                        continue
                    if rgba.shape[:2] != under.shape[:2]:
                        raise PipelineError(f"コマ {index} の寸法が違います: {rgba.shape[1]}x{rgba.shape[0]}（期待 {under.shape[1]}x{under.shape[0]}）")
                    image = composite(image, rgba)
                # 全レイヤーが透明でも、次のコマと土台の配列を共有しない。
                yield image.copy() if image is under else image
            else:
                active = []
                for i, (layer, source) in enumerate(zip(layers, sources)):
                    rgba = None if source is None else next(source)
                    if rgba is not None and rgba.shape[:2] != under.shape[:2]:
                        raise PipelineError(f"コマ {index} の寸法が違います: {rgba.shape[1]}x{rgba.shape[0]}（期待 {under.shape[1]}x{under.shape[0]}）")
                    opacity = opacity_at(layer, index, fps)
                    if opacity <= 0:
                        continue
                    if source is None:
                        if prepared[i] is not None:
                            active.append((prepared[i], opacity))
                    elif rgba is not None:
                        item = prepare_layer(rgba, layer["options"], scale)
                        if item is not None:
                            active.append((item, opacity))
                if clear:
                    yield _transparent(active, under.shape)
                elif not active:
                    yield under
                else:
                    image = under.astype(np.float32)
                    for item, opacity in active:
                        image = apply_prepared(image, item, opacity, inplace=True)
                    yield np.clip(image + 0.5, 0, 255).astype(np.uint8)
            if progress:
                progress(index + 1)
    finally:   # 途中で止まっても、各レイヤーの ffmpeg を閉じる
        for source in sources:
            if source is not None:
                source.close()
        under_frames.close()


# ---- run --------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _record_validator():
    import jsonschema
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def _validate(record):
    errors = sorted(_record_validator().iter_errors(record), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise PipelineError("overlay の記録の形式が違います:\n" + "\n".join(schema_lines(errors)))


def _meter(say, total):
    if say is None:
        return None
    began, every = time.monotonic(), max(1, round(total / 20))

    def report(done):
        if done % every == 0 or done == total:
            spent = time.monotonic() - began
            say(f"[overlay] {done}/{total} コマ 経過 {spent:.1f} 秒 残り約 {spent / done * (total - done):.1f} 秒")
    return report


def run_overlay(base_path, layer_paths, audio_path=None, out=None, fps=None, crf=DEFAULT_CRF, force=False, progress=None, quiet=False,
                layers_file=None, frames_count=None, *, jobs=1, reuse_shots=False, encoding=None, transparent=False, size=None):
    """土台にレイヤーを重ねて overlay.mp4 を書き、run と index に記録する。CLI が stdout に出す要約を返す。

    layer_paths（`--layer`。設定なし）か layers_file（`--layers`。fx-overlay-layers/0.1）のどちらか。frames_count は `--frames`。
    jobs・reuse_shots は segments.py（画素は変わらない）、encoding は encode_formats の設定。
    transparent なら土台なし（base_path は None、size は出力の (幅, 高さ)。既定は最初のレイヤーの寸法）で、アルファつきの形式へ書く。"""
    from .. import encode_formats
    from . import outputs, overlay_segments, segments
    began = time.monotonic()
    say = (lambda message: None) if quiet or progress is None else progress
    if layers_file is not None and layer_paths:
        raise PipelineError("--layer と --layers は一緒に使えません（設定をつけるなら --layers にまとめてください）")
    entries = load_layers(layers_file) if layers_file is not None else [(p, None) for p in layer_paths]
    if not entries:
        raise PipelineError("--layer か --layers を指定してください")
    if transparent == (base_path is not None):
        raise PipelineError("--base か --transparent のどちらか 1 つを指定してください")
    output = encode_formats.resolve(encoding)
    if transparent and (output is None or not output.form.alpha):
        raise PipelineError("--transparent はアルファつきの形式が要ります。--format prores-4444 か --format vp9-alpha を指定してください")
    if transparent and (jobs not in (None, 1) or reuse_shots):
        raise PipelineError("--transparent は --jobs・--reuse-shots と一緒に使えません")
    if size is not None and not transparent:
        raise PipelineError("--size は --transparent のときだけ使えます（土台があるときは土台の寸法）")
    layers = [describe_layer(p, options) for p, options in entries]
    base = transparent_base(size or layers[0]["size"], fps) if transparent else describe_base(base_path, fps)
    audio = describe_audio(audio_path)
    size, fps, n_frames = resolve(base, layers, base["fps"], frames_count)
    layers = [select_frames(layer, n_frames) for layer in layers]
    crf = int(crf)
    if not 0 <= crf <= 51:
        raise PipelineError(f"--crf は 0〜51 にしてください: {crf}")
    record = {"schema_version": SCHEMA_VERSION, "base": base, "layers": layers, "audio": audio,
              "settings": {"fps": fps, "crf": crf, "size": list(size), "frames": n_frames, "blend": "srgb"}}
    _validate(record)
    # 重ねる式や読み方（この package のコード）が変われば key も変わる（古い絵を再利用しない）
    key = runs.content_key_for("overlay", {"record": record, "engine": {"version": SCHEMA_VERSION, "fingerprint": drawing("overlay")},
                                           "libraries": _libraries(), **({} if output is None else {"encoding": output.record()})})
    out = (Path(out) if out else Path(base_path or entries[0][0]).resolve().parent / "overlay_runs").resolve()
    with runs.Session(out, key, "overlay", "render.log", say=say, tag="[overlay]", force=force) as session:
        if session.reused:
            return _summarize(session.reused_dir, session.reused, reused=True, began=began)
        run = session.run
        run.manifest.update(overlay=record, libraries=_libraries(), variants={}, grid=None, warnings=[],
                            interval={"start": 0.0, "duration": n_frames / fps, "fps": fps, "frames": n_frames},
                            output={"size": list(size), "scale": 1.0, "crf": crf})
        run.save()
        run.log(f"overlay start key={key} base={Path(base['path']).name} layers={len(layers)} frames={n_frames} size={size[0]}x{size[1]} fps={fps:g}")
        sound = None if audio is None else {"path": Path(audio["path"]), "start": 0.0, "duration": n_frames / fps}
        meter = _meter(None if quiet else progress, n_frames)
        stream, drawer = None, None
        if jobs not in (None, 1) or reuse_shots:
            chunks, keys = overlay_segments.plan(base, layers, n_frames, {"engine": drawing("overlay"), "libraries": _libraries()})
            opener = ("mv_pipeline.fx.overlay_segments", "open_source", {"base": base, "layers": layers, "n_frames": n_frames})
            drawer = segments.Segments(opener, chunks, keys, size, out, f"overlay:{Path(base['path']).name}", jobs=jobs, reuse=reuse_shots,
                                       say=lambda text: say(f"[overlay] {text}"))
            stream = segments.metered(drawer.frames(), meter)
        item, _ = outputs.write(run, "overlay", stream or frames(base, layers, n_frames, meter), size, fps, crf, n_frames, sound, output)
        checks = item["checks"]
        run.manifest["variants"]["overlay"] = item
        if drawer is not None:
            run.manifest["segments"] = drawer.report
        run.save()
        run.log(f"overlay: {checks['frames']} frames technical_pass={checks['pass']} {checks['failures']}")
        say(f"[overlay] {checks['frames']} フレーム（{item['render_seconds']:.1f} 秒）technical_pass={checks['pass']}")
        if not checks["pass"]:
            message = f"技術検査に失敗しました（{checks['failures']}）。詳細: {run.dir / 'manifest.json'}"
            run.finish(False, message)
            raise PipelineError(message)
        session.succeed()
    return _summarize(run.dir, run.manifest, reused=False, began=began)


def _libraries():
    from . import render
    return render.library_versions()


def _summarize(run_dir, manifest, reused, began):
    item = manifest["variants"]["overlay"]
    return {"run_id": manifest["run_id"], "run_dir": str(run_dir), "reused": reused, "status": manifest["status"],
            "technical_pass": manifest["technical_pass"], "output": str(Path(run_dir) / item["path"]), "frames": item["frames"],
            "size": manifest["output"]["size"], "fps": manifest["interval"]["fps"], "layers": len(manifest["overlay"]["layers"]),
            "audio": manifest["overlay"]["audio"] is not None, "seconds": round(time.monotonic() - began, 1)}
