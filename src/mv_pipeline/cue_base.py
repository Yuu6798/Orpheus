"""台本の試写に使う背景の下ごしらえと、口の位置を決めるための 1 コマの取り出し。"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .fx import overlay, probe
from .io import PipelineError
from .media import ffmpeg
from .process import capture, seconds
from .validate import require

LIMIT = 8192


def _open(path):
    try:
        return Image.open(path)
    except Image.DecompressionBombError as exc:
        raise PipelineError(f"背景の画素数が多すぎます。長辺を {LIMIT} ピクセル以下に縮めてから指定してください: {Path(path).name}") from exc


def upright(path):
    """向きの情報を反映し、幅と高さを 2〜8192 の偶数にした RGB の静止画。(画像, 変えた内容) を返す。変更が無ければ内容は空。"""
    with _open(path) as source:
        require(not getattr(source, "is_animated", False), "背景には静止画または固定 fps の動画を指定してください")
        if source.has_transparency_data:
            require(source.convert("RGBA").getchannel("A").getextrema()[0] == 255,
                    "透過部分のある背景は、不透明な静止画にしてから指定してください")
        turned = source.getexif().get(274, 1) != 1
        before = list(source.size)
        image = ImageOps.exif_transpose(source).convert("RGB")
    changes: dict = {"rotated": True} if turned else {}
    if max(image.size) > LIMIT:
        scale = LIMIT / max(image.size)
        size = max(2, math.floor(image.width * scale)), max(2, math.floor(image.height * scale))
        changes["scale"] = [size[0] / image.width, size[1] / image.height]
        image = image.resize(size, Image.Resampling.LANCZOS)
    require(min(image.size) >= 2, "背景の幅と高さは 2 ピクセル以上にしてください")
    even = image.width - image.width % 2, image.height - image.height % 2
    if even != image.size:
        changes["cropped"] = [image.width - even[0], image.height - even[1]]
        image = image.crop((0, 0, *even))
    return image, {**changes, "original_size": before, "size": list(image.size)} if changes else {}


def prepare(path, folder, *, positioned=False):
    """必要なときだけ、整えた背景を folder に置く。(使う背景, 記録) を返す。元のファイルは変えない。"""
    path = Path(path)
    if path.suffix.lower() not in overlay.IMAGE_SUFFIXES:
        return path, None
    image, changes = upright(path)
    if not changes:
        return path, None
    require("scale" not in changes or not positioned,
            f"背景を {LIMIT} ピクセルまで縮めると、台本の文字の位置と大きさが合わなくなります。背景と台本を同じ寸法で作り直してください")
    target = Path(folder) / "base.png"
    image.save(target)
    return target, changes


def describe(changes):
    """変えた内容を、画面と進捗に出す 1 行にする。"""
    notes = []
    if changes.get("rotated"):
        notes.append("写真の向きを反映")
    if "scale" in changes:
        notes.append(f"長辺を {LIMIT} ピクセルに縮小")
    if "cropped" in changes:
        notes.append("端の 1 ピクセルを落として偶数の寸法に調整")
    return "、".join(notes)


def video_info(path):
    """口の位置決めに要る寸法と fps、おおよそのコマ数。全編は復号しない。寸法は、回転の情報を反映した後のもの。"""
    video = probe.inspect(path, decoded_size=True)["video"]
    require(video["fps"], "動画から fps を読めません")
    length = probe.media_seconds(path) or 0
    return {"size": (video["width"], video["height"]), "fps": float(video["fps"]),
            "frames": max(1, round(length * float(video["fps"]))), "matrix": video["matrix"]}


def video_frame(path, index, info):
    """動画の index 番目（0 始まり）の 1 コマ。"""
    width, height = info["size"]
    at = max(0, (index - .4) / info["fps"])       # -ss はこの時刻以降の最初のコマを返す
    matrix = ":in_color_matrix=bt709" if info["matrix"] == "bt709" else ""
    command = [ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{at:.6f}", "-i", str(path), "-frames:v", "1",
               "-vf", "scale=iw:ih:flags=bicubic+accurate_rnd+full_chroma_int" + matrix,
               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    result, expired = capture(command, None, None, seconds(default=60), binary=True)
    require(not expired and result.returncode == 0 and len(result.stdout) == width * height * 3,
            "この時刻のコマを読み出せません。別の時刻を選んでください")
    return Image.fromarray(np.frombuffer(result.stdout, np.uint8).reshape(height, width, 3))
