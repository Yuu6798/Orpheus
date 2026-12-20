"""Still and video cut backgrounds for mv fx draft. Frame indices stay deterministic."""
from __future__ import annotations

import hashlib
import threading
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from ..io import PipelineError
from ..validate import require
from .draft_input import draft_plate
from .overlay import _VideoReader
from .probe import decode, inspect

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")
def is_video(path: Path | str) -> bool:
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


def media_size(path: Path, key: str, *, oriented=True) -> tuple[int, int]:
    if is_video(path):
        info = describe_video(path, key)
        return info["size"]
    try:
        with Image.open(path) as image:
            width, height = image.size
            if oriented and image.getexif().get(0x0112) in (5, 6, 7, 8):
                width, height = height, width
            require(width > 0 and height > 0, f"{key}: 画像サイズが不正です: {path}")
            return width, height
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise PipelineError(f"{key}: 画像を開けません {path}: {exc}") from exc


def describe_video(path: Path, key: str, *, fps=None) -> dict:
    """Inspect structure and fully decode. Does not judge picture quality."""
    try:
        info = inspect(path, decoded_size=True)["video"]
    except PipelineError as exc:
        raise PipelineError(f"{key}: 動画を開けません {path}: {exc}") from exc
    decoded = decode(path, "v")
    if not decoded["ok"]:
        raise PipelineError(f"{key}: 動画を全編復号できません {path}: {decoded['error']}")
    require(decoded["frames"] > 0, f"{key}: 動画にコマがありません: {path}")
    require(info["fps"] is not None, f"{key}: 動画から fps を読めません: {path}")
    if fps is not None:
        from .runs import same_fps

        require(same_fps(info["fps"], fps),
                f"{key}: 動画の fps {info['fps']:g} がカット表の fps {float(fps):g} と違います")
    width, height = int(info["width"]), int(info["height"])
    require(width > 0 and height > 0, f"{key}: 動画サイズが不正です: {path}")
    return {
        "size": (width, height),
        "fps": float(info["fps"]),
        "frames": int(decoded["frames"]),
        "matrix": info.get("matrix"),
        "decoded_frames": int(decoded["frames"]),
    }


def source_index(cut, output_frame: int) -> int:
    """Map a draft output frame onto a 0-based source video frame, holding the last frame."""
    local = 0 if cut.freeze_frame else max(0, output_frame - cut.start)
    if getattr(cut, "kind", "image") != "video":
        return 0
    last = max(0, int(cut.source_frames) - 1)
    return min(local, last)


def load_still(cut, expected: str) -> np.ndarray:
    try:
        content = cut.image.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise PipelineError(f"{cut.id}: 描画中に入力画像が変わりました: {cut.image}")
        with Image.open(BytesIO(content)) as image:
            return np.asarray(draft_plate(image))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise PipelineError(f"{cut.id}: 画像を開けません {cut.image}: {error}") from error


class _VideoCursor:
    def __init__(self, path: Path, size: tuple[int, int], matrix, frames: int):
        self.path, self.size, self.matrix, self.frames = path, size, matrix, frames
        self.reader = None
        self.next = 0
        self.last = None

    def _open(self, start: int) -> None:
        self.close()
        self.reader = _VideoReader(self.path, self.size, "rgb24", self.matrix, start=start, first_video=True)
        self.next = start

    def get(self, index: int) -> np.ndarray:
        require(0 <= index < self.frames, f"{self.path.name} にコマ {index} がありません")
        # Holding the last source frame, or freeze_frame, asks for the same index again.
        if self.last is not None and self.next == index + 1:
            return self.last
        if self.reader is None or index < self.next:
            self._open(index)
        reader = self.reader
        if reader is None:
            raise PipelineError(f"{self.path.name} を復号できませんでした")
        while self.next <= index:
            self.last = reader.read()
            self.next += 1
        if self.last is None:
            raise PipelineError(f"{self.path.name} にコマ {index} がありません")
        return self.last

    def close(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        self.next = 0
        self.last = None


class MediaBank:
    """Cache still plates and sequential video readers for one draft pass."""

    def __init__(self, plan):
        self.plan = plan
        self.stills: dict[Path, np.ndarray] = {}
        self.videos: dict[Path, _VideoCursor] = {}
        self._lock = threading.Lock()

    def retain(self, paths) -> None:
        with self._lock:
            keep = set(paths)
            for path in list(self.stills):
                if path not in keep:
                    del self.stills[path]
            for path in list(self.videos):
                if path not in keep:
                    self.videos.pop(path).close()

    def frame(self, cut, output_frame: int) -> np.ndarray:
        expected = self.plan.inputs[cut.image]
        with self._lock:
            if getattr(cut, "kind", "image") != "video":
                plate = self.stills.get(cut.image)
                if plate is None:
                    from .draft import _plate

                    plate = _plate(cut, expected)
                    self.stills[cut.image] = plate
                return plate
            cursor = self.videos.get(cut.image)
            if cursor is None:
                cursor = _VideoCursor(cut.image, cut.source_size, cut.matrix, cut.source_frames)
                self.videos[cut.image] = cursor
            return cursor.get(source_index(cut, output_frame))

    def close(self) -> None:
        with self._lock:
            for cursor in self.videos.values():
                cursor.close()
            self.videos.clear()
            self.stills.clear()
