"""動画の読み手（コマの番号 → 画）。timeline の動画のショットと、fx-shot の動く素材（moving・mattes）が使う。cv2 は関数の中でだけ読む。"""
from collections import OrderedDict
from pathlib import Path

from ..io import PipelineError

KEEP_FRAMES = 8         # 復号済みのコマを持つ数


class VideoFrames:
    """1 本の動画の読み手（dance の Source。タグが bt709 なら ffmpeg で行列を指定して読む）と、復号したコマの LRU。"""

    def __init__(self, path, keep=KEEP_FRAMES):
        from ..dance.clips import Source
        try:
            self.source = Source(path)
            self.count = self.source.count()
        except PipelineError as error:
            raise PipelineError(f"動画のショットの動画を読めません（{Path(path).name}）: {error}") from error
        self.fps, self.width, self.height = self.source.fps, self.source.width, self.source.height
        self.keep, self._frames = keep, OrderedDict()

    def get(self, index):
        if index in self._frames:
            self._frames.move_to_end(index)
            return self._frames[index]
        frame = self.source.read(index)
        self._frames[index] = frame
        while len(self._frames) > self.keep:
            self._frames.popitem(last=False)
        return frame

    def at(self, pos):
        """位置 pos（小数のコマ番号）の uint8 RGB。実制作の video_frame と同じ: 0〜コマ数 − 1.001 に止め、
        小数の部分が 0.001 以上なら前後のコマを cv2.addWeighted で混ぜる。"""
        import cv2
        pos = min(max(pos, 0), self.count - 1.001)
        first = int(pos)
        weight = pos - first
        if weight < 1e-3:
            return self.get(first)
        return cv2.addWeighted(self.get(first), 1 - weight, self.get(min(first + 1, self.count - 1)), weight, 0)

    def close(self):
        self._frames.clear()
        self.source.close()
