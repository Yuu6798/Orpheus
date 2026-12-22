"""動画の読み手（コマの番号 → 画）。timeline の動画のショットと、fx-shot の動く素材（moving・mattes）が使う。cv2 は関数の中でだけ読む。"""
import bisect
from collections import OrderedDict
from pathlib import Path

from .. import media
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
        self.keep, self._frames, self._times = keep, OrderedDict(), None

    def get(self, index):
        if index in self._frames:
            self._frames.move_to_end(index)
            return self._frames[index]
        frame = self.source.read(index)
        self._frames[index] = frame
        while len(self._frames) > self.keep:
            self._frames.popitem(last=False)
        return frame

    def steady(self):
        """コマの間隔が一定か（時刻を読めない動画は、確かめられないので一定とみなす）。"""
        try:
            _, packets = media.video_packets(self.source.path)
        except PipelineError:
            return True
        times = sorted(t for t, _ in packets)
        step = (times[-1] - times[0]) / max(1, len(times) - 1)
        return all(abs(t - times[0] - i * step) <= max(1.0, step * 0.49) for i, t in enumerate(times))

    def seconds(self):
        """最初のコマから最後のコマの終わりまでの秒（コマの時刻から。最後のコマの長さは平均の間隔とみなす）。"""
        self.position(0.0)
        times = self._times or [0.0]
        return times[-1] * len(times) / max(1, len(times) - 1)

    def position(self, seconds):
        """動画の中の秒 → 小数のコマ番号（各コマの時刻から。可変フレームレートの動画を、時刻どおりに引く）。"""
        if self._times is None:
            unit, packets = media.video_packets(self.source.path)
            times = sorted(float(t * unit) for t, _ in packets)
            if len(times) != self.count:
                raise PipelineError(f"動画のコマの時刻を読めません（コマ {self.count} に対して時刻 {len(times)}）: {self.source.path.name}")
            self._times = [t - times[0] for t in times]
        index = min(max(bisect.bisect_right(self._times, seconds + 1e-9) - 1, 0), self.count - 1)
        if index + 1 >= self.count:
            return float(index)
        return index + min(max((seconds - self._times[index]) / (self._times[index + 1] - self._times[index]), 0.0), 1.0)

    def at(self, pos, mode="blend"):
        """位置 pos（小数のコマ番号）の uint8 RGB。実制作の video_frame と同じ: 0〜コマ数 − 1.001 に止め、
        小数の部分が 0.001 以上なら前後のコマを cv2.addWeighted で混ぜる。"""
        if mode != "blend":
            from . import retime
            return retime.pick(self.count, pos, self.get, mode)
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
