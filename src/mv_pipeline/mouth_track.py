"""Frame-accurate placement of a mouth cel from an existing animation track."""
import math
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MouthPose:
    x: float
    y: float
    width: float
    angle: float


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


class MouthTrack:
    """Keyframes in output pixels, with the origin at the midpoint of the mouth corners."""

    def __init__(self, data, *, fps, frames):
        if not isinstance(data, dict) or not isinstance(data.get("keys"), list) or not data["keys"]:
            raise ValueError("mouth track needs a non-empty keys array")
        size = data.get("size")
        if not (isinstance(size, list) and len(size) == 2
                and all(type(v) is int and 1 <= v <= 8192 for v in size)):
            raise ValueError("track size must be [W, H] with sides 1..8192")
        if not (_finite(data.get("fps")) and data["fps"] == fps and fps > 0):
            raise ValueError("track fps must match --fps")
        if type(frames) is not int or frames < 1:
            raise ValueError("expected a positive frame count")
        self.size = tuple(size)
        self._indices = []
        self._poses = []
        for i, key in enumerate(data["keys"]):
            if not (isinstance(key, list) and len(key) == 5 and type(key[0]) is int
                    and all(_finite(v) for v in key[1:])):
                raise ValueError(f"keys[{i}] must be [integer frame, x, y, width, angle]")
            index, x, y, width, angle = key
            if not 0 <= index < frames or (i and index <= self._indices[-1]):
                raise ValueError(f"keys[{i}]: frames must be strictly increasing in 0..{frames - 1}")
            if not (0 <= x < size[0] and 0 <= y < size[1] and 4 <= width <= max(size)):
                raise ValueError(f"keys[{i}]: use an inside anchor and width 4..max(W,H)")
            self._indices.append(index)
            self._poses.append(MouthPose(x, y, width, math.remainder(angle, 360)))
        if self._indices[0] != 0 or self._indices[-1] != frames - 1:
            raise ValueError("track must include frame 0 and the last output frame")

    def sample(self, frame: int) -> MouthPose:
        """Linearly interpolate consecutive keys. Take the short arc around ±180°."""
        if type(frame) is not int or not 0 <= frame <= self._indices[-1]:
            raise ValueError("frame outside mouth track")
        i = bisect_right(self._indices, frame) - 1
        a = self._poses[i]
        if self._indices[i] == frame:
            return a
        b = self._poses[i + 1]
        t = (frame - self._indices[i]) / (self._indices[i + 1] - self._indices[i])
        return MouthPose(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
                         a.width + t * (b.width - a.width),
                         a.angle + t * math.remainder(b.angle - a.angle, 360))
