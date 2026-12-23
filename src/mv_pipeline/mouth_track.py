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
    yaw: float = 0.0
    pitch: float = 0.0


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _gaps(rows, frames):
    if not isinstance(rows, list):
        raise ValueError("gaps must be an array of [first frame, last frame]")
    after = -1
    for row in rows:
        if not (isinstance(row, list) and len(row) == 2 and all(type(v) is int for v in row)
                and after < row[0] <= row[1] < frames):
            raise ValueError(f"gaps must be increasing [first frame, last frame] in 0..{frames - 1}")
        after = row[1]
    return [tuple(row) for row in rows]


class MouthTrack:
    """Keyframes in output pixels, with the origin at the midpoint of the mouth corners.

    A key may add yaw and pitch in degrees. Frames in gaps [first, last] have no pose and draw no mouth.
    """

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
        self.gaps = _gaps(data.get("gaps", []), frames)
        for i, key in enumerate(data["keys"]):
            if not (isinstance(key, list) and len(key) in (5, 7) and type(key[0]) is int
                    and all(_finite(v) for v in key[1:])):
                raise ValueError(f"keys[{i}] must be [integer frame, x, y, width, angle] or add yaw, pitch")
            index, x, y, width, angle, *turn = key
            if not 0 <= index < frames or (i and index <= self._indices[-1]):
                raise ValueError(f"keys[{i}]: frames must be strictly increasing in 0..{frames - 1}")
            if not (0 <= x < size[0] and 0 <= y < size[1] and 4 <= width <= max(size)):
                raise ValueError(f"keys[{i}]: use an inside anchor and width 4..max(W,H)")
            if any(abs(v) > 80 for v in turn):
                raise ValueError(f"keys[{i}]: yaw and pitch must be within 80 degrees")
            if self._hidden(index):
                raise ValueError(f"keys[{i}]: frame {index} is inside a gap")
            self._indices.append(index)
            self._poses.append(MouthPose(x, y, width, math.remainder(angle, 360), *turn))
        if not self.gaps and (self._indices[0] != 0 or self._indices[-1] != frames - 1):
            raise ValueError("track must include frame 0 and the last output frame")
        # Never interpolate through a gap: each visible run needs a key on its first and last frame.
        edge = 0
        for first, last in [*self.gaps, (frames, frames)]:
            if edge < first and not {edge, first - 1} <= set(self._indices):
                raise ValueError(f"visible frames {edge}..{first - 1} need a key at both ends")
            edge = last + 1
        self._frames = frames

    def _hidden(self, frame):
        return any(first <= frame <= last for first, last in self.gaps)

    def sample(self, frame: int) -> MouthPose | None:
        """Linearly interpolate consecutive keys. Take the short arc around ±180°. None inside a gap."""
        if type(frame) is not int or not 0 <= frame < self._frames:
            raise ValueError("frame outside mouth track")
        if self._hidden(frame):
            return None
        i = bisect_right(self._indices, frame) - 1
        a = self._poses[i]
        if self._indices[i] == frame:
            return a
        b = self._poses[i + 1]
        t = (frame - self._indices[i]) / (self._indices[i + 1] - self._indices[i])
        return MouthPose(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
                         a.width + t * (b.width - a.width),
                         a.angle + t * math.remainder(b.angle - a.angle, 360),
                         a.yaw + t * (b.yaw - a.yaw), a.pitch + t * (b.pitch - a.pitch))
