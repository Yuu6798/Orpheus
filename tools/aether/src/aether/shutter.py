"""Shutter samples shared by the stage, the character and the procedural effects."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .deform import apply_motion_blur, positions_only
from .exposure import QuadraticExposure, fraction
from .fields import field
from .raster import Camera


def _positions(static, track, t):
    if getattr(track, "cloth", None) is not None:
        return positions_only(static, *track.at(t), cloth=(track.cloth, t))
    return positions_only(static, *track.at(t))


class CharacterShutter:
    """Resolve adjacent poses lazily, after the frame reuse check."""

    def __init__(self, data, static, track, shots):
        self.angle = data.get("motion_blur", {}).get("shutter_angle_deg", 0)
        self.frames = {}
        if self.angle:
            for i, camera in enumerate(shots):
                if duration := fraction(shots, i, self.angle):
                    self.frames[camera.T] = duration

        # Bounded per render. Adjacent three-frame windows share one sample.
        @lru_cache(maxsize=3)
        def positions(t):
            return _positions(static, track, t)

        self.positions = positions

    def at(self, t):
        if t not in self.frames:
            return None
        return QuadraticExposure(self.positions(t - 1), self.positions(t + 1), self.frames[t])


@dataclass(frozen=True)
class Exposure:
    lens: dict
    current: Camera
    before: Camera
    after: Camera
    previous_stage: np.ndarray
    next_stage: np.ndarray

    def blur(self, cloud, start, end):
        return apply_motion_blur(
            cloud,
            start,
            end,
            self.current,
            self.before,
            self.after,
            self.lens["shutter_angle_deg"],
            self.after.T - self.before.T,
            lens=self.lens,
        )

    def character(self, cloud, static, track):
        def centers(camera):
            if camera.T == self.current.T:
                return cloud.mu
            return _positions(static, track, camera.T)

        return self.blur(cloud, centers(self.before), centers(self.after))

    def effect(self, cloud, config, shots, *, wind=None, petals=None):
        # A part-tracked guard acts on opacity in the final view, never on centre positions.
        motion = {k: v for k, v in config.items() if k != "face_guard"}

        def centers(camera):
            if camera.T == self.current.T:
                return cloud.mu
            return field(motion, camera, shots, wind=wind, petals=petals, reference=self.current.T).mu

        return self.blur(cloud, centers(self.before), centers(self.after))


def exposure(data, shots, index, source, stage):
    angle = data.get("lens", {}).get("shutter_angle_deg", 0)
    if not angle or len(shots) < 2:
        return None
    current = shots[index]
    before, after = shots[max(0, index - 1)], shots[min(len(shots) - 1, index + 1)]
    if before.shot_id != current.shot_id:
        before = current
    if after.shot_id != current.shot_id:
        after = current
    if before.T == after.T:
        return None

    def centers(camera):
        return stage.mu if camera.T == current.T else source.at(camera.T).mu

    start, end = centers(before), centers(after)
    # No point correspondence across births/deaths. Camera motion is still well-defined.
    if start.shape != stage.mu.shape or end.shape != stage.mu.shape:
        start = end = stage.mu
    return Exposure(data["lens"], current, before, after, start, end)


def stage_cloud(stage, camera, shutter):
    cloud = stage.cloud(camera)
    if shutter is None:
        return cloud
    return shutter.blur(cloud, shutter.previous_stage, shutter.next_stage)
