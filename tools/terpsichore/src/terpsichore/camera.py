"""Calibrated projection into the analysis image, without per-frame alignment."""

from dataclasses import dataclass

import numpy as np

from .motion import mv


@dataclass(frozen=True)
class Camera:
    focal: float
    height: float
    horizon: float
    center: float
    distance: float
    pixels: tuple[int, int]

    def __post_init__(self):
        if (
            len(self.pixels) != 2
            or not all(type(x) is int and 1 < x <= 65536 for x in self.pixels)
            or not np.isfinite(self.parameters).all()
            or self.focal <= 0
            or self.distance <= 0
        ):
            raise ValueError("invalid camera or analysis image size")

    @property
    def parameters(self):
        return np.array([self.focal, self.height, self.horizon, self.center, self.distance], float)

    def project(self, points):
        return self.project_with_depth(points)[0]

    def project_with_depth(self, points):
        """Depth is the projection denominator. Moving back along Y adds the same distance to it."""
        tilt = (self.horizon - (self.pixels[1] - 1) * 0.5) / self.focal
        cos = (1 + tilt * tilt) ** -0.5
        x, y, z = np.moveaxis(points, -1, 0)
        v = self.height - z
        depth = (y + self.distance) - tilt * v
        if np.any(depth <= 1.0e-8):
            raise ValueError("joint at or behind the projection plane")
        ratio = self.focal / depth
        return np.stack([self.center + x * ratio / cos, self.horizon + v * ratio / cos**2], -1), depth

    def inverse(self, xy, depth):
        """Unproject into a known Y plane. Depth must be provided or estimated separately."""
        tilt = (self.horizon - (self.pixels[1] - 1) * 0.5) / self.focal
        cos = (1 + tilt * tilt) ** -0.5
        u, v = xy[..., 0] - self.center, xy[..., 1] - self.horizon
        denominator = self.focal + v * tilt * cos**2
        if np.any(denominator <= 0) or np.any(np.asarray(depth) <= -self.distance):
            raise ValueError("cannot unproject behind camera")
        scale = (self.distance + depth) / denominator
        return np.stack([u * scale * cos, np.broadcast_to(depth, u.shape), self.height - v * scale * cos**2], -1)

    def landmarks(self, m):
        q = m.rotation("Head")
        eye = m.point("Head") + mv(q, [0.0, -0.087, 0.098])
        projected = np.empty((m.count, 17, 2))
        projected[:, 0] = self.project(eye)
        for k, side in enumerate(("L", "R")):
            for name, i in (
                ("UpperArm", 5),
                ("Forearm", 7),
                ("Hand", 9),
                ("Thigh", 11),
                ("Shin", 13),
                ("Foot", 15),
            ):
                projected[:, i + k] = self.project(m.point(name + "." + side))
            projected[:, 1 + k] = self.project(eye + mv(q, [0.034 if k == 0 else -0.034, 0, 0]))
            projected[:, 3 + k] = self.project(eye + mv(q, [0.069 if k == 0 else -0.069, 0.089, -0.017]))
        return projected
