"""The single conversion from (across, forward, row) in pixels to Orpheus metres."""

from dataclasses import dataclass

import numpy as np

DIAGONAL = 0.5**0.5
VIEWS = {
    "front": (1, 0),
    "portrait": (1, 0),
    "left": (0, 1),
    "face": (0, 1),
    "right": (0, -1),
    "back": (-1, 0),
    "oblique": (DIAGONAL, DIAGONAL),
    "oblique_right": (DIAGONAL, -DIAGONAL),
}


@dataclass(frozen=True)
class Coords:
    px_to_m: float
    floor_row: float

    def __post_init__(self):
        if not np.isfinite([self.px_to_m, self.floor_row]).all() or min(self.px_to_m, self.floor_row) <= 0:
            raise ValueError("px_to_m and floor_row must be positive and finite")

    def to_xyz(self, across, forward, row):
        x, f, r = np.broadcast_arrays(*[np.asarray(v, float) for v in (across, forward, row)])
        return np.stack((x, -f, self.floor_row - r), axis=-1) * self.px_to_m

    def from_xyz(self, xyz):
        p = np.asarray(xyz, float) / self.px_to_m
        return p[..., 0], -p[..., 1], self.floor_row - p[..., 2]

    def points(self, pixels):
        return self.to_xyz(*np.moveaxis(np.asarray(pixels, float), -1, 0))

    def project(self, xyz, view, origin, scale=1.0):
        x, f, r = self.from_xyz(xyz)
        c, s = VIEWS[view]
        u = c * x - s * f
        return np.stack((u, r), axis=-1) * scale + origin

    def cameras(self, spec, *, head_delta=None):
        height = int(np.ceil(self.floor_row))
        views = spec.get("views", {"front": {"size": [height, height + 20], "origin": [height / 2, 10]}})
        frames = {}
        for name, key in views.items():
            follow = key.get("follow_head", name in ("portrait", "face"))
            frame = dict(key, follow_head=follow)
            if follow and head_delta is not None:
                # Move the orthographic window, keeping the original sheet registration intact.
                x, y, z = head_delta
                c, s = VIEWS[name]
                pixels = np.array([c * x + s * y, -z]) * key.get("scale", 1) / self.px_to_m
                frame["origin"] = (key["origin"] - pixels).tolist()
            frames[name] = frame
        return frames


def head_displacement(rest, matrices):
    """Translation of the head pivot, excluding the rotation about its own centre."""
    return matrices[..., :3, :3] @ rest + matrices[..., :3, 3] - rest


def register_head(eye_px, chin_px, eye_row, chin_row, forward_at_eye):
    """Map a cropped left profile to the same pixel space, using vertical eye/chin separation."""
    if not np.isfinite([*eye_px, *chin_px, eye_row, chin_row, forward_at_eye]).all():
        raise ValueError("nonfinite profile")
    if chin_px[1] <= eye_px[1] or chin_row <= eye_row:
        raise ValueError("chin must be below eye in both views")
    scale = (chin_px[1] - eye_px[1]) / (chin_row - eye_row)
    return {"origin": [eye_px[0] + scale * forward_at_eye, eye_px[1] - scale * eye_row], "scale": scale}
