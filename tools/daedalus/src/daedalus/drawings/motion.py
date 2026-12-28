"""Sparse screen-space landmarks. Angles live on an unwrapped circle between keys."""

from dataclasses import dataclass

import numpy as np

from ..inbetween.motion import follow_chain, follower, spline


def points(values, count=None):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError("expected numeric coordinates")
    xy = raw.astype(float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not 2 <= len(xy) <= 1024
        or (count is not None and len(xy) != count)
        or not np.isfinite(xy).all()
        or np.max(abs(xy)) > 32768
    ):
        raise ValueError("invalid drawing registration")
    return xy


def basis(p):
    return np.stack((p[..., 0], p[..., 1], -p[..., 1], p[..., 0]), axis=-1).reshape(*p.shape[:-1], 2, 2)


def transform(source, target):
    """Least-squares similarity with no reflection. Row vectors and translation."""
    anchor = source.mean(0)
    centre = target.mean(0)
    u, v = source - anchor, target - centre
    length = (u * u).sum()
    if length < 1e-9:
        raise ValueError("coincident landmarks")
    dx, dy = u.T
    a = (u * v).sum()
    b = dx @ v[:, 1] - dy @ v[:, 0]
    pair = np.array([a, b]) / length
    if np.linalg.norm(pair) < 1e-5:
        raise ValueError("collapsed drawing registration")
    m = basis(pair)
    return m, centre - anchor @ m


def map_points(xy, src, dst):
    m, b = transform(src, dst)
    return xy @ m + b


def actor_track(t, rows, times):
    """Fit translation, rotation and log scale, then interpolate the small shape residual."""
    poses = np.array(rows)
    ref = poses[0] - poses[0].mean(0)
    vec = np.array([transform(ref, p)[0][0] for p in poses])
    scale = np.linalg.norm(vec, axis=1)
    angles = np.unwrap(np.arctan2(vec[:, 1], vec[:, 0]))
    centres = poses.mean(1)
    params = np.column_stack((centres, np.log(scale), angles))
    residual = (poses - centres[:, None]) @ basis(vec).transpose(0, 2, 1) / scale[:, None, None] ** 2 - ref
    motion = spline(t, params)(times)
    x, y, zoom, a = motion.T
    matrices = basis(np.column_stack((np.cos(a), np.sin(a))) * np.exp(zoom[:, None]))
    return np.stack((x, y), axis=1)[:, None] + (ref + spline(t, residual)(times)) @ matrices


def link_track(t, rows, times, lag):
    """Interpolate apparent lengths and angles separately. Lag never stretches a link."""
    pts = np.stack(rows)
    edges = np.diff(pts, axis=1)
    length = np.linalg.norm(edges, axis=-1)
    if np.min(length) < 1e-5:
        raise ValueError("zero length link")
    angles = np.unwrap(np.arctan2(edges[..., 1], edges[..., 0]), axis=0)
    target = spline(t, length)(times)
    a = spline(t, angles)(times)
    vec = target[..., None] * np.stack((np.cos(a), np.sin(a)), axis=-1)
    roots = spline(t, pts[:, 0])(times)
    path = np.cumsum(np.concatenate((roots[:, None], vec), axis=1), axis=1)
    result = np.stack([follow_chain(p, d) for p, d in zip(path, lag, strict=True)])
    err = float(abs(np.linalg.norm(np.diff(result, axis=1), axis=-1) - target).max())
    return result, err


@dataclass
class Pose:
    head: np.ndarray
    body: np.ndarray
    strands: list[np.ndarray]


def pose(row, plan):
    face = points(row["head"], 6)
    if np.linalg.norm(face[1] - face[0]) < 4 or np.linalg.norm(face[5] - face[:2].mean(0)) < 3:
        raise ValueError("missing eye span or chin")
    body = points(row["body"])
    chains = [
        points(p, 3 if s.get("pendant", False) else None)
        for s, p in zip(plan.get("strands", []), row.get("strands", []), strict=True)
    ]
    return Pose(face, body, chains)


class Track:
    def __init__(self, plan):
        rows = plan["keys"]
        keys = [pose(r, plan) for r in rows]
        t = np.array([k["frame"] for k in rows])
        times = np.arange(t[0], t[-1] + 1)
        head = actor_track(t, [k.head for k in keys], times)
        body = actor_track(t, [k.body for k in keys], times)
        # Remove camera translation, zoom and rotation by measuring the driver in the first torso's plane.
        driver = np.array([map_points(k.head[2], k.body, keys[0].body) for k in keys])
        lag = follower(t, driver, plan["fps"], plan.get("omega", 8.0), plan.get("damping", 0.6))
        lengths = np.diff(t)
        spans = lengths[np.searchsorted(t[1:], times)]
        lag[spans <= 5] = 0
        lag = np.array([d @ transform(keys[0].body, p)[0] for d, p in zip(lag, body, strict=True)])
        self.lag = lag
        self.error = 0.0
        paths = []
        for j, options in enumerate(plan.get("strands", [])):
            gain = options.get("gain", 1.0)
            radius = options["radius_px"]
            if not 0 <= gain <= 3 or not 0 < radius <= 1024:
                raise ValueError("invalid strand registration")
            chain, error = link_track(t, [k.strands[j] for k in keys], times, lag * gain)
            paths.append(chain)
            self.error = max(self.error, error)
        self.times = t
        self.poses = [
            Pose(h, b, [chain[i] for chain in paths]) for i, (h, b) in enumerate(zip(head, body, strict=True))
        ]
        # Preserve all original floating-point coordinates at the drawing times.
        for frame, k in zip(t, keys, strict=True):
            self.poses[frame - t[0]] = k

    def at(self, frame):
        return self.poses[min(frame, self.times[-1]) - self.times[0]]
