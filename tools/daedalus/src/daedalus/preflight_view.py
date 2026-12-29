"""Fixed cameras and geometry-only subpixel visibility on the iris footprints."""

import re

import numpy as np

from .coords import VIEWS
from .preflight_data import number, object_field, row, vector

SUB = 8
EPS = 1e-9  # metres, coplanar triangles do not cover one another


def _unit(a):
    length = np.linalg.norm(a)
    if length < 1e-12:
        raise ValueError("degenerate camera axes")
    return a / length


class Camera:
    """Screen X right, Y down. Smaller depth in metres is closer to the eye."""

    def __init__(self, config, coords):
        object_field(config, "camera")
        size = config.get("size", [config.get("width"), config.get("height")])
        if not isinstance(size, list) or len(size) != 2 or any(type(i) is not int or i < 1 for i in size):
            raise ValueError("camera needs size [width, height]")
        self.size = np.array(size)
        if "origin" in config and np.shape(config["origin"]) != (2,):
            raise ValueError("invalid camera origin")
        self.perspective = "focal_px" in config
        self.eye = np.zeros(3)
        origin = self.size * 0.5
        if self.perspective:
            self.eye = vector(config["eye"])
            forward = (
                _unit(vector(config["target"]) - self.eye) if "target" in config else np.array([0.0, 1.0, 0.0])
            )
            right = _unit(np.cross(forward, vector(config.get("up", [0, 0, 1]))))
            self.axes = np.stack([right, np.cross(forward, right), forward])
            self.scale = number(config["focal_px"], "focal_px", 1e-12)
        else:
            c, s = VIEWS[config.get("view", "front")]
            self.axes = np.array([[c, s, 0], [0, 0, -1], [-s, c, 0]])
            if "pixels_per_m" in config:
                self.scale = number(config["pixels_per_m"], "pixels_per_m", 1e-12)
            elif coords is not None:
                scale = number(config.get("scale", 1), "scale", 1e-12)
                self.scale = scale / coords.px_to_m
                origin = np.asarray(config.get("origin", [size[0] / 2, 0]), float) + [0, coords.floor_row * scale]
            else:
                raise ValueError("orthographic camera needs pixels_per_m or take coordinates")
        if self.perspective or "pixels_per_m" in config:
            origin = config.get("origin", origin)
        self.origin = np.asarray(origin, float)
        if self.origin.shape != (2,) or not np.isfinite(self.origin).all():
            raise ValueError("invalid camera origin")

    def project_frame(self, points, frame):
        return self.project(points)

    def project(self, xyz):
        xy, z = np.split(np.einsum("...i,ji->...j", xyz - self.eye, self.axes), [2], axis=-1)
        if self.perspective:
            if (z <= EPS).any():
                return None
            xy /= z
        screen = np.concatenate((self.origin + xy * self.scale, z), axis=-1)
        if not np.isfinite(screen).all():
            raise ValueError("non-finite projection")
        return screen


def _depth(triangles, low, high, perspective):
    """Nearest geometry on (i + 1/2)/8. Allocate a tile of one eye, never a frame."""
    width, height = high - low
    result = np.full(width * height, np.inf)
    lo = np.maximum(low, np.ceil(triangles[:, :, :2].min(axis=1) * SUB - 0.5))
    hi = np.minimum(high, np.floor(triangles[:, :, :2].max(axis=1) * SUB - 0.5) + 1)
    a, b, c = triangles.transpose(1, 0, 2)
    ux, uy = (b[:, :2] - a[:, :2]).T
    vx, vy = (c[:, :2] - a[:, :2]).T
    det = ux * vy - uy * vx
    use = (hi > lo).all(1) & (abs(det) > 1e-14)
    if not use.any():
        return result
    lo, hi = lo[use].astype(int), hi[use].astype(int)
    ox, oy = a[use, :2].T
    # The two barycentric coordinates and depth (reciprocal for a pinhole)
    # are affine functions of screen position. Fit the coefficients once per face.
    sx, sy = vy[use] / det[use], -vx[use] / det[use]
    tx, ty = -uy[use] / det[use], ux[use] / det[use]
    z = triangles[use, :, 2]
    z0, z1, z2 = (1 / z if perspective else z).T
    spans = hi - lo
    offsets = np.r_[0, np.cumsum(spans[:, 0] * spans[:, 1])]
    for start in range(0, int(offsets[-1]), 65536):
        k = np.arange(start, min(start + 65536, offsets[-1]))
        ids = np.searchsorted(offsets, k, side="right") - 1
        y, x = np.divmod(k - offsets[ids], spans[ids, 0])
        x += lo[ids, 0]
        y += lo[ids, 1]
        dx, dy = (x + 0.5) / SUB - ox[ids], (y + 0.5) / SUB - oy[ids]
        s = dx * sx[ids] + dy * sy[ids]
        t = dx * tx[ids] + dy * ty[ids]
        inside = (s >= -1e-12) & (t >= -1e-12) & (s + t <= 1 + 1e-12)
        i = ids[inside]
        u, v = s[inside], t[inside]
        depth = (1 - u - v) * z0[i] + u * z1[i] + v * z2[i]
        index = (y[inside] - low[1]) * width + x[inside] - low[0]
        np.minimum.at(result, index, 1 / depth if perspective else depth)
    return result


def _parts(track):
    m = track.mesh
    if not {"faces", "part", "part_names"} <= m.keys():
        return None
    names = m["part_names"].tolist()
    labels = m["part"][m["faces"][:, 0]]
    options = object_field(track.rig.get("preflight", {}), "rig.preflight")
    irises = object_field(options.get("iris", {}), "rig.preflight.iris")
    eyes = {}
    for side in ("L", "R"):
        default = [name for name in names if re.fullmatch(r"iris[._-]" + side, name, re.I)]
        parts = irises.get(side, default)
        eyes[side] = np.isin(labels, [names.index(n) for n in parts])
    if not all(eye.any() for eye in eyes.values()):
        return None
    materials = m.get("materials", [""] * len(names))
    default = [
        n
        for n, material in zip(names, materials, strict=True)
        if re.search(r"hair|bang|fringe|strand|sleeve", f"{n} {material}", re.I)
    ]
    default.extend(object_field(track.spec.get("look", {}), "look").get("face_blockers", []))
    blockers = np.isin(labels, [names.index(n) for n in options.get("blockers", default)])
    if not blockers.any():
        return None
    if (eyes["L"] & eyes["R"]).any() or (blockers & (eyes["L"] | eyes["R"])).any():
        raise ValueError("iris and blocker parts must be disjoint")
    return eyes, blockers


def _visible(tri, bounds, iris, blockers, camera):
    first, last = bounds
    eye = tri[iris]
    low = np.maximum(0, np.floor(first[iris, :2].min(0) * SUB))
    high = np.minimum(np.asarray(camera.size) * SUB, np.ceil(last[iris, :2].max(0) * SUB))
    exposed = hidden = 0
    if np.all(high > low):
        # No candidate beyond the farthest iris vertex can obscure this eye.
        near = (
            (last[:, 0] * SUB >= low[0])
            & (first[:, 0] * SUB < high[0])
            & (last[:, 1] * SUB >= low[1])
            & (first[:, 1] * SUB < high[1])
            & (first[:, 2] < last[iris, 2].max() - EPS)
        )
        other, cover = tri[near & ~(iris | blockers)], tri[near & blockers]
        for y in range(int(low[1]), int(high[1]), 512):
            for x in range(int(low[0]), int(high[0]), 512):
                tile = np.array([x, y])
                end = np.minimum(tile + 512, high).astype(int)
                z = _depth(eye, tile, end, camera.perspective)
                visible = np.isfinite(z) & (_depth(other, tile, end, camera.perspective) >= z - EPS)
                exposed += int(visible.sum())
                hidden += int((visible & (_depth(cover, tile, end, camera.perspective) < z - EPS)).sum())
    return dict(exposed=exposed, occluded=hidden, percent=100 * hidden / exposed if exposed else None)


def iris_occlusion(track, camera, accents):
    key = "iris_occlusion"
    if camera is None or not accents:
        return row(key, "not_run", "need camera and accent frames")
    parts = _parts(track)
    if parts is None:
        return row(key, "not_run", "need both iris meshes and potential occluders")
    eyes, blockers = parts
    records, problems, skipped = [], [], []
    for frame in accents:
        screen = camera.project_frame(track.vertices(frame), frame)
        if screen is None:
            skipped.append(dict(frame=frame, reason="geometry at or behind camera"))
            continue
        tri = screen[track.mesh["faces"]]
        a, b, c = tri.transpose(1, 0, 2)
        bounds = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
        samples = {s: _visible(tri, bounds, eye, blockers, camera) for s, eye in eyes.items()}
        if any(not eye["exposed"] for eye in samples.values()):
            skipped.append(dict(frame=frame, reason="no exposed samples for one or both eyes", eyes=samples))
            continue
        weighted = 100 * sum(v["occluded"] for v in samples.values()) / sum(v["exposed"] for v in samples.values())
        worst = max(v["percent"] for v in samples.values())
        records.append(dict(frame=frame, eyes=samples, weighted_pct=weighted, max_eye_pct=worst))
        if weighted > 0.5 or worst > 1:
            problems.append(dict(frame=frame, weighted_pct=weighted, max_eye_pct=worst))
    metrics = dict(
        grid=SUB,
        frames=records,
        skipped=skipped,
        max_weighted_pct=max((r["weighted_pct"] for r in records), default=None),
        max_eye_pct=max((r["max_eye_pct"] for r in records), default=None),
    )
    status = "pass" if not skipped else ("partial" if records else "not_run")
    return row(
        key, "fail" if problems else status, f"measured {len(records)}/{len(accents)} accents", metrics, problems
    )
