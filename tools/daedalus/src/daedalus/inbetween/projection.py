"""Choose sparse 3D keys from a sealed rig and the camera, without reading artwork."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..contract import destination, digest, hashes, write
from ..preflight_data import Inputs, number, object_field
from ..preflight_risk import _events, _sensors
from . import adjacent
from .gaps import choose

PLAN = "daedalus-inbetween/0.3"
KEYS = "aether-key-plan/0.1"


def _file(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or ".." in Path(name).parts:
        raise ValueError("expected a relative numerical input")
    path = (root / name).resolve(strict=True)
    if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("expected a file inside the plan folder")
    return path


def _arrays(rows, key, shape):
    values = np.asarray([row[key] for row in rows])
    if values.shape != (len(rows), *shape) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"invalid camera {key}")
    return values.astype(float)


class Cameras:
    perspective = True

    def __init__(self, config, track):
        if config.get("schema_version") != "model3d-cameras/0.1" or config.get("unit", "m") != "m":
            raise ValueError("expected model3d-cameras/0.1 in metres")
        size = config["resolution"]
        if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
            raise ValueError("invalid camera resolution")
        self.size = size
        fps = number(config.get("fps", track.fps), "fps", 1)
        if abs(fps - track.fps) > 1e-9:
            raise ValueError("camera and trajectory fps differ")
        self.fps = fps
        rows = config["frames"]
        if (
            not isinstance(rows, list)
            or not 2 <= len(rows) <= 901
            or any(not isinstance(r, dict) or type(r.get("T")) is not int for r in rows)
        ):
            raise ValueError("need 2..901 camera times")
        rows = sorted(rows, key=lambda r: r["T"])
        start = rows[0]["T"]
        if start < 1 or rows[-1]["T"] > track.frames or any(r["T"] != start + i for i, r in enumerate(rows)):
            raise ValueError("need contiguous camera times inside poses")
        self.start = start
        self.span = slice(start - 1, start - 1 + len(rows))
        self.cuts = []
        previous = None
        for i, r in enumerate(rows):
            shot = r.get("shot_id", r.get("x_shot_id"))
            if ("shot_id" in r and "x_shot_id" in r) or (shot is not None and type(shot) not in (str, int)):
                raise ValueError("invalid shot id")
            if i and previous != shot:
                self.cuts.extend((i - 1, i))
            previous = shot
        matrices = _arrays(rows, "matrix", (4, 4))
        self.origin = matrices[:, :3, 3]
        self.basis = matrices[:, :3, :3] * [1, -1, -1]
        if (
            not np.allclose(matrices[:, 3], [0, 0, 0, 1])
            or not np.allclose(self.basis.swapaxes(-1, -2) @ self.basis, np.eye(3), atol=1e-5)
            or (np.linalg.det(self.basis) <= 0).any()
        ):
            raise ValueError("need rigid cameras")
        self.focal = _arrays(rows, "focal_px", ())
        if (self.focal <= 0).any():
            raise ValueError("expected positive focal length")
        self.principal = _arrays(rows, "principal_px", (2,))

    @property
    def scale(self):
        return self.focal[:, None]

    def project_frame(self, points, frame):
        # Iris verification needs the camera of this beat, not a projection
        # of the same posed face against every camera on the timeline.
        view = np.einsum("ni,ij->nj", points - self.origin[frame], self.basis[frame])
        if (view[:, 2] <= 0).any():
            return None
        view[:, :2] *= self.focal[frame] / view[:, 2:]
        view[:, :2] += self.principal[frame]
        if not np.isfinite(view).all():
            raise ValueError("non-finite projection")
        return view

    def project(self, points):
        relative = points[self.span] - self.origin[:, None, :]
        view = np.einsum("tni,tij->tnj", relative, self.basis)
        if (view[:, :, 2] <= 0).any():
            raise ValueError("projected point at or behind camera")
        view[:, :, :2] *= self.focal[:, None, None] / view[:, :, 2:]
        view[:, :, :2] += self.principal[:, None, :]
        if not np.isfinite(view).all():
            raise ValueError("non-finite projection")
        return view


@dataclass(frozen=True)
class Limits:
    max_gap: int
    reach_px: float
    view_deg: float
    bend_px: float
    turn_deg: float
    window: str = "cover"


def _request(plan, camera):
    options = {"schema_version", "camera", "poses", "keys", "accepted", *Limits.__annotations__}
    if set(plan) - options or plan.get("accepted", False) is not False:
        raise ValueError("invalid projected drawing option")
    gap = plan.get("max_gap", min(120, math.ceil(2.5 * camera.fps)))
    if type(gap) is not int or not 1 <= gap <= 120:
        raise ValueError("expected max_gap of 1..120 frames")
    given = plan.get("keys", [])
    if (
        not isinstance(given, list)
        or any(type(k) is not int or not camera.start <= k < camera.start + len(camera.focal) for k in given)
        or given != sorted(set(given))
    ):
        raise ValueError("invalid mandatory camera times")
    window = plan.get("window", "cover")
    if window not in ("cover", "adjacent"):
        raise ValueError("expected window cover or adjacent")
    defaults = (80, 30, 16) if window == "adjacent" else (60, 20, 4)
    reach, view, bend, turn = (
        number(plan.get(field, default), field, 1e-6)
        for field, default in (
            ("reach_px", defaults[0]),
            ("view_deg", defaults[1]),
            ("bend_px", defaults[2]),
            ("turn_deg", 25),
        )
    )
    if max(view, turn) > 180:
        raise ValueError("rotation limits cannot exceed 180 degrees")
    return Limits(gap, reach, view, bend, turn, window), {k - camera.start for k in given}


def _anchors(track, camera):
    # Include the true tail of each numerical chain and local head axes, so
    # even a pure rotation about a stationary root has a projected trajectory.
    points = [track.points]
    bones = list(range(len(track.names)))
    for name in sorted(track.links):
        if name in track.index and "tail" in track.links[name]:
            points.append(track.carried(name, track.links[name]["tail"])[:, None, :])
            bones.append(track.index[name])
    for name in ("Head", "Neck", "Chest", "Hips"):
        if name in track.index:
            i = track.index[name]
            offset = 0.045 if name in ("Head", "Neck") else 0.08
            for axis in np.eye(3):
                points.append(track.carried(name, track.rest[i] + offset * axis)[:, None, :])
                points.append(track.carried(name, track.rest[i] - offset * axis)[:, None, :])
                bones.extend((i, i))
    return camera.project(np.concatenate(points, axis=1)), np.asarray(bones, np.int32)


def _risks(track, camera, keys):
    sensors = _sensors(track)
    if not sensors:
        return []
    points, radii = zip(*sensors.values(), strict=True)
    screen = camera.project(np.stack(points, axis=1))
    radius = camera.focal[:, None] * np.array(radii) / screen[:, :, 2]
    events, _ = _events(list(sensors), screen, radius, sorted(keys))
    return events


def _cover(first, last, screen, view, face, limits):
    # Apply the variable-gap covering/pruning rule to projected skeleton
    # samples. Limit each table to one bounded temporal block.
    if last - first < 2:
        return []
    times = list(range(first, last + 1))
    xy = screen[first : last + 1, :, :2]
    axes = view[first : last + 1]
    cosine = 1 + 2 * math.cos(math.radians(limits.view_deg))
    tables = []
    for i in range(len(times)):
        diff = xy - xy[i]
        distance = np.einsum("tni,tni->tn", diff, diff)
        dot = np.einsum("tnij,nij->tn", axes, axes[i])
        seen = (distance <= limits.reach_px**2) & (dot >= cosine - 1e-5)
        seen[i] = True
        tables.append((np.where(seen, 0, np.inf).astype(np.float32), face))
    return choose(times, tables, np.array([3.0, 0.0, 0.0]), {first, last})


def _refine(keys, screen, tolerance):
    # Split at the largest deviation from the endpoint chord. Warp still
    # follows the actual curve, not this straight line.
    xy = screen[:, :, :2]
    times = sorted(keys)
    queue = list(zip(times[:-1], times[1:], strict=True))
    while queue:
        left, right = queue.pop()
        if right - left < 2:
            continue
        t = np.arange(1, right - left)[:, None, None] / (right - left)
        offset = xy[left + 1 : right] - (xy[left] + (xy[right] - xy[left]) * t)
        error = np.einsum("tni,tni->tn", offset, offset).max(1)
        i = int(error.argmax())
        if error[i] > tolerance**2:
            mid = left + i + 1
            keys.add(mid)
            queue.extend(((left, mid), (mid, right)))


def schedule(track, camera, anchors, bones, limits, mandatory):
    keys = {0, len(anchors) - 1, *mandatory, *camera.cuts}
    view = np.einsum("tij,tnik->tnjk", camera.basis, track.matrices[camera.span, :, :3, :3])
    body = [track.index[k] for k in ("Hips", "Chest", "Head") if k in track.index] or [0]
    dot = np.einsum("tnij,tnij->tn", view[:-1, body], view[1:, body])
    turns = np.flatnonzero(dot.min(1) <= 1 + 2 * math.cos(math.radians(limits.turn_deg)))
    for i in turns.tolist():
        keys.update((i, i + 1))
    screen = anchors[:, : len(track.names)]
    face = np.asarray([name in ("Head", "Neck") for name in track.names])
    if limits.window == "adjacent":
        # Fix key-independent hazards before fitting any chords. Adding a
        # reach key changes those chords, so refit its new neighbours too.
        direct = {e["frame"] for e in _risks(track, camera, [])}
        while True:
            keys.update(direct)
            adjacent.fill(keys, anchors, view, face, bones, limits)
            direct.update(e["frame"] for e in _risks(track, camera, keys))
            if direct <= keys:
                return sorted(camera.start + k for k in keys), sorted(camera.start + k for k in direct)
    fixed = sorted(keys)
    for start, stop in zip(fixed[:-1], fixed[1:], strict=True):
        for first in range(start, stop, limits.max_gap):
            last = min(first + limits.max_gap, stop)
            keys.update((first, last))
            keys.update(_cover(first, last, screen, view, face, limits))
    _refine(keys, anchors, limits.bend_px)
    events = _risks(track, camera, keys)
    keys.update(e["frame"] for e in events)
    return sorted(camera.start + k for k in keys), sorted({camera.start + e["frame"] for e in events})


def sealed_frames(inputs, filename, plan, camera):
    """Authenticate the handoff, then map camera T to zero-based audit frames."""
    if not isinstance(camera, Cameras):
        raise ValueError("a sealed plan requires its camera track")
    if (
        plan.get("accepted") is not False
        or type(plan.get("images_opened")) is not int
        or plan["images_opened"] != 0
        or plan.get("resolution") != camera.size
        or plan.get("fps") != camera.fps
    ):
        raise ValueError("invalid sealed plan")
    keys = plan["keys"]
    if (
        not isinstance(keys, list)
        or len(keys) < 2
        or any(type(i) is not int for i in keys)
        or sorted(set(keys)) != keys
        or keys[0] != 1
        or keys[-1] != len(camera.focal)
    ):
        raise ValueError("invalid sealed camera times")
    path = _file(Path(filename).resolve(strict=True).parent, plan["anchors"])
    inputs.record("anchors", path)
    seals = object_field(plan["sha256"], "key plan hashes")
    if "drawing_poses" in seals and "drawing_poses" not in inputs.records:
        raise ValueError("sealed drawing_poses requires --drawing-poses")
    for field in ("camera", "model", "poses", "anchors", "skeleton", "rig", "drawing_poses"):
        if field in ("rig", "drawing_poses") and field not in inputs.records and field not in seals:
            continue
        if not inputs.records.get(field) or seals.get(field) != inputs.records[field]["sha256"]:
            raise ValueError(f"stale key plan: {field}")
    return [t - 1 for t in keys]


def projected(take, filename, plan, target, *, default_poses=None):
    inputs = Inputs(take)
    root = Path(filename).resolve(strict=True).parent
    poses = _file(root, plan["poses"]) if "poses" in plan else default_poses
    if poses and poses.suffix.lower() != ".npz":
        raise ValueError("use poses.npz for a projected key plan")
    track = inputs.track(poses, None)
    config = object_field(inputs.optional("camera", _file(root, plan["camera"])), "camera")
    camera = Cameras(config, track)
    limits, mandatory = _request(plan, camera)
    anchors, bones = _anchors(track, camera)
    keys, direct = schedule(track, camera, anchors, bones, limits, mandatory)
    with destination(target) as folder:
        path = folder / "anchors.npz"
        np.savez(path, anchors=anchors, bones=bones)
        seals = {k: v["sha256"] for k, v in inputs.records.items() if v is not None}
        seals["anchors"] = digest(path)
        write(
            folder / "keys.json",
            dict(
                schema_version=KEYS,
                accepted=False,
                images_opened=0,
                fps=camera.fps,
                resolution=camera.size,
                keys=keys,
                anchors=path.name,
                sha256=seals,
                # Preserve the original cover-plan byte representation.
                limits={k: v for k, v in vars(limits).items() if k != "window" or v != "cover"},
                recommended_direct_frames=direct,
            ),
        )
        write(folder / "manifest.json", dict(accepted=False, files=hashes(folder)))
    return dict(
        accepted=False,
        images_opened=0,
        frames=len(anchors),
        drawings=len(keys),
        generated=0,
        pins=len(bones),
        planned_inbetweens=len(anchors) - len(keys),
    )
