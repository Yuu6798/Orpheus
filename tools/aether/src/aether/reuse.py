"""Exact frame reuse. Fingerprint the renderer inputs, never the location of a take."""

import hashlib
import shutil
import weakref
from pathlib import Path

import numpy as np

from .contract import backend_info, canonical, digest, engine, environment, number, read, verify
from .fields import trail_history
from .keypasses import saved_paths


def _key(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _arrays(items):
    """Separate names, dtypes, shapes and bytes. Do not concatenate a whole baked character."""
    h = hashlib.sha256()
    for name, a in sorted(items.items()):
        # Array order can change the reduction used by einsum, including
        # which side of a Z16 rounding boundary a transformed point lands on.
        # A row of morph weights is read one scalar at a time. Its stride
        # can vary between inline and file inputs without affecting the math.
        strides = a.strides if a.ndim > 1 and a.size else ()
        h.update(canonical([name, a.dtype.str, a.shape, strides]).encode())
        h.update(b"\n")
        if a.size:
            h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


def _camera(camera):
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(camera).items()}


class FrameInputs:
    """Resolve files before hashing. A change to one row must not evict an entire clip."""

    def __init__(self, data, static, shots, backend, *, wind=None, cloth=None):
        # These are consumed by the loaders. Hash their resolved values below.
        resolved = {
            "take",
            "bake",
            "splats_static",
            "morph_weights",
            "stage",
            "transform",
            "cameras",
            "cloth",
            "poses",
            "key_plan",
        }
        settings = {k: v for k, v in data.items() if k not in resolved}
        if wind is not None:
            settings["wind"] = wind
        self.shots = shots
        self.trail = max(
            (
                number(f.get("trail_s", 1.1), "trail_s", positive=True)
                for f in data.get("fields", [])
                if isinstance(f, dict) and f.get("kind") == "ribbon_trail"
            ),
            default=0.0,
        )
        if cloth is not None:
            settings["cloth"] = _arrays({k: v for k, v in vars(cloth).items() if k != "offsets"})
        self.common = _key(
            dict(
                code=engine(),
                environment=environment(),
                backend=backend_info(backend),
                settings=settings,
                static=_arrays(static),
            )
        )
        self._stage = None
        self._stage_key = None

    def at(self, camera, track, stage, shutter=None, *, curve_open=False):
        # StageSource reuses the object for static backgrounds. A weak reference lets it
        # release an animated background before loading the next one.
        if self._stage is None or self._stage() is not stage:
            self._stage = weakref.ref(stage)
            self._stage_key = _arrays(vars(stage))

        def pose(t):
            matrices, morph = track.at(t)
            values = dict(matrices=matrices, morph=morph)
            if getattr(track, "cloth", None) is not None:
                values["cloth"] = track.cloth.offsets[t - 1]
            return _arrays(values)

        def shot(c):
            if not self.trail:
                return _camera(c)
            return [_camera(c), [[p.seconds, p.dancer.tolist()] for p in trail_history(self.shots, c, self.trail)]]

        frame = [self.common, shot(camera), pose(camera.T), self._stage_key]
        if curve_open:
            frame.extend((pose(camera.T - 1), pose(camera.T + 1)))
        if shutter is not None:
            # The exposure uses adjacent camera transforms, deformation and stage positions.
            samples = ((shutter.before, shutter.previous_stage), (shutter.after, shutter.next_stage))
            for neighbour, positions in samples:
                frame.append([shot(neighbour), pose(neighbour.T), _arrays({"mu": positions})])
        return _key(frame)


class Previous:
    """Read only verified render output. Never use a cached path as a copy destination."""

    def __init__(self, folder, target):
        folder = Path(folder).resolve(strict=True)
        if Path(target).resolve().is_relative_to(folder):
            raise ValueError("reuse output must be outside reference")
        result = verify(folder)
        if result["operation"] != "render":
            raise ValueError("--reuse requires a previous render")
        self.folder = folder / "take" if result["frozen"] else folder
        self.files = read(self.folder / "manifest.json")["files"]
        report = read(self.folder / "render.json")
        if report["schema_version"] != "aether-render/0.1" or report["accepted"] is not False:
            raise ValueError("invalid previous render")
        self.rows = {row["T"]: row for row in report["samples"]}
        self.copied = 0

    def copy(self, t, key, folder):
        row = self.rows.get(t)
        if row is None or row.get("input_sha256") != key:
            return None
        for field, layer in (("file", "frames_beauty"), ("depth", "frames_depth")):
            name = f"{layer}/{t:04d}.png"
            if row[field] != name:
                raise ValueError("invalid previous frame path")
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(self.folder / name, path)
            if digest(path) != self.files[name]:
                raise ValueError(f"previous frame changed during reuse: {name}")
        for name in saved_paths(row, t):
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(self.folder / name, path)
            if digest(path) != self.files[name]:
                raise ValueError(f"prior layer changed during reuse: {name}")
        self.copied += 1
        return row
