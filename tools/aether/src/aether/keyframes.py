"""File boundary for Aether key images. Only scheduled key pairs can read an image."""

import hashlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import contract, workers
from .contract import digest, number, read, vector, write
from .laplace.keyflow import between


@dataclass(frozen=True)
class Key:
    frame: int
    rgb: Path
    depth: Path
    sha256: tuple[str, str]


def _file(root, name):
    path = (root / contract.relative(name)).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"invalid keyflow input: {name}")
    return path


def _keys(record, root, times):
    if not isinstance(times, list) or len(times) < 2 or any(type(f) is not int or f < 0 for f in times):
        raise ValueError("keys must contain at least two non-negative frame numbers")
    if times != sorted(set(times)):
        raise ValueError("keys must be strictly increasing")
    samples = {}
    for row in record["samples"]:
        if not isinstance(row, dict) or type(row.get("T")) is not int or row["T"] in samples:
            raise ValueError("invalid or duplicate sample time")
        samples[row["T"]] = row
    result = []
    for frame in times:
        row = samples[frame]
        rgb, depth = (_file(root, row[k]) for k in ("file", "depth"))
        hashes = digest(rgb), digest(depth)
        if row.get("sha256", hashes[0]) != hashes[0] or row.get("depth_sha256", hashes[1]) != hashes[1]:
            raise ValueError(f"key hash mismatch at {frame}")
        result.append(Key(frame, rgb, depth, hashes))
    return result


def _input(spec):
    data = read(spec)
    contract.keys(data, ("schema_version", "render", "keys", "anchors", "background_rgb", "accepted"), "keyflow")
    if data["schema_version"] != "aether-keyflow/0.1" or data.get("accepted", False) is not False:
        raise ValueError("expected aether-keyflow/0.1 without acceptance")
    root = Path(spec).resolve(strict=True).parent
    source = _file(root, data["render"])
    record = read(source)
    if record["schema_version"] != "aether-render/0.1" or record["accepted"] is not False:
        raise ValueError("expected aether-render/0.1 without acceptance")
    size = record["resolution"]
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
        raise ValueError("invalid resolution")
    fps = number(record["fps"], "fps", positive=True)
    limits = vector(record["depth_range_m"], 2, "depth_range_m", positive=True)
    if limits[1] <= limits[0]:
        raise ValueError("invalid depth range")
    keys = _keys(record, source.parent, data["keys"])
    path = _file(root, data["anchors"])
    points = contract.load_npz(path)["anchors"]
    frames = keys[-1].frame - keys[0].frame + 1
    if (
        points.ndim != 3
        or points.shape[0] != frames
        or not points.shape[1]
        or points.shape[2] != 3
        or points.dtype.kind not in "fiu"
        or not np.isfinite(points).all()
        or np.any(points[:, :, 2] <= 0)
    ):
        raise ValueError("anchors must be finite (frames, points, 3) with positive depth")
    plate = vector(data.get("background_rgb", [0, 0, 0]), 3, "background_rgb", lower=0, upper=255)
    return keys, np.ascontiguousarray(points, dtype=np.float64), tuple(size), fps, tuple(limits), np.array(plate)


def _load(key, size):
    result = []
    for path, mode in ((key.rgb, "RGB"), (key.depth, "I;16")):
        with Image.open(path, formats=["PNG"]) as image:
            if image.mode != mode or image.size != size or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"expected {mode} PNG at {size} for frame {key.frame}")
            result.append(np.asarray(image))
    return tuple(result)


def _save(folder, f, pixels, key=None):
    names = [f"frames_{layer}/{f:04d}.png" for layer in ("beauty", "depth")]
    for i, (name, array) in enumerate(zip(names, pixels, strict=True)):
        path = folder / name
        if key is not None:
            copyfile((key.rgb, key.depth)[i], path)
            if digest(path) != key.sha256[i]:
                raise ValueError(f"key changed during interpolation at {f}")
        else:
            Image.fromarray(array).save(path, format="PNG", compress_level=1)
    image = folder / names[0]
    return dict(T=f, f=f, file=names[0], sha256=digest(image), bytes=image.stat().st_size)


def _interval(pair, *, folder, start, size, limits, plate, track):
    left, right, final = pair
    first = _load(left, size)
    rows = [_save(folder, left.frame, first, left)]
    if right.frame > left.frame + 1 or final:
        last = _load(right, size)
        if right.frame > left.frame + 1:
            points = workers.reopen(track)["anchors"] if isinstance(track, dict) else track
            anchors = points[left.frame - start : right.frame - start + 1]
            for f, pixels in enumerate(between(first, last, anchors, limits, plate), left.frame + 1):
                rows.append(_save(folder, f, pixels))
        if final:
            rows.append(_save(folder, right.frame, last, right))
    return rows


def interpolate(spec, target, *, jobs=1):
    keys, points, size, fps, limits, plate = _input(spec)
    pairs = [(a, b, b == keys[-1]) for a, b in zip(keys[:-1], keys[1:], strict=True)]
    count = workers.worker_count(jobs, len(pairs), 384 * 1024**2 + 224 * size[0] * size[1])
    points.setflags(write=False)
    times = [k.frame for k in keys]
    with contract.destination(target) as folder:
        for layer in ("frames_beauty", "frames_depth"):
            (folder / layer).mkdir()
        work = partial(_interval, folder=folder, start=times[0], size=size, limits=limits, plate=plate)
        if count == 1:
            batches = [work(pair, track=points) for pair in pairs]
        else:
            with TemporaryDirectory() as tmp, workers.pool(count, None) as executor:
                shared = workers.mapped(tmp, {"anchors": points})
                batches = list(executor.map(partial(work, track=shared), pairs))
        rows = sorted((r for batch in batches for r in batch), key=lambda r: r["T"])
        if [row["T"] for row in rows] != list(range(times[0], times[-1] + 1)):
            raise RuntimeError("missing or overlapping key intervals")
        write(
            folder / "frames.json",
            dict(
                schema_version="model3d-frames/0.1",
                accepted=False,
                directory=".",
                resolution=size,
                fps=fps,
                frames=rows,
                missing=[],
            ),
        )
        write(folder / "finish.json", dict(schema_version="dance-finish/0.1", frames="frames.json"))
        summary = dict(accepted=False, frames=len(rows), keys=times, resolution=size, fps=fps)
        write(
            folder / "keyflow.json",
            dict(
                schema_version="aether-keyflow-report/0.1",
                **summary,
                depth_range_m=limits,
                anchors_sha256=hashlib.sha256(points).hexdigest(),
                key_hashes=[dict(T=k.frame, rgb=k.sha256[0], depth=k.sha256[1]) for k in keys],
            ),
        )
        write(folder / "manifest.json", dict(accepted=False, files=contract.hashes(folder)))
    return dict(**summary, workers=count)
