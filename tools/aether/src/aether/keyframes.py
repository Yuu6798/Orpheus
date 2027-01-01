"""File boundary for Aether key images. Only scheduled key pairs can read an image."""

import hashlib
from dataclasses import dataclass
from functools import partial
from itertools import repeat
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import contract, workers
from .contract import digest, number, read, vector, write
from .keyflow.tiles import INSPECTION_SCHEMA, build_inspection_record
from .keypasses import NAMES, check_plan
from .laplace.keyflow import Endpoint, between
from .laplace.outlines import composite, scenery, sharpened, surface


@dataclass(frozen=True)
class Key:
    frame: int
    rgb: Path
    depth: Path
    sha256: tuple[str, ...]
    layers: tuple["Key", ...] = ()
    plate: Path | None = None
    focal: float | None = None
    scene: "Key | None" = None


@dataclass(frozen=True)
class Options:
    sharp: bool
    ink_threshold: float
    indices: tuple[tuple[int, ...], ...]


def _file(root, name):
    path = (root / contract.relative(name)).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"invalid keyflow input: {name}")
    return path


def _pair(root, row, frame, *, required=False):
    rgb, depth = (_file(root, row[k]) for k in ("file", "depth"))
    hashes = digest(rgb), digest(depth)
    for field, sha in zip(("sha256", "depth_sha256"), hashes, strict=True):
        if row.get(field, None if required else sha) != sha:
            raise ValueError(f"key hash mismatch at {frame}")
    return Key(frame, rgb, depth, hashes)


def _indices(record, arrays, n):
    if "key_layers" not in record:
        return ()
    groups = record["key_layers"]
    if [g["name"] for g in groups] != list(NAMES):
        raise ValueError("expected back/body/front groups")
    bones = arrays.get("bones", np.arange(n))
    labels = arrays.get("layers")
    for ids in (bones, labels):
        if ids is not None and (ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids < 0)):
            raise ValueError("invalid anchor membership")
    if labels is not None and np.any(labels > 2):
        raise ValueError("invalid anchor layer")
    indices = []
    for i, g in enumerate(groups):
        mask = (labels == i) if labels is not None else np.isin(bones, g["bones"])
        if not g["count"]:
            indices.append(())
            continue
        if not mask.any():
            raise ValueError(f"missing anchors for {g['name']}")
        indices.append(tuple(np.flatnonzero(mask).tolist()))
    return tuple(indices)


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
        key = _pair(root, row, frame)
        if "key_layers" not in record:
            result.append(key)
            continue
        if [r["name"] for r in row["layers"]] != list(NAMES):
            raise ValueError("key layers do not match render")
        layers = tuple(_pair(root, r, frame, required=True) for r in row["layers"])
        hashes = key.sha256 + tuple(sha for part in layers for sha in part.sha256)
        scene = None
        if "scene" in row:
            if row["scene"]["name"] != "scene":
                raise ValueError("invalid scene pass")
            scene = _pair(root, row["scene"], frame, required=True)
            hashes += scene.sha256
        elif record["key_layers"][0]["count"] and row.get("count", 0) > record.get("character_splats", 0):
            raise ValueError("render mixed scenery and moving back parts: redraw the keys")
        if result and (scene is None) != (result[0].scene is None):
            raise ValueError("inconsistent scene passes")
        plate = None
        if "plate" in row:
            plate = _file(root, row["plate"]["file"])
            sha = digest(plate)
            if row["plate"]["sha256"] != sha:
                raise ValueError("key plate hash mismatch")
            hashes += (sha,)
        focal = number(row["focal_px"], "focal_px", positive=True) if "focal_px" in row else None
        result.append(Key(frame, key.rgb, key.depth, hashes, layers, plate, focal, scene))
    return result


def _input(spec, data):
    contract.keys(
        data,
        (
            "schema_version",
            "render",
            "keys",
            "anchors",
            "background_rgb",
            "accepted",
            "key_plan",
            "sharp",
            "ink_threshold",
        ),
        "keyflow",
    )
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
    limits = vector(record["depth_range_m"], 2, "depth_range_m", lower=0)
    if limits[1] <= limits[0]:
        raise ValueError("invalid depth range")
    if "key_plan" in data:
        if "keys" in data or "anchors" in data:
            raise ValueError("key_plan supplies both keys and anchors")
        plan_path = _file(root, data["key_plan"])
        if digest(plan_path) != record.get("key_plan_sha256"):
            raise ValueError("key plan does not match render")
        plan = read(plan_path)
        times = check_plan(plan, size, fps)
        path = _file(plan_path.parent, plan["anchors"])
        if digest(path) != plan["sha256"].get("anchors"):
            raise ValueError("stale key plan: anchors")
    else:
        if "key_plan_sha256" in record:
            raise ValueError("sealed render requires its key_plan")
        times = data["keys"]
        path = _file(root, data["anchors"])
    keys = _keys(record, source.parent, times)
    arrays = contract.load_npz(path)
    points = arrays["anchors"]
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
    sharp = data.get("sharp", False)
    if type(sharp) is not bool:
        raise ValueError("sharp must be boolean")
    cutoff = number(data.get("ink_threshold", 64), "ink_threshold", lower=0, upper=255)
    options = Options(sharp, cutoff, _indices(record, arrays, points.shape[1]))
    plate = vector(
        data.get("background_rgb", record.get("background_rgb", [0, 0, 0])), 3, "background_rgb", lower=0, upper=255
    )
    return (
        keys,
        np.ascontiguousarray(points, dtype=np.float64),
        tuple(size),
        fps,
        tuple(limits),
        np.array(plate),
        options,
    )


def _png(path, mode, size, key):
    with Image.open(path, formats=["PNG"]) as image:
        if image.mode != mode or image.size != size or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"expected {mode} PNG at {size} for frame {key.frame}")
        return np.asarray(image)


def _load(key, size, mode="RGB"):
    return _png(key.rgb, mode, size, key), _png(key.depth, "I;16", size, key)


def _layered(left, right, anchors, limits, plate, size, options, shared):
    if left.plate is not None or right.plate is not None:
        if left.plate is None or right.plate is None or left.sha256[-1] != right.sha256[-1]:
            raise ValueError("the backdrop must be static between keys")
        plate = _png(left.plate, "RGB", size, left)

    def background(begin, end):
        first = _load(begin, size, "RGBA")
        if begin.sha256 == end.sha256:
            # Match the writable layout of the actor buffers in the compiled compositor.
            return repeat(tuple(image.copy() for image in first), len(anchors) - 2)
        return scenery(first, _load(end, size, "RGBA"), len(anchors) - 1)

    streams = []
    if left.scene is not None:
        streams.append(background(left.scene, right.scene))
    for begin, end, indices, endpoints in zip(left.layers, right.layers, options.indices, shared, strict=True):
        if not indices:
            streams.append(background(begin, end))
            continue
        points = np.ascontiguousarray(anchors[:, indices])
        streams.append(
            surface(
                _load(begin, size, "RGBA"),
                _load(end, size, "RGBA"),
                points,
                limits,
                options.sharp,
                options.ink_threshold,
                focal=(left.focal, right.focal),
                endpoints=endpoints,
            )
        )
    yield from composite(streams, plate, size[::-1])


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


def _batch(pairs, *, folder, start, size, limits, plate, options, track):
    # Keep only the shared endpoint of contiguous, recomputed intervals.
    # The same file can occur in several layers with different anchors.
    count = len(options.indices) or 1
    rows = []
    tail = None
    previous = ()
    for pair in pairs:
        left, right, _ = pair
        if left != tail:
            previous = tuple(Endpoint() for _ in range(count))
        following = tuple(Endpoint() for _ in range(count))
        shared = tuple(zip(previous, following, strict=True))
        rows.extend(_interval(pair, folder, start, size, limits, plate, options, track, shared))
        tail, previous = right, following
    return rows


def _interval(pair, folder, start, size, limits, plate, options, track, shared):
    left, right, final = pair
    first = _load(left, size)
    rows = [_save(folder, left.frame, first, left)]
    if right.frame > left.frame + 1 or final:
        last = _load(right, size)
        if right.frame > left.frame + 1:
            points = workers.reopen(track)["anchors"] if isinstance(track, dict) else track
            anchors = points[left.frame - start : right.frame - start + 1]
            if left.layers:
                output = _layered(left, right, anchors, limits, plate, size, options, shared)
            elif options.sharp:
                output = sharpened(first, last, anchors, limits, plate, options.ink_threshold, endpoints=shared[0])
            else:
                output = between(first, last, anchors, limits, plate, endpoints=shared[0])
            for f, pixels in enumerate(output, left.frame + 1):
                rows.append(_save(folder, f, pixels))
        if final:
            rows.append(_save(folder, right.frame, last, right))
    return rows


def _identity(pairs, start, points, size, fps, limits, plate, options):
    common = dict(
        code=contract.engine(),
        environment=contract.environment(),
        backend=contract.backend_info("numba"),
        resolution=size,
        fps=fps,
        depth_range_m=limits,
        background_rgb=plate.tolist(),
        warp=vars(options),
    )
    base = hashlib.sha256(contract.canonical(common).encode())
    records = []
    for left, right, _ in pairs:
        # Include both anchor endpoints. A source image may be unchanged when
        # the projected skeleton that binds it to a neighbour has changed.
        span = points[left.frame - start : right.frame - start + 1]
        info = [
            left.frame,
            right.frame,
            left.sha256,
            right.sha256,
            left.focal,
            right.focal,
            span.dtype.str,
            span.shape,
        ]
        h = base.copy()
        h.update(contract.canonical(info).encode())
        h.update(span)
        records.append(dict(first=left.frame, last=right.frame, input_sha256=h.hexdigest()))
    return records


class _Intervals:
    def __init__(self, previous, target):
        self.entries = set()
        if previous is None:
            return
        root = Path(previous).resolve(strict=True)
        if Path(target).resolve().is_relative_to(root):
            raise ValueError("reuse output must be outside reference")
        manifest = read(_file(root, "manifest.json"))
        path = _file(root, "keyflow.json")
        self.files = manifest["files"]
        if manifest["accepted"] is not False or self.files.get(path.name) != digest(path):
            raise ValueError("keyflow reuse manifest mismatch")
        report = read(path)
        if report["schema_version"] != "aether-keyflow-report/0.1" or report["accepted"] is not False:
            raise ValueError("expected a keyflow report without acceptance")
        self.root = root
        for r in report.get("intervals", []):
            self.entries.add((r["first"], r["last"], r["input_sha256"]))

    def copy(self, identity, pair, folder):
        left, right, final = pair
        if (left.frame, right.frame, identity["input_sha256"]) not in self.entries:
            return None
        # Key frames always come from the current source. This also covers
        # extending or trimming a cut when the old last pair becomes internal.
        rows = [_save(folder, left.frame, (None, None), left)]
        for f in range(left.frame + 1, right.frame):
            for layer in ("beauty", "depth"):
                name = f"frames_{layer}/{f:04d}.png"
                path = folder / name
                copyfile(_file(self.root, name), path)
                sha = digest(path)
                if sha != self.files.get(name):
                    raise ValueError(f"keyflow reuse hash mismatch: {name}")
                if layer == "beauty":
                    rows.append(dict(T=f, f=f, file=name, sha256=sha, bytes=path.stat().st_size))
        if final:
            rows.append(_save(folder, right.frame, (None, None), right))
        return rows


def interpolate(spec, target, *, jobs=1, reuse=None, inspect_tiles=False):
    data = read(spec)
    if isinstance(data, dict) and data.get("schema_version") == contract.SPEC:
        from .keyflow.film import preview_film

        return preview_film(spec, target, jobs=jobs, reuse=reuse, inspect_tiles=inspect_tiles)
    keys, points, size, fps, limits, plate, options = _input(spec, data)
    pairs = [(a, b, b == keys[-1]) for a, b in zip(keys[:-1], keys[1:], strict=True)]
    previous = _Intervals(reuse, target)
    points.setflags(write=False)
    times = [k.frame for k in keys]
    identities = _identity(pairs, times[0], points, size, fps, limits, plate, options)
    with contract.destination(target) as folder:
        for layer in ("frames_beauty", "frames_depth"):
            (folder / layer).mkdir()
        # Group at most four pairs before checking for hits. Keep short
        # timelines fine grained. Neither jobs nor cache contents set a boundary.
        stride = min(4, max(1, len(pairs) // 8))
        found, pending = [], []
        for i in range(0, len(pairs), stride):
            group = []
            for identity, pair in zip(identities[i : i + stride], pairs[i : i + stride], strict=True):
                reused = previous.copy(identity, pair, folder)
                if reused is None:
                    group.append(pair)
                else:
                    found.append(reused)
            if group:
                pending.append(group)
        bytes_per_pixel = (400 if options.sharp else 224) * (3 if options.indices else 1)
        if keys[0].scene is not None:
            bytes_per_pixel += 24  # two RGBA/Z16 inputs, output and decoding scratch
        count = workers.worker_count(jobs, len(pending), 384 * 1024**2 + bytes_per_pixel * size[0] * size[1])
        work = partial(
            _batch, folder=folder, start=times[0], size=size, limits=limits, plate=plate, options=options
        )
        if count == 1:
            batches = [work(group, track=points) for group in pending]
        else:
            with TemporaryDirectory() as tmp, workers.pool(count, None) as executor:
                shared = workers.mapped(tmp, {"anchors": points})
                batches = list(executor.map(partial(work, track=shared), pending))
        batches.extend(found)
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
        tile_records = []
        if inspect_tiles:
            key_set = set(times)
            for row in rows:
                if row["T"] in key_set:
                    continue
                with Image.open(folder / row["file"], formats=["PNG"]) as image:
                    rgb = np.asarray(image)
                rec = build_inspection_record(row["T"] - times[0], rgb, area_fraction=0.05)
                tile_records.append({"T": row["T"], **rec})
            write(
                folder / "tiles.json",
                dict(
                    schema_version=INSPECTION_SCHEMA,
                    accepted=False,
                    method="keyflow",
                    resolution=list(size),
                    fps=fps,
                    area_fraction=0.05,
                    min_disp_px=0.0,
                    frames=tile_records,
                ),
            )
        summary = dict(accepted=False, frames=len(rows), keys=times, resolution=size, fps=fps)
        write(
            folder / "keyflow.json",
            dict(
                schema_version="aether-keyflow-report/0.1",
                **summary,
                depth_range_m=limits,
                intervals=identities,
                layered=bool(options.indices),
                sharp=options.sharp,
                ink_threshold=options.ink_threshold,
                anchors_sha256=hashlib.sha256(points).hexdigest(),
                key_hashes=[dict(T=k.frame, rgb=k.sha256[0], depth=k.sha256[1]) for k in keys],
            ),
        )
        write(folder / "manifest.json", dict(accepted=False, files=contract.hashes(folder)))
    out = dict(**summary, workers=count, reused_intervals=len(found), computed_intervals=len(pairs) - len(found))
    if inspect_tiles:
        out["tiles_inspected"] = len(tile_records)
    return out
