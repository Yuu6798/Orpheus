"""A sealed 3D shot in, a surface-transport RGB preview out. No intermediate image passes."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from shutil import copyfile
from threading import local

from numba import njit
from PIL import Image

from .. import contract, keypasses, render, workers
from ..contract import digest, read, write
from ..deform import MeshInputs
from ..reuse import FrameInputs, _arrays
from .preview import kernels, preview
from .rig import project
from .tiles import INSPECTION_SCHEMA

REPORT = "aether-keyflow-report/0.1"


def _intervals(session, surface, keys):
    """Include the two direct exposures and the entire binding and spring state of each interval."""
    scene = session.scene_motion
    inputs = FrameInputs(
        session.data,
        session.static,
        session.shots,
        session.backend,
        wind=scene.wind_data,
        cloth=session.track.cloth,
    )
    sources = {}
    for i in keys:
        cam = session.shots[i]
        sources[i] = inputs.at(cam, session.track, *session.environment(i), curve_open=cam.T in scene.curves.frames)
    records = []
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        fingerprint = [sources[a], sources[b], _arrays(surface.span(a, b))]
        records.append(
            dict(
                first=session.shots[a].T,
                last=session.shots[b].T,
                input_sha256=hashlib.sha256(contract.canonical(fingerprint).encode()).hexdigest(),
            )
        )
    return records


def _cached(folder, target, intervals, *, inspect_tiles=False):
    """A cached surface interval already contains its final RGBs. It never needs a predicted Z image."""
    if folder is None:
        return {}, set(), {}
    root = Path(folder).resolve(strict=True)
    if Path(target).resolve().is_relative_to(root):
        raise ValueError("reuse output must be outside reference")
    manifest = read(contract._file(root, "manifest.json"))
    path = contract._file(root, "keyflow.json")
    if (
        not isinstance(manifest, dict)
        or manifest.get("accepted") is not False
        or not isinstance(manifest.get("files"), dict)
        or digest(path) != manifest["files"].get(path.name)
    ):
        raise ValueError("surface reuse manifest mismatch")
    previous = read(path)
    if (
        previous["schema_version"] != REPORT
        or previous["accepted"] is not False
        or previous.get("method") != "surface"
    ):
        raise ValueError("expected a surface keyflow reference")
    saved_tiles = {}
    if inspect_tiles:
        tiles_path = root / "tiles.json"
        if not tiles_path.is_file() or manifest["files"].get("tiles.json") != digest(tiles_path):
            return {}, set(), {}
        tiles_doc = read(tiles_path)
        if (
            not isinstance(tiles_doc, dict)
            or tiles_doc.get("schema_version") != INSPECTION_SCHEMA
            or tiles_doc.get("accepted") is not False
            or not isinstance(tiles_doc.get("frames"), list)
        ):
            return {}, set(), {}
        saved_tiles = {int(row["T"]): row for row in tiles_doc["frames"] if isinstance(row, dict) and "T" in row}
    matches = {r["first"]: r for r in previous["intervals"]}
    hits = {i for i, row in enumerate(intervals) if matches.get(row["first"]) == row}
    if inspect_tiles:
        hits = {
            i for i in hits if all(t in saved_tiles for t in range(intervals[i]["first"] + 1, intervals[i]["last"]))
        }
    rows = {r["T"]: r for r in previous["drawings"]}
    saved = {}
    for i in sorted(hits):
        for t in range(intervals[i]["first"], intervals[i]["last"] + 1):
            name = f"frames_beauty/{t:04d}.png"
            if rows[t]["sha256"] != manifest["files"][name]:
                raise ValueError("surface frame seal mismatch")
            saved[t] = (contract._file(root, name), rows[t])
    return saved, hits, saved_tiles


def _drawings(design, session, indices, count):
    """Share the read-only motion and model. Each thread owns its stage reader and optics."""
    if count == 1:
        for i in indices:
            yield i, session.pixels(i, *session.environment(i))[:2]
        return

    private = local()

    def expose(i):
        if not hasattr(private, "session"):
            private.session = render._Session(
                design, None, session.static, session.track, session.shots, session.backend
            )
        worker = private.session
        return i, worker.pixels(i, *worker.environment(i))[:2]

    with ThreadPoolExecutor(max_workers=count) as pool:
        # Bound queued RGB/Z arrays even when interpolation is slower than the renderer.
        for start in range(0, len(indices), count):
            yield from pool.map(expose, indices[start : start + count])


def _png(folder, t, rgb, direct):
    path = folder / f"frames_beauty/{t:04d}.png"
    options = {} if direct else dict(compress_level=3)
    Image.fromarray(rgb).save(path, format="PNG", **options)
    return digest(path)


def _fill(folder, session, surface, keys, spans, stream, background, limits, *, tile_records=None):
    ops = kernels(lambda f: njit(cache=True, fastmath=False, parallel=False)(f))
    for start, end in spans:
        a, b = keys[start], keys[end]
        local_keys = [i - a for i in keys[start : end + 1]]
        arrays = surface.span(a, b)
        follow = (arrays["lag"], arrays["mix"]) if "lag" in arrays else None
        local_sink = [] if tile_records is not None else None

        def direct(t, first=a):
            index, pair = next(stream)
            if index != t + first:
                raise RuntimeError("unexpected key order")
            return pair

        frames = preview(
            local_keys,
            direct,
            arrays["points"],
            arrays.get("face"),
            arrays["parts"],
            background=background,
            near=limits[0],
            far=limits[1],
            followers=follow,
            ops=ops,
            tile_sink=local_sink,
        )
        for frame in frames:
            t = session.shots[frame.frame + a].T
            key = frame.z16 is not None
            yield dict(
                T=t,
                direct=key,
                gaps=frame.gaps,
                unfilled=frame.unfilled,
                sha256=_png(folder, t, frame.rgb, key),
                z16_sha256=hashlib.sha256(frame.z16.tobytes()).hexdigest() if key else None,
            )
        if local_sink is not None and tile_records is not None:
            for rec in local_sink:
                shot_frame = int(rec["frame"]) + a
                t = session.shots[shot_frame].T
                tile_records[t] = {"T": t, **rec, "frame": shot_frame}


def _assemble(design, session, surface, keys, folder, target, reuse, jobs, *, inspect_tiles=False):
    shots = session.shots
    background = [round(c * 255) for c in design.data.get("background_rgb", [0, 0, 0])]
    limits = design.data.get("depth_range_m", [0.1, 100])
    intervals = _intervals(session, surface, keys)
    saved, hits, saved_tiles = _cached(reuse, target, intervals, inspect_tiles=inspect_tiles)
    spans = []
    for cached, group in groupby(range(len(intervals)), key=hits.__contains__):
        if not cached:
            batch = list(group)
            spans.append((batch[0], batch[-1] + 1))
    required = [i for start, end in spans for i in keys[start : end + 1]]
    w, h = shots[0].size
    reserve = 384 * 1024**2 + 1280 * len(session.static["mu"]) + 144 * w * h
    count = workers.worker_count(jobs, len(required), reserve)
    (folder / "frames_beauty").mkdir()
    stream = _drawings(design, session, required, count)
    tile_records = {} if inspect_tiles else None
    try:
        generated = _fill(
            folder, session, surface, keys, spans, stream, background, limits, tile_records=tile_records
        )
        rows = {r["T"]: r for r in generated}
    finally:
        stream.close()
    frames, drawings = [], []
    key_ts = {shots[k].T for k in keys}
    ordered_tiles = []
    for camera in shots:
        t = camera.T
        name = f"frames_beauty/{t:04d}.png"
        path = folder / name
        if t not in rows:
            original, row = saved[t]
            copyfile(original, path)
            if digest(path) != row["sha256"]:
                raise ValueError(f"surface reuse hash mismatch: {name}")
            if inspect_tiles and t not in key_ts:
                ordered_tiles.append(saved_tiles[t])
        else:
            row = rows[t]
            if tile_records is not None and t in tile_records:
                ordered_tiles.append(tile_records[t])
        drawings.append(row)
        frames.append(dict(T=t, f=camera.source_frame, file=name, sha256=row["sha256"], bytes=path.stat().st_size))
    size, fps = shots[0].size, shots[0].fps
    write(
        folder / "frames.json",
        dict(
            schema_version="model3d-frames/0.1",
            accepted=False,
            directory=".",
            resolution=size,
            fps=fps,
            frames=frames,
            missing=[],
        ),
    )
    write(folder / "finish.json", dict(schema_version="dance-finish/0.1", frames="frames.json"))
    if inspect_tiles:
        write(
            folder / "tiles.json",
            dict(
                schema_version=INSPECTION_SCHEMA,
                accepted=False,
                method="surface",
                resolution=size,
                fps=fps,
                area_fraction=0.05,
                min_disp_px=0.25,
                frames=ordered_tiles,
            ),
        )
    report = dict(
        schema_version=REPORT,
        accepted=False,
        method="surface",
        resolution=size,
        fps=fps,
        frames=len(shots),
        keys=[shots[k].T for k in keys],
        key_plan_sha256=digest(design.files[design.data["key_plan"]]),
        intervals=intervals,
        drawings=drawings,
        background_rgb=background,
        depth_range_m=limits,
        projected_markers=len(surface.parts),
        face_protection=surface.face is not None,
        followers=surface.followers is not None,
        tracks_sha256=_arrays(surface.span(0, len(shots) - 1)),
    )
    write(folder / "keyflow.json", report)
    summary = dict(
        accepted=False,
        method="surface",
        workers=count,
        resolution=size,
        fps=fps,
        keys=report["keys"],
        frames=len(shots),
        reused_intervals=len(hits),
        computed_intervals=len(intervals) - len(hits),
        rendered_keys=len(required),
        max_unfilled=max(d["unfilled"] for d in drawings),
    )
    if inspect_tiles:
        summary["tiles_inspected"] = len(ordered_tiles)
    return summary


def preview_film(spec, target, *, jobs=1, reuse=None, inspect_tiles=False):
    """Use the ordinary render design and verified key plan, without changing the production render."""
    source = contract.Design.load(spec, "render")
    if "key_plan" not in source.data or "take" not in source.data:
        raise ValueError("surface preview requires a mesh take and a sealed key_plan")
    plan = read(source.files[source.data["key_plan"]])
    if not {"model", "skeleton"} <= plan["sha256"].keys():
        raise ValueError("surface preview requires a projected key plan sealing model and skeleton")
    seal = contract.context("render", source, "numba")
    design = replace(source, data={k: v for k, v in source.data.items() if k != "key_layers"})
    with contract.destination(target) as folder:
        shared = MeshInputs.load(design)
        static, track, shots = render.inputs(design, shared=shared)
        selected = keypasses.selection(design, shots)
        if shots[-1].T - shots[0].T + 1 != len(shots) or len({s.shot_id for s in shots}) != 1:
            raise ValueError("surface preview requires one continuous shot")
        keys = [i for i, shot in enumerate(shots) if shot.T in selected]
        skeleton = read(design.files[design.data["take"] + "/skeleton.json"])
        surface = project(shared, skeleton, static, track, shots, keys)
        del shared
        session = render._Session(design, None, static, track, shots, "numba")
        result = _assemble(design, session, surface, keys, folder, target, reuse, jobs, inspect_tiles=inspect_tiles)
        if seal != contract.context("render", contract.Design.load(spec, "render"), "numba"):
            raise ValueError("inputs changed during surface preview")
        write(folder / "manifest.json", dict(accepted=False, files=contract.hashes(folder), source=seal))
    return result
