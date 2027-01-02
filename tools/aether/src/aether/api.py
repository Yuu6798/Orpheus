"""Library-first Python API for Aether.

Provides deterministic in-process entry points for stage, bake, render, keyflow, and laplace
without subprocess CLI startup overhead, while keeping the thin CLI layer fully compatible.
"""

import os
from collections.abc import Generator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy import ndarray
else:
    # Import numerical backends only inside the engine's thread guard.
    ndarray = Any

SINGLE_THREAD_COMMANDS = frozenset({"keyflow", "render", "verify", "freeze", "replay", "storm"})
CAS_ENV = "ORPHEUS_CAS_DIR"


@dataclass(frozen=True)
class FramePacket:
    """In-memory rendered frame packet avoiding intermediate PNG disk encode/decode round-trips."""

    T: int
    fps: float
    size: tuple[int, int]
    rgb: ndarray
    depth: ndarray | None
    input_sha256: str
    reused: bool = False


@dataclass(frozen=True)
class RenderRequest:
    spec: Path
    target: Path
    backend: str = "numpy"
    jobs: int = 1
    reuse: Path | None = None


@dataclass(frozen=True)
class KeyflowRequest:
    spec: Path
    target: Path
    jobs: int = 1
    reuse: Path | None = None
    inspect_tiles: bool = False


@dataclass(frozen=True)
class LaplaceRequest:
    spec: Path
    target: Path
    against: Path | None = None
    proof: int = 0
    frames: list[int] | None = None
    cas_dir: Path | None = None
    cas_max_entries: int = 512


@dataclass(frozen=True)
class StormRequest:
    spec: Path
    target: Path
    frames: list[int] | None = None
    backend: str = "auto"


def produce(
    command: str, design: Any, folder: Path, *, previous: Any = None, backend: str = "numpy", jobs: int = 1
) -> dict[str, Any]:
    if command == "preview":
        from .preview import produce_preview

        return produce_preview(design, folder)
    if command == "render":
        from .render import render

        return render(design, folder, previous=previous, backend=backend, jobs=jobs)
    if command == "bake":
        from .bake import bake

        return bake(design, folder)
    if command == "stage":
        from .stage import stage

        return stage(design, folder)
    raise ValueError(f"unknown operation: {command}")


def dispatch(command: str, *, produce_fn: Any = None, **options: Any) -> dict[str, Any]:
    from . import contract

    active_produce = produce if produce_fn is None else produce_fn
    if command == "demo":
        from .demo import demo

        return demo(produce=active_produce, **options)
    if command == "shot":
        from .shot import compile_shot

        return compile_shot(**options)
    if command == "keyflow":
        contract.backend_info("numba")
        from .keyframes import interpolate

        return interpolate(**options)
    if command == "laplace":
        from .contract import backend_info

        backend_info("numba")
        from .laplace.run import run

        return run(**options)
    if command == "storm":
        from .storm.renderer import run_storm as _run_storm

        return _run_storm(**options)
    if command == "preview":
        from .preview import preview

        return preview(produce=active_produce, **options)
    if command in contract.COMMANDS:
        make = active_produce
        if command == "render":
            from .reuse import Previous

            ref = options.pop("reuse", None)
            previous = None if ref is None else Previous(ref, options["target"])
            make = partial(active_produce, previous=previous, jobs=options.pop("jobs", 1))
        return contract.build(command, produce=make, **options)
    if command == "verify":
        return contract.verify(**options)
    if command == "replay":
        return contract.replay(produce=active_produce, **options)
    if command == "freeze":
        return contract.freeze(produce=active_produce, **options)
    raise ValueError(f"unknown operation: {command}")


def execute(command: str, *, produce_fn: Any = None, **options: Any) -> dict[str, Any]:
    """Execute an Aether operation in-process with deterministic single-thread numerical guards."""
    if command in SINGLE_THREAD_COMMANDS:
        from .workers import single_thread

        with single_thread():
            return dispatch(command, produce_fn=produce_fn, **options)
    return dispatch(command, produce_fn=produce_fn, **options)


def run_render(request: RenderRequest) -> dict[str, Any]:
    return execute(
        "render",
        spec=Path(request.spec),
        target=Path(request.target),
        backend=request.backend,
        jobs=request.jobs,
        reuse=Path(request.reuse) if request.reuse is not None else None,
    )


def run_keyflow(request: KeyflowRequest) -> dict[str, Any]:
    return execute(
        "keyflow",
        spec=Path(request.spec),
        target=Path(request.target),
        jobs=request.jobs,
        reuse=Path(request.reuse) if request.reuse is not None else None,
        inspect_tiles=request.inspect_tiles,
    )


def run_laplace(request: LaplaceRequest) -> dict[str, Any]:
    return execute(
        "laplace",
        spec=Path(request.spec),
        target=Path(request.target),
        against=Path(request.against) if request.against is not None else None,
        proof=request.proof,
        frames=request.frames,
        cas_dir=Path(request.cas_dir) if request.cas_dir is not None else None,
        cas_max_entries=request.cas_max_entries,
    )


def run_storm(request: StormRequest) -> dict[str, Any]:
    return execute(
        "storm",
        spec=Path(request.spec),
        target=Path(request.target),
        frames=request.frames,
        backend=request.backend,
    )


def run_render_and_keyflow(render_req: RenderRequest, keyflow_req: KeyflowRequest) -> dict[str, Any]:
    """Run keyframe rendering and keyflow interpolation sequentially in a single Python process."""
    from .workers import single_thread

    with single_thread():
        rendered = dispatch(
            "render",
            spec=Path(render_req.spec),
            target=Path(render_req.target),
            backend=render_req.backend,
            jobs=render_req.jobs,
            reuse=Path(render_req.reuse) if render_req.reuse is not None else None,
        )
        if not rendered.get("technical_pass", True):
            return {"technical_pass": False, "accepted": False, "render": rendered, "keyflow": None}
        filled = dispatch(
            "keyflow",
            spec=Path(keyflow_req.spec),
            target=Path(keyflow_req.target),
            jobs=keyflow_req.jobs,
            reuse=Path(keyflow_req.reuse) if keyflow_req.reuse is not None else None,
            inspect_tiles=keyflow_req.inspect_tiles,
        )
        ok = bool(rendered.get("technical_pass", True) and filled.get("technical_pass", True))
        return {"technical_pass": ok, "accepted": False, "render": rendered, "keyflow": filled}


def _frame_packet(session, index, fingerprints, cache, reference, include_depth):
    camera = session.shots[index]
    key, stage, shutter = session.frame_inputs(index, fingerprints)
    cached = cache.get(key, camera.size, include_depth) if cache is not None else None
    reused = cached is not None
    if cached is None and reference is not None:
        cached = reference.pixels(camera.T, key, camera.size, include_depth)
    if cached is None:
        rgb, depth, _ = session.pixels(index, stage, shutter)
        if not include_depth:
            depth = None
    else:
        rgb, depth = cached
    if cache is not None and not reused:
        cache.put(key, rgb, depth)
    return FramePacket(camera.T, camera.fps, camera.size, rgb, depth, key, reused=cached is not None)


def stream_render_frames(
    spec: str | Path,
    *,
    previous: str | Path | None = None,
    backend: str = "numpy",
    cas_dir: str | Path | None = None,
    include_depth: bool = False,
    cas_max_entries: int = 512,
) -> Generator[FramePacket, None, None]:
    """Yield RGB8 and optional Z16 exposures in camera order without writing intermediate PNGs.

    A verified prior render can supply unchanged frames. When cas_dir or ORPHEUS_CAS_DIR is set,
    reuse raw frames before consulting that render. RGB and depth each keep up to cas_max_entries
    recently used frames. Without either source the generator only reads the original inputs.
    A key plan yields its selected frames only. Layered renders still require run_render.
    """
    from .workers import single_thread

    with single_thread():
        from .contract import Design, backend_info
        from .render import open_render
        from .reuse import FrameCache, Previous

        backend_info(backend)
        design = Design.load(Path(spec), "render")
        session, selected = open_render(design, None, backend)
        fingerprints = session.fingerprints()
        root = cas_dir if cas_dir is not None else os.environ.get(CAS_ENV, "").strip() or None
        reference = Previous(previous, root) if previous is not None else None
        cache = FrameCache(root, cas_max_entries) if root is not None else None

    for index, camera in enumerate(session.shots):
        if selected is not None and camera.T not in selected:
            continue
        # Never hold the process-wide environment lock while a consumer owns control.
        with single_thread():
            packet = _frame_packet(session, index, fingerprints, cache, reference, include_depth)
        yield packet
        del packet
