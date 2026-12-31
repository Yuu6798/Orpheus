"""Library-first Python API for Aether.

Provides deterministic in-process entry points for stage, bake, render, keyflow, and laplace
without subprocess CLI startup overhead, while keeping the thin CLI layer fully compatible.
"""

import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

SINGLE_THREAD_COMMANDS = frozenset({"keyflow", "render", "verify", "freeze", "replay"})
CAS_ENV = "ORPHEUS_CAS_DIR"


@dataclass(frozen=True)
class FramePacket:
    """In-memory rendered frame packet avoiding intermediate PNG disk encode/decode round-trips."""

    T: int
    fps: float
    size: tuple[int, int]
    rgb: np.ndarray
    depth: np.ndarray | None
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


@dataclass(frozen=True)
class LaplaceRequest:
    spec: Path
    target: Path
    against: Path | None = None
    proof: int = 0
    frames: list[int] | None = None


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
    )


def run_laplace(request: LaplaceRequest) -> dict[str, Any]:
    return execute(
        "laplace",
        spec=Path(request.spec),
        target=Path(request.target),
        against=Path(request.against) if request.against is not None else None,
        proof=request.proof,
        frames=request.frames,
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
        )
        ok = bool(rendered.get("technical_pass", True) and filled.get("technical_pass", True))
        return {"technical_pass": ok, "accepted": False, "render": rendered, "keyflow": filled}


def _cas_raw_get(cas_root: Path, key_sha256: str, width: int, height: int) -> np.ndarray | None:
    expected = width * height * 3
    path = cas_root / "aether_rgb_v1" / key_sha256[:2] / f"{key_sha256}.rgb"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    if len(raw) != expected:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()


def _cas_raw_put(cas_root: Path, key_sha256: str, rgb: np.ndarray) -> None:
    dest = cas_root / "aether_rgb_v1" / key_sha256[:2] / f"{key_sha256}.rgb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def stream_render_frames(
    spec: str | Path,
    *,
    backend: str = "numpy",
    cas_dir: str | Path | None = None,
    include_depth: bool = False,
) -> Iterator[FramePacket]:
    """Stream deterministic RGB (and optional Z16) frames directly in memory without PNG disk I/O.

    When ``cas_dir`` (or ``ORPHEUS_CAS_DIR``) is provided, unchanged frames identified by
    ``FrameInputs.at()`` SHA-256 are served directly from uncompressed raw RGB cache (~1 ms/frame)
    without requiring manual ``--reuse`` directory bookkeeping.
    """
    from . import keypasses
    from .contract import Design, backend_info
    from .render import _Session, inputs
    from .reuse import FrameInputs
    from .workers import single_thread

    backend_info(backend)
    env_cas = os.environ.get(CAS_ENV, "").strip()
    active_cas = Path(cas_dir) if cas_dir is not None else (Path(env_cas) if env_cas else None)

    with single_thread(), tempfile.TemporaryDirectory(prefix=".aether-stream-") as scratch:
        design = Design.load(Path(spec), "render")
        if "key_layers" in design.data:
            raise ValueError("stream_render_frames supports direct film exposure without key_layers")
        static, track, shots = inputs(design)
        session = _Session(design, Path(scratch), static, track, shots, backend)
        selected = keypasses.selection(design, shots)
        frame_inputs = FrameInputs(
            session.data,
            static,
            shots,
            backend,
            wind=session.scene_motion.wind_data,
            cloth=track.cloth,
        )
        width, height = int(shots[0].size[0]), int(shots[0].size[1])
        fps = float(shots[0].fps)

        for index, camera in enumerate(shots):
            if selected is not None and camera.T not in selected:
                continue
            stage, shutter = session.environment(index)
            key = frame_inputs.at(
                camera,
                track,
                stage,
                shutter,
                curve_open=camera.T in session.scene_motion.curves.frames,
            )
            if active_cas is not None and not include_depth:
                cached_rgb = _cas_raw_get(active_cas, key, width, height)
                if cached_rgb is not None:
                    del stage, shutter
                    yield FramePacket(
                        T=int(camera.T),
                        fps=fps,
                        size=(width, height),
                        rgb=cached_rgb,
                        depth=None,
                        input_sha256=key,
                        reused=True,
                    )
                    continue
            rgb, depth, _extra = session.pixels(index, stage, shutter)
            del stage, shutter
            rgb_contig = np.ascontiguousarray(rgb, dtype=np.uint8)
            if active_cas is not None:
                _cas_raw_put(active_cas, key, rgb_contig)
            yield FramePacket(
                T=int(camera.T),
                fps=fps,
                size=(width, height),
                rgb=rgb_contig,
                depth=np.ascontiguousarray(depth) if include_depth else None,
                input_sha256=key,
                reused=False,
            )
