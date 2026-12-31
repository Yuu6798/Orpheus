"""Library-first Python API for Aether.

Provides deterministic in-process entry points for stage, bake, render, keyflow, and laplace
without subprocess CLI startup overhead, while keeping the thin CLI layer fully compatible.
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

SINGLE_THREAD_COMMANDS = frozenset({"keyflow", "render", "verify", "freeze", "replay"})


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
