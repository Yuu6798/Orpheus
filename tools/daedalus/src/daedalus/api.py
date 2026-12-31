"""Library-first Python API for Daedalus.

Separates deterministic in-process execution from CLI argument parsing and stdout formatting,
and provides a single-process pipeline for contact -> key planning -> preflight inspection.
"""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

# The modules of the commands that do not have one of their own name
HOME: dict[str, str] = dict(
    look="sheets",
    contact="physics.contact",
    crops="drawn.kit",
    head="drawn.recipe",
    drawings="drawings.direct",
    perform="performance.direct",
    score="performance.score",
    recast="recast.direct",
    recipe="exporters.model3d",
    blender="exporters.blender",
    replay="verify",
    freeze="verify",
)
SINGLE_THREAD_COMMANDS = frozenset({"contact", "preflight", "score"})


@dataclass(frozen=True)
class LookRequest:
    spec: Path
    target: Path
    ledger: Path | None = None
    views: list[str] | None = None
    poses: list[str] | None = None
    height: int = 720
    agent_sheet: bool = False


@dataclass(frozen=True)
class ContactRequest:
    take: Path
    plan: Path
    target: Path
    backend: str = "numpy"
    poses: Path | None = None
    motion: Path | None = None
    motion_fps: list[int] | None = None
    reuse: Path | None = None
    cache: Path | None = None
    jobs: int = 1


@dataclass(frozen=True)
class InbetweenPlanRequest:
    take: Path
    plan: Path
    target: Path
    drawings: Path | None = None


@dataclass(frozen=True)
class PreflightRequest:
    take: Path
    out: Path
    poses: Path | None = None
    surface_plan: Path | None = None
    surface_backend: str = "numpy"
    cloth: Path | None = None
    sample_mm: float = 0.0
    max_deg_s: float = 2160.0
    max_energy: float = 50.0
    camera: Path | None = None
    beats: Path | None = None
    keys: Path | None = None
    fps: float | None = None
    bar_limit_mm: float = 0.5
    bar_fail_mm: float = 2.0
    ground_limit_mm: float = 4.0
    scrub_limit_mm: float = 100.0
    strict_keys: bool = False


def dispatch(command: str, **options: Any) -> dict[str, Any]:
    name = "blender" if command == "render" else command
    runner = getattr(import_module(f"{__package__}.{HOME.get(name, name)}"), name)
    return runner(**options)


def execute(command: str, **options: Any) -> dict[str, Any]:
    """Execute a Daedalus command in-process with deterministic single-thread guards."""
    if command in SINGLE_THREAD_COMMANDS:
        from .workers import single_thread

        with single_thread():
            return dispatch(command, **options)
    return dispatch(command, **options)


def run_look(request: LookRequest) -> dict[str, Any]:
    return execute(
        "look",
        spec=Path(request.spec),
        target=Path(request.target),
        ledger=Path(request.ledger) if request.ledger is not None else None,
        views=request.views,
        poses=request.poses,
        height=request.height,
        agent_sheet=request.agent_sheet,
    )


def run_contact(request: ContactRequest) -> dict[str, Any]:
    return execute(
        "contact",
        take=Path(request.take),
        plan=Path(request.plan),
        target=Path(request.target),
        backend=request.backend,
        poses=Path(request.poses) if request.poses is not None else None,
        motion=Path(request.motion) if request.motion is not None else None,
        motion_fps=request.motion_fps,
        reuse=Path(request.reuse) if request.reuse is not None else None,
        cache=Path(request.cache) if request.cache is not None else None,
        jobs=request.jobs,
    )


def plan_inbetween(request: InbetweenPlanRequest) -> dict[str, Any]:
    return execute(
        "inbetween",
        take=Path(request.take),
        plan=Path(request.plan),
        target=Path(request.target),
        drawings=Path(request.drawings) if request.drawings is not None else None,
    )


def run_preflight(request: PreflightRequest) -> dict[str, Any]:
    return execute(
        "preflight",
        take=Path(request.take),
        out=Path(request.out),
        poses=Path(request.poses) if request.poses is not None else None,
        surface_plan=Path(request.surface_plan) if request.surface_plan is not None else None,
        surface_backend=request.surface_backend,
        cloth=Path(request.cloth) if request.cloth is not None else None,
        sample_mm=request.sample_mm,
        max_deg_s=request.max_deg_s,
        max_energy=request.max_energy,
        camera=Path(request.camera) if request.camera is not None else None,
        beats=Path(request.beats) if request.beats is not None else None,
        keys=Path(request.keys) if request.keys is not None else None,
        fps=request.fps,
        bar_limit_mm=request.bar_limit_mm,
        bar_fail_mm=request.bar_fail_mm,
        ground_limit_mm=request.ground_limit_mm,
        scrub_limit_mm=request.scrub_limit_mm,
        strict_keys=request.strict_keys,
    )


def run_motion_gate_pipeline(
    contact_req: ContactRequest,
    preflight_req: PreflightRequest,
    *,
    inbetween_req: InbetweenPlanRequest | None = None,
) -> dict[str, Any]:
    """Run contact -> optional key planning -> preflight in one Python process without CLI restarts."""
    from .workers import single_thread

    with single_thread():
        contact_res = dispatch(
            "contact",
            take=Path(contact_req.take),
            plan=Path(contact_req.plan),
            target=Path(contact_req.target),
            backend=contact_req.backend,
            poses=Path(contact_req.poses) if contact_req.poses is not None else None,
            motion=Path(contact_req.motion) if contact_req.motion is not None else None,
            motion_fps=contact_req.motion_fps,
            reuse=Path(contact_req.reuse) if contact_req.reuse is not None else None,
            cache=Path(contact_req.cache) if contact_req.cache is not None else None,
            jobs=contact_req.jobs,
        )
        inbetween_res = None
        if inbetween_req is not None:
            inbetween_res = dispatch(
                "inbetween",
                take=Path(inbetween_req.take),
                plan=Path(inbetween_req.plan),
                target=Path(inbetween_req.target),
                drawings=Path(inbetween_req.drawings) if inbetween_req.drawings is not None else None,
            )
        preflight_res = dispatch(
            "preflight",
            take=Path(preflight_req.take),
            out=Path(preflight_req.out),
            poses=Path(preflight_req.poses) if preflight_req.poses is not None else None,
            surface_plan=Path(preflight_req.surface_plan) if preflight_req.surface_plan is not None else None,
            surface_backend=preflight_req.surface_backend,
            cloth=Path(preflight_req.cloth) if preflight_req.cloth is not None else None,
            sample_mm=preflight_req.sample_mm,
            max_deg_s=preflight_req.max_deg_s,
            max_energy=preflight_req.max_energy,
            camera=Path(preflight_req.camera) if preflight_req.camera is not None else None,
            beats=Path(preflight_req.beats) if preflight_req.beats is not None else None,
            keys=Path(preflight_req.keys) if preflight_req.keys is not None else None,
            fps=preflight_req.fps,
            bar_limit_mm=preflight_req.bar_limit_mm,
            bar_fail_mm=preflight_req.bar_fail_mm,
            ground_limit_mm=preflight_req.ground_limit_mm,
            scrub_limit_mm=preflight_req.scrub_limit_mm,
            strict_keys=preflight_req.strict_keys,
        )
        ok = bool(preflight_res.get("technical_pass", preflight_res.get("status") == "pass"))
        return {
            "technical_pass": ok,
            "accepted": False,
            "contact": contact_res,
            "inbetween": inbetween_res,
            "preflight": preflight_res,
        }
