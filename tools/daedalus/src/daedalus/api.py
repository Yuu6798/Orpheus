"""Library-first Python API for Daedalus.

Separates deterministic in-process execution from CLI argument parsing and stdout formatting,
and provides a single-process pipeline for contact -> key planning -> preflight inspection.
"""

from dataclasses import dataclass, replace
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
    max_deg_s: float | None = None
    max_energy: float | None = None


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
    drawing_poses: Path | None = None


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
        max_deg_s=request.max_deg_s,
        max_energy=request.max_energy,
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
        drawing_poses=request.drawing_poses,
    )


def _plan_for_gate(
    request: InbetweenPlanRequest, gate: PreflightRequest
) -> tuple[dict[str, Any], PreflightRequest]:
    from .contract import read
    from .inbetween import projection

    plan = read(request.plan)
    if plan["schema_version"] != projection.PLAN or request.drawings is not None:
        return plan_inbetween(request), gate

    # A projected plan seals its poses and camera. Preflight verifies both before
    # interpreting the one-based camera times as zero-based audit frames.
    result = projection.projected(request.take, request.plan, plan, request.target, default_poses=gate.poses)
    if gate.keys is None:
        root = Path(request.plan).resolve().parent
        camera = gate.camera or projection._file(root, plan["camera"])
        drawn = gate.drawing_poses
        if drawn is None and "drawing_poses" in plan:
            drawn = projection._file(root, plan["drawing_poses"])
        gate = replace(gate, camera=camera, keys=Path(request.target) / "keys.json", drawing_poses=drawn)
    return result, gate


def run_motion_gate_pipeline(
    contact_req: ContactRequest,
    preflight_req: PreflightRequest,
    *,
    inbetween_req: InbetweenPlanRequest | None = None,
) -> dict[str, Any]:
    """Check the corrected motion, using explicit preflight inputs when provided.

    A projected inbetween plan supplies the camera and keys for the gate.
    Drawing plans produce artwork only. They do not replace the gate's keys.
    """
    from .workers import single_thread

    take = Path(contact_req.take).resolve()
    if Path(preflight_req.take).resolve() != take or (
        inbetween_req is not None and Path(inbetween_req.take).resolve() != take
    ):
        raise ValueError("contact, inbetween and preflight must use the same take")
    corrected = Path(contact_req.target)
    gate = preflight_req
    if gate.poses is None:
        gate = replace(gate, poses=corrected / "poses.npz", cloth=gate.cloth or corrected / "cloth.npz")

    contact_res = run_contact(contact_req)
    inbetween_res = None
    if inbetween_req is not None:
        with single_thread():
            inbetween_res, gate = _plan_for_gate(inbetween_req, gate)
    preflight_res = run_preflight(gate)
    return {
        "technical_pass": preflight_res["technical_pass"],
        "accepted": False,
        "contact": contact_res,
        "inbetween": inbetween_res,
        "preflight": preflight_res,
    }
