"""Opt-in export of the neutral armature. The Blender executable comes from the CLI only."""

import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import _process_tree
from .jobs import JOB, new_output, read, write
from .motion import Motion, arrays, mv, sha256, state_hash
from .pipeline import verify


def compare(original: Motion, samples):
    """Compare evaluated heads, tails and bind-relative orientations in world space."""
    m = original
    for key in ("points", "tips_world", "rotations"):
        shape = m.rotations.shape if key == "rotations" else m.points.shape
        if samples[key].shape != shape or not np.isfinite(samples[key]).all():
            raise ValueError(f"invalid Blender sample: {key}")
    actual = samples["rotations"]
    delta = actual @ m.rotations.swapaxes(-1, -2)
    angles = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()
    tips = m.points + mv(m.rotations, m.tips)
    errors = {
        "max_head_mm": float(np.max(np.linalg.norm(m.points - samples["points"], axis=-1)) * 1000),
        "max_tail_mm": float(np.max(np.linalg.norm(tips - samples["tips_world"], axis=-1)) * 1000),
        "max_rotation_deg": float(np.rad2deg(angles.max())),
    }
    if errors["max_head_mm"] > 0.1 or errors["max_tail_mm"] > 0.1 or errors["max_rotation_deg"] > 0.01:
        raise ValueError(f"Blender readback exceeded tolerance: {errors}")
    # Carry only skeleton, clock and support metadata. No copied position, rotation or projection tracks.
    new = {k: m.data[k] for k in ("names", "parent", "rest", "tips", "fps", "support", "height") if k in m.data}
    extracted = Motion(dict(**new, points=samples["points"], rotations=actual))
    return extracted, errors


def launch(program, worker, arguments, out):
    """Start a clean background session. Nothing from the user's Blender configuration is loaded."""
    args = [
        str(program),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--threads",
        "4",
        "--python-exit-code",
        "17",
        "--python",
        str(worker),
        "--",
        *map(str, arguments),
    ]
    with (out / "blender.log").open("xb") as stream:
        try:
            result = _process_tree.run(args, stdout=stream, stderr=subprocess.STDOUT, timeout=3600)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"Blender timed out, see {stream.name}") from exc
        if result.returncode:
            raise ValueError(f"Blender exited with {result.returncode}, see {stream.name}")


def background(executable: Path, worker: str, request: dict, out: Path):
    """Run a worker of this package that takes one JSON request and an output folder."""
    program = executable.resolve(strict=True)
    if not program.is_file():
        raise ValueError("specify a Blender executable")
    write(out / "request.json", request)
    launch(program, Path(__file__).with_name(worker), [out / "request.json", out], out)


def bake(take: Path, out: Path, executable: Path):
    # Blender's own logs must stay available at the requested path even on failure.
    with new_output(out, direct=True) as directory:
        return _bake(take, directory, executable)


def _bake(take, out, executable):
    receipt = verify(take)
    path = (take / "motion.npz").resolve()
    digest = receipt["outputs"]["motion"]["sha256"]
    worker = Path(__file__).with_name("_blender_worker.py")
    program = executable.resolve(strict=True)
    if not program.is_file():
        raise ValueError("specify a Blender executable")
    m = Motion(arrays(path))
    if len(max(m.names, key=len)) > 63 or np.min(np.linalg.norm(m.tips, axis=-1)) < 1e-5:
        raise ValueError("Blender needs bone names up to 63 characters and nonzero bone lengths")
    out.mkdir(parents=True, exist_ok=True)
    launch(program, worker, [path, out, digest], out)
    if sha256(path) != digest:
        raise ValueError("motion changed while baking")
    worker_result = read(out / "scene.json")
    if worker_result["frames"] != m.count or abs(worker_result["fps"] - float(m.fps)) > 1e-4:
        raise ValueError("Blender frame clock mismatch")
    extracted, error = compare(m, arrays(out / "evaluated.npz"))
    np.savez_compressed(out / "extracted.npz", **extracted.data)
    write(
        out / "job.json",
        {
            "schema_version": JOB,
            "mode": "replay",
            "fps": receipt["fps"],
            "inputs": {"actor": "extracted.npz"},
            "expected_states": {"actor": state_hash(extracted.data)},
        },
    )
    report = {
        "schema_version": "terpsichore-blender/0.1",
        "scope": "local_review",
        "accepted": False,
        "motion_sha256": digest,
        "fps": receipt["fps"],
        "evaluated": worker_result,
        "joints": len(m.names),
        "frames": m.count,
        **error,
        "output_sha256": {
            name: sha256(out / name) for name in ("actor.blend", "evaluated.npz", "extracted.npz", "job.json")
        },
    }
    write(out / "blender.json", report)
    return {
        "blend": str(out / "actor.blend"),
        "job": str(out / "job.json"),
        "report": str(out / "blender.json"),
        **error,
    }
