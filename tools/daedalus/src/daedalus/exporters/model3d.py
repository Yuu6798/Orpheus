"""Run an existing model3d recipe. CLI and artifacts are the only shared interface."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from itertools import batched
from pathlib import Path

import numpy as np

from .. import __version__
from ..contract import Design, canonical, destination, environment, read, write
from ..look.paint import picture_names, texture_names
from ..rig.skinning import LEVELS, blend


def execute(command, work, timeout=900):
    # The parent CLI owns the agent envelope. The private handoff reads the
    # ordinary model3d run record (status, steps, artifacts).
    env = os.environ.copy()
    env.pop("ORPHEUS_AGENT", None)
    try:
        process = subprocess.run(
            command, cwd=work, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{command[0]} exceeded {timeout} seconds") from exc
    if process.returncode:
        raise ValueError(
            f"{command[0]} failed ({process.returncode}): {process.stderr[-1600:]} {process.stdout[-1800:]}"
        )
    return process.stdout


def run(executable, work, name, inputs, steps, *, blender=None):
    path = work / (name + ".json")
    write(path, dict(schema_version="model3d-recipe/0.1", name="daedalus-" + name, inputs=inputs, steps=steps))
    command = [str(executable.resolve(strict=True)), "run", str(path), "--quiet"]
    if blender:
        command.extend(["--tool", "blender=" + str(blender)])
    result = json.loads(execute(command, work))
    if result["status"] != "succeeded":
        raise ValueError(f"model3d failed: {result.get('error')}")
    return {key: entry["artifacts"] for key, entry in result["steps"].items()}


def artifacts(design):
    spec = design.data
    out = dict(
        glb="model.glb",
        mesh="model.npz",
        skeleton="skeleton.json",
        bind="bind.npz",
        joint_map="map.json",
        paint="paint.png",
        materials="materials.json",
        look="look.json",
        viewer="viewer.html",
    )
    if "vrm" in spec:
        out["vrm"] = "model.vrm"
    files = texture_names(spec["materials"], design.file)
    for kind, names in (("texture", files), ("picture", picture_names(spec["materials"]))):
        for i, name in enumerate(sorted(set(names.values()))):
            out[f"{kind}_{i}"] = name
    return out


def publish(spec, target, expected_context):
    """model3d needs flat artifact names. Keep its external.log outside the strictly sealed take."""
    from ..build import build
    from ..verify import verify

    with destination(target) as work:
        take = work / "take"
        build(spec, take, expected_context)
        result = verify(take, spec)
        for filename in artifacts(Design.load(take / "source/spec.json")).values():
            shutil.copyfile(take / filename, work / filename)
    return result


def recipe(spec, out):
    design = Design.load(spec)
    files = design.inputs()
    inputs = {}
    for i, (name, path) in enumerate(sorted(design.files.items())):
        key = "spec" if name == "spec.json" else f"input_{i}"
        inputs[key] = dict(path=str(path), sha256=files[name])
    # Do not resolve the interpreter symlink on POSIX. Its venv must be preserved.
    argv = [
        str(Path(sys.executable).absolute()),
        "-I",
        "-X",
        "utf8",
        "-m",
        "daedalus.exporters.model3d",
        "{spec}",
        "{work}",
        design.context(),
    ]
    config = dict(
        tool="daedalus",
        license="LicenseRef-PolyForm-Strict-1.0.0",
        version=__version__,
        environment=environment(),
        argv=argv,
    )
    steps = [
        dict(
            id="character",
            operation="external.run",
            inputs={k: "$inputs." + k for k in inputs},
            parameters=dict(config=config, timeout=3600),
            outputs=artifacts(design),
        )
    ]
    if "vrm" in design.data:
        steps.append(
            dict(
                id="vrm_check",
                operation="check.vrm",
                inputs=dict(vrm="$steps.character.vrm"),
                parameters=dict(strict=True),
                outputs=dict(report="vrm.json"),
            )
        )
    graph = dict(schema_version="model3d-recipe/0.1", name="daedalus-character", inputs=inputs, steps=steps)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        stream.write((canonical(graph) + "\n").encode())
    return dict(accepted=False, recipe=str(out), steps=[s["operation"] for s in steps])


def rebuild(executable, ref, target):
    """Delegate array / PNG diagnostics to model3d. Byte equality is always checked separately."""
    with tempfile.TemporaryDirectory() as tmp:
        original = str(ref.resolve())
        steps = [
            dict(
                id="baseline",
                operation="check.rebuild",
                parameters=dict(folder=original, groups=dict(take=["**/*"])),
                outputs=dict(ledger="ledger.json"),
            ),
            dict(
                id="compare",
                operation="check.rebuild",
                inputs=dict(ledger="$steps.baseline.ledger"),
                parameters=dict(folder=str(target.resolve()), original=original, report_only=True),
                outputs=dict(report="comparison.json"),
            ),
        ]
        files = run(executable, Path(tmp), "replay", {}, steps)
        report = read(files["compare"]["report"])
        return {key: report[key] for key in ("files", "arrays", "same", "pass", "failures")}


def surface_plan(check, names, count):
    """Use explicit, disjoint part sets. Frame -1 always denotes the bind pose."""
    if not isinstance(check, dict) or set(check) - {"mesh", "collider", "frames", "tolerance"}:
        raise ValueError("expected mesh, collider and optional frames / tolerance in surface_checks")
    for side in ("mesh", "collider"):
        parts = check.get(side)
        if not isinstance(parts, list) or not parts or len(set(parts)) != len(parts) or set(parts) - set(names):
            raise ValueError(f"surface_checks.{side} needs a list of known, distinct part names")
    if set(check["mesh"]) & set(check["collider"]):
        raise ValueError("surface_checks needs disjoint parts")
    tol = check.get("tolerance", 1e-6)
    if type(tol) not in (int, float) or tol < 0 or not np.isfinite(tol):
        raise ValueError("surface_checks.tolerance must be a nonnegative distance in metres")
    frames = check.get("frames", "all")
    if frames == "all":
        return range(-1, count)
    if (
        not isinstance(frames, list)
        or not frames
        or any(type(f) is not int or f < -1 or f >= count for f in frames)
        or len(set(frames)) != len(frames)
    ):
        raise ValueError("surface_checks.frames needs 'all' or distinct valid frame numbers")
    return sorted(frames)


def _subset(mesh, names):
    """Use the mesh contract in metres. Remove only the UV splits declared by the author."""
    faces = mesh["faces"]
    labels = mesh["part_names"][mesh["part"][faces[:, 0]]]
    mask = np.isin(labels, names)
    indices, local = np.unique(mesh["seam"][faces[mask]].ravel(), return_inverse=True)
    keep = labels[mask]
    obj = dict(
        schema_version="model3d-mesh/0.1",
        units="m",
        axes=dict(up="+Z", forward="-Y"),
        faces=local.reshape(-1, 3).tolist(),
        parts={name: np.flatnonzero(keep == name).tolist() for name in names},
    )
    return indices, obj, np.flatnonzero(mask)


def surface_samples(executable, take, checks):
    """Send skinned triangle sets to check.penetration. Bound disk use for long motions."""
    with np.load(take / "model.npz", allow_pickle=False) as data:
        mesh = {k: data[k] for k in ("faces", "part_names", "part", "seam", "vertices", "joints", "weights")}
    with np.load(take / "poses.npz", allow_pickle=False) as data:
        poses = data["matrices"]
    for index, check in enumerate(checks):
        plan = surface_plan(check, mesh["part_names"], len(poses))
        pair = {side: _subset(mesh, check[side]) for side in ("mesh", "collider")}
        for batch in batched(plan, 12, strict=False):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                inputs, steps = {}, []
                for frame in batch:
                    key = f"sample{frame + 1}"
                    for side, (ids, obj, _) in pair.items():
                        points = mesh["vertices"][ids]
                        if frame >= 0:
                            points = blend(points, mesh["joints"][ids], mesh["weights"][ids] / LEVELS, poses[frame])
                        path = work / f"{key}{side}.json"
                        write(path, dict(obj, vertices=points.tolist()))
                        inputs[key + side] = dict(path=str(path))
                    steps.append(
                        dict(
                            id=key,
                            operation="check.penetration",
                            inputs={side: "$inputs." + key + side for side in pair},
                            parameters=dict(
                                method="surfaces", report_only=True, tolerance=check.get("tolerance", 1e-6)
                            ),
                            outputs=dict(report="result.json"),
                        )
                    )
                results = run(executable, work, "surfaces", inputs, steps)
                for frame in batch:
                    report = read(results[f"sample{frame + 1}"]["report"])
                    found = report["surfaces"]
                    # Translate local face ids back into rows of the original model.npz.
                    worst = [
                        [int(pair["mesh"][2][a]), int(pair["collider"][2][b]), depth]
                        for a, b, depth in found["worst"]
                    ]
                    yield dict(
                        check=index,
                        frame=frame,
                        passed=report["pass"],
                        face_pairs=found["face_pairs"],
                        sunk_points=found["sunk_points"],
                        contained=found["contained_count"],
                        containment=found["containment"],
                        max_depth_m=found["max_depth"],
                        worst=worst,
                        reason=report.get("reason"),
                    )


if __name__ == "__main__":
    # Private external.run protocol, distinct from the public build command.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("expected_context")
    print(canonical(publish(**vars(parser.parse_args()))))
