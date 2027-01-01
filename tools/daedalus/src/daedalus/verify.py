"""Verify a sealed take without running its recipe. Replay executes the explicitly supplied spec."""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .build import build
from .contract import ENGINE, MANIFEST, PROJECT_ROOT, Design, destination, engine, environment, hashes, read, write
from .exporters.glb import inspect
from .exporters.model3d import rebuild
from .geometry.mesh import check_moves, check_seam, check_surface
from .physics import layer_guard
from .rig.bind import layer_report
from .rig.skinning import LEVELS

FREEZE = "daedalus-freeze/0.1"
PROJECT = ("pyproject.toml", "uv.lock", "LICENSE", "README.md")


def changes(before, after):
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def verify(take, spec=None):
    take = Path(take)
    if (take / "freeze.json").is_file() and not (take / "manifest.json").exists():
        return verify_frozen(take, spec)
    return verify_take(take, spec)


def verify_frozen(folder, spec):
    record = read(folder / "freeze.json")
    if record["schema_version"] != FREEZE or record["accepted"] is not False:
        raise ValueError("invalid freeze or acceptance flag")
    if diff := changes(record["environment"], environment()):
        raise ValueError(f"frozen environment mismatch: {diff}")
    files = hashes(folder, installed=True)
    files.pop("freeze.json")
    if diff := changes(record["files"], files):
        raise ValueError(f"frozen file mismatch: {diff}")
    for name in PROJECT:
        if name not in files:
            raise ValueError(f"missing frozen project file: {name}")
    prefix = "src/daedalus/"
    if diff := changes(engine(), {k.removeprefix(prefix): v for k, v in files.items() if k.startswith(prefix)}):
        raise ValueError(f"frozen engine mismatch: {diff}")
    return dict(verify_take(folder / "take", spec), frozen_files=len(files))


def verify_take(take, spec):
    manifest = read(take / "manifest.json")
    if manifest["schema_version"] != MANIFEST or manifest["accepted"] is not False:
        raise ValueError("invalid manifest or acceptance flag")
    current = hashes(take)
    current.pop("manifest.json")
    if diff := changes(manifest["files"], current):
        raise ValueError(f"file mismatch: {diff}")
    design = Design.load(take / "source/spec.json")
    if design.inputs() != manifest["inputs"] or (spec and Design.load(spec).inputs() != manifest["inputs"]):
        raise ValueError("input mismatch")
    if diff := changes(manifest["code"], engine()):
        raise ValueError(f"engine mismatch: {diff}")
    if diff := changes(manifest["environment"], environment()):
        raise ValueError(f"environment mismatch: {diff}")
    with np.load(take / "model.npz", allow_pickle=False) as mesh:
        check_surface(mesh["vertices"], mesh["faces"], mesh["uv"], mesh["line_width"])
        seam = mesh["seam"]
        check_seam(mesh["vertices"], seam)
        for name in ("part", "normals", "joints", "weights", "tangent", "aU", "aV"):
            values = mesh[name]
            if not np.isfinite(values).all() or not np.array_equal(values, values[seam]):
                raise ValueError(f"inconsistent {name} at UV seam")
        if not np.allclose(np.linalg.norm(mesh["normals"], axis=1), 1):
            raise ValueError("invalid vertex normals")
        shapes = {name: set(mesh["part"][rows].tolist()) for name, (rows, _) in check_moves(mesh).items()}
        faces = read(take / "faces.json") if (take / "faces.json").is_file() else None
        if bool(shapes) and faces is None:
            raise ValueError("moves without a table of expressions")
        rig = read(take / "skeleton.json")
        weights, joints = mesh["weights"], mesh["joints"]
        if (
            rig["weight_levels"] != LEVELS
            or int(mesh["weight_levels"]) != LEVELS
            or joints.shape != (len(weights), 4)
            or weights.shape != joints.shape
            or len(weights) != len(mesh["vertices"])
            or weights.dtype != np.uint16
            or joints.dtype != np.uint16
            or joints.max() >= len(rig["names"])
            or (weights.sum(1) != LEVELS).any()
        ):
            raise ValueError("invalid skin weights")
        with np.load(take / "poses.npz", allow_pickle=False) as track:
            matrices = track["matrices"]
            playback = read(take / "playback.json")
            if (
                matrices.ndim != 4
                or matrices.shape[1:] != (len(rig["names"]), 4, 4)
                or not len(matrices)
                or playback["frames"] != len(matrices)
                or playback["fps"] != track["fps"].tolist()
                or not np.isfinite(matrices).all()
            ):
                raise ValueError("invalid pose matrices")
            config = design.data.get("rig", {})
            if pairs := layer_guard.parse(config.get("sway_layers", ())):
                saved = read(take / "sway.json").get("layer_guard")
                if (
                    not isinstance(saved, dict)
                    or layer_guard.audit(pairs, rig, matrices, saved.get("tips")) != saved
                ):
                    raise ValueError("inconsistent sway layer report")
            checks = config.get("layer_checks", [])
            layers = layer_report(dict(mesh), checks, matrices) if checks else []
            if layers != read(take / "layers.json") or any(pair["inversions"] for pair in layers):
                raise ValueError("layer inversion or inconsistent report")
        measured = dict(parts=len(mesh["part_names"]), vertices=len(mesh["vertices"]), triangles=len(mesh["faces"]))
        if measured != manifest["structure"]:
            raise ValueError("structure mismatch")
    for suffix in ["glb"] + (["vrm"] if "vrm" in design.data else []):
        doc = inspect(take / ("model." + suffix))
        if (
            len(doc["meshes"]) != measured["parts"]
            or len(doc["skins"][0]["joints"]) != len(rig["names"])
            or sum(doc["accessors"][m["primitives"][0]["indices"]]["count"] for m in doc["meshes"])
            != 3 * measured["triangles"]
        ):
            raise ValueError("GLB mesh or skin mismatch")
        names = [name for m in doc["meshes"] for name in m.get("extras", {}).get("targetNames", [])]
        if sorted(names) != sorted(name for name, parts in shapes.items() for _ in parts):
            raise ValueError("GLB morph targets do not match the moves")
        if suffix == "vrm" and doc["extensions"]["VRMC_vrm"]["meta"] != design.data["vrm"]:
            raise ValueError("VRM metadata mismatch")
    for path in sorted(take.rglob("*.png")):
        if "source" in path.relative_to(take).parts:
            continue
        with Image.open(path) as im:
            im.verify()
    return dict(technical_pass=True, accepted=False, files=len(current), **measured)


def array_diff(path, other):
    with np.load(path, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
        diff = {}
        for key in sorted(set(a.files) | set(b.files)):
            if key not in a or key not in b or a[key].shape != b[key].shape or a[key].dtype != b[key].dtype:
                diff[key] = "shape, keys or dtype changed"
            elif a[key].tobytes() != b[key].tobytes():
                x, y = a[key], b[key]
                diff[key] = {"max_abs": float(np.max(abs(x - y)))} if x.dtype.kind == "f" else "bytes differ"
        return diff


def replay(spec, ref, target, model3d=None):
    ref, target = Path(ref), Path(target)
    verify(ref, spec)
    build(spec, target)
    verify(target, spec)
    diff = changes(hashes(ref), hashes(target))
    arrays = {
        k: array_diff(ref / k, target / k)
        for k in diff
        if k.endswith(".npz") and (target / k).is_file() and (ref / k).is_file()
    }
    result = dict(identical=not diff, technical_pass=not diff, accepted=False, changed=diff, arrays=arrays)
    if model3d:
        report = rebuild(model3d, ref, target)
        result.update(model3d=report, technical_pass=not diff and report["pass"] is True)
    return result


def freeze(spec, ref, target):
    with tempfile.TemporaryDirectory() as tmp:
        if not replay(spec, ref, Path(tmp) / "take")["identical"]:
            raise ValueError("freeze requires byte-identical replay")
    with destination(target) as folder:
        shutil.copytree(ref, folder / "take")
        verify(folder / "take", spec)
        for name in engine():
            dest = folder / "src/daedalus" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ENGINE / name, dest)
        for name in PROJECT:
            shutil.copyfile(PROJECT_ROOT / name, folder / name)
        write(
            folder / "freeze.json",
            dict(
                schema_version=FREEZE,
                environment=environment(),
                files=hashes(folder),
                accepted=False,
            ),
        )
    return dict(identical=True, accepted=False, spec="take/source/spec.json", reference="take")
