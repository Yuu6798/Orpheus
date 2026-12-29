"""Portable input snapshots and byte-for-byte replay. No project code is executed."""

import hashlib
import json
import math
import ntpath
import platform
import shutil
import sys
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np
import PIL
import scipy

from . import __version__
from .waiting import publish

SPEC = "aether-spec/0.1"
MANIFEST = "aether-manifest/0.1"
FREEZE = "aether-freeze/0.1"
ENGINE = Path(__file__).resolve().parent
PROJECT = ENGINE / "distribution" if (ENGINE / "distribution/uv.lock").is_file() else ENGINE.parents[1]
META = ("LICENSE", "README.md", "pyproject.toml", "uv.lock")
COMMANDS = ("stage", "bake", "render")  # The three production steps exercised by demo.


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(path, data):
    Path(path).write_bytes((canonical(data) + "\n").encode("utf-8"))


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"duplicate JSON key in {path}")
        return obj

    data = json.loads(Path(path).read_text("utf-8-sig"), object_pairs_hook=unique)
    canonical(data)  # also reject overflow to infinity
    return data


def load_npz(path):
    """Read only arrays. Reject ambiguous duplicate members and object pickles."""
    with np.load(path, allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError(f"duplicate arrays in {path.name}")
        return {key: archive[key] for key in archive.files}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(name):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or PureWindowsPath(name).anchor
        or any(not p or p.endswith((" ", ".")) or ntpath.isreserved(p) for p in name.split("/"))
    ):
        raise ValueError(f"unsafe relative path {name!r}")
    return Path(name)


def number(value, label, *, lower=None, upper=None, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if (positive and value <= 0) or (lower is not None and value < lower) or (upper is not None and value > upper):
        raise ValueError(f"{label} outside allowed range")
    return float(value)


def shot_id(row):
    """The portable camera schema reserves x_ for extensions."""
    if "shot_id" in row and "x_shot_id" in row:
        raise ValueError("specify only one of shot_id and x_shot_id")
    for name in ("shot_id", "x_shot_id"):
        if name in row:
            if type(row[name]) not in (int, str):
                raise ValueError("shot_id must be an integer or a string")
            return row[name]
    return None


def vector(values, length, label, **limits):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{label} must have {length} entries")
    return [number(v, label, **limits) for v in values]


def keys(obj, allowed, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be an object")
    if extra := sorted(set(obj) - set(allowed)):
        raise ValueError(f"unknown {label} keys: {extra}")


def validate(data):
    if not isinstance(data, dict) or data.get("schema_version") != SPEC or data.get("accepted", False) is not False:
        raise ValueError(f"expected {SPEC} with no acceptance")
    keys(
        data,
        (
            "schema_version",
            "accepted",
            "stage",
            "cameras",
            "transform",
            "depth_range_m",
            "tau_occ",
            "light_probe_radius_m",
            "character_light",
            "look",
            "motion_blur",
            "lens",
            "background_rgb",
            "take",
            "closeup25d",
            "bake",
            "splats_static",
            "cloth",
            "poses",
            "key_layers",
            "key_plan",
            "recast",
            "morph_weights",
            "fields",
            "wind",
        ),
        "spec",
    )
    near, far = vector(data.get("depth_range_m", [0.1, 100]), 2, "depth_range_m", lower=0)
    if near >= far:
        raise ValueError("depth_range_m needs near < far")
    number(data.get("tau_occ", 0.5), "tau_occ", positive=True, upper=1)
    number(data.get("light_probe_radius_m", 3), "light_probe_radius_m", positive=True)
    vector(data.get("background_rgb", [0, 0, 0]), 3, "background_rgb", lower=0, upper=1)
    lens = data.get("lens", {})
    keys(lens, ("aperture_f", "sensor_width_mm", "near_clip_m", "near_fade_m", "shutter_angle_deg"), "lens")
    if "near_fade_m" in lens and "near_clip_m" not in lens:
        raise ValueError("lens.near_fade_m requires lens.near_clip_m")
    for key, value in lens.items():
        if key == "shutter_angle_deg":
            number(value, "lens.shutter_angle_deg", lower=0, upper=360)
        else:
            number(value, f"lens.{key}", positive=True)
    if "motion_blur" in data:
        blur = data["motion_blur"]
        keys(blur, ("shutter_angle_deg",), "motion_blur")
        angle = number(blur.get("shutter_angle_deg"), "motion_blur.shutter_angle_deg", lower=0, upper=360)
        if angle and lens.get("shutter_angle_deg"):
            raise ValueError("motion_blur and lens.shutter_angle_deg cannot both be active")
    look = data.get("look", {})
    keys(look, ("ink_strength", "ink_threshold", "highlight_rolloff"), "look")
    for key, value in look.items():
        number(value, f"look.{key}", lower=0, upper=1, positive=key == "ink_threshold")
    light = data.get("character_light", {})
    keys(light, ("rim_gain", "forward_gain", "highlight_knee"), "character_light")
    if "recast" in data:
        from .recast import validate as validate_recast

        validate_recast(data["recast"])
    for key, value in light.items():
        level = number(value, f"character_light.{key}", lower=0)
        if key == "highlight_knee" and level >= 1:
            raise ValueError("character_light.highlight_knee must be below 1")
    for field in ("take", "cameras", "morph_weights", "splats_static", "cloth", "wind", "poses", "key_plan"):
        if field in data:
            relative(data[field])
    if not isinstance(data.get("bake", {}), dict) or not isinstance(data.get("fields", []), list):
        raise ValueError("expected a bake object and a fields list")
    if "closeup25d" in data:
        from .closeup25d import sources

        if set(data) & {"take", "bake", "splats_static", "morph_weights", "cloth", "poses"}:
            raise ValueError("closeup25d replaces take, bake, splats_static, morph_weights, cloth and poses")
        for name in sources(data["closeup25d"]):
            relative(name)


def merge_overlay(base, overlay):
    """Merge JSON objects in order. Arrays, including fields, are replaced as a unit."""
    if not isinstance(overlay, dict):
        raise ValueError("overlay must be a JSON object")
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_overlay(merged[key], value)
        else:
            merged[key] = value
    return merged


def _overlay_names(preview):
    if preview is None:
        return []
    keys(preview, ("overlays", "frames", "select_t", "scale", "layers"), "preview")
    names = preview["overlays"]
    if not isinstance(names, list) or any(relative(n).name != n for n in names):
        raise ValueError("expected overlay filenames")
    return [f"aether-overlays/{i:04d}/{name}" for i, name in enumerate(names, 1)]


def stage_files(data):
    stage = data["stage"]
    if isinstance(stage, str):
        return [stage]
    keys(stage, ("file", "frames", "transform"), "stage")
    if "transform" in stage and "transform" in data:
        raise ValueError("specify transform once")
    if ("file" in stage) == ("frames" in stage):
        raise ValueError("stage needs either file or frames")
    if "file" in stage:
        return [stage["file"]]
    frames = stage["frames"]
    if not isinstance(frames, list) or not frames:
        raise ValueError("stage.frames needs a list of files by T")
    names = {}
    for row in frames:
        keys(row, ("T", "file"), "stage frame")
        t = row["T"]
        if type(t) is not int or t < 1 or t in names:
            raise ValueError("expected distinct positive stage frame numbers")
        names[t] = row["file"]
    return list(names.values())


def _file(base, name):
    path = base / relative(name)
    if not path.resolve(strict=True).is_relative_to(base) or not path.is_file() or name.casefold() == "spec.json":
        raise ValueError(f"invalid input: {name}")
    return path


def projected_members(data, seals):
    """Minimal key lists may have no rig. Projected plans also bind the rest positions and chain tips."""
    if "take" not in data:
        return {}
    take = data["take"]
    members = {}
    if "model" in seals or "take" in seals:
        members["model"] = f"{take}/model.npz"
    if seals.keys() & {"take", "skeleton", "rig"}:
        members["skeleton"] = f"{take}/skeleton.json"
        if "rig" in seals:
            members["rig"] = f"{take}/recast.json"
    return members


def _character_files(base, data, command):
    take = data["take"]
    names = []
    if command == "render":
        names.append(data.get("poses", f"{take}/poses.npz"))
        if (base / take / "acting.npz").exists():
            names.append(f"{take}/acting.npz")
        elif "morph_weights" in data:
            names.append(data["morph_weights"])
        if "cloth" in data:
            names.append(data["cloth"])
            if "splats_static" in data:
                names.append(f"{take}/model.npz")
        if "splats_static" in data:
            return [*names, data["splats_static"]]
    materials = f"{take}/materials.json"
    names.extend((materials, f"{take}/model.npz"))
    table = read(_file(base, materials))
    if not isinstance(table, dict) or not table:
        raise ValueError("expected a materials table")
    for style in table.values():
        if not isinstance(style, dict):
            raise ValueError("expected a material object")
        image = relative(style.get("image", "paint.png"))
        names.append(f"{take}/{image.as_posix()}")
    return names


@dataclass(frozen=True)
class Design:
    data: dict
    files: dict[str, Path]
    preview: dict | None = None

    @classmethod
    def load(cls, spec, command, *, preview=None, overlays=None):
        path = Path(spec).resolve(strict=True)
        data = read(path)
        validate(data)
        if command not in COMMANDS and command != "preview":
            raise ValueError("invalid operation")
        files = {"spec.json": path}
        if (command == "preview") != (preview is not None):
            raise ValueError("preview needs its own options")
        overlay_names = _overlay_names(preview)
        if overlays is None:
            overlays = [_file(path.parent, name) for name in overlay_names]
        for name, source in zip(overlay_names, overlays, strict=True):
            files[name] = Path(source).resolve(strict=True)
            data = merge_overlay(data, read(files[name]))
            validate(data)
        materials_only = False
        if preview is not None:
            layers = preview["layers"]
            materials_only = layers == ["materials"]
            command = "stage" if layers == ["scene"] else "render"
        needed = {"stage": {"cameras", "stage"}, "bake": {"take"}, "render": {"cameras", "stage", "take"}}
        if "closeup25d" in data:
            needed["render"].remove("take")
        if materials_only:
            needed["render"].remove("stage")
        if missing := sorted(needed[command] - data.keys()):
            raise ValueError(f"{command} requires spec keys: {missing}")
        names = []
        if command in ("stage", "render"):
            names.append(data["cameras"])
            if not materials_only:
                names.extend(stage_files(data))
        if command == "render" and "key_plan" in data:
            spec_name = data["key_plan"]
            names.append(spec_name)
            plan = read(_file(path.parent, spec_name))
            if not isinstance(plan, dict) or not isinstance(plan.get("sha256"), dict):
                raise ValueError("invalid key_plan seals")
            anchor_name = relative(spec_name).parent / relative(plan["anchors"])
            names.append(anchor_name.as_posix())
            members = projected_members(data, plan["sha256"])
            if (
                "skeleton" in members
                and "rig" not in members
                and (path.parent / data["take"] / "recast.json").exists()
            ):
                raise ValueError("stale key plan: rig")
            names.extend(members.values())
        if command == "render" and "closeup25d" in data:
            from .closeup25d import sources

            names.extend(sources(data["closeup25d"]))
        elif command in ("bake", "render"):
            names.extend(_character_files(path.parent, data, command))
        if command == "render" and "wind" in data and (preview is None or "film" in preview["layers"]):
            names.append(data["wind"])
        if "cloth" in data and command == "render":
            slot = data["cloth"].casefold()
            if sum(name.casefold() == slot for name in names) != 1:
                raise ValueError("expected a separate cloth sidecar")
        for name in names:
            if preview is not None and relative(name).parts[0].casefold() == "aether-overlays":
                raise ValueError("input name collision with preview overlays")
            files[name] = _file(path.parent, name)
        if len({n.casefold() for n in files}) != len(files) or path in list(files.values())[1:]:
            raise ValueError("input name collision")
        return cls(data, files, preview)

    def inputs(self):
        return {name: digest(path) for name, path in self.files.items()}

    def copy(self, folder, command):
        for name, source in self.files.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return Design.load(folder / "spec.json", command, preview=self.preview)


def engine():
    config = tomllib.loads((PROJECT / "pyproject.toml").read_text("utf-8"))
    result = {}
    for entry in config["tool"]["hatch"]["build"]["only-include"]:
        name = relative(entry).relative_to("src/aether")
        path = ENGINE / name
        if not path.resolve(strict=True).is_relative_to(ENGINE):
            raise ValueError("engine file outside package")
        result[name.as_posix()] = digest(path)
    return result


def environment():
    info = dict(
        aether=__version__,
        python=platform.python_version(),
        os=sys.platform,
        machine=platform.machine(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pillow=PIL.__version__,
        lock_sha256=digest(PROJECT / "uv.lock"),
    )
    info["sha256"] = hashlib.sha256(canonical(info).encode()).hexdigest()
    return info


def backend_info(backend):
    if backend == "numpy":
        return dict(name=backend)
    if backend != "numba":
        raise ValueError("unknown render backend")
    try:
        import llvmlite
        import numba
    except (ImportError, OSError) as exc:
        raise ValueError("the numba backend needs uv sync --locked --extra fast in tools/aether") from exc
    return dict(name=backend, numba=numba.__version__, llvmlite=llvmlite.__version__)


def context(command, design, backend="numpy"):
    record = dict(command=command, inputs=design.inputs(), code=engine(), environment=environment())
    if command == "render":
        record["backend"] = backend_info(backend)
    if design.preview is not None:
        record["preview"] = design.preview
    record["context_sha256"] = hashlib.sha256(canonical(record).encode()).hexdigest()
    return record


def hashes(folder, *, installed=False):
    def fail(error):
        raise error

    result = {}
    for root, dirs, files in Path(folder).walk(on_error=fail):
        if installed:
            if root == folder and ".venv" in dirs:
                dirs.remove(".venv")
            if root.is_relative_to(folder / "src") and "__pycache__" in dirs:
                dirs.remove("__pycache__")
        for name in sorted(dirs + files):
            p = root / name
            if p.is_symlink() or p.is_junction():
                raise ValueError(f"link in sealed directory: {name}")
        for name in sorted(files):
            p = root / name
            result[p.relative_to(folder).as_posix()] = digest(p)
    return result


@contextmanager
def destination(target):
    """Publish only complete results. An existing non-empty directory is never replaced."""
    target = Path(target).absolute()
    if (
        target.is_symlink()
        or target.is_junction()
        or (target.exists() and (not target.is_dir() or any(target.iterdir())))
    ):
        raise ValueError(f"output must be new or empty: {target}")
    work = target.with_name(f".{target.name}.aether-tmp")
    work.mkdir(parents=True)
    try:
        yield work
        if target.is_dir():
            target.rmdir()
        publish(work, target)
    finally:
        if work.is_dir():
            shutil.rmtree(work)


def build(command, spec, target, produce, *, backend="numpy", preview=None, overlays=None):
    original = Design.load(spec, command, preview=preview, overlays=overlays)
    seal = context(command, original, backend)
    with destination(target) as folder:
        snapshot = original.copy(folder / "source", command)
        if snapshot.data != original.data or seal != context(command, snapshot, backend):
            raise ValueError("input changed during snapshot")
        if backend == "numpy":
            result = produce(command, snapshot, folder)
        else:
            result = produce(command, snapshot, folder, backend=backend)
        # The manifest already digests the entire snapshot. Check those very bytes
        # against the original seal, including any additions or removals.
        files = hashes(folder)
        copied = {k.removeprefix("source/"): v for k, v in files.items() if k.startswith("source/")}
        current = Design.load(spec, command, preview=preview, overlays=overlays)
        if copied != seal["inputs"] or seal != context(command, current, backend):
            raise ValueError("input or engine changed during build")
        write(folder / "manifest.json", dict(schema_version=MANIFEST, accepted=False, files=files, **seal))
    return dict(result, accepted=False)


def changes(before, after):
    return sorted(k for k in set(before) | set(after) if k not in before or k not in after or before[k] != after[k])


def _record(folder, filename, version):
    record = read(folder / filename)
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != version
        or record.get("accepted") is not False
    ):
        raise ValueError(f"invalid {filename} or acceptance flag")
    files = hashes(folder, installed=version == FREEZE)
    files.pop(filename)
    if diff := changes(record["files"], files):
        raise ValueError(f"file mismatch: {diff}")
    return record


def _replay_options(folder, record):
    """Reuse the sealed ordered overlays even if the original edits have since moved."""
    preview = record.get("preview")
    names = _overlay_names(preview)
    base = (folder / "source").resolve(strict=True)
    return dict(preview=preview, overlays=[_file(base, name) for name in names])


def verify(ref, spec=None):
    folder = Path(ref)
    frozen = (folder / "freeze.json").is_file()
    if frozen:
        record = _record(folder, "freeze.json", FREEZE)
        required = {f"src/aether/{name}": sha for name, sha in engine().items()}
        required.update({name: digest(PROJECT / name) for name in META})
        if record["environment"] != environment() or any(record["files"].get(k) != v for k, v in required.items()):
            raise ValueError("frozen engine or environment mismatch")
        folder /= "take"
    record = _record(folder, "manifest.json", MANIFEST)
    command = record["command"]
    options = _replay_options(folder, record)
    snapshot = Design.load(folder / "source/spec.json", command, **options)
    backend = "numpy"
    if command == "render":
        if not isinstance(record.get("backend"), dict):
            raise ValueError("render has no backend record, rebuild with this version")
        backend = record["backend"]["name"]
    expected = context(command, snapshot, backend)
    if diff := [k for k, value in expected.items() if record.get(k) != value]:
        raise ValueError(f"manifest mismatch: {diff}")
    if spec is not None and Design.load(spec, command, **options).inputs() != record["inputs"]:
        raise ValueError("input mismatch")
    report = dict(technical_pass=True, accepted=False, operation=command, files=len(record["files"]), frozen=frozen)
    if command == "render":
        if read(folder / "render.json")["backend"] != backend:
            raise ValueError("render backend mismatch")
        report["backend"] = backend
    return report


def replay(spec, ref, target, produce):
    report = verify(ref, spec)
    if Path(target).resolve().is_relative_to(Path(ref).resolve()):
        raise ValueError("replay output must be outside reference")
    original = Path(ref) / "take" if report["frozen"] else Path(ref)
    options = _replay_options(original, read(original / "manifest.json"))
    build(report["operation"], spec, target, produce, backend=report.get("backend", "numpy"), **options)
    verify(target, spec)
    diff = changes(hashes(original), hashes(target))
    return dict(technical_pass=not diff, identical=not diff, changed=diff, accepted=False)


def freeze(spec, ref, target, produce):
    with destination(target) as folder:
        result = replay(spec, ref, folder / "take", produce)
        if not result["identical"]:
            raise ValueError("freeze requires identical replay")
        for name in engine():
            dest = folder / "src/aether" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ENGINE / name, dest)
        for name in META:
            shutil.copyfile(PROJECT / name, folder / name)
        write(
            folder / "freeze.json",
            dict(schema_version=FREEZE, environment=environment(), files=hashes(folder), accepted=False),
        )
        verify(folder, spec)
    return dict(identical=True, accepted=False, spec="take/source/spec.json", reference="take")
