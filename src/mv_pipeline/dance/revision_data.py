"""Read numerical dance sources. No renderer, process runner or engine imports."""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..io import read_json, sha256

DYNAMIC = {
    "poses": ("matrices",),
    "motion": ("points", "rotations"),
    "target": ("points", "mat"),
    "cloth": ("offsets",),
}
SOURCES = {*DYNAMIC, "camera"}
REPORT = "dance-revision/0.1"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file(root, name):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
    ):
        raise ValueError("expected a relative source file")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("input is outside the plan directory")
    return path


def object_only(value, allowed):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"expected an object with fields {sorted(allowed)}")
    return value


def _archive(path):
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)) or any(
            not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", k) or k in {"file", "allow_pickle"} for k in archive.files
        ):
            raise ValueError("invalid array names")
        result = {key: archive[key] for key in sorted(archive.files)}
    for array in result.values():
        if array.dtype.kind not in "iufbUS" or (array.dtype.kind == "f" and not np.isfinite(array).all()):
            raise ValueError("invalid values in dance source")
    return result


def _rigid(matrices):
    rot = matrices[..., :3, :3].astype(np.float64, copy=False)
    if not np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1e-5, rtol=0) or (np.linalg.det(rot) <= 0).any():
        raise ValueError("invalid rotation")
    if matrices.shape[-1] == 4 and not np.allclose(matrices[..., 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError("invalid transform")


def _arrays(data, kind, fps):
    sizes = {"points": (3,), "rotations": (3, 3), "mat": (4, 4), "matrices": (4, 4), "offsets": (3,)}
    dims = data[DYNAMIC[kind][0]].shape[:2]
    if len(dims) != 2 or not all(dims):
        raise ValueError(f"empty {kind}")
    for key in DYNAMIC[kind]:
        array = data[key]
        if array.shape != (*dims, *sizes[key]) or array.dtype.kind not in "fiu":
            raise ValueError(f"invalid {kind}.{key}")
        if array.ndim == 4:
            _rigid(array)
    if "fps" in data:
        rate = data["fps"]
        if rate.shape != (2,) or rate.dtype.kind not in "iuf" or np.any(rate <= 0) or rate[0] / rate[1] != fps:
            raise ValueError("source clocks differ")
    if kind == "cloth":
        ids = data["ids"]
        if (
            ids.shape != (dims[1],)
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("invalid cloth vertex ids")
    elif "names" in data or kind in {"motion", "target"}:
        names = data["names"]
        if names.shape != (dims[1],) or names.dtype.kind != "U" or len(set(names.tolist())) != dims[1]:
            raise ValueError("invalid joint names")
    return dims[0]


def _cameras(data, fps):
    if (
        data.get("schema_version") != "model3d-cameras/0.1"
        or data.get("fps", fps) != fps
        or data.get("unit", "m") != "m"
    ):
        raise ValueError("expected matching model3d-cameras/0.1")
    rows = data["frames"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty camera")
    for t, row in enumerate(rows, 1):
        if not isinstance(row, dict) or type(row.get("T")) is not int or row["T"] != t:
            raise ValueError("expected sorted camera times starting at one")
        matrix = np.asarray(row["matrix"])
        if matrix.shape != (4, 4) or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
            raise ValueError("invalid camera matrix")
        _rigid(matrix)
        focal = row["focal_px"]
        if type(focal) not in (int, float) or not math.isfinite(focal) or focal <= 0:
            raise ValueError("invalid focal length")
    return len(rows)


@dataclass
class Snapshot:
    content: dict
    engine: str | None
    fingerprint: str
    frames: int
    previous: dict | None


def snapshot(root, ref, fps):
    previous = None
    if isinstance(ref, str):
        path = file(root, ref)
        previous = read_json(path, finite_floats=True)
        if (
            previous.get("schema_version") != REPORT
            or previous.get("accepted") is not False
            or previous.get("status") != "written"
            or previous.get("fps") != fps
        ):
            raise ValueError("expected a completed numerical revision")
        root = path.parent
        manifest = read_json(file(root, "manifest.json"))
        if manifest.get("accepted") is not False or manifest["files"].get(path.name) != sha256(path):
            raise ValueError("revision record hash mismatch")
        ref = {**previous["outputs"], "engine_sha256": previous["engine_sha256"]}
    object_only(ref, SOURCES | {"engine_sha256"})
    engine = ref.get("engine_sha256")
    if engine is not None and (not isinstance(engine, str) or not re.fullmatch("[a-f0-9]{64}", engine)):
        raise ValueError("engine_sha256 must be a lowercase SHA-256")
    present = set(ref) & SOURCES
    if not present or len(present & {"poses", "motion", "target"}) > 1:
        raise ValueError("expected sources with at most one skeleton track")
    content = {}
    files = {}
    counts = set()
    for kind in sorted(present):
        path = file(root, ref[kind])
        files[kind] = sha256(path)
        if previous is not None and files[kind] != previous["sha256"][kind]:
            raise ValueError(f"revision source hash mismatch: {kind}")
        if kind == "camera":
            data = read_json(path, finite_floats=True)
            counts.add(_cameras(data, fps))
        else:
            data = _archive(path)
            counts.add(_arrays(data, kind, fps))
        if sha256(path) != files[kind]:
            raise ValueError("source changed during read")
        content[kind] = data
    if len(counts) != 1:
        raise ValueError("sources differ in duration")
    return Snapshot(content, engine, identity([engine, files]), counts.pop(), previous)


def _attachments(kind, arrays):
    """Auxiliary paired channels travel with the joint they describe."""
    if kind == "motion":
        for key, joint in (("support", "Foot"), ("height", "Foot"), ("fist", "Hand"), ("support_error_m", "Foot")):
            if key not in arrays:
                continue
            values = arrays[key]
            if values.dtype.kind not in "fibu" or values.shape[:2] != (len(arrays["points"]), 2):
                raise ValueError(f"invalid side channels: {key}")
            if key == "support" and (values.dtype.kind not in "iu" or np.any(values < 0)):
                raise ValueError("invalid support identifiers")
            yield key, [joint + ".R", joint + ".L"]
    if kind == "target" and "src" in arrays:
        names = arrays["snames"]
        if (
            names.ndim != 1
            or names.dtype.kind != "U"
            or len(set(names.tolist())) != len(names)
            or arrays["src"].shape != (len(arrays["mat"]), len(names), 3)
            or arrays["src"].dtype.kind != "f"
        ):
            raise ValueError("invalid target source joints")
        yield "src", names.tolist()


def compatible(base, branch):
    if branch.frames != base.frames or set(branch.content) != set(base.content):
        raise ValueError("source sets or durations differ")
    for kind, original in base.content.items():
        other = branch.content[kind]
        if kind == "camera":
            if canonical({k: v for k, v in original.items() if k != "frames"}) != canonical(
                {k: v for k, v in other.items() if k != "frames"}
            ):
                raise ValueError("camera metadata differs")
            continue
        if set(original) != set(other):
            raise ValueError("array sets differ")
        changing = {*DYNAMIC[kind], *dict(_attachments(kind, original))}
        for name, value in original.items():
            new = other[name]
            if new.shape != value.shape or new.dtype != value.dtype:
                raise ValueError(f"layout differs: {kind}.{name}")
            if name not in changing and value.tobytes() != new.tobytes():
                raise ValueError(f"immutable field differs: {kind}.{name}")


def partition(snapshot, spec):
    """Non-overlapping atomic parts. Unassigned channels stay together."""
    if not isinstance(spec, dict):
        raise ValueError("invalid parts")
    content = snapshot.content
    rig = next((k for k in content if k in ("poses", "motion", "target")), None)
    n = content[rig][DYNAMIC[rig][0]].shape[1] if rig else 0
    lookup = {name: i for i, name in enumerate(content[rig].get("names", []))} if rig else {}
    ids = content.get("cloth", {}).get("ids", [])
    vertex = {v: i for i, v in enumerate(ids)}
    free = {"bones": set(range(n)), "vertices": set(range(len(ids)))}
    result = {}
    for group, selections in sorted(spec.items()):
        if not group or group in {"camera", "remaining"}:
            raise ValueError("reserved or empty part name")
        objects = object_only(selections, free)
        part = {}
        for key, channels in objects.items():
            if not isinstance(channels, list) or not channels:
                raise ValueError("empty part selection")
            indices = []
            for c in channels:
                if key == "vertices":
                    index = vertex.get(c) if type(c) is int else None
                else:
                    index = lookup.get(c) if isinstance(c, str) else c
                if type(index) is not int or index not in free[key]:
                    raise ValueError("overlapping or unknown part member")
                free[key].remove(index)
                indices.append(index)
            part["cloth" if key == "vertices" else rig] = sorted(indices)
        if not part:
            raise ValueError("empty part")
        result[group] = part
    if any(free.values()):
        result["remaining"] = {rig if k == "bones" else "cloth": sorted(v) for k, v in free.items() if v}
    if rig:
        owner = {index: group for group, entry in result.items() for index in entry.get(rig, [])}
        for label, names in _attachments(rig, content[rig]):
            for col, name in enumerate(names):
                group = owner.get(lookup.get(name), "remaining")
                result.setdefault(group, {}).setdefault(f"{rig}/{label}", []).append(col)
    if "camera" in content:
        result["camera"] = {"camera": []}
    return result


def cell(snapshot, part, frame):
    h = hashlib.sha256()
    for channel, indices in sorted(part.items()):
        kind, _, aux = channel.partition("/")
        data = snapshot.content[kind]
        if kind == "camera":
            h.update(canonical(data["frames"][frame]))
        else:
            for field in (aux,) if aux else DYNAMIC[kind]:
                value = data[field][frame, indices]
                h.update(canonical([kind, field, value.dtype.str, value.shape]))
                h.update(value.tobytes())
    return h.hexdigest()


def copy_cell(dest, source, part, frame):
    for channel, indices in part.items():
        kind, _, aux = channel.partition("/")
        data = source.content[kind]
        if kind == "camera":
            dest[kind]["frames"][frame] = data["frames"][frame]
        else:
            for name in (aux,) if aux else DYNAMIC[kind]:
                dest[kind][name][frame, indices] = data[name][frame, indices]
