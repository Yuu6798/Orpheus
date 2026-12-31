"""Dynamic minimal recipe & CLI skeleton generator (`orpheus template`).

Eliminates multi-turn source/schema exploration by combining:
1. Read-only introspection of concrete input assets (`.glb`, `.gltf`, `.obj`, `.npz`,
   `.json`, `.wav`, images, or project/take directories) to extract real identifiers
   (bone names, material names, mesh parts, semantic regions, views, poses, media bounds).
2. Schema-driven synthesis of minimal valid JSON templates and ready-to-run CLI commands
   for capabilities, workflows, `model3d` operations, and registered JSON formats.
"""

from __future__ import annotations

import json
import struct
import wave
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import formats
from .agent_mode import suggest_ids
from .capability_catalog import CatalogError
from .foundation import atomic_write_json
from .template_schema import synthesize_from_schema

TEMPLATE_SCHEMA = "orpheus-template/0.1"
_GLB_MAGIC = 0x46546C67  # b"glTF"
_GLB_JSON_CHUNK = 0x4E4F534A  # b"JSON"
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


def _dedup(items: Sequence[str], *, limit: int = 120) -> list[str]:
    seen: dict[str, None] = {}
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen[text] = None
            if len(seen) >= limit:
                break
    return list(seen)


def _inspect_gltf_dict(gltf: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(gltf, Mapping):
        raise ValueError("glTF のルートは JSON オブジェクトです")
    nodes = gltf.get("nodes") or []
    skins = gltf.get("skins") or []
    joint_indices = [idx for skin in skins if isinstance(skin, Mapping) for idx in (skin.get("joints") or [])]
    if joint_indices:
        bones = [
            nodes[i]["name"]
            for i in joint_indices
            if isinstance(i, int) and 0 <= i < len(nodes) and isinstance(nodes[i], Mapping) and nodes[i].get("name")
        ]
    else:
        bones = [n["name"] for n in nodes if isinstance(n, Mapping) and n.get("name")]

    materials = [m["name"] for m in (gltf.get("materials") or []) if isinstance(m, Mapping) and m.get("name")]
    meshes = [m["name"] for m in (gltf.get("meshes") or []) if isinstance(m, Mapping) and m.get("name")]
    morphs: list[str] = []
    for mesh in gltf.get("meshes") or ():
        if not isinstance(mesh, Mapping):
            continue
        extras = mesh.get("extras")
        if isinstance(extras, Mapping) and isinstance(extras.get("targetNames"), list):
            morphs.extend(str(n) for n in extras["targetNames"])
        for prim in mesh.get("primitives") or ():
            if isinstance(prim, Mapping) and isinstance(prim.get("extras"), Mapping):
                tn = prim["extras"].get("targetNames")
                if isinstance(tn, list):
                    morphs.extend(str(n) for n in tn)

    extensions = gltf.get("extensions") or {}
    if isinstance(extensions, Mapping):
        vrm0 = extensions.get("VRM")
        if isinstance(vrm0, Mapping):
            groups = (vrm0.get("blendShapeMaster") or {}).get("blendShapeGroups") or []
            morphs.extend(g["name"] for g in groups if isinstance(g, Mapping) and g.get("name"))
        vrm1 = extensions.get("VRMC_vrm")
        if isinstance(vrm1, Mapping):
            preset = (vrm1.get("expressions") or {}).get("preset") or {}
            if isinstance(preset, Mapping):
                morphs.extend(preset.keys())

    animations = [
        a.get("name") or f"animation_{i}"
        for i, a in enumerate(gltf.get("animations") or ())
        if isinstance(a, Mapping)
    ]
    return {
        "bones": _dedup(bones),
        "materials": _dedup(materials),
        "parts": _dedup(meshes),
        "expressions": _dedup(morphs),
        "animations": _dedup(animations),
        "counts": {
            "nodes": len(nodes),
            "bones": len(_dedup(bones, limit=10000)),
            "materials": len(materials),
            "meshes": len(meshes),
        },
    }


def _inspect_glb(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        header = handle.read(20)
        if len(header) < 20:
            raise CatalogError("INVALID_INPUT", f"GLB ヘッダーが短すぎます: {path}")
        magic, version, length, chunk_len, chunk_type = struct.unpack("<IIIII", header)
        if (
            magic != _GLB_MAGIC
            or version != 2
            or chunk_type != _GLB_JSON_CHUNK
            or length != path.stat().st_size
            or chunk_len > length - 20
        ):
            raise CatalogError("INVALID_INPUT", f"有効な GLB JSON チャンクが見つかりません: {path}")
        raw_json = handle.read(chunk_len)
    gltf = json.loads(raw_json.decode("utf-8"))
    return {"kind": "glb", **_inspect_gltf_dict(gltf)}


def _inspect_obj(path: Path) -> dict[str, Any]:
    parts: list[str] = []
    materials: list[str] = []
    v_count = 0
    f_count = 0
    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split(maxsplit=1)
            head, tail = fields[0], fields[1] if len(fields) == 2 else ""
            if head == "v":
                coords = tail.split()
                if len(coords) >= 3:
                    v_count += 1
                    for axis in range(3):
                        val = float(coords[axis])
                        if val < mins[axis]:
                            mins[axis] = val
                        if val > maxs[axis]:
                            maxs[axis] = val
            elif head == "f":
                f_count += 1
            elif head in ("g", "o") and tail.strip():
                parts.extend(tail.split())
            elif head == "usemtl" and tail.strip():
                materials.append(tail.strip())
    info: dict[str, Any] = {
        "kind": "obj",
        "parts": _dedup(parts),
        "materials": _dedup(materials),
        "counts": {"vertices": v_count, "faces": f_count},
    }
    if v_count > 0:
        info["bounds"] = {
            "min": [round(v, 5) for v in mins],
            "max": [round(v, 5) for v in maxs],
        }
    return info


def _inspect_npz(path: Path) -> dict[str, Any]:
    arrays: dict[str, Any] = {}
    bones: list[str] = []
    materials: list[str] = []
    parts: list[str] = []
    expressions: list[str] = []
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                if not any(
                    term in key.lower()
                    for term in ("bone", "joint", "name", "part", "mesh", "mat", "expression", "morph")
                ):
                    arrays[key] = {}
                    continue
                arr = archive[key]
                arrays[key] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                if arr.ndim == 1 and arr.size <= 512 and arr.dtype.kind in ("U", "S"):
                    items = [v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v) for v in arr.tolist()]
                    low = key.lower()
                    if "bone" in low or "joint" in low or low == "names":
                        bones.extend(items)
                    elif "expression" in low or "morph" in low:
                        expressions.extend(items)
                    elif "mat" in low:
                        materials.extend(items)
                    elif "part" in low or "mesh" in low:
                        parts.extend(items)
    except ImportError:
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.endswith(".npy"):
                    arrays[name[:-4]] = {}
    return {
        "kind": "npz",
        "arrays": arrays,
        "expressions": _dedup(expressions),
        "bones": _dedup(bones),
        "materials": _dedup(materials),
        "parts": _dedup(parts),
    }


def _extract_names(val: Any) -> list[str]:
    if isinstance(val, Mapping):
        return [str(k) for k in val]
    if isinstance(val, list):
        out: list[str] = []
        for item in val:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, Mapping):
                for key in ("name", "id", "label", "role"):
                    if isinstance(item.get(key), str):
                        out.append(item[key])
                        break
        return out
    return []


def _inspect_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, Mapping):
        return {
            "kind": "json",
            "top_type": type(data).__name__,
            "length": len(data) if isinstance(data, list) else 0,
        }
    detected_format = next(
        (str(data[k]) for k in ("schema_version", "schema", "format") if isinstance(data.get(k), str)),
        None,
    )
    bones: list[str] = []
    for key in ("bones", "joints", "names"):
        bones.extend(_extract_names(data.get(key)))
    if isinstance(data.get("rig"), Mapping):
        bones.extend(_extract_names(data["rig"].get("bones")))

    materials: list[str] = _extract_names(data.get("materials"))
    if isinstance(data.get("paint"), Mapping):
        materials.extend(_extract_names(data["paint"].get("materials")))

    parts: list[str] = []
    for key in ("parts", "blocks", "meshes"):
        parts.extend(_extract_names(data.get(key)))
    regions = _extract_names(data.get("regions"))
    views = _extract_names(data.get("views"))
    poses = [
        *_extract_names(data.get("marks")),
        *_extract_names(data.get("motions")),
        *_extract_names(data.get("events")),
    ]
    expressions = _extract_names(data.get("expressions") or data.get("morphs"))
    lines = _extract_names(data.get("lines") or data.get("cues"))
    cuts = _extract_names(data.get("cuts") or data.get("shots"))
    return {
        "kind": "json",
        "detected_format": detected_format,
        "top_keys": list(data.keys())[:30],
        "bones": _dedup(bones),
        "materials": _dedup(materials),
        "parts": _dedup(parts),
        "regions": _dedup(regions),
        "expressions": _dedup(expressions),
        "views": _dedup(views),
        "poses": _dedup(poses),
        "lines": _dedup(lines),
        "cuts": _dedup(cuts),
    }


def _inspect_wav(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        frames = wf.getnframes()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
    return {
        "kind": "wav",
        "media": {
            "sample_rate": rate,
            "channels": channels,
            "sample_width_bytes": sampwidth,
            "frames": frames,
            "duration_s": round(frames / rate, 4) if rate > 0 else 0.0,
        },
    }


def _inspect_image(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            width, height = im.size
            has_alpha = "A" in im.getbands() or "transparency" in im.info
            return {
                "kind": "image",
                "media": {"width": width, "height": height, "mode": im.mode, "has_alpha": has_alpha},
            }
    except ImportError:
        with path.open("rb") as handle:
            head = handle.read(24)
        if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            return {"kind": "image", "media": {"width": w, "height": h}}
        return {"kind": "image"}


def inspect_single_path(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise CatalogError("FILE_NOT_FOUND", f"--for で指定されたパスが見つかりません: {path}", path=str(path))
    if path.is_dir():
        priority_names = (
            "spec.json",
            "skeleton.json",
            "look.json",
            "playback.json",
            "recipe.json",
            "model.glb",
            "bind.npz",
            "model.npz",
            "poses.npz",
        )
        candidates: list[Path] = [path / name for name in priority_names if (path / name).is_file()]
        if (path / "source" / "spec.json").is_file():
            candidates.append(path / "source" / "spec.json")
        for child in sorted(path.iterdir()):
            if len(candidates) >= 14:
                break
            if (
                child.is_file()
                and child not in candidates
                and child.suffix.lower()
                in (
                    ".glb",
                    ".gltf",
                    ".obj",
                    ".json",
                    ".npz",
                    ".wav",
                    *_IMAGE_SUFFIXES,
                )
            ):
                candidates.append(child)
        sub_reports = []
        for child in candidates:
            try:
                sub_reports.append({"file": child.relative_to(path).as_posix(), **inspect_single_path(child)})
            except (CatalogError, OSError, ValueError, EOFError, struct.error, wave.Error, zipfile.BadZipFile):
                continue
        return {"kind": "directory", "path": str(path), "inspected_files": sub_reports}

    suffix = path.suffix.lower()
    if suffix == ".glb":
        return {"path": str(path), **_inspect_glb(path)}
    if suffix == ".gltf":
        gltf = json.loads(path.read_text(encoding="utf-8"))
        return {"path": str(path), "kind": "gltf", **_inspect_gltf_dict(gltf)}
    if suffix == ".obj":
        return {"path": str(path), **_inspect_obj(path)}
    if suffix == ".npz":
        return {"path": str(path), **_inspect_npz(path)}
    if suffix == ".json":
        return {"path": str(path), **_inspect_json(path)}
    if suffix == ".wav":
        return {"path": str(path), **_inspect_wav(path)}
    if suffix in _IMAGE_SUFFIXES:
        return {"path": str(path), **_inspect_image(path)}
    return {"path": str(path), "kind": suffix.lstrip(".") or "file", "size_bytes": path.stat().st_size}


def inspect_inputs(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Inspect multiple input files/folders and aggregate domain vocabulary for recipe generation."""
    sources: list[dict[str, Any]] = []
    agg: dict[str, list[str]] = {
        "bones": [],
        "materials": [],
        "parts": [],
        "regions": [],
        "views": [],
        "poses": [],
        "expressions": [],
        "animations": [],
        "lines": [],
        "cuts": [],
    }
    media: list[dict[str, Any]] = []

    def absorb(report: Mapping[str, Any]) -> None:
        for key in agg:
            vals = report.get(key)
            if isinstance(vals, list):
                agg[key].extend(str(v) for v in vals)
        if isinstance(report.get("media"), Mapping):
            media.append({"path": report.get("path") or report.get("file"), **report["media"]})
        for child in report.get("inspected_files") or ():
            if isinstance(child, Mapping):
                absorb(child)

    for raw in paths:
        try:
            report = inspect_single_path(Path(raw))
        except CatalogError:
            raise
        except (OSError, ValueError, EOFError, struct.error, wave.Error, zipfile.BadZipFile) as error:
            raise CatalogError(
                "INVALID_INPUT", f"--for の入力を読めません: {raw} ({error})", path=str(raw)
            ) from error
        sources.append(report)
        absorb(report)

    vocabulary: dict[str, Any] = {k: _dedup(v) for k, v in agg.items() if v}
    if media:
        vocabulary["media"] = media
    return {"sources": sources, "vocabulary": vocabulary}


# Bind only declared input roles. A GLB used as a vocabulary source must never
# become the output directory or a Daedalus JSON spec.
_INPUT_FORMATS = {
    "mv.fx.clips": "fx-clips",
    "mv.fx.masks": "fx-masks",
    "mv.fx.mix": "fx-mix",
    "mv.fx.points": "fx-points",
    "mv.fx.render": "fx-shot",
    "mv.fx.stills": "fx-shot",
    "mv.fx.timeline.camera3d": "fx-timeline",
    "mv.fx.timeline.plan": "fx-timeline",
    "mv.fx.timeline.render": "fx-timeline",
    "mv.overlay": "fx-overlay-layers",
    "mv.dance.plan": "dance-shot",
    "mv.dance.render": "dance-shot",
    "mv.dance.stills": "dance-shot",
    "mv.dance.passes": "dance-passes",
    "mv.dance.finish": "dance-finish",
    "mv.workflow.check": "orpheus-workflow",
    "mv.workflow.omit": "orpheus-workflow",
    "mv.workflow.restore": "orpheus-workflow",
    "model3d.plan": "model3d-recipe",
    "model3d.run": "model3d-recipe",
}
_FORMAT_COMMANDS = {
    "fx-shot": ["mv", "fx", "render", "<SPEC>"],
    "fx-overlay-layers": ["mv", "overlay", "--base", "<BASE>", "--layers", "<LAYERS>"],
    "fx-timeline": ["mv", "fx", "timeline", "render", "<TIMELINE>"],
    "dance-shot": ["mv", "dance", "render", "<SPEC>"],
    "model3d-recipe": ["model3d", "run", "<RECIPE.json>"],
}
# The flat catalog marks each member of a required exclusive group optional.
# Pick one local form for the example, leaving the other choices in the guide.
_EXAMPLE_ALTERNATIVES = {
    "mv.archive.check-drive": "evidence",
    "mv.archive.release": "evidence",
    "mv.archive.send": "evidence",
    "mv.handoff.register": "assets_json",
    "mv.story.diff": "revision",
    "mv.story.merge": "branch",
    "tool.preview": "out",
}
_IMAGE_INPUTS = {"image", "sheet", "render", "texture", "front", "side", "back", "mask", "illustration"}
_INPUT_EXTENSIONS = {
    "spec": {".json"},
    "recipe": {".json"},
    "plan": {".json"},
    "timeline": {".json"},
    "layers": {".json"},
    "mesh": {".json", ".obj", ".npz"},
    "rig": {".json"},
    "profile": {".json"},
    "audio": {".wav"},
    "verify": {".zip"},
    "glb": {".glb"},
    "blend": {".blend"},
    "vrm": {".vrm"},
    "model": {".glb", ".gltf", ".obj", ".npz", ".blend", ".vrm"},
}


def _take_input(name: str, remaining: list[Path]) -> str | None:
    allowed = _IMAGE_SUFFIXES if name in _IMAGE_INPUTS else _INPUT_EXTENSIONS.get(name, ())
    for i, path in enumerate(remaining):
        if name == "spec" and path.is_dir() and (path / "spec.json").is_file():
            return str(remaining.pop(i) / "spec.json")
        if path.is_file() and (name == "file" or path.suffix.lower() in allowed):
            return str(remaining.pop(i))
    return None


def _fill_cli_argv(
    item: Mapping[str, Any], for_paths: Sequence[str | Path], *, writing_json: bool = False
) -> list[str]:
    argv = list((item.get("entrypoint") or {}).get("argv") or [])
    remaining = [Path(p) for p in for_paths]
    command = str(item.get("id"))
    alternative = _EXAMPLE_ALTERNATIVES.get(command)
    if command == "mv.cue-movie":
        alternative = "audio" if any(p.suffix.lower() == ".wav" and p.is_file() for p in remaining) else "silent"
    if command == "tool.preview" and any(p.suffix.lower() == ".zip" and p.is_file() for p in remaining):
        alternative = "verify"

    def bind(name: str) -> str | None:
        # Keep the generated JSON slot free for --out, even if --for supplied an existing spec.
        if writing_json and name in {"spec", "recipe", "plan", "timeline", "layers"}:
            return None
        return _take_input(name, remaining)

    if argv and argv[-1] == "RECIPE":
        argv[-1] = bind("recipe") or "<RECIPE.json>"
    if command == "mv.overlay":
        argv.extend(["--base", "<BASE>", "--layers", bind("layers") or "<LAYERS>"])
    for arg in (item.get("parameters") or {}).get("arguments") or []:
        options = arg.get("options") or []
        name = str(arg.get("name") or "VALUE")
        if not arg.get("required") and name != alternative:
            continue
        if options:
            argv.append(options[0])
        nargs = arg.get("nargs")
        if nargs == 0 or arg.get("action") in {"_StoreTrueAction", "_StoreFalseAction", "BooleanOptionalAction"}:
            continue
        count = nargs if isinstance(nargs, int) else 1
        labels = arg.get("metavar")
        choices = arg.get("choices")
        for index in range(count):
            label = name.upper() if count == 1 else f"{name.upper()}_{index + 1}"
            if isinstance(labels, (tuple, list)) and index < len(labels):
                label = labels[index]
            value = bind(name) if arg.get("type") == "Path" else None
            argv.append(value or (str(choices[0]) if choices else f"<{label}>"))
    return argv


def _output_name(operation: str, name: str) -> str:
    if name == "mesh" and operation.startswith("mesh."):
        return "mesh.json"
    if name in {
        "image",
        "overlay",
        "mask",
        "texture",
        "sheet",
        "prepared",
        "heads",
        "zoom",
        "bust",
        "compare",
        "preview",
        "atlas",
        "front",
        "view",
        "views",
        "top",
        "section",
    }:
        return f"{name}.png"
    if name in {"mesh", "geometry", "weights", "points", "normals", "keypoints", "shape", "deltas"}:
        return f"{name}.npz"
    if name in {"obj", "glb", "vrm", "blend"}:
        return f"model.{name}"
    if name == "video":
        return "video.mp4"
    return f"{name}.json"


def _try_model3d_op_template(
    op_name: str,
    vocab: Mapping[str, Any],
    for_paths: Sequence[str | Path],
) -> dict[str, Any] | None:
    clean = op_name.removeprefix("model3d.op.").removeprefix("model3d.")
    try:
        from model3d.ops import load_all
    except ImportError:
        return None
    spec = load_all().get(clean)
    if spec is None:
        return None
    op_schema = spec.capability.get("parameters", {}).get("schema")
    params, guide = synthesize_from_schema(op_schema, vocab) if op_schema else ({}, [])
    remaining = [Path(p).resolve() for p in for_paths]
    inputs = {name: {"path": _take_input(name, remaining) or f"<{name.upper()}_PATH>"} for name in spec.inputs}
    step = {
        "id": "step_1",
        "operation": clean,
        "inputs": {name: f"$inputs.{name}" for name in inputs},
        "parameters": params,
        "outputs": {name: _output_name(clean, name) for name in spec.outputs},
    }
    return {
        "schema_version": TEMPLATE_SCHEMA,
        "target": op_name,
        "target_kind": "model3d-operation",
        "summary": spec.summary,
        "declared_inputs": list(spec.inputs),
        "declared_outputs": list(spec.outputs),
        "argv_template": ["model3d", "run", "<RECIPE.json>"],
        "json_template": {
            "schema_version": "model3d-recipe/0.1",
            "name": f"template-{clean.replace('.', '-')}",
            "inputs": inputs,
            "steps": [step],
        },
        "parameter_guide": guide,
    }


def _format_example(info: Mapping[str, Any], vocab: Mapping[str, Any], paths: Sequence[str | Path], base: Path):
    sample, guide = synthesize_from_schema(info["schema"], vocab)
    if info["name"] == "model3d-recipe":
        meshes = [p for p in paths if Path(p).suffix.lower() in (".json", ".obj")]
        operation = _try_model3d_op_template("mesh.import", vocab, meshes)
        if operation:
            sample = operation["json_template"]
    elif info["name"] == "fx-shot":
        from jsonschema.validators import validator_for

        schema = info["schema"]
        validator = validator_for(schema)(schema)
        for media in vocab.get("media", ()):
            source = Path(media["path"]).resolve()
            if not source.is_relative_to(base):
                continue
            path = source.relative_to(base).as_posix()
            if "width" in media and sample.get("assets", {}).get("base") == "<BASE>":
                bound = {**sample, "assets": {**sample["assets"], "base": path}}
            elif "sample_rate" in media and "audio" not in sample:
                bound = {**sample, "audio": {"path": path}}
            else:
                continue
            if validator.is_valid(bound):
                sample = bound
    return sample, guide


def _input_example(
    item: Mapping[str, Any], vocab: Mapping[str, Any], paths: Sequence[str | Path], base: Path
) -> dict[str, Any]:
    if not (name := _INPUT_FORMATS.get(item["id"])):
        return {}
    try:
        info = formats.schema(name)
    except CatalogError as exc:
        if exc.code == "NO_FORMAT_SCHEMA":  # Optional packages in a minimal installation
            return {}
        raise
    sample, guide = _format_example(info, vocab, paths, base)
    return {
        "input_json_templates": {f"{name}/{info['version']}": sample},
        "json_template": sample,
        "parameter_guide": guide,
    }


def generate_template(
    catalog: Mapping[str, Any],
    target_id: str,
    *,
    for_paths: Sequence[str | Path] = (),
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a minimal recipe/command template enriched with dynamic vocabulary from ``for_paths``."""
    inspected = inspect_inputs(for_paths) if for_paths else {"sources": [], "vocabulary": {}}
    vocab = inspected["vocabulary"]
    base = Path(out_path).parent.resolve() if out_path is not None else Path.cwd()

    by_id = {item["id"]: item for key in ("capabilities", "workflows") for item in catalog.get(key, ())}
    fmt_doc = formats.load()
    known_formats = {row["name"]: row for row in [*fmt_doc["formats"], *fmt_doc["unversioned"]]}

    result: dict[str, Any] | None = None

    if target_id in by_id and by_id[target_id]["kind"] != "operation":
        item = by_id[target_id]
        if item["kind"] == "workflow":
            steps_out = []
            for step in item.get("steps", ()):
                cap = by_id.get(step["capability"])
                steps_out.append(
                    {
                        "capability": step["capability"],
                        "required": bool(step.get("required", True)),
                        "summary": cap["summary"] if cap else "",
                        "argv_template": _fill_cli_argv(cap, for_paths) if cap else [],
                    }
                )
            result = {
                "schema_version": TEMPLATE_SCHEMA,
                "target": target_id,
                "target_kind": "workflow",
                "maturity": item["maturity"],
                "summary": item["summary"],
                "docs": item.get("docs"),
                "starters": [s.get("commands", []) for s in item.get("starters", ())],
                "steps": steps_out,
            }
        else:
            args_meta = (item.get("parameters") or {}).get("arguments") or []
            cli_guide = [
                {
                    "name": a.get("name"),
                    "options": a.get("options") or [],
                    "required": bool(a.get("required")),
                    **({"nargs": a["nargs"]} if a.get("nargs") is not None else {}),
                    **({"metavar": a["metavar"]} if a.get("metavar") is not None else {}),
                    **({"type": a["type"]} if a.get("type") else {}),
                    **({"default": a["default"]} if a.get("default") is not None else {}),
                    **({"choices": a["choices"]} if a.get("choices") else {}),
                    **({"help": a["help"]} if a.get("help") else {}),
                }
                for a in args_meta
            ]
            example = _input_example(item, vocab, for_paths, base)
            result = {
                "schema_version": TEMPLATE_SCHEMA,
                "target": target_id,
                "target_kind": item["kind"],
                "maturity": item["maturity"],
                "summary": item["summary"],
                "docs": (item.get("entrypoint") or {}).get("docs"),
                "argv_template": _fill_cli_argv(item, for_paths, writing_json=out_path is not None and bool(example)),
                "cli_arguments": cli_guide,
                "parameter_guide": cli_guide,
                **example,
            }
    elif target_id.partition("/")[0] in known_formats:
        fmt_info = formats.show(target_id)
        fmt_schema = formats.schema(target_id)
        skeleton, guide = _format_example(fmt_schema, vocab, for_paths, base)
        result = {
            "schema_version": TEMPLATE_SCHEMA,
            "target": target_id,
            "target_kind": "format",
            "format_version": f"{fmt_info['name']}/{fmt_schema['version']}".rstrip("/"),
            "role": fmt_info["role"],
            "summary": fmt_info["summary"],
            "json_template": skeleton,
            "parameter_guide": guide,
        }
        if fmt_info["name"] in _FORMAT_COMMANDS:
            result["argv_template"] = list(_FORMAT_COMMANDS[fmt_info["name"]])

    else:
        op_result = _try_model3d_op_template(target_id, vocab, for_paths)
        if op_result is not None:
            result = op_result

    if result is None:
        pool = [*by_id.keys(), *known_formats.keys()]
        try:
            from model3d.ops import load_all

            pool.extend(load_all().keys())
        except ImportError:
            pass
        candidates = suggest_ids(target_id, pool)
        extra: dict[str, Any] = {"id": target_id}
        if candidates:
            extra["candidates"] = candidates
            extra["fix_hint"] = f"近い対象 ID / 形式名: {', '.join(candidates)}"
        raise CatalogError(
            "NOT_FOUND",
            f"テンプレート対象が見つかりません: {target_id}（能力 ID・workflow ID・JSON 形式名・model3d 操作名が指定できます）",
            **extra,
        )

    if vocab:
        result["vocabulary"] = vocab
    if (target_id.partition("/")[0] == "fx-shot" or _INPUT_FORMATS.get(target_id) == "fx-shot") and any(
        not Path(m["path"]).resolve().is_relative_to(base) for m in vocab.get("media", ())
    ):
        result["path_hint"] = (
            "素材は設定 JSON のフォルダー以下に置いてください。外部の素材からは寸法や秒数だけを反映します。"
        )
    if inspected["sources"]:
        result["inspected_inputs"] = [{"path": s.get("path"), "kind": s.get("kind")} for s in inspected["sources"]]

    if out_path is not None:
        payload_to_write = result.get("json_template", result)
        dest = Path(out_path)
        previous = dest.resolve()
        sources = [Path(src) for src in for_paths]
        for report in inspected["sources"]:
            sources.extend(Path(report["path"]) / child["file"] for child in report.get("inspected_files", ()))
        if any(previous == src.resolve() for src in sources):
            raise CatalogError("ARGUMENT_ERROR", "--out と --for に同じファイルは指定できません", path=str(dest))
        destination = atomic_write_json(dest, payload_to_write).resolve()
        if "json_template" in result and "argv_template" in result:
            result["argv_template"] = [
                str(destination) if arg in ("<RECIPE.json>", "<SPEC>", "<PLAN>", "<TIMELINE>", "<LAYERS>") else arg
                for arg in result["argv_template"]
            ]
        result["written_to"] = str(destination)

    return result
