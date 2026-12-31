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

    materials = [
        m["name"] for m in (gltf.get("materials") or []) if isinstance(m, Mapping) and m.get("name")
    ]
    meshes = [
        m["name"] for m in (gltf.get("meshes") or []) if isinstance(m, Mapping) and m.get("name")
    ]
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
        magic, _version, _length, chunk_len, chunk_type = struct.unpack("<IIIII", header)
        if magic != _GLB_MAGIC or chunk_type != _GLB_JSON_CHUNK:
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
            head, _, tail = stripped.partition(" ")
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
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                arr = archive[key]
                arrays[key] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                if arr.ndim == 1 and arr.size <= 512 and arr.dtype.kind in ("U", "S"):
                    items = [
                        v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
                        for v in arr.tolist()
                    ]
                    low = key.lower()
                    if "bone" in low or "joint" in low or low == "names":
                        bones.extend(items)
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
        return {"kind": "json", "top_type": type(data).__name__, "length": len(data) if isinstance(data, list) else 0}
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
            if child.is_file() and child not in candidates and child.suffix.lower() in (
                ".glb", ".gltf", ".obj", ".json", ".npz", ".wav", ".png", ".jpg",
            ):
                candidates.append(child)
        sub_reports = []
        for child in candidates:
            try:
                sub_reports.append({"file": child.relative_to(path).as_posix(), **inspect_single_path(child)})
            except (CatalogError, OSError, ValueError, struct.error, wave.Error, zipfile.BadZipFile):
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
        report = inspect_single_path(Path(raw))
        sources.append(report)
        absorb(report)

    vocabulary: dict[str, Any] = {k: _dedup(v) for k, v in agg.items() if v}
    if media:
        vocabulary["media"] = media
    return {"sources": sources, "vocabulary": vocabulary}


def _resolve_ref(node: Mapping[str, Any], root_schema: Mapping[str, Any]) -> Mapping[str, Any]:
    ref = node.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return node
    current: Any = root_schema
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return node
    if isinstance(current, Mapping):
        merged = dict(current)
        for k, v in node.items():
            if k != "$ref":
                merged[k] = v
        return merged
    return node


_VOCAB_FIELD_MAP: dict[str, tuple[str, bool]] = {
    "bone": ("bones", True),
    "joint": ("bones", True),
    "root_bone": ("bones", True),
    "bones": ("bones", False),
    "joints": ("bones", False),
    "material": ("materials", True),
    "mat": ("materials", True),
    "materials": ("materials", False),
    "part": ("parts", True),
    "mesh_part": ("parts", True),
    "view": ("views", True),
    "views": ("views", False),
}


def _contextual_vocab_value(field_name: str, vocab: Mapping[str, Any]) -> Any | None:
    if not field_name:
        return None
    low = field_name.lower()
    if low in _VOCAB_FIELD_MAP:
        key, single = _VOCAB_FIELD_MAP[low]
        items = vocab.get(key)
        if items:
            return items[0] if single else items[:4]
    media_list = vocab.get("media") or ()
    for item in media_list:
        if low in ("width", "height") and low in item:
            return item[low]
        if low in ("duration", "duration_s") and "duration_s" in item:
            return item["duration_s"]
    return None


def _merge_all_of(node: Mapping[str, Any], root_schema: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(node.get("allOf"), list):
        return node
    merged_props: dict[str, Any] = dict(node.get("properties") or {})
    merged_req: list[str] = list(node.get("required") or [])
    for sub in node["allOf"]:
        if not isinstance(sub, Mapping):
            continue
        resolved = _resolve_ref(sub, root_schema)
        if isinstance(resolved.get("properties"), Mapping):
            merged_props.update(resolved["properties"])
        for req in resolved.get("required") or ():
            if req not in merged_req:
                merged_req.append(req)
    out = {k: v for k, v in node.items() if k != "allOf"}
    if merged_props:
        out["type"] = "object"
        out["properties"] = merged_props
    if merged_req:
        out["required"] = merged_req
    return out


def _normalize_schema_node(node: Mapping[str, Any], root_schema: Mapping[str, Any]) -> Mapping[str, Any]:
    node = _merge_all_of(node, root_schema)
    for combo_key in ("oneOf", "anyOf"):
        choices = node.get(combo_key)
        if isinstance(choices, list) and choices:
            non_null = [
                _resolve_ref(b, root_schema)
                for b in choices
                if isinstance(b, Mapping) and b.get("type") != "null"
            ]
            chosen = non_null[0] if non_null else _resolve_ref(choices[0], root_schema)
            out = {k: v for k, v in node.items() if k != combo_key}
            if isinstance(chosen, Mapping):
                out.update(chosen)
            return out
    return node


def _effective_schema_type(node: Mapping[str, Any]) -> str | None:
    raw = node.get("type")
    if isinstance(raw, list) and raw:
        return next((str(t) for t in raw if t != "null"), str(raw[0]))
    if isinstance(raw, str):
        return raw
    if "properties" in node:
        return "object"
    if "items" in node:
        return "array"
    return None


def _record_guide_entry(
    guide: list[dict[str, Any]],
    node: Mapping[str, Any],
    pointer: str,
    required_flag: bool,
    eff_type: str | None,
) -> None:
    if not pointer or len(guide) >= 80:
        return
    entry: dict[str, Any] = {"pointer": pointer, "required": required_flag}
    if eff_type:
        entry["type"] = eff_type
    if "const" in node:
        entry["const"] = node["const"]
    if "enum" in node:
        entry["enum"] = list(node["enum"])[:20]
    for bound in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "default"):
        if bound in node:
            entry[bound] = node[bound]
    desc = node.get("description") or node.get("title")
    if isinstance(desc, str) and desc.strip():
        entry["description"] = desc.strip()[:160]
    guide.append(entry)


def _synthesize_scalar(node: Mapping[str, Any], eff_type: str | None, field_leaf: str) -> Any:
    if eff_type == "integer":
        low = node.get("minimum", 1 if node.get("exclusiveMinimum") == 0 else 0)
        return int(low) if isinstance(low, (int, float)) else 0
    if eff_type == "number":
        if isinstance(node.get("minimum"), (int, float)):
            return float(node["minimum"])
        if isinstance(node.get("exclusiveMinimum"), (int, float)):
            return round(float(node["exclusiveMinimum"]) + 1.0, 3)
        return 1.0
    if eff_type == "boolean":
        return False
    if eff_type == "string":
        return f"<{field_leaf.upper() or 'VALUE'}>"
    return {}


def _select_object_keys(props: Any, req_list: list[str], depth: int) -> list[str]:
    keys = list(req_list)
    if not isinstance(props, Mapping):
        return keys
    if not keys:
        return list(props.keys())[:6]
    if depth == 0:
        for k in ("schema_version", "schema", "format"):
            if k in props and k not in keys:
                keys.insert(0, k)
    return keys


def synthesize_from_schema(
    schema: Mapping[str, Any],
    vocabulary: Mapping[str, Any] | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Synthesize a minimal valid JSON skeleton and flat parameter constraint guide from JSON Schema."""
    vocab = vocabulary or {}
    guide: list[dict[str, Any]] = []

    def build(node: Mapping[str, Any], pointer: str, required_flag: bool, depth: int, seen_refs: frozenset[str]) -> Any:
        if depth > 7:
            return {}
        ref = node.get("$ref")
        if isinstance(ref, str):
            if ref in seen_refs:
                return {}
            seen_refs = seen_refs | {ref}
            node = _resolve_ref(node, schema)

        node = _normalize_schema_node(node, schema)
        eff_type = _effective_schema_type(node)
        _record_guide_entry(guide, node, pointer, required_flag, eff_type)

        if "const" in node:
            return node["const"]
        field_leaf = pointer.rsplit("/", 1)[-1] if pointer else ""
        ctx_val = _contextual_vocab_value(field_leaf, vocab)
        if "default" in node and ctx_val is None:
            return node["default"]
        enums = node.get("enum")
        if isinstance(enums, list) and enums:
            return ctx_val if ctx_val in enums else enums[0]
        if ctx_val is not None:
            return ctx_val

        if eff_type == "object":
            props = node.get("properties") or {}
            req_list = list(node.get("required") or [])
            out_obj: dict[str, Any] = {}
            for k in _select_object_keys(props, req_list, depth):
                sub = props.get(k, {}) if isinstance(props, Mapping) else {}
                out_obj[k] = build(sub if isinstance(sub, Mapping) else {}, f"{pointer}/{k}", k in req_list, depth + 1, seen_refs)
            return out_obj

        if eff_type == "array":
            items_schema = node.get("items")
            count = max(1 if depth <= 1 else 0, min(int(node.get("minItems", 0)), 2))
            if isinstance(items_schema, Mapping) and count > 0:
                return [build(items_schema, f"{pointer}/0", False, depth + 1, seen_refs) for _ in range(count)]
            return []

        return _synthesize_scalar(node, eff_type, field_leaf)

    return build(schema, "", True, 0, frozenset()), guide


def _fill_cli_argv(item: Mapping[str, Any], for_paths: Sequence[str | Path]) -> list[str]:
    raw_argv = (item.get("entrypoint") or {}).get("argv") or []
    argv: list[str] = [str(tok) for tok in raw_argv]
    args_meta = (item.get("parameters") or {}).get("arguments") or []
    remaining_inputs = [str(Path(p)) for p in for_paths]

    for arg in args_meta:
        options = arg.get("options") or []
        name = str(arg.get("name") or "VALUE")
        required = bool(arg.get("required"))
        if not options:
            if remaining_inputs:
                argv.append(remaining_inputs.pop(0))
            elif required:
                argv.append(f"<{name.upper()}>")
        elif required:
            flag = options[0]
            choices = arg.get("choices")
            val = str(choices[0]) if isinstance(choices, list) and choices else f"<{name.upper()}>"
            argv.extend([flag, val])
    return argv


def _related_input_formats(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    doc = formats.load()
    source_hint = item["id"].split(".", 1)[0]
    related: list[dict[str, Any]] = []
    for row in doc.get("formats", ()):
        if row.get("role") not in ("input", "data") or not row.get("schemas"):
            continue
        readers = " ".join(row.get("readers") or ())
        if (
            (source_hint == "mv" and "src/mv_pipeline/" in readers and item["id"].split(".")[1] in readers)
            or (source_hint in ("model3d", "daedalus", "aether", "terpsichore") and f"tools/{source_hint}/" in readers)
        ):
            related.append(row)
    return related[:3]


def _try_model3d_op_template(op_name: str, vocab: Mapping[str, Any]) -> dict[str, Any] | None:
    clean = op_name.removeprefix("model3d.op.").removeprefix("model3d.")
    try:
        from model3d.ops import load_all
    except ImportError:
        return None
    ops_map = load_all()
    if clean not in ops_map:
        return None
    spec = ops_map[clean]
    cap_meta = getattr(spec, "capability", None) or {}
    op_schema = (cap_meta.get("parameters") or {}).get("schema") if isinstance(cap_meta, Mapping) else None
    params_skeleton, param_guide = (
        synthesize_from_schema(op_schema, vocab) if isinstance(op_schema, Mapping) and op_schema else ({}, [])
    )
    in_names = list(getattr(spec, "inputs", ()) or ("source",))
    recipe_skeleton = {
        "schema_version": "model3d-recipe/0.1",
        "name": f"template-{clean.replace('.', '-')}",
        "inputs": {name: {"path": f"<{name.upper()}_PATH>", "kind": "mesh"} for name in in_names},
        "steps": [
            {
                "id": "step_1",
                "op": clean,
                "inputs": in_names,
                "params": params_skeleton,
            }
        ],
    }
    return {
        "schema_version": TEMPLATE_SCHEMA,
        "target": clean,
        "target_kind": "model3d-operation",
        "summary": getattr(spec, "summary", clean),
        "declared_inputs": list(getattr(spec, "inputs", ())),
        "declared_outputs": list(getattr(spec, "outputs", ())),
        "argv_template": ["model3d", "run", "<RECIPE.json>"],
        "json_template": recipe_skeleton,
        "parameter_guide": param_guide,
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

    by_id = {
        item["id"]: item
        for key in ("capabilities", "workflows")
        for item in catalog.get(key, ())
    }
    fmt_doc = formats.load()
    known_formats = {row["name"]: row for row in fmt_doc.get("formats", ())}

    result: dict[str, Any] | None = None

    if target_id in by_id:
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
                    **({"type": a["type"]} if a.get("type") else {}),
                    **({"default": a["default"]} if a.get("default") is not None else {}),
                    **({"choices": a["choices"]} if a.get("choices") else {}),
                    **({"help": a["help"]} if a.get("help") else {}),
                }
                for a in args_meta
            ]
            input_templates: dict[str, Any] = {}
            for fmt_row in _related_input_formats(item):
                try:
                    fmt_schema = formats.schema(fmt_row["name"])
                    skel, _ = synthesize_from_schema(fmt_schema, vocab)
                    input_templates[f"{fmt_row['name']}/{fmt_row['current']}"] = skel
                except CatalogError:
                    continue
            result = {
                "schema_version": TEMPLATE_SCHEMA,
                "target": target_id,
                "target_kind": item["kind"],
                "maturity": item["maturity"],
                "summary": item["summary"],
                "docs": (item.get("entrypoint") or {}).get("docs"),
                "argv_template": _fill_cli_argv(item, for_paths),
                "cli_arguments": cli_guide,
                **({"input_json_templates": input_templates} if input_templates else {}),
            }
            if input_templates:
                result["json_template"] = next(iter(input_templates.values()))

    elif target_id.partition("/")[0] in known_formats:
        fmt_info = formats.show(target_id)
        fmt_schema = formats.schema(target_id)
        skeleton, guide = synthesize_from_schema(fmt_schema, vocab)
        result = {
            "schema_version": TEMPLATE_SCHEMA,
            "target": target_id,
            "target_kind": "format",
            "format_version": f"{fmt_info['name']}/{target_id.partition('/')[2] or fmt_info['current']}",
            "role": fmt_info["role"],
            "summary": fmt_info["summary"],
            "json_template": skeleton,
            "parameter_guide": guide,
        }

    else:
        op_result = _try_model3d_op_template(target_id, vocab)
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
    if inspected["sources"]:
        result["inspected_inputs"] = [
            {"path": s.get("path"), "kind": s.get("kind")} for s in inspected["sources"]
        ]

    if out_path is not None:
        payload_to_write = result.get("json_template", result)
        dest = Path(out_path)
        atomic_write_json(dest, payload_to_write)
        result["written_to"] = str(dest.resolve())

    return result
