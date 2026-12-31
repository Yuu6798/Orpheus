"""model3d の CLI。出力は JSON（mv と同じ）。失敗は Error: を stderr に出して終了コード 1。"""
import argparse
import difflib
import errno
import json
import os
import re
import stat
import sys
from pathlib import Path

from . import VERSION, contracts
from .io import ToolError, atomic_json, read_json, sha256

INPUT_KINDS = ("mesh", "image", "blend", "glb", "fbx", "obj", "json", "recipe", "other")


def parser(parser_class=argparse.ArgumentParser):
    p = parser_class(prog="model3d", description="self-made 3D modeling tool: recipes, semantic parts, checks, run records")
    p.add_argument("--version", action="version", version=f"model3d {VERSION}")
    commands = p.add_subparsers(dest="command", required=True)
    for build, _ in COMMANDS.values():
        build(commands)
    return p


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def _pairs(values, label):
    result = {}
    for item in values:
        if "=" not in item:
            raise ToolError(f"{label} は NAME=PATH の形にしてください: {item!r}")
        name, value = item.split("=", 1)
        result[name] = value
    return result


def _labelled(mesh, parts, path):
    """面集合を付け替えた写しを書く（OBJ なら面集合ごとの g。Blender で部位ごとに分けて見られる）。"""
    copy = mesh.copy()
    copy.parts = parts
    copy.save(path)
    return str(Path(path).resolve())


def _regions(args, semantic):
    """面領域（役割 → このメッシュ版の面）のコマンド: components / add-region / check / remap / preview。"""
    import numpy as np

    from .mesh import Mesh, describe_faces, face_centers, face_components
    if args.semantic_command == "remap":
        data = contracts.load("semantic-map", args.semantic_map)
        report = semantic.remap_regions(data, read_json(args.mapping), args.by)
        if not report["remapped"]:
            raise ToolError(f"対応の source（部品 {report['source_name']} と、その頂点構成）に結び付いた面領域がありません"
                            "（別の部品か別のメッシュ版の対応を渡していないか確かめてください）")
        contracts.validate("semantic-map", data)
        atomic_json(args.out, data)
        return {"out": str(args.out.resolve()), **report}
    mesh = Mesh.load(args.mesh)
    if args.semantic_command == "components":
        groups = face_components(mesh)
        report = {"mesh": str(args.mesh.resolve()), "topology_sha256": mesh.topology_hash(), "vertices": mesh.vertex_count,
                  "faces": mesh.face_count, "components": [{"component": i, **describe_faces(mesh, faces)} for i, faces in enumerate(groups)]}
        if args.obj:
            width = len(str(max(len(groups) - 1, 0)))
            report["obj"] = _labelled(mesh, {f"component_{i:0{width}d}": faces for i, faces in enumerate(groups)}, args.obj)
        if args.out:
            atomic_json(args.out, report)
        return report
    data = contracts.load("semantic-map", args.semantic_map)
    if args.semantic_command == "check":
        report = semantic.region_status(data, mesh)
        # 別の部品の面領域（other）は、このメッシュの不合格に数えない。この部品の面領域が 1 つ以上当たり、古い対応が無いこと
        report["pass"] = bool(report["bound"]) and not report["stale"] and not report["invalid"]
        args.failed = 0 if report["pass"] else 1
        return report
    if args.semantic_command == "preview":
        status = semantic.region_status(data, mesh)
        parts, covered, overlapping = {}, set(), 0
        for key in status["bound"]:
            faces = data["regions"][key]["faces"]
            overlapping += len(covered.intersection(faces))
            covered.update(faces)
            parts[key] = list(faces)
        rest = [k for k in range(mesh.face_count) if k not in covered]
        if rest:
            parts["~unassigned"] = rest   # ~ は面領域の key に使えない文字なので重ならない
        return {"out": _labelled(mesh, parts, args.out),
                "regions": {key: {"role": data["regions"][key]["role"], "state": data["regions"][key]["state"],
                                  "faces": len(data["regions"][key]["faces"])} for key in status["bound"]},
                "unassigned_faces": len(rest), "overlapping_faces": overlapping, "other": status["other"], "stale": status["stale"],
                "invalid": status["invalid"]}
    chosen, selection = set(), {}
    if args.component:
        groups = face_components(mesh)
        for number in args.component:
            if not 0 <= number < len(groups):
                raise ToolError(f"成分 {number} はありません（0〜{len(groups) - 1}。番号は semantic components の component）")
            chosen.update(groups[number])
        selection["components"] = list(args.component)
    if args.faces:
        listed = read_json(args.faces)
        listed = listed.get("faces") if isinstance(listed, dict) else listed
        if not isinstance(listed, list):
            raise ToolError("--faces は面番号の列か {\"faces\": [...]} の JSON にしてください")
        chosen.update(semantic.face_list(mesh, listed))
        selection["faces_file"] = {"path": str(args.faces.resolve()), "sha256": sha256(args.faces)}
    for name in args.mesh_part:
        if name not in mesh.parts:
            raise ToolError(f"メッシュに面集合 {name} がありません（ある面集合: {', '.join(sorted(mesh.parts)) or 'なし'}）")
        chosen.update(mesh.parts[name])
    if args.mesh_part:
        selection["mesh_parts"] = list(args.mesh_part)
    if args.box:
        lo, hi = np.asarray(args.box[:3]), np.asarray(args.box[3:])
        if (lo > hi).any():
            raise ToolError("--box は X0 Y0 Z0 X1 Y1 Z1（X0 <= X1、Y0 <= Y1、Z0 <= Z1）の順にしてください")
        centers = face_centers(mesh)
        boxed = set(np.flatnonzero(np.all((centers >= lo) & (centers <= hi), axis=1)).tolist()) if len(centers) else set()
        chosen = chosen & boxed if selection else boxed   # ほかの選び方があれば、その中で箱に入る面だけ
        selection["box"] = list(args.box)
    if not selection:
        raise ToolError("面の選び方を 1 つ以上指定してください（--component / --faces / --mesh-part / --box）")
    selection["mesh"] = {"path": str(args.mesh.resolve()), "sha256": sha256(args.mesh)}
    entry = semantic.add_region(data, args.key, args.role, mesh, sorted(chosen), args.by, args.basis, args.note,
                                args.replace, selection)
    contracts.validate("semantic-map", data)
    atomic_json(args.semantic_map, data)
    return {"out": str(args.semantic_map.resolve()), "key": args.key, "role": entry["role"], "faces": len(entry["faces"]),
            "topology_sha256": entry["topology_sha256"], "basis": entry["basis"], "state": entry["state"]}


# ---- 命令ごとの組み立てと処理 ------------------------------------------------------------

def _demo_parser(commands):
    demo = commands.add_parser("demo", help="write synthetic inputs, preset, semantic map and a recipe")
    demo.add_argument("dir", type=Path)
    demo.add_argument("--clearance", type=float, default=0.004)
    demo.add_argument("--resolution", type=int, default=64, help="grid resolution passed to the stand-in generator")


def _demo_command(args):
    from . import demo
    return demo.create(args.dir, args.clearance, args.resolution)


def _dance_recipe_parser(commands):
    dance = commands.add_parser("dance-recipe", help="connect a private recovered dance worker bundle to RecipeGraph")
    dance.add_argument("dir", type=Path)
    dance.add_argument("--bundle", type=Path, required=True)
    dance.add_argument("--preset", type=Path, required=True)
    dance.add_argument("--face-config", type=Path, required=True)
    dance.add_argument("--python", type=Path, required=True, help="isolated legacy worker Python; venv symlink is preserved")
    dance.add_argument("--blender", type=Path, required=True)
    dance.add_argument("--frames", default="1:147:3")
    dance.add_argument("--profile", default="preview")
    dance.add_argument("--threads", type=int, default=4)


def _dance_recipe_command(args):
    from . import dance_recipe
    return dance_recipe.build(args.dir, args.bundle, args.preset, args.face_config, args.python, args.blender,
                              args.frames, args.profile, args.threads)


def _plan_parser(commands):
    plan = commands.add_parser("plan", help="inspect step order, tools and settings without running the recipe")
    plan.add_argument("recipe", type=Path)


def _plan_command(args):
    from .ops import plan_recipe
    result = plan_recipe(args.recipe)
    args.failed = int(bool(result["parameter_issues"]))
    return result


def _run_parser(commands):
    run = commands.add_parser("run", help="execute a recipe and write a run record")
    run.add_argument("recipe", type=Path)
    run.add_argument("--out", type=Path, help="default: <recipe dir>/model3d_runs")
    run.add_argument("--force", action="store_true", help="run every step again even if an identical step succeeded before")
    run.add_argument("--preset", type=Path, help="override the recipe's preset")
    run.add_argument("--tool", action="append", default=[], metavar="NAME=PATH", help="external tool path (e.g. blender=/path/to/blender)")
    run.add_argument("--quiet", action="store_true")


def _run_command(args):
    from . import executor
    result = executor.run_recipe(args.recipe, args.out, args.force, args.preset, _pairs(args.tool, "--tool"),
                                 None if args.quiet else _progress)
    args.failed = 1 if result["status"] == "failed" else 0
    return result


def _accept_parser(commands):
    accept = commands.add_parser("accept", help="record the human decision for a run")
    accept.add_argument("run_dir", type=Path)
    accept.add_argument("--decision", choices=["accepted", "rejected", "hold"], required=True)
    accept.add_argument("--by", required=True)
    accept.add_argument("--note")


def _accept_command(args):
    from . import executor
    return executor.accept(args.run_dir, args.decision, args.by, args.note)


def _edit_parser(commands):
    edit = commands.add_parser("edit", help="record a manual edit (what, by whom, minutes) on a run")
    edit.add_argument("run_dir", type=Path)
    edit.add_argument("--by", required=True)
    edit.add_argument("--what", required=True)
    edit.add_argument("--minutes", type=float)


def _edit_command(args):
    from . import executor
    return executor.note_edit(args.run_dir, args.by, args.what, args.minutes)


def _manifest_parser(commands):
    manifest = commands.add_parser("manifest", help="write an AssetManifest for input files")
    manifest.add_argument("out", type=Path)
    manifest.add_argument("--asset-id", required=True)
    manifest.add_argument("--input", action="append", default=[], metavar="NAME=PATH[:KIND]", required=True,
                          help=f"KIND: {', '.join(INPUT_KINDS)}（省略時は拡張子と中身から決める）")
    manifest.add_argument("--units", default="m", choices=["m", "cm", "mm"])
    manifest.add_argument("--up", default="+Z")
    manifest.add_argument("--forward", default="-Y")
    manifest.add_argument("--asset-version", default="1")
    manifest.add_argument("--part", action="append", default=[], help="part id")
    manifest.add_argument("--notes")


def _manifest_command(args):
    from . import manifest
    inputs = []
    for item in args.input:
        if "=" not in item:
            raise ToolError(f"--input は NAME=PATH[:KIND] の形にしてください: {item!r}")
        name, rest = item.split("=", 1)
        path, kind = rest, None
        if ":" in rest:
            head, tail = rest.rsplit(":", 1)
            if tail in INPUT_KINDS:   # 末尾が種類のときだけ切る（Windows の C: やパスの中のコロンは残す）
                path, kind = head, tail
        inputs.append((name, path, kind))
    data = manifest.build(args.asset_id, inputs, args.units, {"up": args.up, "forward": args.forward}, args.asset_version,
                          args.part or None, notes=args.notes)
    atomic_json(args.out, data)
    return {"out": str(args.out.resolve()), "inputs": len(data["inputs"])}


def _semantic_parser(commands):
    sem = commands.add_parser("semantic", help="build or confirm a SemanticMap, and bind face regions of a mesh version to roles")
    sem_sub = sem.add_subparsers(dest="semantic_command", required=True)
    build = sem_sub.add_parser("build", help="map part ids and bone names to roles with a preset")
    build.add_argument("preset", type=Path)
    build.add_argument("out", type=Path)
    build.add_argument("--asset-id", required=True)
    build.add_argument("--parts", default="", help="comma-separated part ids")
    build.add_argument("--bones", default="", help="comma-separated bone names (NAME or NAME:PARENT)")
    build.add_argument("--rig", type=Path, help="take bone names and parents from a model3d-rig/0.1 file")
    confirm = sem_sub.add_parser("confirm", help="record a human confirmation of one mapping")
    confirm.add_argument("semantic_map", type=Path)
    confirm.add_argument("--kind", choices=["parts", "bones", "regions"], required=True)
    confirm.add_argument("--key", required=True)
    confirm.add_argument("--state", choices=["confirmed", "rejected", "unconfirmed"], required=True)
    confirm.add_argument("--by", required=True)
    confirm.add_argument("--note")
    components = sem_sub.add_parser("components", help="list the face-connected components of a mesh (material for regions)")
    components.add_argument("mesh", type=Path)
    components.add_argument("--out", type=Path, help="also write the report as JSON")
    components.add_argument("--obj", type=Path, help="write the mesh as OBJ with one group per component (to look at in Blender)")
    region = sem_sub.add_parser("add-region", help="bind faces of this mesh (its name and topology) to a part role (state unconfirmed)")
    region.add_argument("semantic_map", type=Path)
    region.add_argument("mesh", type=Path)
    region.add_argument("--key", required=True, help="region id (letters, digits, _ . -)")
    region.add_argument("--role", required=True)
    region.add_argument("--by", required=True)
    region.add_argument("--component", type=int, nargs="+", default=[], help="component numbers from `semantic components`")
    region.add_argument("--faces", type=Path, help="JSON list of face indices, or {\"faces\": [...]}")
    region.add_argument("--mesh-part", action="append", default=[], help="a face set of the mesh (mesh parts / OBJ group)")
    region.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                        help="keep only faces whose centre lies in this axis-aligned box (mesh units)")
    region.add_argument("--basis", choices=["user", "inferred"], default="user")
    region.add_argument("--note")
    region.add_argument("--replace", action="store_true")
    status = sem_sub.add_parser("check", help="which regions bind to this mesh version (bound / other part / stale / invalid)")
    status.add_argument("semantic_map", type=Path)
    status.add_argument("mesh", type=Path)
    remap = sem_sub.add_parser("remap", help="rebind regions through an exact face mapping (the mapping output of mesh.weld)")
    remap.add_argument("semantic_map", type=Path)
    remap.add_argument("mapping", type=Path)
    remap.add_argument("out", type=Path)
    remap.add_argument("--by", required=True)
    preview = sem_sub.add_parser("preview", help="write the mesh as OBJ with one group per region bound to it (to look at in Blender)")
    preview.add_argument("semantic_map", type=Path)
    preview.add_argument("mesh", type=Path)
    preview.add_argument("out", type=Path)


def _semantic_command(args):
    from . import semantic
    if args.semantic_command == "build":
        preset = semantic.load_preset(args.preset)
        parts = [p for p in args.parts.split(",") if p]
        bones = []
        if args.rig:
            rig = contracts.load("rig", args.rig)
            bones = [{"name": b["name"], "parent": b["parent"]} for b in rig["bones"]]
        for item in [b for b in args.bones.split(",") if b]:
            name, _, parent = item.partition(":")
            bones.append({"name": name, "parent": parent or None})
        data = semantic.build(args.asset_id, preset, parts, bones, preset_path=args.preset.resolve())
        atomic_json(args.out, data)
        return {"out": str(args.out.resolve()), "parts": len(data["parts"]), "bones": len(data["bones"]),
                "unmapped": data["unmapped"], "required_missing": data["required_missing"]}
    if args.semantic_command in ("components", "add-region", "check", "remap", "preview"):
        return _regions(args, semantic)
    data = contracts.load("semantic-map", args.semantic_map)
    semantic.confirm(data, args.kind, args.key, args.state, args.by, args.note)
    contracts.validate("semantic-map", data)
    atomic_json(args.semantic_map, data)
    return {"out": str(args.semantic_map.resolve()), "kind": args.kind, "key": args.key, "state": args.state}


def _validate_parser(commands):
    validate = commands.add_parser("validate", help="validate a file against one of the data contracts")
    validate.add_argument("kind", choices=list(contracts.KINDS))
    validate.add_argument("file", type=Path)


def _validate_command(args):
    contracts.load(args.kind, args.file)
    return {"valid": True, "kind": args.kind, "file": str(args.file)}


def _check_parser(commands):
    check = commands.add_parser("check", help="run one check on files")
    check_sub = check.add_subparsers(dest="check_command", required=True)
    structure = check_sub.add_parser("structure")
    structure.add_argument("rig", type=Path)
    structure.add_argument("--mesh", type=Path, help="also verify vertex count and recorded topology against this mesh")
    structure.add_argument("--semantic-map", type=Path)
    structure.add_argument("--required", help="comma-separated bone roles, or 'humanoid'")
    structure.add_argument("--tolerance", type=float, default=1e-3)
    penetration = check_sub.add_parser("penetration")
    penetration.add_argument("mesh", type=Path)
    penetration.add_argument("collider", type=Path)
    continuity = check_sub.add_parser("continuity")
    continuity.add_argument("track", type=Path)
    continuity.add_argument("--max-jump", type=float, required=True)


def _check_command(args):
    from . import checks, semantic
    from .mesh import Mesh
    if args.check_command == "structure":
        rig = contracts.load("rig", args.rig)
        semantic_map = contracts.load("semantic-map", args.semantic_map) if args.semantic_map else None
        required = None
        if args.required == "humanoid":
            required = list(semantic.HUMANOID_REQUIRED_BONES)
        elif args.required:
            required = [r for r in args.required.split(",") if r]
        report = checks.structure(rig, semantic_map, required, args.tolerance,
                                  mesh=Mesh.load(args.mesh) if args.mesh else None)
    elif args.check_command == "penetration":
        report = checks.penetration(Mesh.load(args.mesh), Mesh.load(args.collider))
    else:
        report = checks.continuity(read_json(args.track), args.max_jump)
    args.failed = 0 if report.get("pass") else 1
    return report


def _mesh_parser(commands):
    obj = commands.add_parser("mesh", help="convert between model3d-mesh JSON and OBJ, or summarize a mesh")
    obj_sub = obj.add_subparsers(dest="mesh_command", required=True)
    convert = obj_sub.add_parser("convert")
    convert.add_argument("src", type=Path)
    convert.add_argument("dst", type=Path)
    info = obj_sub.add_parser("info")
    info.add_argument("file", type=Path)
    compare = obj_sub.add_parser("compare", help="same geometry up to vertex/face enumeration order?")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    compare.add_argument("--no-colors", action="store_true")
    parts = obj_sub.add_parser("parts", help="list the parts of a parts npz (names, co{i}, f{i}, uv{i}) and check optional normals")
    parts.add_argument("npz", type=Path)
    parts.add_argument("--normals", type=Path, help="normals npz (n{i}) to check against the parts")


def _mesh_command(args):
    from .mesh import Mesh, compare_geometry
    if args.mesh_command == "compare":
        return compare_geometry(Mesh.load(args.left), Mesh.load(args.right), colors=not args.no_colors)
    if args.mesh_command == "parts":
        from .mesh import list_parts
        report = list_parts(args.npz, args.normals)
        args.failed = 1 if report["problems"] else 0
        return report
    mesh = Mesh.load(args.src if args.mesh_command == "convert" else args.file)
    if args.mesh_command == "convert":
        mesh.save(args.dst)
        return {"out": str(args.dst.resolve()), **mesh.summary()}
    return {**mesh.summary(), "units": mesh.units, "axes": mesh.axes, "parts": {k: len(v) for k, v in mesh.parts.items()},
            "edges": mesh.edge_report(), "area": mesh.area(), "signed_volume": mesh.signed_volume()}


def _generate_parser(commands):
    gen = commands.add_parser("generate", help="initial model from a setting sheet: prepare the image or inspect a generated mesh")
    gen_sub = gen.add_subparsers(dest="generate_command", required=True)
    prep = gen_sub.add_parser("prepare", help="write the prepared RGB PNG and the preparation metadata")
    prep.add_argument("image", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--foreground-ratio", type=float, default=0.85)
    inspect = gen_sub.add_parser("inspect", help="geometry and structure checks of an initial model (OBJ or JSON)")
    inspect.add_argument("mesh", type=Path)
    inspect.add_argument("--out", type=Path)
    inspect.add_argument("--agent-sheet", type=Path,
                         help="write a single-image VLM diagnostic sheet (.png) with top/oblique-top views, height ruler and optional XOR diffs")
    inspect.add_argument("--reference", action="append", default=[], metavar="VIEW=IMAGE",
                         help="reference RGBA image (front/left/back/right) for XOR silhouette diff on --agent-sheet")


def _generate_command(args):
    from . import generate
    from .mesh import Mesh
    if args.generate_command == "prepare":
        return generate.prepare_file(args.image, args.out, args.foreground_ratio)
    if args.reference and not args.agent_sheet:
        raise ToolError("--reference は --agent-sheet と一緒に指定してください")
    loaded = Mesh.load(args.mesh)
    report = {"check": "initial_model", **generate.inspect_mesh(loaded)}
    if args.agent_sheet:
        from . import agent_sheet
        refs = _pairs(args.reference, "--reference") if args.reference else None
        sources = {args.mesh.resolve(), *(Path(ref).resolve() for ref in (refs or {}).values())}
        outputs = [args.agent_sheet.resolve(), args.agent_sheet.with_suffix(".json").resolve()]
        if args.out:
            outputs.append(args.out.resolve())
        if len(outputs) != len(set(outputs)) or sources.intersection(outputs):
            raise ToolError("入力・参照画像と診断シートの PNG・JSON・--out には別々のパスを指定してください")
        report["agent_sheet"] = agent_sheet.render_agent_sheet(loaded, args.agent_sheet, references=refs)
    if args.out:
        atomic_json(args.out, report)
    return report


def _handoff_parser(commands):
    hand = commands.add_parser("handoff", help="write a handoff record (run, recipe and artifact sha256) for Orpheus")
    hand.add_argument("run_dir", type=Path)
    hand.add_argument("artifact", help="<step id>/<output name> or the artifact file name")
    hand.add_argument("out", type=Path)
    hand.add_argument("--notes")


def _handoff_command(args):
    from . import handoff
    return handoff.write(args.run_dir, args.artifact, args.out, args.notes)


def _rea_parser(commands):
    rea = commands.add_parser("rea", help="turn REA analysis outputs into recipe evidence")
    rea_sub = rea.add_subparsers(dest="rea_command", required=True)
    for name, text in (("report", "from an analysis_report.json"), ("summary", "from a rea-real-3d-tools-experiment/0.1 summary"),
                       ("pyc", "from a parsePythonPyc evidence-summary.json (REA 6.8)")):
        reader = rea_sub.add_parser(name, help=text)
        reader.add_argument("file", type=Path)
        reader.add_argument("out", type=Path)


def _rea_command(args):
    from .rea_bridge import evidence
    reader = {"report": evidence.from_analysis_report, "summary": evidence.from_summary, "pyc": evidence.from_pyc_evidence}[args.rea_command]
    data = reader(args.file)
    atomic_json(args.out, data)
    count = len(data.get("evidence", [])) or sum(len(t["evidence"]) for t in data.get("tools", {}).values())
    return {"out": str(args.out.resolve()), "evidence": count, "limitations": len(data.get("limitations", []))}


def _blender_parser(commands):
    blender = commands.add_parser("blender", help="run Blender in the background (unverified on this machine)")
    blender_sub = blender.add_subparsers(dest="blender_command", required=True)
    observe = blender_sub.add_parser("observe", help="write an Observation3D of a .blend scene")
    observe.add_argument("--blender", type=Path, required=True)
    observe.add_argument("--blend", type=Path, required=True)
    observe.add_argument("--out", type=Path, required=True)
    observe.add_argument("--objects", nargs="*")
    observe.add_argument("--units", default="m", choices=["m", "cm", "mm"])
    observe.add_argument("--timeout", type=float)
    script = blender_sub.add_parser("script", help="run a Python script inside Blender")
    script.add_argument("--blender", type=Path, required=True)
    script.add_argument("--script", type=Path, required=True)
    script.add_argument("--blend", type=Path)
    script.add_argument("--timeout", type=float)
    script.add_argument("args", nargs="*")
    for command in (observe, script):
        command.add_argument("--addon", action="append", default=[], metavar="MODULE",
                             help="add-on to enable before the .blend is read (repeatable, e.g. bl_ext.user_default.vrm)")
        command.add_argument("--extensions", type=Path, help="extensions folder for BLENDER_USER_EXTENSIONS (Blender writes .cache there)")


def _blender_command(args):
    from .blender_adapter import launcher
    addons = {"addons": tuple(args.addon), "extensions": args.extensions.resolve() if args.extensions else None}
    if args.blender_command == "observe":
        extra = ["--out", str(args.out.resolve()), "--units", args.units]
        if args.objects:
            extra += ["--objects", *args.objects]
        record = launcher.run_blender(args.blender.resolve(), launcher.OBSERVE_SCRIPT, args.blend.resolve(), extra,
                                      log=args.out.resolve().with_suffix(".log"), timeout=args.timeout, **addons)
        contracts.load("observation", args.out)
        return {"out": str(args.out.resolve()), **record}
    return launcher.run_blender(args.blender.resolve(), args.script.resolve(), args.blend.resolve() if args.blend else None,
                                args.args, timeout=args.timeout, **addons)


def _frames_parser(commands):
    frames = commands.add_parser("frames", help="compare two folders of rendered frames (f<T>.png) or two frames lists")
    frames_sub = frames.add_subparsers(dest="frames_command", required=True)
    frames_compare = frames_sub.add_parser("compare", help="pixel differences of the same T in two frame sequences")
    frames_compare.add_argument("left", type=Path, help="frame folder (f<T>.png) or model3d-frames/0.1 JSON")
    frames_compare.add_argument("right", type=Path, help="frame folder (f<T>.png) or model3d-frames/0.1 JSON")
    frames_compare.add_argument("--out", type=Path, help="write the full report (with one row per frame) here")
    frames_compare.add_argument("--view", type=Path, help="write [left | right | difference] of one frame as PNG")
    frames_compare.add_argument("--view-frame", type=int, help="T to view (default: the frame with the most differing pixels)")
    frames_compare.add_argument("--amplify", type=float, default=8.0, help="difference brightness factor in the view (default 8)")
    frames_compare.add_argument("--top", type=int, default=5, help="how many worst frames to list (default 5)")
    frames_compare.add_argument("--max-differing-pixels", type=float, help="per-frame limit; with any limit the exit code is 1 on failure")
    frames_compare.add_argument("--max-channel-diff", type=float, help="per-frame limit of the largest value difference (0-255)")
    frames_compare.add_argument("--max-mean-abs", type=float, help="per-frame limit of the mean colour difference")


def _frames_command(args):
    from . import checks
    sides = {side: checks.frame_files(path) for side, path in (("left", args.left), ("right", args.right))}
    if not sides["left"]:
        raise ToolError(f"左にコマがありません（f<T>.png）: {args.left}")
    limits = {"max_differing_pixels": args.max_differing_pixels, "max_channel_diff": args.max_channel_diff,
              "max_mean_abs": args.max_mean_abs}
    report = checks.compare_frames(sides["left"], sides["right"], {k: v for k, v in limits.items() if v is not None}, args.top)
    report.update(left=str(args.left.resolve()), right=str(args.right.resolve()))
    if args.view:
        T = args.view_frame if args.view_frame is not None else (report["worst_frames"][0]["T"] if report["worst_frames"] else None)
        if T is None or T not in sides["left"] or T not in sides["right"]:
            raise ToolError(f"--view に並べるコマがありません（T {T!r} が左右の両方に無い）")
        report["view"] = {"T": T, "out": str(args.view.resolve()),
                          **checks.frame_view(sides["left"][T], sides["right"][T], args.view, args.amplify)}
    if args.out:
        atomic_json(args.out, report)
    args.failed = 1 if report["pass"] is False else 0
    return {k: v for k, v in report.items() if k != "rows"}


def _ops_parser(commands):
    sub = commands.add_parser("ops", help="list the registered operations",
                              description="3D 操作を探します。例  model3d ops render --brief / model3d ops render.stage")
    sub.add_argument("name", nargs="?", help="操作名（例 render.stage）または分類（例 render）。省略時は全件")
    sub.add_argument("--brief", action="store_true", help="操作名と短い説明だけを 1 操作 1 行で表示")


def _ops_command(args):
    from . import ops
    return ops.describe(args.name, brief=args.brief)


def _character_args(commands, name, description):
    sub = commands.add_parser(name, help=description)
    sub.add_argument("spec", type=Path, help="local JSON configuration")
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--blender", type=Path, required=True, help="Blender executable")


def _review_parser(commands):
    _character_args(commands, "character-review", "render six matched character views and a local comparison sheet")


def _review_command(args):
    from .character_review import run
    return run(args.spec, args.out, args.blender)


def _roundtrip_parser(commands):
    _character_args(commands, "character-roundtrip", "compare animated limb sections and expressions in a blend and its GLB")


def _roundtrip_command(args):
    from .character_roundtrip import run
    return run(args.spec, args.out, args.blender)


COMMANDS = {   # 命令の名前 → (組み立て, 処理)。この並びが help の並び
    "demo": (_demo_parser, _demo_command),
    "dance-recipe": (_dance_recipe_parser, _dance_recipe_command),
    "plan": (_plan_parser, _plan_command),
    "run": (_run_parser, _run_command),
    "accept": (_accept_parser, _accept_command),
    "edit": (_edit_parser, _edit_command),
    "manifest": (_manifest_parser, _manifest_command),
    "semantic": (_semantic_parser, _semantic_command),
    "validate": (_validate_parser, _validate_command),
    "check": (_check_parser, _check_command),
    "mesh": (_mesh_parser, _mesh_command),
    "generate": (_generate_parser, _generate_command),
    "handoff": (_handoff_parser, _handoff_command),
    "rea": (_rea_parser, _rea_command),
    "blender": (_blender_parser, _blender_command),
    "frames": (_frames_parser, _frames_command),
    "character-review": (_review_parser, _review_command),
    "character-roundtrip": (_roundtrip_parser, _roundtrip_command),
    "ops": (_ops_parser, _ops_command),
}


def command(args):
    entry = COMMANDS.get(args.command)
    if entry is None:
        raise ToolError(f"知らないコマンドです: {args.command}")
    return entry[1](args)


class _AgentParser(argparse.ArgumentParser):
    """Subparsers inherit the class, including argument conversion and required-field errors."""

    def error(self, message):
        raise _AgentArgError(message)

    def _print_message(self, message, file=None):
        # argparse's explicit --help and --version requests bypass the command handler.
        if message:
            print(json.dumps({"ok": True, "command": self.prog, "result": {"text": message.strip()}}))


class _AgentArgError(Exception):
    pass


def _agent_arg_details(root, argv, message):
    active = root
    for token in argv:
        for action in active._actions:
            if isinstance(action, argparse._SubParsersAction) and token in action.choices:
                active = action.choices[token]
                break
    options = [opt for a in active._actions for opt in a.option_strings if opt not in ("--help", "-h")]
    bad = []
    if match := re.search(r"unrecognized arguments:\s*(.+)$", message):
        bad = [t.split("=", 1)[0] for t in match.group(1).split() if t.startswith("-")]
    candidates = list(dict.fromkeys(c for t in bad for c in difflib.get_close_matches(t, options, n=3, cutoff=0.45)))
    details: dict[str, object] = {"invalid_tokens": bad} if bad else {}
    if candidates:
        details["candidates"] = candidates
        details["fix_hint"] = f"有効な候補: {', '.join(candidates)}"
    return details


def main(argv=None):
    if argv is None:
        # model3d is also distributed without the catalog. Keep this entry point standalone.
        for stream, original in ((sys.stdout, sys.__stdout__), (sys.stderr, sys.__stderr__)):
            if stream is original and hasattr(stream, "reconfigure") and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    agent = os.environ.get("ORPHEUS_AGENT", "").strip().lower() in {"1", "true", "yes", "on"}
    raw = list(sys.argv[1:] if argv is None else argv)
    p = parser(_AgentParser) if agent else parser()
    try:
        args = p.parse_args(raw)
    except _AgentArgError as err:
        payload = {"ok": False, "error": {"code": "ARGUMENT_ERROR", "message": str(err),
                                          "details": _agent_arg_details(p, raw, str(err)), "retryable": True}}
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 2
    try:
        result = command(args)
        failed = getattr(args, "failed", 0)
        output_obj = {"ok": failed == 0, "command": f"model3d {args.command}", "result": result} if agent else result
        try:
            print(json.dumps(output_obj, ensure_ascii=False, indent=None if agent else 2), flush=True)
        except OSError as error:
            # A disconnected pipe can be reported as EINVAL on Windows.
            # Do not hide errors on regular files or modify caller-provided streams.
            if sys.stdout is not sys.__stdout__:
                raise
            fd = sys.stdout.fileno()
            if not (isinstance(error, BrokenPipeError) or
                    (sys.platform == "win32" and error.errno == errno.EINVAL and stat.S_ISFIFO(os.fstat(fd).st_mode))):
                raise
            # Avoid a second flush of pending bytes at interpreter shutdown.
            with open(os.devnull, "wb") as sink:
                os.dup2(sink.fileno(), fd)
            return 1
    except (ToolError, OSError, ValueError, KeyError, TypeError, IndexError) as error:   # 形の違う入力は Error: で止める
        if agent:
            payload = {"ok": False, "error": {"code": "TOOL_ERROR", "message": str(error),
                                              "details": {"command": f"model3d {args.command}"}, "retryable": False}}
            print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        else:
            print(f"Error: {error}", file=sys.stderr)
        return 1
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
