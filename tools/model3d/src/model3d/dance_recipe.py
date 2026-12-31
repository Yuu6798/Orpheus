"""Connect a private, recovered dance CLI to RecipeGraph without importing it.

Only the reviewed legacy directory layout is supported. Asset names, part and
bone conventions remain in that private worker; this is not a general rigger.
The stage entry point uses only stdlib so worker dependencies stay isolated.

A face config that declares "model3d-face-projection/0.1" replaces the legacy
face worker with model3d's own steps (mesh.import_parts, texture.draw_mask,
texture.project_reference). They paint the accepted atlas that the bundle preset
names in face_atlas; the part name, reference image, mask and landmarks stay in
the private config. The files the workers reuse are listed in the preset's
reused, so no private asset name lives in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

STAGES = ("rebuild", "project_reference", "apply_texture", "render", "assemble")
REBUILD_STAGES = ("import_mesh", "import_segmentation", "label_parts", "split_parts", "dump_geometry",
                  "binding_validation", "extract_texture", "normalize_rig", "label_rig",
                  "add_secondary_bones", "bind_character", "outline")
WORKERS = ("rebuild_recipe.py", "run_upstream_blender.py", "face_project.py", "apply_texture.py",
           "dance_tool.py", "render_stage.py")
OUTPUTS = {
    "rebuild": {"blend": "character.blend", "geometry": "parts_geo.npz", "normals": "parts_n.npz",
                "provenance": "provenance.json", "execution": "execution.json"},
    "project_reference": {"texture": "integrated_basecolor.png", "report": "report.json", "integration": "integration_report.json"},
    "apply_texture": {"blend": "character.blend", "report": "character.texture_application.json"},
    "render": {"manifest": "render_manifest.json"},
    "assemble": {"video": "dance.mp4", "report": "dance.json"},
}


FACE_SCHEMA = "model3d-face-projection/0.1"
FACE_KEYS = {"schema", "part_name", "reference", "mask", "projection", "notes"}
FACE_STEP = "face_projection"
LEGACY_FACE_WORKER = "face_project.py"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def absolute_executable(path):
    # Preserve venv symlinks; Path.resolve() would select the base environment.
    path = Path(os.path.abspath(Path(path).expanduser()))
    if not path.is_file():
        raise ValueError(f"Executable does not exist: {path}")
    return path


VIDEO_TOOLS = ("ffmpeg", "ffprobe")


def video_tools(setting):
    # The bundle preset declares the encoder tools its workers call. Bundles that
    # declare nothing call both, so both stay required for them.
    tools = setting.get("video_tools", list(VIDEO_TOOLS))
    if (not isinstance(tools, list) or "ffmpeg" not in tools or len(set(tools)) != len(tools)
            or any(tool not in VIDEO_TOOLS for tool in tools)):
        raise ValueError(f"video_tools must list ffmpeg and optionally ffprobe: {tools!r}")
    return tools


def runtime_versions(python, blender, tools=VIDEO_TOOLS):
    code = ("import json,platform,importlib.metadata as m; "
            "print(json.dumps({'python':platform.python_version(),'packages':"
            "{n:m.version(n) for n in ['numpy','scipy','Pillow','opencv-python-headless']}}))")
    py = subprocess.run([str(python), "-c", code], capture_output=True, text=True, check=True, timeout=60)
    bl = subprocess.run([str(blender), "--version"], capture_output=True, text=True, check=True, timeout=60)
    result = {**json.loads(py.stdout), "blender": bl.stdout.strip()}
    for tool in tools:
        executable = shutil.which(tool)
        if not executable:
            raise ValueError(f"Required encoder tool missing: {tool}")
        version = subprocess.run([executable, "-version"], capture_output=True, text=True, check=True, timeout=60)
        result[tool] = {"path": executable, "sha256": digest(executable), "version": version.stdout.splitlines()[0]}
    return result


def validate_frames(spec, total):
    if spec == "all":
        frames = list(range(1, total + 1))
    elif ":" in spec:
        values = [int(v) for v in spec.split(":")]
        if len(values) not in (2, 3):
            raise ValueError("Frames must use start:end[:step]")
        step = values[2] if len(values) == 3 else 1
        if step <= 0:
            raise ValueError("Frame step must be positive")
        frames = list(range(values[0], values[1] + 1, step))
    else:
        frames = [int(v) for v in spec.split(",")]
    if len(frames) < 2 or frames != sorted(set(frames)) or min(frames) < 1 or max(frames) > total:
        raise ValueError("Video needs at least two unique ascending frames within the animation")
    step = frames[1] - frames[0]
    if any(b - a != step for a, b in zip(frames, frames[1:])) or frames[-1] + step - 1 > total:
        raise ValueError("Video sampling must be evenly spaced and stay inside the source interval")
    return frames


def reused_files(setting, upstream):
    """The accepted files under upstream/models/mv that the recovered workers reuse, as the bundle preset lists them.

    The names (parts, chains, the accepted atlas, the motion blend) belong to the private bundle, so they come from the
    preset key reused instead of this module. Each must be a file inside upstream/models/mv; all of them are hashed.
    """
    names = setting.get("reused")
    if (not isinstance(names, list) or not names or len(set(map(str, names))) != len(names)
            or not all(isinstance(name, str) and name for name in names)):
        raise ValueError("The bundle preset needs reused: the distinct files under upstream/models/mv the workers reuse")
    base = (upstream / "models/mv").resolve()
    paths = {}
    for name in names:
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError(f"reused must name files inside upstream/models/mv: {name!r}")
        paths[name] = path
    return paths


def face_projection_images(root, reused, atlas, face):
    """Check a model3d face projection config before anything runs and return its images by recipe input name.

    The atlas is the accepted image apply_texture replaces, named by the bundle preset's face_atlas and listed in its
    reused files, so texels outside the face stay as accepted. Projection and mask parameters go through the same
    checks the steps use, so a bad view, landmark, mask or a misspelled key stops here instead of after the long rebuild.
    """
    from PIL import Image

    from .io import ToolError, safe_path
    from .ops.texture_ops import color_match_settings, mask_from, projection_settings
    from .texture import check_boxes

    if atlas not in reused:
        raise ValueError("A model3d face config needs the bundle preset's face_atlas: one of its reused files")
    unknown = set(face) - FACE_KEYS
    if unknown:
        raise ValueError(f"Unknown face projection keys: {sorted(unknown)}")
    if not isinstance(face.get("part_name"), str) or not face["part_name"]:
        raise ValueError("Face projection needs part_name (the rebuilt part to paint)")
    if not isinstance(face.get("projection"), dict) or not isinstance(face.get("mask", {}), dict):
        raise ValueError("Face projection needs projection (and mask, if given) as objects")
    try:
        reference = safe_path(root, face.get("reference"))
        if not reference.is_file():
            raise ToolError(f"reference is not a file inside the bundle: {face.get('reference')!r}")
        projection_settings(face["projection"])
        if "occlusion_part" in face["projection"]:   # the face steps build no occlusion map, so the step would stop after the rebuild
            raise ToolError("occlusion_part needs an occlusion map from texture.view_parts, which these face steps do not build")
        matching = color_match_settings(face["projection"])   # the model boxes were checked against the view above
        if "mask" in face or matching is not None:
            with Image.open(reference) as image:
                size = list(image.size)
            if "mask" in face:
                mask_from(face["mask"], size)
            if matching is not None:   # the reference boxes need the sheet's size, which the step only learns after the rebuild
                check_boxes(matching["reference"], size[0], size[1], "color_match.reference")
    except (ToolError, OSError) as error:
        raise ValueError(f"Face projection config is invalid: {error}") from error
    return {"face_atlas": reused[atlas], "face_reference": reference}


def face_steps(face):
    """model3d steps that paint the face: read the rebuilt part, draw the mask, project the reference onto the atlas."""
    steps = [{"id": "face_mesh", "operation": "mesh.import_parts",
              "inputs": {"parts": "$steps.rebuild.geometry", "normals": "$steps.rebuild.normals"},
              "parameters": {"part": face["part_name"]}, "outputs": {"mesh": "face_mesh.json"}}]
    project = {"mesh": "$steps.face_mesh.mesh", "texture": "$inputs.face_atlas", "reference": "$inputs.face_reference"}
    if "mask" in face:
        steps.append({"id": "face_mask", "operation": "texture.draw_mask", "inputs": {"like": "$inputs.face_reference"},
                      "parameters": face["mask"], "outputs": {"mask": "face_mask.png"}})
        project["mask"] = "$steps.face_mask.mask"
    steps.append({"id": FACE_STEP, "operation": "texture.project_reference", "inputs": project,
                  "parameters": face["projection"],
                  "outputs": {"texture": "basecolor_face.png", "weights": "face_weights.png", "report": "face_report.json",
                              "overlay": "face_overlay.png"},
                  "notes": "Landmarks and mask come from the private face config; look at the overlay before accepting."})
    return steps


def build(out, bundle, preset, face_config, python, blender, frames="1:147:3", profile="preview", threads=4):
    from . import contracts

    root, preset, face_config = (Path(p).resolve(strict=True) for p in (bundle, preset, face_config))
    python, blender = absolute_executable(python), absolute_executable(blender)
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty recipe directory")
    if threads < 1:
        raise ValueError("Threads must be positive")
    setting, face = read(preset), read(face_config)
    if not isinstance(face, dict):
        raise ValueError("The face config must be a JSON object")
    if face.get("schema", FACE_SCHEMA) != FACE_SCHEMA:
        raise ValueError(f"Unknown face config schema: {face['schema']!r} (use {FACE_SCHEMA}, or a legacy config without schema)")
    native = "schema" in face
    if not native and not isinstance(face.get("inputs"), dict):
        raise ValueError(f"A legacy face config needs inputs; a model3d face config declares schema {FACE_SCHEMA}")
    source = (root / setting["source_assets"]).resolve(strict=True)
    upstream = (root / setting["recipe"]).resolve(strict=True)
    if upstream != (root / "upstream").resolve():
        raise ValueError("Recovered render workers require the bundle/upstream recipe layout")
    reused = reused_files(setting, upstream)
    face_images = face_projection_images(root, reused, setting.get("face_atlas"), face) if native else {}
    keys = (root / setting["light_keys"]).resolve(strict=True)
    animation = read(keys)
    selected = validate_frames(frames, int(animation["frames"]))
    tools = video_tools(setting)
    if profile not in setting["render_profiles"]:
        raise ValueError(f"Unknown render profile: {profile}")
    files = {preset, face_config, keys, source / "manifest.json", Path(__file__).resolve(), python, blender}
    files.update(root / name for name in WORKERS if not (native and name == LEGACY_FACE_WORKER))
    files.update(reused.values())
    files.update(upstream.joinpath("scripts").glob("*.py"))
    for item in read(source / "manifest.json"):
        path = (source / item["name"]).resolve(strict=True)
        if not path.is_relative_to(source) or digest(path) != item["sha256"]:
            raise ValueError(f"Source manifest mismatch: {item['name']}")
        files.add(path)
    if native:
        files.update(face_images.values())
    else:
        for name, path in face["inputs"].items():
            if name not in ("geometry_npz", "normals_npz", "part_name"):
                files.add((root / path).resolve(strict=True))
    inventory = {"schema": "model3d-dance-inputs/0.1", "files": [
        {"path": str(p), "sha256": digest(p), "bytes": p.stat().st_size} for p in sorted(files)],
        "runtime": runtime_versions(python, blender, tools), "starts_from_completed_character": False}
    config = {"schema": "model3d-dance-connector/0.1", "bundle": str(root), "preset": str(preset),
              "face_config": str(face_config), "python": str(python), "blender": str(blender), "video_tools": tools,
              "frames": frames, "selected_frames": selected, "profile": profile, "threads": threads,
              "source_fps": animation["fps"], "source_frames": animation["frames"]}
    out.mkdir(parents=True, exist_ok=True)
    config_path, inventory_path = out / "connector.json", out / "input_inventory.json"
    write(config_path, config)
    write(inventory_path, inventory)
    inputs = {name: {"path": str(path), "sha256": digest(path), "kind": "json"}
              for name, path in (("config", config_path), ("inventory", inventory_path))}
    inputs.update({f"source_{i:04d}": {"path": item["path"], "sha256": item["sha256"], "kind": "other"}
                   for i, item in enumerate(inventory["files"])})
    inputs.update({name: {"path": str(path), "sha256": digest(path), "kind": "image"} for name, path in face_images.items()})
    dependencies = {
        "rebuild": {},
        "project_reference": {"source_geometry": "$steps.rebuild.geometry", "source_normals": "$steps.rebuild.normals"},
        "apply_texture": {"source_blend": "$steps.rebuild.blend",
                          "source_texture": f"$steps.{FACE_STEP if native else 'project_reference'}.texture"},
        "render": {"source_blend": "$steps.apply_texture.blend"},
        "assemble": {"render_manifest": "$steps.render.manifest"},
    }
    config_sha256, inventory_sha256 = inputs["config"]["sha256"], inputs["inventory"]["sha256"]
    steps = []
    for stage in STAGES:
        if native and stage == "project_reference":
            steps.extend(face_steps(face))
            continue
        argv = [sys.executable, str(Path(__file__).resolve()), "--stage", stage, "--config", "{config}",
                "--config-sha256", config_sha256, "--inventory", "{inventory}",
                "--inventory-sha256", inventory_sha256, "--work", "{work}"]
        for name in dependencies[stage]:
            argv.extend(["--input", name + "={" + name + "}"])
        parameters = {"config": {"tool": "private-dance-connector", "version": "0.1", "argv": argv}}
        if stage == "project_reference":
            parameters["review_note"] = "Reference projection uses a recovered heuristic; visual review and human acceptance remain required."
        steps.append({"id": stage, "operation": "external.run", "inputs": {"config": "$inputs.config", "inventory": "$inputs.inventory", **dependencies[stage]},
                      "parameters": parameters, "outputs": {**OUTPUTS[stage], "receipt": "stage_receipt.json"},
                      "notes": "Private recovered workers; original assets and accepted motion/corrections are reused."})
    recipe = {"schema_version": "model3d-recipe/0.1", "name": "Private recovered dance reconstruction",
              "scope": "Raw asset rebuild, reference texture, existing choreography and preview rendering; not new image-to-3D generation.",
              "inputs": inputs, "steps": steps}
    contracts.validate("recipe", recipe)
    write(out / "recipe.json", recipe)
    return {"recipe": str(out / "recipe.json"), "inventory": str(inventory_path), "input_files": len(inventory["files"]),
            "stages": [step["id"] for step in steps], "frames": len(selected), "status": "ready_for_execution"}


def check_inventory(inventory):
    for item in inventory["files"]:
        path = Path(item["path"])
        if not path.is_file() or digest(path) != item["sha256"]:
            raise ValueError(f"Pinned input changed or missing: {path}")


def copy_artifact(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError(f"Required worker output missing or empty: {source}")
    if source != destination:
        shutil.copyfile(source, destination)


def _run_assemble_stage(cli, config, inputs, job, work, execute):
    # The legacy assembler writes logs/sequence into its job directory.
    # Give it an isolated copy so a completed render step remains intact.
    manifest_path = Path(inputs["render_manifest"])
    manifest = read(manifest_path)
    if manifest.get("status") != "passed" or manifest["config"]["frames"] != config["selected_frames"]:
        raise ValueError("Assembly requires the validated render for this recipe")
    if [v["frame"] for v in manifest["outputs"]] != config["selected_frames"]:
        raise ValueError("Assembly frame list differs from requested frames")
    shutil.copyfile(manifest_path, job / "render_manifest.json")
    for item in manifest["outputs"]:
        source = (manifest_path.parent / item["file"]).resolve(strict=True)
        if not source.is_relative_to(manifest_path.parent) or digest(source) != item["sha256"]:
            raise ValueError("Assembly source frame changed or escaped the render directory")
        destination = job / item["file"]
        try:
            destination.symlink_to(source)
        except OSError:
            # Symlinks need extra privilege on Windows (WinError 1314); hand over a verified copy instead.
            shutil.copyfile(source, destination)
            if digest(destination) != item["sha256"]:
                raise ValueError("Assembly frame copy differs from the render record") from None
    execute([*cli, "assemble", "--job", job, "--output", work / "dance.mp4"])
    report = read(work / "dance.json")
    if report["frames"] != len(config["selected_frames"]) or report.get("audio") is not False:
        raise ValueError("Encoded video metadata differs from this recipe")
    return {name: work / filename for name, filename in OUTPUTS["assemble"].items()}


def _dispatch_stage(stage, config, setting, root, python, blender, cli, inputs, job, work, execute):
    if stage == "rebuild":
        execute([python, root / "rebuild_recipe.py", "--blender", blender, "--recipe", root / setting["recipe"],
                 "--source", root / setting["source_assets"], "--job", job, "--threads", config["threads"]])
        execution, provenance = read(job / "execution.json"), read(job / "provenance.json")
        if [v["step"] for v in execution] != list(REBUILD_STAGES) or any(v["status"] != "passed" for v in execution):
            raise ValueError("Worker did not complete all twelve rebuild stages")
        if provenance.get("starts_from_completed_character") is not False:
            raise ValueError("Rebuild did not attest raw-asset input")
        return {"blend": job / "models/mv/char_o.blend", "geometry": job / "models/mv/parts_geo.npz",
                "normals": job / "models/mv/parts_n.npz", "provenance": job / "provenance.json", "execution": job / "execution.json"}
    if stage == "project_reference":
        face = read(config["face_config"])
        if face.get("schema") == FACE_SCHEMA:
            raise ValueError(f"A {FACE_SCHEMA} face config has no external project_reference stage; its face steps run in the recipe")
        for name, value in face["inputs"].items():
            if name != "part_name":
                face["inputs"][name] = str((root / value).resolve())
        face["inputs"].update(geometry_npz=str(inputs["source_geometry"]), normals_npz=str(inputs["source_normals"]))
        face["output_dir"] = str(job)
        write(work / "face_config.json", face)
        execute([python, root / "face_project.py", "--config", work / "face_config.json"])
        report = read(job / "integration_report.json")
        if not all(report.get(k) is True for k in ("outside_exactly_accepted_fix3", "inside_exactly_new_projection", "source_files_unchanged")):
            raise ValueError("Reference texture integration invariants failed")
        return {name: job / filename for name, filename in OUTPUTS[stage].items()}
    if stage == "apply_texture":
        execute([blender, "--background", "--factory-startup", "--threads", config["threads"], "--disable-autoexec",
                 "--python-exit-code", "1", "--python", root / "apply_texture.py", "--", "--blend", inputs["source_blend"],
                 "--texture", inputs["source_texture"], "--out", work / "character.blend"])
        report = read(work / "character.texture_application.json")
        if not report.get("replacement_texture_packed") or not report.get("input_files_unchanged") or report.get("replaced_node_count", 0) < 1:
            raise ValueError("Texture application did not meet its output contract")
        return {name: work / filename for name, filename in OUTPUTS[stage].items()}
    if stage == "render":
        execute([*cli, "render", "--blend", inputs["source_blend"], "--job", work,
                 "--frames", config["frames"], "--profile", config["profile"]])
        manifest = read(work / "render_manifest.json")
        if manifest.get("status") != "passed" or manifest["config"]["frames"] != config["selected_frames"]:
            raise ValueError("Render did not validate every requested frame")
        if [v["frame"] for v in manifest["outputs"]] != config["selected_frames"]:
            raise ValueError("Render output list differs from requested frames")
        for item in manifest["outputs"]:
            if digest(work / item["file"]) != item["sha256"]:
                raise ValueError("Rendered frame hash mismatch")
        return {"manifest": work / "render_manifest.json"}
    if stage == "assemble":
        return _run_assemble_stage(cli, config, inputs, job, work, execute)
    raise ValueError(f"Unknown stage: {stage}")


def run_stage(stage, config, inventory, work, inputs):
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    job = work / "job"
    job.mkdir()  # Never consume stale worker output, including after a failed run.
    check_inventory(inventory)
    runtime = runtime_versions(config["python"], config["blender"], config.get("video_tools", list(VIDEO_TOOLS)))
    if runtime != inventory["runtime"]:
        raise ValueError("Worker runtime versions changed since recipe preparation")
    input_hashes = {name: digest(path) for name, path in inputs.items()}
    root = Path(config["bundle"])
    setting = read(config["preset"])
    python, blender = config["python"], config["blender"]
    started, commands = time.monotonic(), []

    def execute(argv):
        argv = [str(v) for v in argv]
        commands.append(argv)
        with (work / "worker.log").open("a", encoding="utf-8") as log:
            # Workers read JSON and text without naming an encoding; UTF-8 mode keeps
            # Windows from decoding them with the ANSI code page.
            completed = subprocess.run(argv, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"})
        if completed.returncode:
            raise RuntimeError(f"Worker exited {completed.returncode}; see {work / 'worker.log'}")

    cli = [python, root / "dance_tool.py", "--preset", config["preset"], "--python", python,
           "--blender", blender, "--threads", str(config["threads"])]
    sources = _dispatch_stage(stage, config, setting, root, python, blender, cli, inputs, job, work, execute)
    for name, source in sources.items():
        copy_artifact(source, work / OUTPUTS[stage][name])
    check_inventory(inventory)
    if any(digest(inputs[name]) != expected for name, expected in input_hashes.items()):
        raise ValueError("A stage input changed during execution")
    receipt = {"schema": "model3d-dance-stage/0.1", "stage": stage, "status": "executed",
               "visual_review_required": True, "runtime": runtime, "commands": commands,
               "input_sha256": input_hashes, "inventory_checked_before_and_after": True,
               "seconds": round(time.monotonic() - started, 3), "outputs": {
                   name: {"file": filename, "sha256": digest(work / filename), "bytes": (work / filename).stat().st_size}
                   for name, filename in OUTPUTS[stage].items()}}
    write(work / "stage_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--input", action="append", default=[])
    args = parser.parse_args()
    for path, expected in ((args.config, args.config_sha256), (args.inventory, args.inventory_sha256)):
        if digest(path) != expected:
            raise ValueError(f"Connector configuration changed: {path}")
    inputs = {name: Path(path).resolve(strict=True) for name, path in (v.split("=", 1) for v in args.input)}
    result = run_stage(args.stage, read(args.config), read(args.inventory), args.work, inputs)
    print(json.dumps({"stage": args.stage, "seconds": result["seconds"], "outputs": list(result["outputs"])}))


if __name__ == "__main__":
    main()
