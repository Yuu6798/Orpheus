"""Re-use the same two FX camera moves on an image and a model3d stage.

The default run needs only the fx and model3d extras. A trusted rigged .blend
and an explicit Blender executable opt in to the stage render.
"""

import argparse
import json
import math
import shutil
from pathlib import Path

from model3d import contracts, executor
from model3d.io import ToolError, safe_path
from PIL import Image, ImageDraw

from mv_pipeline.creation import demo_directory
from mv_pipeline.dance import passes
from mv_pipeline.fx import sequence_camera3d, sequence_render
from mv_pipeline.gate import faces
from mv_pipeline.io import PipelineError, atomic_json


def prepare_image(root, image, size):
    if image:
        if image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            raise PipelineError("背景は PNG か JPEG にしてください")
        target = root / ("plate" + image.suffix.lower())
        shutil.copyfile(image, target)
        with Image.open(target) as src:
            return target, src.size
    target = root / "plate.png"
    w, h = size
    canvas = Image.new("RGB", size, "#192341")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, h * 0.6, w, h], fill="#22505f")
    for i in range(-6, 7):
        draw.line([w / 2, h / 2, w * (0.5 + i / 3), h], fill="#72bcb8")
    for i in range(1, 6):
        draw.line([0, h * (0.5 + 0.5 / i), w, h * (0.5 + 0.5 / i)], fill="#72bcb8")
    for i, color in enumerate(["#d89a68", "#f5d196", "#e17b67"]):
        x = w * (0.22 + i * 0.28)
        draw.ellipse([x - h * 0.08, h * 0.21, x + h * 0.08, h * 0.37], fill=color)
    canvas.save(target)
    return target, size


def timeline(root, plate, output, frames, second_y):
    fps = output["fps"]
    cuts = []
    for i, (start, end, a, b) in enumerate([(0, frames // 2, 1.0, 1.10), (frames // 2, frames, 1.35, 1.12)]):
        name = f"shot-{i+1}.json"
        duration = (end - start) / fps
        camera = {"frame": "source", "plate": "full", "clamp": True, "keys": [
            {"t": 0, "zoom": a, "center": [0.5, second_y if i else 0.5]},
            {"t": duration, "zoom": b, "center": [0.52 - 0.04 * i, 0.49]},
        ]}
        atomic_json(root / name, {"schema_version": "fx-shot/0.3", "assets": {"base": plate.name},
                                  "output": output, "camera": camera, "duration_s": duration})
        cuts.append({"spec": name, "start": start / fps})
    path = root / "timeline.json"
    atomic_json(path, {"schema_version": "fx-timeline/0.2", "output": output,
                       "duration_s": frames / fps, "shots": cuts})
    return path


def check_image_boxes(path, boxes):
    """Include the same source rectangles in both cuts, before any render."""
    folder = path.parent / "framing"
    folder.mkdir()
    extra = folder / "boxes.json"
    atomic_json(extra, {"schema_version": "gate-boxes/0.1", "boxes": [
        {"shot": shot, "box": box, "role": "main", "estimated": False, "label": f"box-{i+1}"}
        for shot in (0, 1) for i, box in enumerate(boxes)
    ]})
    result = faces.write(path, folder, extra_path=extra)
    if result["frames_with_cut"]:
        first = result["cut_shots"][0]
        raise PipelineError(
            f"描画前に停止。ショット {first['shot'] + 1} の {first['first_cut_t']} 秒から背景の指定枠が切れます。"
            f"枠・出力寸法・--second-y を確認してください。全件: {result['report']}"
        )
    return result["report"]


def room_geometry(room, source_height):
    # A coarse floor grid stretches the texture near the horizon. Bound the
    # row count using the source height, not the output resolution.
    horizon, origin = room["center_px"][1], room["origin_px"][1]
    wall = (horizon + origin) / 2
    start = round(wall)
    if not horizon < start < origin:  # rows take integers, wall_px can be fractional
        return {**room, "wall_px": wall}
    rows = [start, 2 * source_height, max(1, round(source_height / 256))]
    return {**room, "wall_px": start, "floor": {"rows": rows}}


def recipe(root, plate, plan, args, source_height):
    inputs = {"plan": {"path": "shots.json"}}
    steps = []
    rate, count = plan["fps"], plan["frames"]
    dance = plan["dance"]
    rig = {"bone_prefix": ""}
    if args.armature:
        rig["armature"] = args.armature
    if args.blend:
        inputs.update(actor={"path": str(args.blend.resolve())}, image={"path": plate.name})
        names = list(dict.fromkeys([args.hips, *args.watch_bone]))
        steps.extend([
            {"id": "timing", "operation": "plan.retime",
             "parameters": {"fps": rate, "frames": count, "motion_fps": dance["fps"], "start": dance["frame0"]},
             "outputs": {"track": "input-track.json"}},
            {"id": "pose", "operation": "motion.bone_path",
             "inputs": {"blend": "$inputs.actor", "track": "$steps.timing.track"},
             "parameters": {**rig, "bones": names, "points": {"hips": [{"bone": args.hips, "at": 0}]}},
             "outputs": {"path": "bones.json"}},
        ])
        bones = "$steps.pose.path"
    else:
        # A stationary reference, explicitly separate from animation measurements.
        first = dance["frame0"]
        atomic_json(root / "origin.json", {"schema_version": "model3d-bone-path/0.1", "unit": "m",
                    "frames": [first, first + count * dance["fps"] / rate],
                    "bones": {}, "points": {"hips": [[0, 0, 0.9], [0, 0, 0.9]]}})
        inputs["origin"] = {"path": "origin.json"}
        bones = "$inputs.origin"
    steps.append({"id": "camera", "operation": "plan.shots", "inputs": {"plan": "$inputs.plan", "bones": bones},
                  "parameters": {}, "outputs": {"cameras": "cameras.json", "track": "track.json", "report": "report.json"}})
    if args.blend:
        if args.watch_bone:
            watch = {name: {"point": name} for name in args.watch_bone}
            steps.append({"id": "bounds", "operation": "check.on_screen",
                          "inputs": {"cameras": "$steps.camera.cameras", "path": "$steps.pose.path"},
                          "parameters": {"points": watch, "margin": args.margin, "strict": True},
                          "outputs": {"report": "bounds.json"}})
        room = room_geometry(plan["room"], source_height)
        steps.extend([
            {"id": "set", "operation": "render.box_room", "inputs": {"blend": "$inputs.actor", "image": "$inputs.image"},
             "depends_on": ["bounds"] if args.watch_bone else ["camera"],
             "parameters": {**room, "collection": "camera_room",
                            **({"armature": args.armature} if args.armature else {})},
             "outputs": {"blend": "room.blend", "report": "room.json"}},
            {"id": "stage", "operation": "render.passes",
             "inputs": {"blend": "$steps.set.blend", "track": "$steps.camera.track", "cameras": "$steps.camera.cameras"},
             "parameters": {**rig, "resolution": plan["camera"]["resolution"], "format": "png",
                            "passes": ["room", "char", "shade", "disc"], "passes_dir": "images",
                            "room": {"collection": "camera_room"}, "dancer": {"bones": [args.hips]}},
             "outputs": {"passes": "passes.json", "report": "report.json", "cameras": "rendered.json"}},
        ])
    return {"schema_version": "model3d-recipe/0.1", "name": "image-to-stage", "inputs": inputs, "steps": steps}


def check_foreground(path):
    """The demo requires the room and the actor to be visible at the same time."""
    data = contracts.load("passes", path)
    edge_frames = 0
    for row in data["passes"]["char"]["frames"]:
        with Image.open(safe_path(data["directory"], row["file"])) as image:
            if "A" not in image.getbands():
                raise PipelineError(f"T={row['T']}: 人物の層にアルファがありません")
            alpha = image.getchannel("A")
            lo, hi = alpha.getextrema()
            box = alpha.getbbox()
            if box and (box[0] == 0 or box[1] == 0 or
                        box[2] == image.width or box[3] == image.height):
                edge_frames += 1
        if lo == 255:
            raise PipelineError(f"T={row['T']}: 人物の層が背景を全面で隠します。モデルの元の舞台を非表示にしてください")
        if hi == 0:
            raise PipelineError(f"T={row['T']}: 人物の層が透明です。モデルの位置と表示設定を確認してください")
    return edge_frames


def _validate_run_args(args):
    if bool(args.blend) != bool(args.blender):
        raise PipelineError("3D の実描画には --blend と --blender を一緒に指定してください")
    if any(p is not None and not p.is_file() for p in (args.image, args.blend, args.blender)):
        raise PipelineError("入力画像・モデル・実行ファイルの場所を確認してください")
    if args.frames < 2 or any(n < 64 or n % 2 for n in args.size) or not 0 < args.fps <= 120:
        raise PipelineError("2 コマ以上、出力寸法は 64 以上の偶数、fps は 0 より大きく 120 以下にしてください")
    if not 0 <= args.second_y <= 1:
        raise PipelineError("--second-y は 0 以上 1 以下にしてください")
    for x0, y0, x1, y1 in args.keep_box:
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise PipelineError("--keep-box は元画像上の左、上、右、下を 0〜1 で指定してください")
    if not 0 < args.stand_x < 1:
        raise PipelineError("--stand-x は 0 と 1 の間の値にしてください")
    if args.floor_gap is not None and not 0 < args.floor_gap < 0.5:
        raise PipelineError("--floor-gap は 0 と 0.5 の間の値にしてください")
    if args.watch_bone and not args.blend:
        raise PipelineError("--watch-bone には --blend と --blender が必要です")
    if args.margin is not None and (not args.watch_bone or not 0 <= args.margin < 0.5):
        raise PipelineError("--margin は --watch-bone と一緒に、0 以上 0.5 未満で指定してください")
    if args.margin is None:
        args.margin = 0.02


def run(args):
    _validate_run_args(args)
    root = demo_directory(args.out).resolve()
    plate, (w, h) = prepare_image(root, args.image, args.size)
    width, height = args.size
    path = timeline(root, plate, {"width": width, "height": height, "fps": args.fps}, args.frames, args.second_y)
    cover = max(width / w, height / h)
    x = w / 2 + (args.stand_x - 0.5) * width / cover
    # In portrait, reserve horizontal room for the hands as well as head room.
    gap = args.floor_gap if args.floor_gap is not None else min(0.30, 0.365 * width / height)
    info = sequence_camera3d.create(path, root / "shots.json", motion_fps=args.motion_fps, frame0=args.frame0,
                                     origin_px=[x, h / 2 + gap * height / cover])
    if args.keep_box:
        info["framing"] = check_image_boxes(path, args.keep_box)
    plan = contracts.load("shot-plan", root / "shots.json")
    atomic_json(root / "recipe.json", recipe(root, plate, plan, args, h))
    preview = sequence_render.render_run(path, quiet=True)
    if not preview["technical_pass"]:
        raise PipelineError("2D の描画結果を確認してください")
    tools = {"blender": str(args.blender.resolve())} if args.blender else {}
    result = executor.run_recipe(root / "recipe.json", root / "runs", tools=tools)
    if result["status"] != "succeeded":
        if result["steps"].get("bounds", {}).get("status") == "failed":
            first = str(result["error"]).split("; ", 1)[0]
            detail = Path(result["run_dir"]) / "bounds" / "bounds.json"
            if detail.is_file():
                raise ToolError(f"舞台の描画前に停止。{first}。--stand-x または --floor-gap を調整してください。全件: {detail}")
        raise ToolError(f"model3d: {result['error']}。記録: {result['run_dir']}")
    outputs = result["steps"]["camera"]["artifacts"]
    track = contracts.load("stage-track", outputs["track"])
    if len(track["frames"]) != args.frames or any(
        row["T"] != i + 1 or not math.isclose(row["f"], args.frame0 + i * plan["dance"]["fps"] / args.fps)
        for i, row in enumerate(track["frames"])
    ):
        raise PipelineError("2D と 3D のコマの並びが一致しません")
    summary = {**info, "preview": preview["video"], "cameras": str(outputs["cameras"]),
               "track": str(outputs["track"]), "stage": None}
    if args.watch_bone:
        summary["bounds"] = str(result["steps"]["bounds"]["artifacts"]["report"])
    if args.blend:
        layers = Path(result["steps"]["stage"]["artifacts"]["passes"])
        summary["edge_frames"] = check_foreground(layers)
        spec = {"schema_version": "dance-passes/0.1", "passes": layers.relative_to(root).as_posix(),
                "floor_shadow": {"strength": 0.45, "sigma": 13},
                "figure": {"light": [1, 0.97, 0.93], "shadow": [0.56, 0.60, 0.77], "face_smooth": 0}}
        atomic_json(root / "composite.json", spec)
        stage = passes.render_run(root / "composite.json", quiet=True)
        if not stage["technical_pass"]:
            raise PipelineError("3D の合成結果を確認してください")
        summary["stage"] = stage["variants"]["dance"]["path"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--size", type=int, nargs=2, default=[320, 180])
    parser.add_argument("--fps", type=float, default=24)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--hips", default="Hips")
    parser.add_argument("--armature")
    parser.add_argument("--watch-bone", action="append", default=[], help="check the bone head before drawing the room (repeatable)")
    parser.add_argument("--margin", type=float, help="fraction of each edge to keep clear for --watch-bone (default: 0.02)")
    parser.add_argument("--keep-box", type=float, nargs=4, action="append", default=[], metavar=("L", "T", "R", "B"),
                        help="keep this rectangle in view in both shots (0..1 of image, repeatable)")
    parser.add_argument("--second-y", type=float, default=0.46, help="second shot's starting centre Y (0..1 of image)")
    parser.add_argument("--stand-x", type=float, default=0.5, help="performer position in the initial view, 0 to 1")
    parser.add_argument("--floor-gap", type=float, help="horizon to ground contact, as a fraction of view height")
    parser.add_argument("--frame0", type=float, default=1.0)
    parser.add_argument("--motion-fps", type=float)
    try:
        summary = run(parser.parse_args())
    except (ToolError, PipelineError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
