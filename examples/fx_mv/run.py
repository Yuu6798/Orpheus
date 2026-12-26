"""Synthetic fx lyric MV: timeline -> PNG captions -> overlay -> audio -> workflow.

Run from the repository root with a new output directory:
    uv run python examples/fx_mv/run.py projects/fx-mv-example

No browser, network, external model or real song is used. The known caption
intervals belong to this fixture, not a human review or a vocal measurement.
"""
import argparse
import contextlib
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mv_pipeline import cli, workflow
from mv_pipeline.io import PipelineError, atomic_json, read_json

DURATION = 8
FPS = 12
RATE = 48000
BPM = 120
TEXT = ("OPEN THE WINDOW", "FOLLOW THE LIGHT")
INTERVALS = ((0.5, 3.5), (4.5, 7.5))


def step(root, commands, name, *args):
    """Run the public CLI and retain the command and its actual stdout/stderr."""
    argv = [str(arg) for arg in args]
    stdout, stderr = io.StringIO(), io.StringIO()
    print(f"[{name}]", file=sys.stderr, flush=True)
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli.main(argv)
    folder = root / "work/example"
    (folder / f"{name}.stdout").write_text(stdout.getvalue(), encoding="utf-8")
    (folder / f"{name}.stderr").write_text(stderr.getvalue(), encoding="utf-8")
    commands.append({"step": name, "argv": ["mv", *argv], "exit_code": code})
    atomic_json(folder / "commands.json", commands)
    if code:
        raise PipelineError(f"{name} failed ({code}): {stderr.getvalue().strip()}")
    try:
        return json.loads(stdout.getvalue())
    except ValueError:
        return stdout.getvalue().strip()


def fixtures(root, width, height):
    """Generate an exact-length signal, fictional text and two geometric images."""
    t = np.arange(DURATION * RATE) / RATE
    pulse = 0.2 + 0.8 * np.exp(-12 * (t % (60 / BPM)))
    left = 0.08 * pulse * np.sin(2 * np.pi * 220 * t)
    right = 0.08 * pulse * np.sin(2 * np.pi * 330 * t)
    with wave.open(str(root / "song.wav"), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes((np.stack([left, right], axis=1) * 32767).astype("<i2").tobytes())
    (root / "lyrics.txt").write_text("\n".join(TEXT) + "\n", encoding="utf-8")
    images = root / "images"
    images.mkdir()
    for index, color in enumerate(((20, 42, 64), (56, 33, 48)), 1):
        image = Image.new("RGB", (width, height), color)
        draw = ImageDraw.Draw(image)
        draw.rectangle((width * .2, height * .12, width * .8, height * .65),
                       fill=(112, 166, 189) if index == 1 else (225, 170, 92))
        draw.line((width / 2, height * .12, width / 2, height * .65), fill=color, width=max(2, width // 80))
        image.save(images / f"{index:02d}.png")


def caption_frames(root, props):
    """Draw each line separately so the alpha measurement has unambiguous IDs."""
    width, height = props["width"], props["height"]
    font = ImageFont.load_default(size=max(9, min(height // 11, width // 23)))
    frames = []
    for row in props["lines"]:
        folder = root / "lyric_frames" / row["id"]
        folder.mkdir(parents=True)
        visible = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(visible)
        if height > width:
            box = (width * .16, height * .65, width * .84, height * .77)
        else:
            box = (width * .07, height * .72, width * .93, height * .89)
        draw.rectangle(box, fill=(0, 0, 0, 160))
        draw.text((width / 2, (box[1] + box[3]) / 2), row["display"], font=font, anchor="mm", fill=(255, 255, 255, 255))
        hidden = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        for frame in range(props["duration_frames"]):
            image = visible if row["start_frame"] <= frame < row["end_frame"] else hidden
            image.save(folder / f"frame-{frame:04d}.png")
        frames.append({"id": row["id"], "path": folder})
    return frames


def prepare(root, width=320, height=180):
    root = Path(root).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise PipelineError("Use a new or empty directory; existing work is never replaced")
    if width < 128 or height < 72 or width % 2 or height % 2:
        raise PipelineError("Use even dimensions of at least 128 x 72")
    (root / "work/example").mkdir(parents=True)
    commands = []
    fixtures(root, width, height)
    step(root, commands, "init", "init", root / "lyrics", "--audio", root / "song.wav", "--lyrics", root / "lyrics.txt",
         "--duration", DURATION, "--width", width, "--height", height, "--fps", FPS)
    analysis = read_json(root / "lyrics/analysis.json")
    rows = [{"id": row["id"], "text": row["text"], "start_s": start, "end_s": end}
            for row, (start, end) in zip(analysis["lyrics"], INTERVALS, strict=True)]
    atomic_json(root / "lines.json", [{"text": row["text"], "start": row["start_s"]} for row in rows])
    step(root, commands, "line-table", "gate", "lines", root / "lines.json", root / "line-check")
    atomic_json(root / "timings.json", {"audio_sha256": analysis["audio"]["sha256"], "lyrics": rows})
    atomic_json(root / "confirmed.json", [{"text": row["text"], "start": row["start_s"]} for row in rows])
    atomic_json(root / "work/example/fixture-review.json", {
        "synthetic_fixture": True, "contains_singing": False, "human_review": "not_performed", "accepted": False,
        "beats": {"bpm": BPM, "offset_s": 0, "basis": "Known pulse envelope in the generated audio; no beat estimation."},
        "basis": "Known display intervals of this generated fixture; no vocal measurement or human acceptance.",
        "warning": "For real songs, review the audio before applying timing edits. gate lines estimates stay estimates."})
    step(root, commands, "fixture-timings", "apply-edits", root / "lyrics", root / "timings.json")
    step(root, commands, "props", "export", "remotion-props", root / "lyrics", "--out", root / "props.json", "--no-storyboard")
    frames = caption_frames(root, read_json(root / "props.json"))
    for index in (1, 2):
        step(root, commands, f"shot-{index}", "fx", "quick", root / f"images/{index:02d}.png", root / f"shots/{index:02d}",
             "--size", f"{width}x{height}", "--seconds", 4, "--fps", FPS, "--json")
    step(root, commands, "timeline-new", "fx", "timeline", "new", root / "shots/01/shot.json", root / "shots/02/shot.json",
         "--starts", "0,4", "--duration", DURATION, "--out", root / "timeline.json", "--transition", "xfade:0.25", "--crf", 12, "--json")
    timeline = read_json(root / "timeline.json")
    timeline["beats"] = {"bpm": BPM, "offset_s": 0, "beats_per_bar": 4, "count": int(DURATION * BPM / 60) + 1}
    atomic_json(root / "timeline.json", timeline)
    step(root, commands, "timeline-plan", "fx", "timeline", "plan", root / "timeline.json")
    step(root, commands, "workflow-plan", "workflow", "plan", root / "timeline.json", "--purpose", "fx-timeline", "--lyrics")
    frame_args = [value for row in frames for value in ("--frames", f"{row['path']}:{row['id']}")]
    step(root, commands, "lyric-timeline", "gate", "timeline", *frame_args, "--lyrics", root / "props.json", "--layer", "band",
         "--out", root / "lyric-timeline.json")
    atomic_json(root / "layers.json", {"schema_version": "fx-overlay-layers/0.1",
               "layers": [{"path": row["path"].relative_to(root).as_posix(), "first_frame": 0, "missing": "error"} for row in frames]})
    return {"project": str(root), "plan": str(root / "workflow.json"), "synthetic_fixture": True,
            "contains_singing": False, "accepted": False, "commands": commands}


def finish(result):
    root, commands = Path(result["project"]), result["commands"]
    rendered = step(root, commands, "timeline-render", "fx", "timeline", "render", root / "timeline.json", "--out", root / "fx_runs", "--quiet")
    timeline_run = Path(rendered["run_dir"])
    overlaid = step(root, commands, "overlay", "overlay", "--base", timeline_run / "timeline.mp4", "--layers", root / "layers.json",
                    "--out", root / "overlay_runs", "--crf", 18, "--quiet")
    overlay_run = Path(overlaid["run_dir"])
    delivered = step(root, commands, "deliver", "deliver", "join", overlay_run / "overlay.mp4", "--out", root / "master.mp4",
                     "--audio", root / "song.wav")
    measured = read_json(root / "lyric-timeline.json")
    background = read_json(timeline_run / "timeline.json")
    for key in ("clips", "seams", "flashes", "seam_info", "flash_info", "beats", "interval"):
        if key in background:
            measured[key] = background[key]
    atomic_json(root / "gate-timeline.json", measured)
    atomic_json(root / "gate.json", {"timeline": "gate-timeline.json", "measured_lines": "line-check/lines_measured.json",
               "confirmed": "confirmed.json", "video": "master.mp4", "master": "master.mp4", "lyric_layer": "band", "tail": {}})
    step(root, commands, "gate", "gate", "check", root / "gate.json")
    step(root, commands, "sheet", "sheet", root / "master.mp4", "--out", root / "sheet.jpg", "--at", 1, 3, 5, 7)
    atomic_json(root / "fx-evidence.json", {
        "schema_version": "orpheus-fx-evidence/0.1", "audio": "song.wav",
        "timeline_run": timeline_run.relative_to(root).as_posix(),
        "overlay_run": overlay_run.relative_to(root).as_posix(), "deliver": "master.deliver.json",
        "gate_config": "gate.json", "lyrics_project": "lyrics"})
    if not (rendered["technical_pass"] and overlaid["technical_pass"] and delivered["technical_pass"]):
        raise PipelineError("A synthetic rendering stage did not pass its technical checks")
    result.update(video=str(root / "master.mp4"), technical_pass=True, evidence=str(root / "fx-evidence.json"))
    return result


def run(root, width=320, height=180, prepare_only=False):
    result = prepare(root, width, height)
    if not prepare_only:
        finish(result)
    root = Path(result["project"])
    report_dir = root / "work/workflow-check"
    report = workflow.check(result["plan"], out=report_dir)
    result.update(workflow=report["overall"], workflow_report=str(report_dir / "workflow_report.json"), prepared_only=prepare_only)
    atomic_json(root / "work/example/result.json", {key: value for key, value in result.items() if key != "commands"})
    if not prepare_only and report["overall"] != "complete":
        raise PipelineError(f"Synthetic fx workflow is {report['overall']}; inspect {report_dir}")
    return {key: value for key, value in result.items() if key != "commands"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="new or empty output directory")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--prepare-only", action="store_true", help="do not render; the workflow stays incomplete")
    args = parser.parse_args(argv)
    try:
        result = run(args.project, args.width, args.height, args.prepare_only)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (PipelineError, OSError, ValueError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
