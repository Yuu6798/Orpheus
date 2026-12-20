"""Optional private two-panel review. Use verified presentation frames, never independent players."""

import contextlib
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .motion import sha256
from .video import checked_decoder, images

LEFT, RIGHT = "#5de0cb", "#ffc47b"
INK = "#101824"
TOP, BOTTOM = 54, 62


def layout(pixels):
    w, h = pixels
    scale = min(800 / h, 960 / w)
    return [max(2, 2 * round(x * scale / 2)) for x in pixels]


def skeleton(size, pixels, model, i):
    w, h = size
    scale = 2 * w / pixels[0], 2 * h / pixels[1]
    image = Image.new("RGB", (w * 2, h * 2), "#182534")
    pen = ImageDraw.Draw(image)
    for y in range(0, h * 2, 80):
        pen.line((0, y, w * 2, y), fill="#223345")
    points = {
        k: ((v[i].x + 0.5) * scale[0], (v[i].y + 0.5) * scale[1])
        for k, v in model.items()
        if v[i].counted and v[i].x is not None
    }

    def connect(keys, color):
        for a, b in zip(keys, keys[1:]):
            if a in points and b in points:
                pen.line((points[a], points[b]), fill=color, width=10)

    root = "hip" if "hip.L" in model else "thigh"
    for joint in ("shoulder", root):
        connect([joint + ".L", joint + ".R"], "#9dabbc")
    for side, color in ((".L", RIGHT), (".R", "#82aaff")):
        chain = ("wrist", "elbow", "shoulder", root, "knee", "ankle", "toe")
        connect([key + side for key in chain], color)
        connect(["eye", "shoulder" + side], "#9dabbc")
    for key, p in points.items():
        pen.circle(p, radius=14 if key == "eye" else 9, outline="#e1f0fc", fill=INK, width=4)
    return image.resize(size, Image.Resampling.LANCZOS)


def panels(sync, decoders, pixels, model, width, height):
    logo = ImageFont.load_default(size=18)
    time = ImageFont.load_default(size=19)
    second = "MODEL RENDER" if len(decoders) == 2 else "PROJECTED JOINTS"
    with contextlib.ExitStack() as stack:
        streams = []
        for decoder, frames, size in zip(decoders, (sync.frames, sync.model_frames), pixels):
            log = stack.enter_context(tempfile.TemporaryFile())
            count = frames[-1] + 1 - frames.start
            stream = images(decoder, count, size, log, first=frames.start)
            streams.append(stack.enter_context(contextlib.closing(stream)))
        for i, f in enumerate(sync.frames):
            image = Image.new("RGB", (2 * width, height + TOP + BOTTOM), INK)
            pen = ImageDraw.Draw(image)
            for side, (title, tint, frame) in enumerate(
                (("REFERENCE", LEFT, f), (second, RIGHT, sync.model_frames[i]))
            ):
                x = width * side
                if side < len(streams):
                    if side and i:
                        for _ in range(sync.model_frames.step - 1):
                            next(streams[side])
                    _, array = next(streams[side])
                    view = Image.fromarray(array[:, :, ::-1])
                else:
                    view = skeleton(pixels[1], sync.model_pixels, model, i)
                image.paste(view, (x + (width - view.width) // 2, TOP + (height - view.height) // 2))
                pen.rounded_rectangle((x + 18, 20, x + 29, 31), 3, fill=tint)
                pen.text((x + 41, 26), title, font=logo, fill=tint, anchor="lm")
                pen.text((x + 18, height + TOP + 28), f"F {frame:04}", font=time, fill="#f1f6ff", anchor="lm")
                rate = sync.fps if not side else sync.fps * sync.model_frames.step
                pen.text(
                    (x + width - 18, height + TOP + 28),
                    f"{float(frame / rate):.3f} s",
                    font=time,
                    fill="#bbcbe1",
                    anchor="rm",
                )
                pen.rectangle(
                    (x, image.height - 4, x + (i + 1) * width // len(sync.frames), image.height), fill=tint
                )
            yield image
        for stream in streams:
            next(stream, None)  # check decoder exits and reject extra samples


def encode_pair(path, files, sync, model):
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ValueError("install the optional Terpsichore video group for --movie") from exc
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve(strict=True)
    decoders, clocks = [], {}
    for name, frames, size in (
        ("video", sync.frames, sync.pixels),
        ("render", sync.model_frames, sync.model_pixels),
    ):
        if name in files:
            decoder, clock = checked_decoder(
                ffmpeg, files[name], frames[-1] + 1 - frames.start, size, sync.fps * frames.step, first=frames.start
            )
            decoders.append(decoder)
            clocks[name] = clock
    pixels = [layout(sync.pixels), layout(sync.model_pixels)]
    width = max(320, *(w for w, _ in pixels))
    height = max(h for _, h in pixels)
    clock = clocks["video"]
    start = float(clock["first_pts"] * Fraction(*clock["time_base"]) + sync.frames.start / sync.fps)
    duration = float(len(sync.frames) / sync.fps)
    size = [2 * width, height + TOP + BOTTOM]
    # The first video PTS may be offset from the audio. Keep the source's timestamps until trimming.
    audio = f"atrim=start={start:.12f}:end={start + duration:.12f},asetpts=PTS-({start:.12f})/TB,aresample=48000:first_pts=0"
    args = [
        str(ffmpeg),
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{size[0]}x{size[1]}",
        "-framerate",
        str(sync.fps),
        "-i",
        "pipe:0",
        "-protocol_whitelist",
        "file,pipe",
        "-t",
        str(start + duration + 1),
        "-i",
        str(files["video"]),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-af",
        audio,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-g",
        "12",
        "-video_track_timescale",
        str(sync.fps.numerator),
        "-movflags",
        "+faststart",
        "-n",
        str(path),
    ]
    with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as process:
        try:
            if process.stdin is None:
                raise ValueError("comparison encoder is unavailable")
            with contextlib.closing(panels(sync, decoders, pixels, model, width, height)) as stream:
                for image in stream:
                    process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait(timeout=900):
                raise ValueError("comparison encoding failed")
        finally:
            if process.poll() is None:
                process.terminate()
    _, clocks["output"] = checked_decoder(ffmpeg, path, len(sync.frames), size, sync.fps)
    return {
        "clocks": clocks,
        "decoder_sha256": sha256(ffmpeg),
        "right": "render" if "render" in files else "projection",
        "panel": [width, height],
        "top": TOP,
        "size": size,
        "images": pixels,
        "audio": "source_if_present",
    }
