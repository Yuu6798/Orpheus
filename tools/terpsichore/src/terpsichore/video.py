"""Optional offline CPU observations. Models are explicit local files, never fetched by this tool."""

import contextlib
import importlib
import importlib.metadata
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .ffmpeg_tool import resolve
from .motion import numeric, sha256


def find_ffmpeg(purpose):
    path, reasons = resolve()
    if path is None:
        raise ValueError(
            f"no usable FFmpeg for {purpose}; run uv sync --locked --project tools/terpsichore "
            f"--group video, or set ORPHEUS_FFMPEG ({' / '.join(reasons)})"
        )
    return path


def check_clock(lines, n, pixels, fps):
    """Read decoded presentation timestamps. Keep the first frame at t=0, never resample."""
    pts = []
    tick = None
    w, h = pixels
    for line in lines:
        if "showinfo" not in line:
            continue
        time = re.search(r"config in time_base: (\d+/\d+)", line)
        if time:
            tick = Fraction(time[1])
        frame = re.search(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+).*?\bsar:(\d+)/(\d+)\s+s:(\d+)x(\d+)", line)
        if frame:
            index, stamp, a, b, width, height = map(int, frame.groups())
            if index != len(pts) or (a not in (0, b)) or width * h != height * w:
                raise ValueError(f"unexpected frame index or aspect ratio at frame {index + 1}")
            pts.append(stamp)
    if len(pts) != n or not tick:
        raise ValueError(f"expected {n} decoded timestamps, got {len(pts)}")
    for i in range(1, n):
        actual = tick * (pts[i] - pts[0])
        if pts[i] <= pts[i - 1] or abs(actual - i / fps) > min(tick, Fraction(1, 4) / fps):
            raise ValueError(f"variable or mismatched frame clock at frame {i + 1}")
    return {"time_base": [tick.numerator, tick.denominator], "first_pts": pts[0], "last_pts": pts[-1]}


def unmirror(points, width):
    """Map body, feet and hands back to the visible subject. Facial points are unused."""
    result = points.copy()
    result[:, 0] = width - 1 - result[:, 0]
    result[1:17] = result[1:17].reshape(-1, 2, 4)[:, ::-1].reshape(-1, 4).copy()
    if len(points) == 133:
        result[17:23] = result[17:23].reshape(2, 3, 4)[::-1].reshape(-1, 4).copy()
        result[91:] = result[91:].reshape(2, 21, 4)[::-1].reshape(-1, 4).copy()
    return result


def predict(model, image, bbox, whole):
    result = model(image, [bbox.tolist()])
    if whole:
        xyz, score, _, xy = result
        z = xyz[0, :, 2]
    else:
        xy, score = result
        z = np.zeros(len(xy[0]))
    data = np.column_stack([xy[0], z, score[0]])
    if data.shape != (133 if whole else 17, 4) or not np.isfinite(data).all():
        raise ValueError("model did not produce the requested whole-body or body landmarks")
    return data


def models(files, ort, rtm):
    # Configure both libraries in a single-purpose CLI process. Restore the session factory even on error.
    create = ort.InferenceSession
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    def session(*args, **kwargs):
        return create(*args, **kwargs, sess_options=options)

    with patch.object(ort, "InferenceSession", session), contextlib.redirect_stdout(sys.stderr):
        return rtm.RTMPose(str(files["body_model"])), rtm.RTMPose3d(str(files["whole_model"]))


def checked_decoder(ffmpeg, path, n, pixels, fps, *, first=None):
    """Check every PTS up to the end of a cut. Without a cut, require the exact file length."""
    stop = n if first is None else first + n
    prefix = "" if first is None else f"trim=end_frame={stop},"
    decoder = [
        str(ffmpeg),
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-threads",
        "3",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-map",
        "0:v:0",
    ]
    with tempfile.TemporaryFile("w+", encoding="utf8", errors="replace") as log:
        checked = subprocess.run(
            [
                *decoder,
                "-vf",
                prefix + "showinfo=checksum=0",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(stop + 1),
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=log,
            timeout=900,
            check=False,
        )
        if checked.returncode:
            raise ValueError("could not decode the supplied video")
        log.seek(0)
        clock = check_clock(log, stop, pixels, fps)
    return decoder, clock


def images(decoder, n, pixels, log, *, first=None):
    prefix = "" if first is None else f"trim=start_frame={first}:end_frame={first + n},"
    w, h = pixels
    args = [
        *decoder,
        "-vf",
        prefix + f"scale={w}:{h}:flags=lanczos",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            if proc.stdout is None:
                raise ValueError("video decoder pipe unavailable")
            for i in range(n):
                buf = proc.stdout.read(w * h * 3)
                if len(buf) != w * h * 3:
                    raise ValueError(f"short video read at frame {i + 1}")
                yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            if proc.stdout.read(1) or proc.wait() != 0:
                raise ValueError("video decode failed or yielded extra frames")
        finally:
            if proc.poll() is None:
                proc.terminate()


def observe_video(files, n, pixels, fps, guides, flow_path, *, first=None):
    try:
        import cv2

        onnxruntime = importlib.import_module("onnxruntime")
        rtmlib = importlib.import_module("rtmlib")
    except ImportError as exc:
        raise ValueError("run uv sync --locked --project tools/terpsichore --group video first") from exc
    if any(files[k].suffix.lower() != ".onnx" for k in ("body_model", "whole_model")):
        raise ValueError("local ONNX model files are required")
    w, h = pixels
    boxes = np.broadcast_to([0, 0, w, h], (n, 2, 4))
    if "boxes" in guides:
        boxes = numeric(guides, "boxes", (n, 2, 4), integral=True)
        if (
            np.any(boxes[..., :2] < 0)
            or np.any(boxes[..., 2:] > [w, h])
            or np.any(boxes[..., :2] >= boxes[..., 2:])
        ):
            raise ValueError("crops must be inside the analysis image")
    ffmpeg = Path(find_ffmpeg("video observation"))
    decoder, clock = checked_decoder(ffmpeg, files["video"], n, pixels, fps, first=first)
    cv2.setNumThreads(2)
    body, whole = models(files, onnxruntime, rtmlib)
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setVariationalRefinementIterations(2)
    dis.setGradientDescentIterations(14)
    field = np.lib.format.open_memmap(flow_path, mode="w+", dtype=np.int16, shape=(n - 1, 2, h // 4, w // 4, 2))
    raw = np.empty((4, n, 17, 4))
    full = np.empty((2, n, 133, 4))
    previous = None
    with (
        tempfile.TemporaryFile() as log,
        contextlib.closing(images(decoder, n, pixels, log, first=first)) as frames,
    ):
        for i, frame in frames:
            for flip, view in enumerate((frame, np.ascontiguousarray(frame[:, ::-1]))):
                half = predict(body, view, boxes[i, flip], False)
                all_points = predict(whole, view, boxes[i, flip], True)
                raw[flip, i] = unmirror(half, w) if flip else half
                full[flip, i] = unmirror(all_points, w) if flip else all_points
                raw[flip + 2, i] = full[flip, i, :17]
            # The reference flow measurements use a quality-96 JPEG round trip.
            # Reproduce the sampling convention in memory, without saving image frames.
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise ValueError("could not prepare flow frame")
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError("could not decode flow frame")
            current = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                for j, (start, stop) in enumerate(((previous, current), (current, previous))):
                    # OpenCV accepts None to request an unseeded solve. An output array is treated as
                    # the initial estimate, despite the non-null annotation in the 5.1 stubs.
                    vectors = dis.calc(start, stop, None)  # ty: ignore[no-matching-overload]
                    grid = cv2.resize(vectors, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                    fixed = np.rint(grid * 32)
                    if not np.isfinite(fixed).all() or fixed.min() < -32768 or fixed.max() > 32767:
                        raise ValueError("flow outside 16-bit range")
                    field[i - 1, j] = fixed.astype(np.int16)
            previous = current
            if (i + 1) % 60 == 0 or i + 1 == n:
                print(f"observed {i + 1}/{n}", file=sys.stderr, flush=True)
    field.flush()
    versions = {
        k: importlib.metadata.version(k)
        for k in ("rtmlib", "onnxruntime", "opencv-python-headless", "imageio-ffmpeg")
    }
    return {"raw": raw, "full": full}, {"timestamps": clock, "versions": versions, "decoder_sha256": sha256(ffmpeg)}
