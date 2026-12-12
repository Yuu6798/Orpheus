"""Fixed frame clock and all-or-nothing publication for generated layers."""
import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def add_frame_args(parser):
    parser.add_argument("timing", type=Path, help="UTF-8 JSON with checked cue times in seconds")
    parser.add_argument("--fps", required=True, type=float, help="frames per second")
    parser.add_argument("--frames", required=True, type=int, help="output frame count, from frame 0")
    parser.add_argument("--out", required=True, type=Path, help="new output directory (must not exist)")


def _canvas_limit(size):
    """Bound live RGBA canvases, including the one being drawn."""
    pixels = size[0] * size[1]
    if pixels < 256 * 256:
        return 1
    return max(1, min(os.cpu_count() or 1, 5, (96 * 1024 * 1024) // (4 * pixels)))


def write_frames(output, size, count, draw, *, cached=None):
    """Draw on the caller thread and overlap lossless PNG encoding with the next frame.

    The temporary output directory must outlive the writers, even on error. Each
    worker owns one distinct canvas. Surface every failure before publication.
    """
    from PIL import Image

    def missing():
        for index in range(count):
            data = None if cached is None else cached(index)
            if data is None:
                yield index
            else:
                (output / f"{index:06d}.png").write_bytes(data)

    limit = min(_canvas_limit(size), count)
    if limit <= 1:
        for index in missing():
            with closing(Image.new("RGBA", size)) as frame:
                draw(frame, index)
                frame.save(output / f"{index:06d}.png")
        return

    def save(frame, path):
        try:
            frame.save(path)
        finally:
            frame.close()

    Image.preinit()  # Register PNG before the first concurrent save.
    pending = deque()
    with ThreadPoolExecutor(max_workers=limit - 1) as pool:
        for index in missing():
            frame = Image.new("RGBA", size)
            draw(frame, index)
            pending.append(pool.submit(save, frame, output / f"{index:06d}.png"))
            if len(pending) == limit:
                pending.popleft().result()
        for job in pending:
            job.result()


@contextmanager
def new_sequence(args):
    """Build beside the destination. A failed render cannot leave a partial sequence."""
    try:
        valid = (math.isfinite(args.fps) and args.fps > 0 and args.frames > 0
                 and math.isfinite(args.frames / args.fps))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("--fps and --frames must be finite and positive")
    with new_directory(args.out) as run:
        yield run


@contextmanager
def new_directory(out):
    """Publish a complete set of files under a new name."""
    if out.exists() or out.is_symlink():
        raise ValueError(f"--out already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".render-") as temp:
        layer = Path(temp) / "run"
        layer.mkdir()
        yield layer
        layer.rename(out)
