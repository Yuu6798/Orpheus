"""Fixed frame clock and all-or-nothing publication for generated layers."""
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def add_frame_args(parser):
    parser.add_argument("timing", type=Path, help="UTF-8 JSON with checked cue times in seconds")
    parser.add_argument("--fps", required=True, type=float, help="frames per second")
    parser.add_argument("--frames", required=True, type=int, help="output frame count, from frame 0")
    parser.add_argument("--out", required=True, type=Path, help="new output directory (must not exist)")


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
