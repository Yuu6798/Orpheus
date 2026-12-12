"""Sample singing cues into weights and an optional transparent mouth layer."""
import math
from pathlib import Path

from ..io import atomic_json, read_json
from ..lipsync import LipSync
from ..mouth_track import MouthPose, MouthTrack
from ._sequence import add_frame_args, new_sequence


def _lipsync_parser(commands):
    parser = commands.add_parser("lipsync", help="歌唱のリップシンク（口形の重み・透過連番）",
                                 description="歌唱の発音時刻から五母音と閉口を補間し、口形の重みと任意の透過PNG連番を作る。")
    add_frame_args(parser)
    parser.add_argument("--strength", type=float, default=1.0, help="vowel articulation, 0 to 1")
    layer = parser.add_mutually_exclusive_group()
    layer.add_argument("--mouth", nargs=5, type=int, metavar=("W", "H", "X", "Y", "SIZE"),
                       help="also draw a simple mouth on a W x H canvas (mouth-corner midpoint X Y, width SIZE in pixels)")
    layer.add_argument("--mouth-track", type=Path,
                       help="draw on a moving face using JSON size, fps and keys [frame, x, y, width, angle]")


def _mouth(weights, width):
    """Reference cel on transparent RGBA. All poses share the same midpoint between corners."""
    from PIL import Image, ImageDraw

    # width, jaw, visible teeth. Rest and M differ in width, even with lips sealed.
    poses = {"A": (.91, .51, .83), "I": (1, .105, 1), "U": (.47, .17, .16),
             "E": (.99, .29, 1), "O": (.60, .43, .23), "M": (.75, 0, 0)}
    total = sum(weights.values())
    w, jaw, teeth = (sum(weights[k] * v[j] for k, v in poses.items()) / max(total, 1)
                     for j in range(3))
    w += .9 * max(0, 1 - total)
    scale = min(4, max(1, 2048 // width))
    size = width * scale
    cell = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(cell)
    ink = "#291329"
    cx, y = size / 2, size * .32
    half = .46 * size * w
    depth = size * jaw
    pen = max(1, round(size * .028))
    # Paired parabolas keep both corners joined as the jaw drops.
    def curve(height, span=1):
        return [(cx + half * x, y + height * (1 - x * x))
                for x in (span * (i / 16 - 1) for i in range(33))]
    if depth < pen:
        draw.line(curve(size * .015), fill=ink, width=pen)
    else:
        upper, lower = curve(-depth * .22), curve(depth * .78)
        lip = upper + lower[::-1]
        draw.polygon(lip, fill="#57152b")
        if depth > 3 * pen:
            draw.polygon(curve(depth * .50, .73) + curve(depth * .78, .73)[::-1], fill="#f77473")
        if teeth > .25:
            span = .90 * teeth
            draw.polygon(curve(-depth * .22, span) + curve(-depth * .22 + min(depth * .5, size * .08), span)[::-1],
                         fill="#fff9eb")
        draw.line(lip + [lip[0]], fill=ink, width=pen, joint="curve")
    return cell.resize((width, width), Image.Resampling.LANCZOS)


def _place(frame, weights, pose):
    """Rotate around the corners, not the cel center. Only resample the visible tile."""
    from PIL import Image

    x, y = pose.x, pose.y
    size = round(pose.width)
    cell = _mouth(weights, size)
    if not pose.angle and (x, y, pose.width) == (round(x), round(y), size):
        frame.alpha_composite(cell, (round(x) - size // 2, round(y) - round(.32 * size)))
        return
    # All four corners of the source square are < 1 width from the anchor.
    radius = math.ceil(pose.width) + 2
    left, top = max(0, int(x) - radius), max(0, int(y) - radius)
    right, bottom = min(frame.width, int(x) + radius), min(frame.height, int(y) + radius)
    theta = math.radians(pose.angle)
    c, s = math.cos(theta) * size / pose.width, math.sin(theta) * size / pose.width
    dx, dy = left - x, top - y
    # PIL wants the inverse transform from destination pixels into the source cel.
    inverse = (c, -s, .5 * size + c * dx - s * dy,
               s, c, .32 * size + s * dx + c * dy)
    tile = cell.transform((right - left, bottom - top), Image.Transform.AFFINE, inverse,
                          resample=Image.Resampling.BICUBIC)
    frame.alpha_composite(tile, (left, top))


def _placement(args):
    if args.mouth_track:
        track = MouthTrack(read_json(args.mouth_track), frames=args.frames, fps=args.fps)
        return track.size, track.sample
    if args.mouth:
        width, height, x, y, size = args.mouth
        if not (0 < width <= 8192 and 0 < height <= 8192 and 4 <= size <= max(width, height)
                and 0 <= x < width and 0 <= y < height):
            raise ValueError("--mouth needs canvas sides 1..8192, an inside anchor and size 4..max(W,H)")
        pose = MouthPose(x, y, size, 0)
        return (width, height), lambda _: pose
    return None, None


def lipsync_command(args):
    rows = read_json(args.timing)
    if not isinstance(rows, list) or not rows:
        raise ValueError("timing must be a non-empty array of rows with mora")
    notes = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("mora"), list):
            raise ValueError(f"row {i}: expected a mora array")
        notes.extend(row["mora"])
    voice = LipSync(notes)
    canvas, pose_at = _placement(args)
    with new_sequence(args) as run:
        if pose_at:
            from PIL import Image
            (run / "mouth").mkdir()
        samples = []
        for index in range(args.frames):
            weights = voice.weights(index / args.fps, strength=args.strength)
            samples.append(weights)
            if pose_at:
                frame = Image.new("RGBA", canvas)
                _place(frame, weights, pose_at(index))
                frame.save(run / "mouth" / f"{index:06d}.png")
        atomic_json(run / "weights.json", {"fps": args.fps, "frames": samples})
    return {"weights": str(args.out / "weights.json"), "mora": len(notes), "frames": args.frames,
            "fps": args.fps, "layer": str(args.out / "mouth") if pose_at else None}
