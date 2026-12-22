"""Sample singing cues into weights and an optional transparent mouth layer."""
import math
from pathlib import Path

from ..io import atomic_json, read_json
from ..lipsync import LipSync
from ..mouth_sprites import Cel, Sprites, draw
from ..mouth_track import MouthPose, MouthTrack
from ._sequence import add_frame_args, new_sequence, write_frames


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
    parser.add_argument("--sprites", type=Path, metavar="DIR",
                        help="描いた口の絵を使う（A・I・U・E・O・M・rest の PNG。行の expression で下位フォルダを選ぶ）")
    parser.add_argument("--sprite-hold", type=int, default=2, help="口の絵を続けて出す最小のコマ数（既定 2。閉口はすぐ出す）")
    parser.add_argument("--track", help="同時に歌うパートのうち、口を作るパート（行の track）")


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


def _place(frame, weights, pose, cel=None):
    """Rotate around the corners, not the cel center. Only resample the visible tile."""
    from PIL import Image

    if cel is not None:
        draw(frame, cel, pose)
        return
    x, y = pose.x, pose.y
    size = round(pose.width)
    cell = _mouth(weights, size)
    if pose.yaw or pose.pitch:
        draw(frame, Cel(cell, .5 * size, .32 * size, size), pose)
        return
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
    notes, sung = [], []
    if args.track is not None:
        rows = [row for row in rows if isinstance(row, dict) and row.get("track") == args.track]
        if not rows:
            raise ValueError(f"track が {args.track} の行がありません")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("mora"), list):
            raise ValueError(f"row {i}: expected a mora array")
        notes.extend(row["mora"])
        sung.append(row)
    try:
        voice = LipSync(notes)
    except ValueError as exc:
        names = {str(row.get("track")) for row in rows}
        raise ValueError(f"{exc}（パートが {len(names)} つあります。--track で 1 つを選んでください）" if len(names) > 1 else str(exc)) from exc
    canvas, pose_at = _placement(args)
    if args.sprites and not pose_at:
        raise ValueError("--sprites には口の位置（--mouth か --mouth-track）が必要です")
    sprites = Sprites(args.sprites, sung, hold=args.sprite_hold, strength=args.strength) if args.sprites else None
    with new_sequence(args) as run:
        samples = [voice.weights(i / args.fps, strength=args.strength) for i in range(args.frames)]
        if pose_at:
            (run / "mouth").mkdir()

            def draw(frame, index):
                pose = pose_at(index)
                cel = sprites.pick(samples[index], index / args.fps) if sprites else None
                if pose is not None:
                    _place(frame, samples[index], pose, cel)

            write_frames(run / "mouth", canvas, args.frames, draw)
        atomic_json(run / "weights.json", {"fps": args.fps, "frames": samples})
    tracks = sorted({str(row["track"]) for row in sung if row.get("track")})
    return {"weights": str(args.out / "weights.json"), **({"merged_tracks": tracks} if len(tracks) > 1 else {}), "mora": len(notes), "frames": args.frames,
            "fps": args.fps, "layer": str(args.out / "mouth") if pose_at else None,
            **({"sprites": sprites.summary()} if sprites else {}),
            **({"hidden_frames": hidden} if (hidden := sum(pose_at(i) is None for i in range(args.frames)) if pose_at else 0) else {})}
