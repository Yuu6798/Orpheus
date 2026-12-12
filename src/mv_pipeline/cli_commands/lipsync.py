"""Sample singing cues into weights and an optional transparent mouth layer."""
from ..io import atomic_json, read_json
from ..lipsync import LipSync
from ._sequence import add_frame_args, new_sequence


def _lipsync_parser(commands):
    parser = commands.add_parser("lipsync", help="歌唱のリップシンク（口形の重み・透過連番）",
                                 description="歌唱の発音時刻から五母音と閉口を補間し、口形の重みと任意の透過PNG連番を作る。")
    add_frame_args(parser)
    parser.add_argument("--strength", type=float, default=1.0, help="vowel articulation, 0 to 1")
    parser.add_argument("--mouth", nargs=5, type=int, metavar=("W", "H", "X", "Y", "SIZE"),
                        help="also draw a simple mouth on a W x H canvas (mouth-corner midpoint X Y, width SIZE in pixels)")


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
    if args.mouth:
        from PIL import Image
        width, height, x, y, size = args.mouth
        if not (0 < width <= 8192 and 0 < height <= 8192 and 4 <= size <= max(width, height)
                and 0 <= x < width and 0 <= y < height):
            raise ValueError("--mouth needs canvas sides 1..8192, an inside anchor and size 4..max(W,H)")
    with new_sequence(args) as run:
        if args.mouth:
            (run / "mouth").mkdir()
        samples = []
        for index in range(args.frames):
            weights = voice.weights(index / args.fps, strength=args.strength)
            samples.append(weights)
            if args.mouth:
                frame = Image.new("RGBA", (width, height))
                frame.alpha_composite(_mouth(weights, size), (x - size // 2, y - round(.32 * size)))
                frame.save(run / "mouth" / f"{index:06d}.png")
        atomic_json(run / "weights.json", {"fps": args.fps, "frames": samples})
    return {"weights": str(args.out / "weights.json"), "mora": len(notes), "frames": args.frames,
            "fps": args.fps, "layer": str(args.out / "mouth") if args.mouth else None}
