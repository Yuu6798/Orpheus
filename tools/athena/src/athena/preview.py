"""A plain drawing of a take: round limbs, the weapon and its trail. For judging a motion, not for showing it."""

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from .geometry import norm
from .skeleton import DIGITS, SIDES

VIEWS = {"front": (0, 9), "quarter": (38, 14), "side": (90, 9), "back": (180, 12), "top": (0, 86)}
BACK, GRID, SHADE = (24, 26, 34), (44, 48, 62), (12, 13, 18)
SKINS = ((222, 226, 238), (240, 178, 108), (150, 212, 168), (226, 140, 160), (140, 180, 236), (206, 170, 236),
         (216, 210, 140), (150, 214, 220))  # fmt: skip
STEEL, WOOD, SHEATH, TRAIL = (250, 222, 130), (176, 128, 84), (126, 82, 60), (255, 214, 120)
TRAIL_S, SMOOTH = 0.085, 3
FINGERS = [(f"{d}{i}", f"{d}{i + 1}") for d in DIGITS for i in (1, 2)]


class Camera:
    def __init__(self, view, centre, half, size):
        turn, rise = np.radians(VIEWS[view] if isinstance(view, str) else view)
        self.right = np.array([np.cos(turn), np.sin(turn), 0.0])
        self.ahead = np.array([-np.sin(turn) * np.cos(rise), np.cos(turn) * np.cos(rise), -np.sin(rise)])
        self.up = np.cross(self.right, self.ahead)
        self.centre, self.size = np.asarray(centre, float), size
        self.far = max(6.0, 4.5 * half)
        self.zoom = 0.5 * min(size) / half * self.far

    def __call__(self, points):
        """Pixels right and down, how many pixels a metre is there, and how far away it is."""
        v = np.asarray(points, float) - self.centre
        depth = np.maximum(self.far + v @ self.ahead, 0.3)
        scale = self.zoom / depth
        return (
            np.stack([self.size[0] / 2 + scale * (v @ self.right), self.size[1] / 2 - scale * (v @ self.up)], -1),
            scale,
            depth,
        )


def _frame_of(takes, frame, view, size):
    """Where to look at and how far around it, so that everybody and every weapon is in the picture."""
    points = []
    for take in takes.values():
        points.append(take.points[frame])
        if take.weapon is not None:
            points.append(take.blade([-1.0, 1.0])[frame])
    points = np.concatenate(points)
    low, high = points.min(axis=0), points.max(axis=0)
    centre, half = (low + high) / 2, max(0.5, 0.5 * float(np.max(high - low)))
    for _ in range(4):
        camera = Camera(view, centre, half, size)
        flat, _, _ = camera(points)
        low, high = flat.min(axis=0), flat.max(axis=0)
        off = ((low + high) - size) / 2 * camera.far / camera.zoom
        centre = centre + off[0] * camera.right - off[1] * camera.up
        half *= float(np.max((high - low) / (0.84 * np.array(size))))
    return centre, max(half, 0.9)


def _limb(draw, a, b, ra, rb, colour):
    way = b - a
    far = float(np.hypot(*way))
    if far > 1e-6:
        side = np.array([-way[1], way[0]]) / far
        draw.polygon(
            [tuple(a + ra * side), tuple(b + rb * side), tuple(b - rb * side), tuple(a - ra * side)], fill=colour
        )
    for p, r in ((a, ra), (b, rb)):
        draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=colour)


def capsules(take, frame, colour):
    """Capsules of one fighter: start, end, both radii, the colour, and a name for those that make one thing together.

    A blade in its scabbard has no thickness.
    """
    size = take.rig.height / 1.62
    rows = [
        (c[:3], c[3:6], c[6], c[6] * (0.86 if i > 5 else 1), colour, None) for i, c in enumerate(take.body[frame])
    ]
    at = take.rig.index
    points, turns = take.points[frame], take.turns[frame]
    for s in SIDES:
        foot, toe = points[at[f"Foot.{s}"]], points[at[f"Toe.{s}"]]
        tip = toe + turns[at[f"Toe.{s}"]] @ (take.rig.tips[at[f"Toe.{s}"]] * [1, 0.7, 0.2])
        rows += [
            (foot, toe, 0.038 * size, 0.030 * size, colour, None),
            (toe, tip, 0.030 * size, 0.022 * size, colour, None),
        ]
        for a, b in FINGERS:
            rows.append((points[at[f"{a}.{s}"]], points[at[f"{b}.{s}"]], 0.0105 * size, 0.009 * size, colour, None))
    if take.weapon is not None:
        grown = float(take.scale[frame]) ** 0.5
        if take.weapon.kind == "katana":
            sheath = take.props["scabbard_matrices"][frame]
            curve = sheath[:3, 3] + take.weapon.curve(np.linspace(0, 1.02, 7)) @ sheath[:3, :3].T
            rows += [(a, b, 0.016, 0.015, SHEATH, "sheath") for a, b in zip(curve, curve[1:], strict=False)]
        blade = take.blade(np.linspace(1 - take.drawn[frame], 1, 9))[frame]
        handle = take.blade([0.0, -1.0])[frame]
        spear, out = take.weapon.kind == "spear", float(take.drawn[frame] > 0.01)
        thick = (np.full(9, 0.014) if spear else np.linspace(0.011, 0.004, 9)) * grown * out
        rows += [
            (a, b, r, q, WOOD if spear else STEEL, "blade")
            for a, b, r, q in zip(blade, blade[1:], thick, thick[1:], strict=False)
        ]
        if spear:
            rows[-1] = (blade[-2], blade[-1], 0.020 * grown, 0.004, STEEL, "head")
        rows.append(
            (handle[0], handle[1], 0.014, 0.014, WOOD if spear else (96, 74, 88), "blade" if spear else "handle")
        )
    return rows


def draw(takes, frame, view="quarter", size=(240, 300), frame_of=None):
    """One picture. `frame_of` gives the middle and the reach when a camera moves over several frames."""
    big = (size[0] * SMOOTH, size[1] * SMOOTH)
    centre, half = frame_of or _frame_of(takes, frame, view, size)
    camera = Camera(view, centre, half, big)
    image = Image.new("RGB", big, BACK)
    pen = ImageDraw.Draw(image)
    _ground(pen, camera, half)
    shade = Image.new("L", big, 255)
    dark = ImageDraw.Draw(shade)
    rows = []
    for take, colour in zip(takes.values(), SKINS, strict=False):
        mine = [row for row in capsules(take, frame, colour) if row[2]]
        rows += [(*row[:5], row[5] and (take.name, row[5])) for row in mine]
        for a, b, ra, rb, *_ in mine:
            flat, scale, _ = camera(np.array([a, b]) * [1, 1, 0])
            _limb(dark, flat[0], flat[1], 0.8 * ra * scale[0], 0.8 * rb * scale[1], 170)
    image = ImageChops.multiply(image, Image.merge("RGB", [shade] * 3))
    image = _trails(image, takes, frame, camera)
    pen = ImageDraw.Draw(image)
    ends, scale, depth = camera(np.array([row[:2] for row in rows]))
    thick = np.maximum(np.array([row[2:4] for row in rows]) * scale, 0.9 * SMOOTH)
    edged = set()
    for i in np.argsort(-depth.mean(axis=1)):
        (a, b), (ra, rb), colour, part = ends[i], thick[i], rows[i][4], rows[i][5]
        fog = float(np.clip(1.12 - 0.10 * (depth[i].mean() - camera.far), 0.55, 1.0))
        body = tuple(int(v * 0.74 * fog) for v in colour)
        light = tuple(int(min(255, v * 1.02 * fog)) for v in colour)
        # The pieces of a blade get one outline together, or it would look like a string of beads.
        for k in [i] if part is None else [k for k, row in enumerate(rows) if row[5] == part and part not in edged]:
            _limb(pen, *ends[k], *(thick[k] + 0.7 * SMOOTH), SHADE)
        edged.add(part)
        _limb(pen, a, b, ra, rb, body)
        lift = np.array([-0.22, -0.28])
        _limb(pen, a + lift * ra, b + lift * rb, 0.62 * ra, 0.62 * rb, light)
    return image.resize(size, Image.Resampling.LANCZOS)


def _ground(pen, camera, half):
    reach = np.ceil(2.2 * half)
    middle = np.round(camera.centre[:2])
    for k in np.arange(-reach, reach + 0.1, 0.5 if half < 2.5 else 1.0):
        for ends in (((k, -reach), (k, reach)), ((-reach, k), (reach, k))):
            line = np.column_stack([np.array(ends) + middle, np.zeros(2)])
            steps = line[0] + np.linspace(0, 1, 9)[:, None] * (line[1] - line[0])
            flat, _, depth = camera(steps)
            if (depth > 0.5).all():
                pen.line([tuple(p) for p in flat], fill=GRID, width=SMOOTH)


def _trails(image, takes, frame, camera):
    """What the blade has just swept over."""
    glow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(glow)
    for take in takes.values():
        if take.weapon is None:
            continue
        back = max(1, round(TRAIL_S * take.fps))
        ribbon = take.props["trail_ribbon"]
        for i in range(max(0, frame - back), frame):
            fast = norm(ribbon[i + 1, 1] - ribbon[i, 1]) * take.fps
            if fast < 3.0 or take.warped[i] or take.warped[i + 1] or take.drawn[i] < 1:
                continue
            flat, _, depth = camera(np.array([ribbon[i, 0], ribbon[i, 1], ribbon[i + 1, 1], ribbon[i + 1, 0]]))
            if (depth > 0.5).all():
                new = 1 - (frame - i - 1) / back
                pen.polygon([tuple(p) for p in flat], fill=(*TRAIL, int(150 * new * min(1.0, fast / 14))))
    return Image.alpha_composite(image.convert("RGBA"), glow).convert("RGB")


def sheet(takes, frames, view="quarter", size=(240, 300), columns=6):
    """Several frames next to each other, with their numbers."""
    last = min(t.count for t in takes.values()) - 1
    frames = [f for f in frames if 0 <= f <= last]
    if not frames:
        raise ValueError(f"expected frames from 0 to {last}")
    columns = min(columns, len(frames))
    image = Image.new("RGB", (columns * size[0], -(-len(frames) // columns) * size[1]), BACK)
    fps = next(iter(takes.values())).fps
    for i, frame in enumerate(frames):
        tile = draw(takes, frame, view, size)
        ImageDraw.Draw(tile).text(
            (8, 6), f"{frame}  {frame / fps:.2f} s", fill=(150, 156, 176), font=ImageFont.load_default(12)
        )
        image.paste(tile, (i % columns * size[0], i // columns * size[1]))
    return image


def preview(takes, folder, view, size, frames=None):
    """Every frame as a numbered PNG, with a camera that follows calmly."""
    take = next(iter(takes.values()))
    spreads = [_frame_of(takes, k, view, size) for k in range(take.count)]
    centres, halves = np.array([c for c, _ in spreads]), np.array([h for _, h in spreads])
    reach = max(2, round(0.45 * take.fps))
    wide = np.array([halves[max(0, i - reach) : i + reach + 1].max() for i in range(len(halves))])
    w = np.hanning(2 * reach + 3)[1:-1]
    w /= w.sum()

    def calm(values):
        long = np.concatenate([np.repeat(values[:1], reach, axis=0), values, np.repeat(values[-1:], reach, axis=0)])
        return np.array([w @ long[i : i + 2 * reach + 1] for i in range(len(values))])

    # Calm, but never so calm that somebody who falls or vanishes leaves the picture.
    smooth, wide = calm(centres), calm(wide)
    late = norm(centres - smooth)
    share = 1 - np.minimum(1.0, 0.3 * wide / np.maximum(late, 1e-9))
    centres = smooth + share[:, None] * (centres - smooth)
    chosen = range(take.count) if frames is None else frames
    for k in chosen:
        draw(takes, k, view, size, (centres[k], float(wide[k]))).save(folder / f"{k:06d}.png")
    return len(chosen)
