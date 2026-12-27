"""A drawing of the head turned half to the side. It tells what neither the front nor the profile can: how round the
cheek and the jaw are between the two.

The head read from front and side is laid into the drawing: eyes and mouth say how far it is turned, how large it is
and where it lies. Then the line of the far cheek is followed from the chin up to the eye, and the rings of the head
are made as round as that line asks for.
"""

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    gaussian_filter,
    gaussian_filter1d,
    label,
    median_filter,
)
from scipy.optimize import least_squares

from ..craft.pieces import quads
from ..render import fragments
from .heads import DOWN
from .lines import disc, lab, look

A = np.array
TALL = 280  # pixels: the head is looked for in a drawing of that height, and read in one that is twice as high
YAWS = (30.0, 42.0, 54.0)
SIDES = {"oblique": 1, "oblique_right": -1}  # the face looks to the left of the picture, or to the right
SIZES = (0.30, 0.95)  # how much of the height of the picture the face may fill, from the crown to the chin


def basis(yaw, pitch, roll):
    """The axes of the picture for a head that is turned: right, down, and towards the viewer (across, back, row).

    yaw: 0 is the front, 90 the left side, which looks to the left of the picture. pitch: seen from above. roll: how
    far the head leans within the picture.
    """
    y, p, q = np.radians([yaw, pitch, roll])
    right, near, down = A([np.cos(y), np.sin(y), 0]), A([np.sin(y), -np.cos(y), 0]), A([0, 0, 1.0])
    low, near = down * np.cos(p) + near * np.sin(p), near * np.cos(p) - down * np.sin(p)
    return A([right * np.cos(q) - low * np.sin(q), right * np.sin(q) + low * np.cos(q), near])


class Spot:
    """A part of the face with its colours on the skin of the head, to be seen from anywhere.

    front: heads.FrontHead after upright(). off: where the middle of the features lies on it. side: -1 takes the
    colours from the other half of the face, for a drawing that was turned over.
    """

    def __init__(self, front, off, skull, centre, half, side=1):
        x, y = (np.linspace(c - 1.6 * h, c + 1.6 * h, 25) for c, h in zip(centre, half, strict=True))
        xx, yy = np.meshgrid(x, y)
        self.points = np.stack([xx, skull.depth(xx, yy), yy], -1).reshape(-1, 3)
        f = quads(25, 25)
        self.faces = np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        self.middle = A([centre[0], float(skull.depth(*centre)), centre[1]])
        self.half = A(half, float)
        # Colours at every unit of the table
        self.at = A([x[0], y[0]])
        w, h = (int(np.ceil(np.ptp(v))) + 1 for v in (x, y))
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        p = front.pose.back(np.column_stack([side * (u.ravel() + x[0]) + off, v.ravel() + y[0]]))
        s = 0.45 / front.pose.scale
        lo, hi = np.maximum(p.min(0) - 4 * s, 0).astype(int), (p.max(0) + 4 * s).astype(int) + 1
        cut = front.rgb[lo[1] : hi[1], lo[0] : hi[0]]
        self.colour = np.stack(
            [look(gaussian_filter(cut[..., i], s), *(p - lo).T).reshape(h, w) for i in range(3)], -1
        )

    def seen(self, turn, k):
        """The spot as the picture shows it at k pixels per unit: Lab, where it is, and its corner in units."""
        q = self.points @ turn.T
        c = turn[:2] @ self.middle
        half = self.half * [max(abs(turn[0, 0]), 0.45), 1]
        w, h = (max(3, round(2 * v * k)) for v in half)
        near, at = np.full(w * h, -np.inf), np.zeros((w * h, 2))
        for flat, i, b in fragments((q[:, :2] - c + half) * k, self.faces, w, h):
            t = self.faces[i]
            d = (q[t, 2] * b).sum(1)
            np.maximum.at(near, flat, d)
            win = d == near[flat]
            at[flat[win]] = np.einsum("ij,ijk->ik", b[win], self.points[t[win]][:, :, [0, 2]])
        on = np.isfinite(near)
        out = np.ones((w * h, 3))
        size = 0.4 / k  # one pixel of a small drawing covers more than one unit
        paint = self.colour if size < 0.5 else gaussian_filter(self.colour, (size, size, 0))
        out[on] = np.stack([look(paint[..., i], *(at[on] - self.at).T) for i in range(3)], -1)
        return lab(out.reshape(h, w, 3)), on.reshape(h, w), c - half


def match(image, part, on):
    """How well a small picture fits at every place of a larger one, -1 to 1. on: where the small one shows anything."""
    (H, W), (h, w) = image.shape[:2], on.shape
    size, n = [next_fast_len(v) for v in (H + h, W + w)], on.sum()
    window = np.conj(rfft2(on.astype(float), size))
    top = spread = own = 0.0
    for c in range(3):
        v = (part[..., c] - part[..., c][on].mean()) * on
        i = image[..., c] - image[..., c].mean()
        s = irfft2(rfft2(i, size) * window, size)
        top = top + irfft2(rfft2(i, size) * np.conj(rfft2(v, size)), size)
        spread = spread + irfft2(rfft2(i * i, size) * window, size) - s * s / n
        own += float((v**2).sum())
    return (top / np.sqrt(np.maximum(spread, 0.04 * own + 1e-6) * own + 1e-9))[: H - h + 1, : W - w + 1]


def peak(q):
    """The highest place of a map: (value, across, down), between the pixels."""
    j, i = np.unravel_index(np.argmax(q), q.shape)
    out = []
    for v, a in ((q[j], i), (q[:, i], j)):
        bend = v[a - 1] - 2 * v[a] + v[a + 1] if 0 < a < len(v) - 1 else 0
        out.append(a + (0.5 * (v[a - 1] - v[a + 1]) / bend if bend < -1e-9 else 0.0))
    return float(q[j, i]), *out


class Place:
    """Where a head lies in a picture: turned (yaw, pitch, roll), k pixels per unit, the origin of the table at `at`."""

    def __init__(self, turn, k, at):
        self.turn, self.k, self.at = tuple(float(v) for v in turn), float(k), A(at, float)
        self.axes = basis(*self.turn)

    def __call__(self, p):
        """Points of the head (across, back, row) in the pixels of the picture."""
        return np.asarray(p, float) @ self.axes[:2].T * self.k + self.at

    def level(self, q, back=False):
        """Pixels as units of the head in a picture without its lean: (across, down). back: the other way."""
        c, s = np.cos(np.radians(self.turn[2])), np.sin(np.radians(self.turn[2]))
        m = A([[c, -s], [s, c]])
        return (
            np.asarray(q, float) @ m.T * self.k + self.at if back else (np.asarray(q, float) - self.at) / self.k @ m
        )


def settle(image, spots, place, rounds=4):
    """Look for every spot close to where it should be and lay the head through them. (score, place), or None."""
    H = len(image)
    for reach in np.geomspace(40, 14, rounds):
        found = {}
        for name, spot in spots.items():
            part, on, corner = spot.seen(place.axes, place.k)
            if on.sum() < 25:
                continue
            r = int(np.ceil(reach * place.k)) + 1
            x, y = (int(round(v)) - r for v in corner * place.k + place.at)
            h, w = (n + 2 * r for n in on.shape)
            if y + h < 3 or x + w < 3 or y > H - 3 or x > image.shape[1] - 3:
                continue
            i, j = np.clip(np.arange(y, y + h), 0, H - 1), np.clip(np.arange(x, x + w), 0, image.shape[1] - 1)
            score, u, v = peak(match(image[np.ix_(i, j)], part, on))
            middle = place.axes[:2] @ spot.middle
            found[name] = (score, A([u + x, v + y]) + (middle - corner) * place.k)
        if len(found) < len(spots):
            return None
        P, Q = A([spots[n].middle for n in found]), A([q for _, q in found.values()])
        trust = A([max(s, 0.05) for s, _ in found.values()])[:, None]

        def miss(v, P=P, Q=Q, trust=trust, k=place.k):
            q = Place(v[:3], v[3] * k, v[4:])
            return np.r_[
                ((q(P) - Q) / k * trust).ravel(), (v[0] - 45) / 15, v[1] / 5, v[2] / 5, np.log(v[3]) / 0.12
            ]

        v = least_squares(miss, [*place.turn, 1.0, *place.at]).x
        place = Place(v[:3], v[3] * place.k, v[4:])
        if not (15 < place.turn[0] < 75 and 0.8 * SIZES[0] < place.k * 400 / H < 1.2 * SIZES[1]):
            return None
    return float(np.mean([s for s, _ in found.values()])), place, found


def search(image, spots, tries=16):
    """Find the head in a picture (Lab). The eye that is closer to the viewer is looked for everywhere, then the rest."""
    H = len(image)
    seeds = []
    for yaw in YAWS:
        turn = basis(yaw, 0, 0)
        for k in np.geomspace(*SIZES, 14) * H / 400:
            part, on, corner = spots["near"].seen(turn, k)
            if min(on.shape) < 6 or on.shape[0] >= H or on.shape[1] >= image.shape[1]:
                continue
            q = match(image, part, on)
            for _ in range(3):
                score, x, y = peak(q)
                seeds.append((score, yaw, k, A([x, y]) - corner * k))
                i, j = round(y), round(x)
                r = max(3, round(12 * k))
                q[max(i - r, 0) : i + r + 1, max(j - r, 0) : j + r + 1] = -1
    seeds.sort(key=lambda s: -s[0])
    best = None
    for _, yaw, k, at in seeds[:tries]:
        got = settle(image, spots, Place((yaw, 0, 0), k, at))
        if got is not None and (best is None or got[0] > best[0]):
            best = got
    return best


def upright(image, place, box, step=1.0):
    """The picture as the head stands in it, without its lean, `step` units per pixel. box: left, top, right, bottom."""
    u, v = np.meshgrid(np.arange(box[0], box[2], step), np.arange(box[1], box[3], step))
    p = place.level(np.stack([u, v], -1), back=True)
    return np.stack([look(image[..., i], p[..., 0], p[..., 1]) for i in range(image.shape[-1])], -1)


def cheek(image, place, spots, chin):
    """The bare skin around the cheek in an upright picture, one unit per pixel: (mask, box, column and row of the chin).

    chin: the lowest place of the head (across, back, row).
    """
    axes = basis(*place.turn[:2], 0)[:2]
    near, lips = (axes @ spots[n].middle for n in ("near", "mouth"))
    box = near[0] - 260, near[1] - 90, near[0] + 160, near[1] + 230
    v = upright(image, place, box)
    x, y = (int(round(q)) for q in 0.5 * (near + lips) - box[:2])
    here = slice(y - 12, y + 13), slice(x - 12, x + 13)
    tone = np.median(v[here].reshape(-1, 3), 0)
    paper = np.linalg.norm(A([100.0, 0, 0]) - tone)
    end, start = axes @ chin - box[:2], int(lips[1] - box[1]) + 14
    below = slice(int(end[0]) - 15, int(end[0]) + 16)
    for reach in 9.0, 6.0, 4.0:  # where no line is drawn below the chin only the shadow tells the neck apart
        name, _ = label(np.linalg.norm(v - tone, axis=-1) < min(reach, 0.9 * paper))
        count = np.bincount(name[here].ravel())
        count[0] = 0
        if not count.any():
            continue
        m = binary_fill_holes(binary_closing(np.pad(name == count.argmax(), 6), disc(4)))[6:-6, 6:-6]
        # Straight down from the lips. Further back the jaw may run into a neck that is as light
        down = np.argmin(np.vstack([m[start:, below], np.zeros((1, 31), bool)]), axis=0)
        last = start + down.max() - 1
        if abs(last - end[1]) < 30:
            return m, box, (below.start + np.flatnonzero(down >= down.max() - 1).mean(), last)
    raise ValueError("its chin cannot be told from what lies around it")


def far_line(image, place, spots, chin, low, ink):
    """The drawn edge of the far cheek from below the eye down to the chin, and the lowest place of the chin.

    Points in pixels of the picture, and how much a step to the side leads away from the line at each of them.
    low: the row where the eye ends. ink: how wide the drawn outline is, in units. The skin ends within it.
    """
    m, box, (across, end) = cheek(image, place, spots, chin)
    first = np.argmax(m, axis=1).astype(float)
    far = spots["far"].middle
    top = int((basis(*place.turn[:2], 0)[:2] @ far)[1] + low - far[2] - box[1])
    line = np.arange(max(top, np.flatnonzero(m.any(1))[0]), end - 5)
    if len(line) < 60:
        raise ValueError("its far cheek cannot be followed from the chin up to the eye")
    u = gaussian_filter1d(median_filter(first[line], 9, mode="nearest"), 2.0, mode="nearest")
    slope = np.hypot(1, np.gradient(u))
    q = np.vstack([np.column_stack([u - ink * slope, line]), [[across, end + 0.5 + ink]]]) + box[:2]
    q = place.level(q, back=True)
    return q[:-1], q[-1], 1 / slope


class Rings:
    """The rings of a skull below the eye, to be seen from the side with other powers than its own."""

    def __init__(self, skull, low):
        self.rows = np.arange(low, DOWN + 0.1, 3.0)
        self.w, self.f, self.m, _, power, out, reach = (v[:, None] for v in skull.ring(self.rows))
        self.power = power[:, 0]
        self.q = np.sin(np.linspace(0, 0.5 * np.pi, 72))[None]
        self.x = -self.w * self.q
        self.more = skull.depth(self.x, self.rows[:, None]) - self._oval(power)

    def _oval(self, power):
        return self.m + (self.f - self.m) * np.maximum(1 - self.q**power, 0) ** (1 / power)

    def far(self, power, yaw, pitch):
        """The edge of the far side in an upright picture, ring by ring: (across, down)."""
        d = self._oval(power[:, None]) + self.more
        right, low, _ = basis(yaw, pitch, 0)
        u = self.x * right[0] + d * right[1]
        i, n = np.argmin(u, axis=1), np.arange(len(u))
        return u[n, i], self.x[n, i] * low[0] + d[n, i] * low[1] + self.rows * low[2]


# How far a drawing may be off, in units (across, down). The eyes say how far the head is turned; a mouth is drawn
# turned towards the viewer, and the lowest place of the chin is flat: only their heights count.
LOOSE = {"near": (2.0, 2.0), "far": (3.0, 4.0), "mouth": (20.0, 4.0), "chin": (10.0, 2.5)}
LINE = 4.0
POWERS = 1.5, 3.0  # from a lean to a square front
# How far the power of a ring may be off. A lock before the cheek makes it look leaner, nothing makes it look fuller
LEANER, FULLER = 0.25, 0.6
HALF = 25, 70  # degrees: further to the front the cheek hides nothing, further to the side the nose hides the cheek
WORST = 5.0  # units that a line may be off in the end. Beyond that it is no far cheek of this head


class Look:
    """One drawing of the turned head: its picture (Lab), where the head lies in it, and the line of its cheek.

    picture: RGB, the head looks to the left. chin: the lowest place of the head (across, back, row). low: the row
    where the eye ends. ink: how wide the outline is drawn, in units.
    """

    def __init__(self, picture, spots, chin, low, ink):
        def sized(tall):
            """The picture, made smaller when it is higher than that, and how much smaller."""
            k = max(1.0, picture.height / tall)
            size = round(picture.width / k), round(picture.height / k)
            return lab(np.asarray(picture.resize(size, Image.Resampling.LANCZOS), float) / 255), k

        (self.image, self.zoom), (small, k) = sized(2 * TALL), sized(TALL)
        self.spots, self.chin, self.low, self.ink = spots, chin, low, ink
        got = search(small, spots)
        if got is not None and k > self.zoom:
            k, place = k / self.zoom, got[1]
            got = settle(self.image, spots, Place(place.turn, place.k * k, (place.at + 0.5) * k - 0.5), 2)
        if got is None or got[0] < 0.55:
            raise ValueError(
                "no face like the one from the front was found: its box has to hold the head and little else, "
                f"and the head has to be turned by {HALF[0]} to {HALF[1]} degrees"
            )
        self.score, self.place, found = got
        self.found = {name: q for name, (_, q) in found.items()}
        self.follow()

    def follow(self):
        self.line, self.found["chin"], self.weight = far_line(
            self.image, self.place, self.spots, self.chin, self.low, self.ink
        )

    def misses(self, place, edge):
        """How far the head at `place` is off, in units: at every spot, and along the line. edge: see Rings.far."""
        level = basis(*place.turn[:2], 0)[:2]
        at = {name: level @ (self.chin if name == "chin" else self.spots[name].middle) for name in LOOSE}
        spots = {name: q - place.level(self.found[name]) for name, q in at.items()}
        q = place.level(self.line)
        across, down = edge
        inside = (q[:, 1] > down[0]) & (q[:, 1] < down[-1])
        return spots, np.where(inside, np.interp(q[:, 1], down, across) - q[:, 0], 0) * self.weight


def believed(miss):
    """Misses along the line, without those that a lock before the cheek or a gap in the outline would make."""
    return np.where(miss > 0, 25 * np.tanh(miss / 25), 10 * np.tanh(miss / 10))


def solve(looks, skull, low):
    """Lay the head into every drawing and make its rings as round as the far cheek is drawn in all of them.

    The power of a ring changes smoothly from the eye, where the side view has the say, to the chin, and no further
    than the line asks for. Returns the powers for the rows of the skull and the misses before and after.
    """
    rings = Rings(skull, low)
    knots = np.r_[low, low + np.array([0.13, 0.30, 0.50, 0.74, 1.0]) * (DOWN - low)]
    n = len(knots) - 1

    def power(change, rows, own):
        more = PchipInterpolator(knots, np.r_[0, change])(np.clip(rows, low, DOWN))
        return np.where(rows > low, np.clip(own + more, *POWERS), own)

    def places(v):
        return [Place(q[:3], q[3], q[4:]) for q in v[n:].reshape(-1, 6)]

    def misses(v, change):
        p = power(change, rings.rows, rings.power)
        return [look.misses(q, rings.far(p, *q.turn[:2])) for look, q in zip(looks, places(v), strict=True)]

    def cost(v):
        out = [v[:n] / np.where(v[:n] > 0, FULLER, LEANER), np.diff(np.r_[0, v[:n]]) / 0.45]
        for place, (spots, line) in zip(places(v), misses(v, v[:n]), strict=True):
            out += [A([(place.turn[0] - 45) / 20, place.turn[1] / 6, place.turn[2] / 6])]
            out += [miss / LOOSE[name] for name, miss in spots.items()]
            out += [believed(line) / LINE * np.sqrt(12 / len(line))]
        return np.concatenate(out)

    for _ in range(2):  # the line is followed in a picture without its lean: once more when that is known better
        v = np.concatenate([np.zeros(n), *(np.r_[q.place.turn, q.place.k, q.place.at] for q in looks)])
        scale = np.concatenate([np.full(n, 0.3), np.tile([5, 3, 3, 0.05 * looks[0].place.k, 4, 4], len(looks))])
        v = least_squares(cost, v, x_scale=scale).x
        for one, place in zip(looks, places(v), strict=True):
            one.place = place
            one.follow()
    before, after = (misses(v, change) for change in (0 * v[:n], v[:n]))
    return power(v[:n], skull.rows, skull.p), [q[1] for q in before], [q[1] for q in after]


def read(kit, front, skull, eye, off, mouth, lips, ink):
    """Make the skull as round as the turned drawings of the kit show it. Without such a drawing nothing changes.

    front, skull: the head read so far. eye: the one that is not covered. ink: the width of the outline in units.
    Returns by view where the head lies in the box of the drawing, in pixels, with the line of the far cheek and the
    edge of the head before and after. `miss` is how far these two lie from the line on average, in units.
    """
    drawings = dict(kit.turned())
    if not drawings:
        return {}
    o = A(eye["opening"])[:, :2]
    middle, half = 0.5 * (o.min(0) + o.max(0)), 0.5 * np.ptp(o, 0) + 9
    low = o[:, 1].max() + 2
    chin = A([0, 0.5 * (skull.at[-1, 1] + skull.at[-1, 3]), DOWN - 0.4])
    looks = {}
    for view, picture in drawings.items():
        side = SIDES[view]
        spots = {
            name: Spot(front, off, skull, *at, side)
            for name, at in dict(
                near=(middle, half),
                far=(middle * [-1, 1], half),
                mouth=((0.0, mouth), (lips[0] + 9 if lips else 30.0, 11.0)),
            ).items()
        }
        try:
            looks[view] = Look(picture if side > 0 else ImageOps.mirror(picture), spots, chin, low, 0.8 * ink)
        except ValueError as error:
            raise ValueError(f"the drawing turned.{view}: {error}") from None
    power, before, after = solve(list(looks.values()), skull, low)
    for (view, one), miss in zip(looks.items(), after, strict=True):
        yaw, way = one.place.turn[0], "left" if SIDES[view] > 0 else "right"
        if not HALF[0] <= yaw <= HALF[1]:
            raise ValueError(
                f"the drawing turned.{view} seems to show the head turned by {yaw:.0f} degrees: it has to look to the "
                f"{way} of the picture, turned by {HALF[0]} to {HALF[1]} degrees"
            )
        if np.abs(miss).mean() > WORST:
            raise ValueError(
                f"the drawing turned.{view} does not fit the head from the front and the side: it shows another head, "
                f"does not look to the {way} of the picture, or hair hides the far cheek"
            )
    rings = Rings(skull, low)
    powers = [np.interp(rings.rows, skull.rows, p) for p in (skull.p, power)]
    skull.rounded(power)
    out = {}
    for (view, one), *misses in zip(looks.items(), before, after, strict=True):
        place, wide = one.place, one.image.shape[1] - 1

        def drawn(q, side=SIDES[view], wide=wide, k=one.zoom):
            """Pixels of the box in the drawing, which was turned over and made smaller."""
            q = np.asarray(q, float) if side > 0 else np.asarray(q) * [-1, 1] + [wide, 0]
            return (q + 0.5) * k - 0.5

        edges = [np.column_stack(rings.far(p, *place.turn[:2]))[::4] for p in powers]
        out[view] = dict(
            turn=place.turn,
            scale=place.k * one.zoom,
            at=drawn(place.at),
            score=one.score,
            found={name: drawn(q) for name, q in one.found.items()},
            line=drawn(one.line[::6]),
            edges=[drawn(place.level(q, back=True)) for q in edges],
            miss=[float(np.abs(q).mean()) for q in misses],
        )
    return out
