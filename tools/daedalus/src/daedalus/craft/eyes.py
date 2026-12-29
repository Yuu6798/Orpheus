"""Eyes as drawn lines laid on a face, their closed shapes, and the painting of an iris.

Tables hold (away, row) points, from the inner corner to the outer one. `away` counts sheet pixels from the middle
of the face, so one table serves both eyes: side is +1 for the character's left eye and -1 for the right.
`depth(across, row)` is the front of the skin (back positive, like everywhere in this package).

Open and closed shapes keep the same point order. A blink is a straight blend between the two sets of points.
"""

import numpy as np
from scipy.interpolate import CubicSpline, LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import KDTree

from ..layers import coverage
from .curves import noise1, resample, smoothstep, steps, unit
from .patch import inside
from .pen import Field, ramp
from .pieces import Piece, quads, upright

# Upper lashes: (height within the band, how far it stands out). Open, then closed.
LASH = ((0.0, 2.7), (0.22, 3.1), (0.5, 2.6), (0.78, 1.6), (1.0, 0.25))
SHUT = ((0.0, 1.9), (0.22, 2.2), (0.5, 1.9), (0.78, 1.2), (1.0, 0.2))


def ribbon(depth, side, points, width, *, rise=0.45, base=0.12, n=60, columns=5):
    """A line on the skin: as wide as `width` says at each point, a little higher in its middle.

    Lash lines, lid creases, brows and single hairs are ribbons. rise may change along the line, which lets a lash
    leave the skin at its root and lie down at its tip. The tags hold the place along (s, 0..1) and across
    (u, -1..1); the corner UVs run along the line (u) and across it (v). A width of 0 hides the line, which is
    meant for shapes that a standing line moves to.
    """
    p = np.asarray(points, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    c = CubicSpline(d, p, bc_type="natural")(s)
    w = np.maximum(np.interp(s, d, np.broadcast_to(width, d.shape)), 0.04 if np.max(width) > 0 else 0.0)
    t = unit(np.gradient(c, axis=0))
    e = np.stack([-t[:, 1], t[:, 0]], axis=1)
    u = np.linspace(-1, 1, columns)
    q = c[:, None] + e[:, None] * (0.5 * w[:, None] * u[None])[..., None]
    x, y = side * q[..., 0], q[..., 1]
    high = np.asarray(rise)[:, None] if np.ndim(rise) else rise
    v = np.stack([x, depth(x, y) - base - high * (1 - u[None] ** 2), y], axis=-1).reshape(-1, 3)
    f = quads(n, columns, flip=side < 0)
    tags = dict(s=np.repeat(s / d[-1], columns), u=np.tile(u, n))
    return Piece(v, f, np.stack([tags["s"], 0.5 - 0.5 * tags["u"]], axis=-1)[f], 1.0, tags)


class Eye:
    """The surfaces of one eye.

    under, over    lower and upper edge of the upper lash band
    opening        closed outline of the white, reaching a little under the lashes
    shut           where the lower edge of the lashes rests when the eye is closed
    scale          sheet pixels per pixel of the drawing these heights were tuned on (an eye 83 pixels wide)
    """

    def __init__(self, depth, side, *, under, over, opening=None, shut=None, scale=1.0):
        self.depth, self.side, self.k = depth, side, scale
        self.under, self.over, self.opening, self.shut = under, over, opening, shut
        self.first, self.last = under[0][0], under[-1][0]

    def arch(self, away):
        """0 at both corners, 1 in the middle."""
        return np.sqrt(np.sin(np.pi * np.clip((away - self.first) / (self.last - self.first), 0, 1)))

    def _put(self, away, row, base, out=0.0):
        x = self.side * away
        return np.stack([x, self.depth(x, row) - base - out, row], axis=-1)

    def plate(self, core, *, rings=13, around=160, lift=0.35):
        """What carries the white and the iris: the opening filled by rings, close in front of the sunken skin.

        core is a line of points inside the opening. The rings end on it, not on one point that would pinch
        the picture. An eyeball is not needed: the lids and their shadow make the depth.
        """
        c = resample(self.opening, around, closed=True)
        k = np.asarray(core, float).T
        x = np.clip(c[:, 0], k[0, 0], k[0, -1])
        middle = np.stack([x, np.interp(x, *k)], axis=1)
        p = np.stack([middle + (c - middle) * q for q in np.linspace(1, 0, rings) ** 0.9])
        v = self._put(p[..., 0], p[..., 1], lift * self.k).reshape(-1, 3)
        f, q = quads(rings, around, ring=True), upright(v)
        n = np.cross(q[f[:, 1]] - q[f[:, 0]], q[f[:, 3]] - q[f[:, 0]])
        return Piece(v, f[:, ::-1] if n[:, 1].sum() > 0 else f)

    def hollow(self, skin, *, deep=6.0, edge=0.5, soft=2.5):
        """The points of a skin without eye holes, pushed back where the opening covers them.

        Between two shapes every point takes the straight way. On a round face that way runs behind the skin, which
        then shows between the lashes and the white of a half closed eye. deep must exceed the bulge of the face
        over the height of the eye. A gentle wall (soft) leaves the narrow corners of the eye too shallow. Take
        `depth` from the face as it was before: the lids lie on that.
        """
        p, u = np.array(skin, float), self.k
        q, ring = p.reshape(-1, 3), resample(self.opening, 240, closed=True)
        at = np.stack([self.side * q[:, 0], q[:, 2]], axis=1)
        near = np.asarray(((at > ring.min(0)) & (at < ring.max(0))).all(axis=1), dtype=bool)
        near[near] = np.abs(q[near, 1] - self.depth(q[near, 0], q[near, 2])) < 8 * u  # not the back of the head
        i = np.flatnonzero(near)[inside(ring, at[near])]
        d = KDTree(ring, leafsize=16).query(at[i])[0]
        q[i, 1] += deep * u * smoothstep(edge * u, (edge + soft) * u, d)
        return p

    def lashes(self, *, profile=LASH, n=110, ease=1.2):
        """The upper lash band. Its lower edge stands out like a small roof, its upper edge returns to the skin."""
        a = np.linspace(self.first, self.last, n)
        low, up = (gaussian_filter1d(steps(t, a), ease, mode="nearest") for t in (self.under, self.over))
        k, u = np.sin(np.pi * np.clip((a - a[0]) / (a[-1] - a[0]), 0, 1)) ** 0.5, self.k
        rows = [self._put(a, low - 0.4 * u, 0.15 * u, 0.2 * u * k)]  # behind the edge, down to the plate
        rows += [self._put(a, low + (up - low) * v, 0.15 * u, out * u * k) for v, out in profile]
        return Piece(np.stack(rows[::-1]).reshape(-1, 3), quads(len(rows), n, flip=self.side < 0))

    def lashes_shut(self, *, profile=SHUT, n=110, ease=1.2, thin=0.60, least=0.7, most=4.2):
        """The same points when closed: along the line `shut`, thinner, still a roof."""
        a, u = np.linspace(self.first, self.last, n), self.k
        low, up, end = (
            gaussian_filter1d(steps(t, a), ease, mode="nearest") for t in (self.under, self.over, self.shut)
        )
        k, w = self.arch(a), np.clip(thin * (low - up), least * u, most * u)
        rows = []
        for v, out in ((0.06, 0.2), *profile):
            y = end + 1.1 * u - w * v
            rows.append(np.stack([self.side * a, self.lid_depth(a, y) - 0.12 * u - out * u * k, y], axis=-1))
        return np.stack(rows[::-1]).reshape(-1, 3)

    def lid_depth(self, away, row):
        """The closed lid: from the root of the lashes to the closed line, a little round, in front of the plate."""
        u, x = self.k, self.side * away
        top, end = steps(self.over, away) + 0.4 * u, steps(self.shut, away)
        v, e = (row - top) / np.maximum(end - top, 0.8 * u), self.arch(away)
        q = np.clip(v, 0, 1)
        t = (1 - q) * (self.depth(x, top) - 0.2 * u * e) + q * (self.depth(x, end) - 1.2 * u * e)
        t = t - 1.5 * u * e * np.sin(np.pi * q)
        below = self.depth(x, row) - 1.2 * u * e * np.exp(-np.maximum(row - end, 0) / (3.0 * u))
        t = np.where(v > 1, below, t)
        return np.minimum(t, self.depth(x, row) - 0.12 * u - 0.7 * u * e * smoothstep(0.0, 0.25, v))

    def lid(self, span, *, uv_at=None, n=72, m=11):
        """The lid, folded away behind the lashes while the eye is open. Returns the piece and its closed points.

        span is the (first, last) away covered. uv_at(across, row) gives the place on the skin picture, so that the
        closed lid shows what is painted there. Paint it: it is hidden while the eye is open.
        """
        u, a = self.k, np.linspace(*span, n)
        top, low, end = steps(self.over, a) + 0.4 * u, steps(self.under, a) - 0.5 * u, steps(self.shut, a) + 0.2 * u
        arch = np.sin(np.pi * (a - self.first) / (self.last - self.first))
        e, v = np.sqrt(np.maximum(arch, 0)), np.linspace(0, 1, m)[:, None]
        y0, y1 = top + (np.maximum(low, top + 0.05 * u) - top) * v, top + (end - top) * v
        a = np.broadcast_to(a, y0.shape)
        x = self.side * a
        p = np.stack([x, self.depth(x, y0) - 0.14 * u * e, y0], axis=-1).reshape(-1, 3)
        c = np.stack([x, self.lid_depth(a, y1), y1], axis=-1).reshape(-1, 3)
        f = quads(m, n, flip=self.side < 0)
        return Piece(p, f, None if uv_at is None else uv_at(c[:, 0], c[:, 2])[f]), c

    def droop(self, points, turn=0.0, down=0.0, window=None):
        """Closed points of what sits on the upper lid. Heights above the skin are kept.

        turn > 0 folds lash tips down below the closed line, turn times as long as they stood above the band.
        turn = 0 lowers a crease by `down`, fading at both ends of window = (start, full, full, end).
        """
        a, y = np.abs(points[:, 0]), points[:, 2]
        high = self.depth(points[:, 0], y) - points[:, 1]
        if turn:
            row = steps(self.shut, a) + 0.7 * self.k + turn * (steps(self.over, a) - y)
            return np.stack([points[:, 0], self.lid_depth(a, row) - high, row], axis=-1)
        if window is None:
            raise ValueError("a crease that sinks needs window=(start, full, full, end)")
        row = y + down * smoothstep(*window[:2], a) * (1 - smoothstep(*window[2:], a))
        return np.stack([points[:, 0], self.depth(points[:, 0], row) - high, row], axis=-1)

    def glance(self, points, reach, window, soft=(-0.5, 7.0)):
        """How far the picture of the eye slides at each point for a full look to the side and up (sheet pixels).

        It slides freely where the iris is and not at all at the corners and under the lid. Shift the UVs by it.
        """
        a, y = np.abs(points[:, 0]), points[:, 2]
        side = smoothstep(*window[:2], a) * (1 - smoothstep(*window[2:], a))
        return reach[0] * side, reach[1] * smoothstep(soft[0] * self.k, soft[1] * self.k, y - steps(self.under, a))

    def below(self, field):
        """Distance below the lash line for every pixel of a `Field`. The shadow of the lid is painted by it."""
        return field.y - steps(self.under, field.x)


def on_box(points, faces, box):
    """Corner UVs for pictures that show (away, row) inside box = (left, top, right, bottom), as `Field.over`."""
    x0, y0, x1, y1 = box
    at = [(np.abs(points[:, 0]) - x0) / (x1 - x0), 1 - (points[:, 2] - y0) / (y1 - y0)]
    return np.stack(at, axis=-1)[faces]


def locate(grid, inside):
    """Finds the place on the picture of a ring-shaped skin grid from (across, row). inside picks the points used."""
    rows, columns = grid.shape[:2]
    i, j = np.nonzero(inside)
    uv = np.stack([j / columns, 1 - i / (rows - 1)], axis=1)
    f = LinearNDInterpolator(grid[i, j][:, [0, 2]], uv)
    return lambda x, y: f(np.stack([x, y], axis=-1))


class Iris:
    """An iris painted on a layer over a `Field`, in sheet pixels. Call the marks in painting order, then `put`.

    The order that worked: rows, streaks and glows, halo, small lights, pupil, ring, shade of the lid, highlights.
    look moves the iris with all its marks. The shade under the lid stays where the lid is.
    """

    def __init__(self, field, centre, radii, look=(0.0, 0.0)):
        self.field, self.look = field, look
        self.u = (field.x - (centre[0] + look[0])) / radii[0]
        self.r = np.hypot(self.u, (field.y - (centre[1] + look[1])) / radii[1])
        self.edge = (1 - self.r) * min(radii)  # pixels inside the edge
        self.layer = Field(field.x - look[0], field.y - look[1], (0, 0, 0))

    def rows(self, stops, middle, *, bend=0.017, tremble=0.9, grain=0.55, seed=5):
        """The ground: colours by row, dark above and light below. The bands sag in the middle and tremble a little."""
        x = self.layer.x
        q = self.layer.y - bend * (x - middle) ** 2 + tremble * (2 * noise1(x * grain + 20, seed) - 1)
        self.layer.c = ramp(q, stops)

    def glow(self, amount, at, radii, colour, turn=0.0, gain=1.0):
        """A soft spot. gain above 1 gives it a flat middle and a harder edge, as light shining through has."""
        self.layer.mix(amount * np.clip(gain * self.layer.spot(at, radii, turn), 0, 1), colour)

    def _pupil(self, at, radii):
        return np.hypot((self.layer.x - at[0]) / radii[0], (self.layer.y - at[1]) / radii[1])

    def halo(self, amount, at, radii, width, colour):
        """Colour around the pupil."""
        self.layer.mix(amount * np.exp(-((np.maximum(self._pupil(at, radii) - 1, 0) / width) ** 2)), colour)

    def pupil(self, at, radii, colour, *, hard=1.8, glow=None):
        """glow = (amount, first row, full row, colour) lifts the lower part of the pupil out of the black."""
        q = (1 - self._pupil(at, radii)) * min(radii)
        self.layer.mix(np.clip(q * hard + 0.5, 0, 1), colour)
        if glow:
            amount, a, b, c = glow
            self.layer.mix(amount * np.clip(q, 0, 1) * smoothstep(a, b, self.layer.y), c)

    def ring(self, colour, fade, *, width=(0.7, 1.5), wide=1.0, inner=0.85):
        """The dark edge line: strong under the lid, thinner and paler below, wider at the sides.

        fade = (row, strength) pairs. inner weakens the side towards the nose.
        """
        side = np.abs(self.u) / np.maximum(self.r, 1e-6)
        ink = steps(fade, self.layer.y) * np.where(self.u > 0, 1.0, inner)
        self.layer.mix(ink * (1 - smoothstep(width[0], width[1] + wide * side * ink, self.edge)), colour)

    def rim(self, amount, width, colour):
        """A softer second line inside the ring, at the sides only."""
        side = np.abs(self.u) / np.maximum(self.r, 1e-6)
        self.layer.mix(amount * (1 - smoothstep(*width, self.edge)) * side, colour)

    def shade(self, amount, below, width, factor, wave=(0.4, 0.7)):
        """The shadow of the lid, dimming by a colour factor. below is `Eye.below(field)`."""
        edge = below + wave[0] * np.sin(self.field.x * wave[1])
        self.layer.dim(amount * (1 - smoothstep(*width, edge)), factor)

    def light(self, at, radii, colour, *, hard=1.8):
        """A highlight with a clean edge."""
        self.layer.mix(self.layer.disc(at, radii, hard), colour)

    def put(self, density):
        """Set the iris into the field with a clean soft edge. density counts picture pixels per sheet pixel."""
        k = np.clip(self.edge * density * 0.6 + 0.5, 0, 1)
        self.field.c = self.field.c + (self.layer.c - self.field.c) * k[..., None]


def _upper_lash_band(m_lash):
    """Isolate the primary upper eyelash band from thin crease or lower-lash fragments."""
    h, w = m_lash.shape
    ys_all = np.nonzero(m_lash)[0]
    if not len(ys_all):
        return m_lash
    y_split = float(ys_all.min()) + 0.65 * max(1.0, float(ys_all.max() - ys_all.min()))
    out = np.zeros_like(m_lash)
    for x in range(w):
        ys = np.flatnonzero(m_lash[:, x])
        if not len(ys):
            continue
        breaks = np.where(np.diff(ys) > 2)[0]
        runs, s0 = [], 0
        for b in breaks:
            runs.append((int(ys[s0]), int(ys[b])))
            s0 = b + 1
        runs.append((int(ys[s0]), int(ys[-1])))
        upper = [r for r in runs if 0.5 * (r[0] + r[1]) <= y_split]
        best = max(upper or runs, key=lambda r: r[1] - r[0])
        out[best[0] : best[1] + 1, x] = True
    return out


def _col_bounds(m, n, to_table):
    ys, xs = np.nonzero(m)
    x0, x1 = int(xs.min()), int(xs.max())
    cols = np.round(np.linspace(x0, x1, n)).astype(int)
    top, bot = [], []
    for x in cols:
        cy = np.nonzero(m[:, x])[0]
        if len(cy):
            top.append([float(x), float(cy[0])])
            bot.append([float(x), float(cy[-1])])
    pt = np.asarray(to_table(np.asarray(top, float)), float)
    pb = np.asarray(to_table(np.asarray(bot, float)), float)
    pt = np.column_stack([np.abs(pt[:, 0]), pt[:, 1]])
    pb = np.column_stack([np.abs(pb[:, 0]), pb[:, 1]])
    order = np.argsort(pt[:, 0])
    return pt[order], pb[order]


def _extract_lash_extras(ml, ul, to_table, samples=7):
    """Extract optional double-eyelid crease and lower-lash curves from regions outside the main upper lash."""
    ys_u, xs_u = np.nonzero(ul)
    if not len(ys_u):
        return None, None
    h, w = ml.shape
    u_top = np.full(w, h, dtype=int)
    u_bot = np.full(w, -1, dtype=int)
    for x in range(w):
        ys = np.flatnonzero(ul[:, x])
        if len(ys):
            u_top[x], u_bot[x] = int(ys[0]), int(ys[-1])
    u_mid = 0.5 * (float(ys_u.min()) + float(ys_u.max()))

    crease_pts, lower_pts = [], []
    for x in range(w):
        ys = np.flatnonzero(ml[:, x] & ~ul[:, x])
        if not len(ys):
            continue
        if u_top[x] < h:
            above = ys[ys <= u_top[x] - 2]
            if len(above):
                crease_pts.append([float(x), float(np.median(above))])
        if u_bot[x] >= 0:
            below = ys[ys >= max(u_bot[x] + 4, int(u_mid + 4))]
            if len(below):
                lower_pts.append([float(x), float(np.median(below))])

    def _fit_poly(pts, n):
        if len(pts) < 4:
            return None
        arr = np.asarray(pts, float)
        mapped = np.asarray(to_table(arr), float)
        mapped = np.column_stack([np.abs(mapped[:, 0]), mapped[:, 1]])
        order = np.argsort(mapped[:, 0])
        mapped = mapped[order]
        xs_q = np.linspace(mapped[0, 0], mapped[-1, 0], n)
        ys_q = gaussian_filter1d(np.interp(xs_q, mapped[:, 0], mapped[:, 1]), 1.0, mode="nearest")
        return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(xs_q, ys_q, strict=True)]

    return _fit_poly(crease_pts, max(5, samples - 2)), _fit_poly(lower_pts, max(5, samples - 2))


def _pack_eye_spec(
    over,
    under,
    w_top,
    w_bot,
    i_top,
    i_bot,
    *,
    face_half_width=None,
    crease=None,
    lower_lash=None,
    brow=None,
    brow_widths=None,
):
    opening = np.vstack([w_top, w_bot[-2:0:-1]])
    shut_y = 0.25 * w_top[:, 1] + 0.75 * w_bot[:, 1]
    shut = np.column_stack([w_bot[:, 0], shut_y])

    inner_x, outer_x = float(w_top[0, 0]), float(w_top[-1, 0])
    eye_w = max(1.0, outer_x - inner_x)
    eye_h = max(1.0, float(w_bot[:, 1].max() - w_top[:, 1].min()))
    ix0, ix1 = float(i_top[:, 0].min()), float(i_top[:, 0].max())
    iy0, iy1 = float(i_top[:, 1].min()), float(i_bot[:, 1].max())
    ir_x = max(1.0, 0.5 * (ix1 - ix0))
    vis_h = max(1.0, iy1 - iy0)
    ir_y = max(0.5 * vis_h, 1.05 * ir_x)
    ic_x = 0.5 * (ix0 + ix1)
    ic_y = iy1 - ir_y + 0.08 * vis_h

    pad_x = max(8.0, 0.22 * eye_w)
    pad_y = max(8.0, 0.45 * eye_h)
    eye_box = [
        round(float(min(over[:, 0].min(), inner_x) - pad_x), 2),
        round(float(min(over[:, 1].min(), w_top[:, 1].min()) - pad_y), 2),
        round(float(max(over[:, 0].max(), outer_x) + pad_x), 2),
        round(float(max(under[:, 1].max(), w_bot[:, 1].max()) + pad_y), 2),
    ]
    mid_y = 0.5 * (w_top[:, 1].mean() + w_bot[:, 1].mean())
    core = [
        [round(float(inner_x + 0.30 * eye_w), 2), round(float(mid_y), 2)],
        [round(float(inner_x + 0.70 * eye_w), 2), round(float(mid_y), 2)],
    ]
    # 4 crisp upturned lash spikes strictly INBOARD of outer lash tip `over[-1, 0]` (hand-drawn wing density, zero oblique float)
    over_x, over_y = over[:, 0], over[:, 1]
    ox0, ox1 = float(over_x[0]), float(over_x[-1])
    o_span = max(ox1 - ox0, 1.0)
    spikes = []
    for f0, f1, lift_h in ((0.52, 0.71, 0.18), (0.62, 0.81, 0.26), (0.72, 0.90, 0.22), (0.81, 0.97, 0.15)):
        xa, xb = ox0 + f0 * o_span, ox0 + f1 * o_span
        ya, yb = float(np.interp(xa, over_x, over_y)), float(np.interp(xb, over_x, over_y))
        spikes.append(
            [
                [round(xa, 2), round(ya, 2)],
                [round(0.5 * (xa + xb), 2), round(0.5 * (ya + yb) - 0.45 * lift_h * eye_h, 2)],
                [round(xb, 2), round(yb - lift_h * eye_h, 2)],
            ]
        )
    if crease is None:
        crease = [
            [round(float(over[1, 0]), 2), round(float(over[1, 1] - 0.30 * eye_h), 2)],
            [round(float(over[len(over) // 2, 0]), 2), round(float(over[len(over) // 2, 1] - 0.34 * eye_h), 2)],
            [round(float(over[-2, 0]), 2), round(float(over[-2, 1] - 0.26 * eye_h), 2)],
        ]
    if lower_lash is None:
        lower_lash = [
            [round(float(inner_x + 0.32 * eye_w), 2), round(float(w_bot[len(w_bot) // 2, 1] + 0.05 * eye_h), 2)],
            [round(float(inner_x + 0.68 * eye_w), 2), round(float(w_bot[-2, 1] + 0.04 * eye_h), 2)],
            [round(float(outer_x + 0.02 * eye_w), 2), round(float(w_bot[-1, 1] - 0.04 * eye_h), 2)],
        ]
    # 6 delicate downward lower lash flick hairs anchored along the outer 70% of `lower_lash`
    ll_arr = np.asarray(lower_lash, float)
    ll_x, ll_y = ll_arr[:, 0], ll_arr[:, 1]
    lower_hairs = []
    for k_i, frac in enumerate(np.linspace(0.22, 0.92, 6)):
        hx = float(ll_x[0] + frac * (ll_x[-1] - ll_x[0]))
        hy = float(np.interp(hx, ll_x, ll_y))
        dx_h = (0.025 + 0.015 * frac) * eye_w
        dy_h = (0.14 + 0.04 * (k_i % 2)) * eye_h
        lower_hairs.append([[round(hx, 2), round(hy, 2)], [round(hx + dx_h, 2), round(hy + dy_h, 2)]])
    # Sleek, low, composed anime eyebrow anchored ~0.50*eye_h above upper lash peak (overridden by `brow_mask` when given!)
    if brow is None:
        top_peak = float(over[:, 1].min())
        brow = [
            [round(float(inner_x - 0.06 * eye_w), 2), round(float(top_peak - 0.44 * eye_h), 2)],
            [round(float(inner_x + 0.28 * eye_w), 2), round(float(top_peak - 0.58 * eye_h), 2)],
            [round(float(inner_x + 0.66 * eye_w), 2), round(float(top_peak - 0.62 * eye_h), 2)],
            [round(float(outer_x + 0.02 * eye_w), 2), round(float(top_peak - 0.56 * eye_h), 2)],
            [round(float(outer_x + 0.16 * eye_w), 2), round(float(top_peak - 0.46 * eye_h), 2)],
        ]
        brow_widths = [round(float(f * eye_h), 2) for f in (0.12, 0.22, 0.19, 0.12, 0.04)]
    metrics = {
        "eye_width": round(eye_w, 2),
        "eye_height": round(eye_h, 2),
        "aspect_ratio": round(eye_w / eye_h, 3),
        "gap_to_eye_ratio": round((2.0 * inner_x) / eye_w, 3),
        "iris_to_eye_ratio": round((2.0 * ir_x) / eye_w, 3),
    }
    if face_half_width is not None and face_half_width > 0:
        metrics["inner_over_face_hw"] = round(inner_x / float(face_half_width), 3)
        metrics["iris_cx_over_face_hw"] = round(ic_x / float(face_half_width), 3)
        metrics["eye_w_over_face_hw"] = round(eye_w / float(face_half_width), 3)
    return {
        "under": [[round(float(a), 2), round(float(b), 2)] for a, b in under],
        "over": [[round(float(a), 2), round(float(b), 2)] for a, b in over],
        "opening": [[round(float(a), 2), round(float(b), 2)] for a, b in opening],
        "shut": [[round(float(a), 2), round(float(b), 2)] for a, b in shut],
        "crease": crease,
        "lower_lash": lower_lash,
        "lower_hairs": lower_hairs,
        "spikes": spikes,
        "brow": brow,
        "brow_widths": brow_widths,
        "core": core,
        "iris_centre": [round(ic_x, 2), round(ic_y, 2)],
        "iris_radii": [round(ir_x, 2), round(ir_y, 2)],
        "visible_top": round(iy0, 2),
        "visible_bottom": round(iy1, 2),
        "eye_box": eye_box,
        "scale": round(max(0.25, eye_w / 83.0), 4),
        "metrics": metrics,
    }


def from_masks(lash_mask, white_mask, iris_mask, to_table, *, face_half_width=None, samples=9, threshold=128):
    """Extract `Eye` and `Iris` parameters from 3 eye masks that share the EXACT same pixel canvas.

    Raises ValueError if the three masks have different dimensions — for independently cropped layer masks
    (e.g. separate tight PNG crops of lash, white, and iris), call `fit_masks(..., sclera_rect)` instead.
    """
    if samples < 4:
        raise ValueError("from_masks requires samples >= 4")
    ml, mw, mi = (coverage(m, threshold) for m in (lash_mask, white_mask, iris_mask))
    if not (ml.shape == mw.shape == mi.shape):
        raise ValueError(
            f"from_masks requires identical mask shapes, got {ml.shape}, {mw.shape}, {mi.shape}; "
            "use eyes.fit_masks(lash, white, iris, sclera_rect) for independently cropped masks"
        )
    for name, m in (("lash_mask", ml), ("white_mask", mw), ("iris_mask", mi)):
        if not m.any():
            raise ValueError(f"from_masks found no foreground pixels in {name}")
    ul = _upper_lash_band(ml)
    over, under = _col_bounds(ul, samples, to_table)
    crease, lower_lash = _extract_lash_extras(ml, ul, to_table, samples)
    w_top, w_bot = _col_bounds(mw, samples, to_table)
    i_top, i_bot = _col_bounds(mi, max(7, samples), to_table)
    return _pack_eye_spec(
        over,
        under,
        w_top,
        w_bot,
        i_top,
        i_bot,
        face_half_width=face_half_width,
        crease=crease,
        lower_lash=lower_lash,
    )


def fit_masks(
    lash_mask,
    white_mask,
    iris_mask,
    sclera_rect,
    *,
    brow_mask=None,
    brow_gap_h=0.50,
    face_half_width=None,
    outer_wing_share=0.85,
    inner_side="left",
    preserve_aspect=True,
    samples=9,
    threshold=128,
):
    """Fit independently cropped lash, sclera, iris (and optional brow) masks onto an exact face-measured sclera box.

    sclera_rect       `(inner_away, top_row, outer_away, bot_row)` measured directly on the front face sheet
                      in head-table `(away, row)` pixels (`away > 0` from facial midline).
    brow_mask         optional eyebrow layer mask (e.g. `mask_eye_brow_L.png`); when provided, extracts exact artist
                      eyebrow centerline `brow` and tapered `brow_widths` at the same uniform pixel scale `sx`, seated
                      `brow_gap_h * eye_h` above the upper lash peak. They are 0.65 of the thickness of the mask,
                      as full widths for `ribbon`; `lids.brow` and `lids.carry` take half of a width.
    outer_wing_share  fraction of extra lash width (`lash_w - white_w`) extending past `outer_away` (default 0.85).
    inner_side        `"left"` for character-left (`_L`, viewer-right) masks or `"right"` for `_R` masks.
    preserve_aspect   when True (default), locks BOTH X and Y to the uniform pixel scale `(outer_away - inner_away) / white_w`
                      centered vertically in `sclera_rect`, preserving the exact artist-drawn almond eye aspect ratio
                      even if `top_row` included the upper eyelash.
    Returns the exact dict for `Eye(...)`, `Iris(...)`, `brow`/`brow_widths`, plus anatomical `metrics`.
    """
    if samples < 4:
        raise ValueError("fit_masks requires samples >= 4")
    if inner_side not in ("left", "right"):
        raise ValueError("inner_side must be 'left' or 'right'")
    if not (0.0 <= outer_wing_share <= 1.0):
        raise ValueError("outer_wing_share must be in [0, 1]")
    in_x, top_y, out_x, bot_y = (float(v) for v in sclera_rect)
    if not (0.0 < in_x < out_x and top_y < bot_y):
        raise ValueError("sclera_rect requires (0 < inner_away < outer_away, top_row < bot_row)")
    ml, mw, mi = (coverage(m, threshold) for m in (lash_mask, white_mask, iris_mask))
    if inner_side == "right":
        ml, mw, mi = ml[:, ::-1], mw[:, ::-1], mi[:, ::-1]
    for name, m in (("lash_mask", ml), ("white_mask", mw), ("iris_mask", mi)):
        if not m.any():
            raise ValueError(f"fit_masks found no foreground pixels in {name}")
    ul = _upper_lash_band(ml)

    def _bbox(m):
        ys, xs = np.nonzero(m)
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())

    wx0, wy0, wx1, wy1 = _bbox(mw)
    lx0, ly0, lx1, ly1 = _bbox(ul)
    ix0, iy0, ix1, iy1 = _bbox(mi)
    ww = max(1.0, wx1 - wx0)
    wh = max(1.0, wy1 - wy0)
    sx = (out_x - in_x) / ww
    if preserve_aspect:
        sy = sx
        y_mid = 0.5 * (top_y + bot_y)
        w_top_t = y_mid - 0.5 * wh * sy
        w_bot_t = y_mid + 0.5 * wh * sy
    else:
        sy = (bot_y - top_y) / wh
        w_top_t, w_bot_t = top_y, bot_y

    # Map white_mask strictly onto sclera width (and native aspect when preserve_aspect=True)
    def _map_white(pts):
        p = np.asarray(pts, float)
        return np.column_stack([in_x + (p[:, 0] - wx0) * sx, w_top_t + (p[:, 1] - wy0) * sy])

    w_top, w_bot = _col_bounds(mw, samples, _map_white)

    # Map lash_mask using the SAME uniform scale sx/sy so lash thickness & outer wing stay true to mask
    lw = max(1.0, lx1 - lx0)
    extra = max(0.0, lw * sx - (out_x - in_x))
    lash_in_x = in_x - (1.0 - outer_wing_share) * extra

    def _map_lash(pts):
        p = np.asarray(pts, float)
        return np.column_stack([lash_in_x + (p[:, 0] - lx0) * sx, w_top_t + (p[:, 1] - ly1) * sy])

    over_raw, under_raw = _col_bounds(ul, samples, _map_lash)
    # Seat the lower edge of the upper lash band flush onto the upper sclera rim over the sclera span
    inside = (under_raw[:, 0] >= in_x) & (under_raw[:, 0] <= out_x)
    ref = under_raw[inside] if inside.any() else under_raw
    w_rim_at_lash = np.interp(ref[:, 0], w_top[:, 0], w_top[:, 1])
    dy_seat = float(np.median(w_rim_at_lash - ref[:, 1]))
    over = np.column_stack([over_raw[:, 0], over_raw[:, 1] + dy_seat])
    under = np.column_stack([under_raw[:, 0], under_raw[:, 1] + dy_seat])

    def _map_lash_seated(pts):
        m = _map_lash(pts)
        m[:, 1] += dy_seat
        return m

    crease, lower_lash = _extract_lash_extras(ml, ul, _map_lash_seated, samples)

    # Map iris_mask at the EXACT SAME uniform scale sx/sy centered inside sclera (clipped cleanly at top lid)
    icx_m = 0.5 * (ix0 + ix1)
    icx_t = 0.5 * (in_x + out_x)
    iy_bot_t = w_bot_t - 0.04 * (w_bot_t - w_top_t)

    def _map_iris(pts):
        p = np.asarray(pts, float)
        return np.column_stack([icx_t + (p[:, 0] - icx_m) * sx, iy_bot_t + (p[:, 1] - iy1) * sy])

    i_top, i_bot = _col_bounds(mi, max(7, samples), _map_iris)
    i_top[:, 1] = np.maximum(i_top[:, 1], w_top_t)

    brow_pts, brow_ws = None, None
    if brow_mask is not None:
        mb = coverage(brow_mask, threshold)
        if inner_side == "right":
            mb = mb[:, ::-1]
        if mb.any():
            bx0, by0, bx1, by1 = _bbox(mb)
            bw_t = (bx1 - bx0) * sx
            eye_h_t = max(1.0, float(w_bot[:, 1].max() - w_top[:, 1].min()))
            # Center brow gently over eye (shifting slightly outward to match natural anime brow sweep)
            b_in_x = max(2.0, in_x - 0.15 * max(0.0, bw_t - (out_x - in_x)))
            b_bot_y = float(over[:, 1].min()) - float(brow_gap_h) * eye_h_t
            cols_b = np.round(np.linspace(bx0, bx1, max(7, samples))).astype(int)
            pts_b, ws_b = [], []
            for ci in cols_b:
                cy_b = np.nonzero(mb[:, ci])[0]
                if len(cy_b):
                    xm_b = b_in_x + (float(ci) - bx0) * sx
                    ym_b = b_bot_y + (0.5 * (float(cy_b[0]) + float(cy_b[-1])) - by1) * sy
                    th_b = max(0.03 * eye_h_t, (float(cy_b[-1]) - float(cy_b[0]) + 1.0) * sy * 0.65)
                    pts_b.append([round(xm_b, 2), round(ym_b, 2)])
                    ws_b.append(round(min(th_b, 0.28 * eye_h_t), 2))
            if len(pts_b) >= 4:
                arr_b = np.asarray(pts_b, float)
                arr_b[:, 1] = gaussian_filter1d(arr_b[:, 1], 0.9, mode="nearest")
                brow_pts = [[round(float(a), 2), round(float(b), 2)] for a, b in arr_b]
                ws_b[0] = round(min(ws_b[0], 0.10 * eye_h_t), 2)
                ws_b[-1] = round(min(ws_b[-1], 0.04 * eye_h_t), 2)
                brow_ws = ws_b

    return _pack_eye_spec(
        over,
        under,
        w_top,
        w_bot,
        i_top,
        i_bot,
        face_half_width=face_half_width,
        crease=crease,
        lower_lash=lower_lash,
        brow=brow_pts,
        brow_widths=brow_ws,
    )


def lash_tile(
    base=(17, 8, 10),
    inner=(124, 26, 24),
    outer=(92, 12, 16),
    gleam=(96, 70, 82),
    *,
    size=256,
):
    """Upper eyelash ribbon texture: dark body with warm inner corner tint and subtle specular silk gleam."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = (xx + 0.5) / size, (yy + 0.5) / size
    im = np.broadcast_to(np.asarray(base, np.float32), (size, size, 3)).copy()

    def _mix(k, c):
        im[:] = im + np.clip(k, 0.0, 1.0)[..., None] * (np.asarray(c, np.float32) - im)

    _mix(0.90 * (1.0 - smoothstep(0.02, 0.20, u)), inner)
    _mix(0.75 * smoothstep(0.74, 0.85, u) * smoothstep(0.55, 0.95, v), outer)
    gl = (
        np.exp(-(((v - 0.36) / 0.14) ** 2))
        * smoothstep(0.16, 0.30, u)
        * (1.0 - smoothstep(0.48, 0.65, u))
        * (0.5 + 0.5 * noise1(u * 160.0, 3))
    )
    _mix(0.52 * gl, gleam)
    return np.clip(im, 0, 255)


def paint_jewel_eye(
    eye,
    spec,
    *,
    stops,
    pupil=(34, 7, 11),
    pupil_glow=(88, 22, 28),
    halo_color=(222, 88, 6),
    ring_color=(58, 10, 8),
    rim_color=(150, 52, 8),
    glow_color=(255, 240, 128),
    glint_color=(255, 242, 140),
    catchlight=(255, 255, 255),
    catchlight_rim=(206, 198, 204),
    sclera=(253, 250, 250),
    sclera_shade=(196, 178, 190),
    inner_blush=(240, 184, 180),
    density=10,
):
    """Paint a high-craft anime sclera & jewel iris RGB picture from `spec` (`fit_masks`/`from_masks`) and palette.

    stops  sequence of `(t_in_0_to_1, rgb)` from top (`visible_top`) to bottom (`visible_bottom`) of the visible iris.
    The default colours are those of one golden eye. Read your own from the sheet for any other.
    """
    box = tuple(spec["eye_box"])
    f = Field.over(box, density, sclera)
    below = eye.below(f)
    ew = float(spec["metrics"]["eye_width"])
    eh = float(spec["metrics"]["eye_height"])
    in_x = float(spec["opening"][0][0])
    out_x = float(spec["opening"][len(spec["opening"]) // 2][0])

    # Crisp layered upper-lid sclera shadow + soft rosy inner/outer corner warmth
    f.mix(1.0 - smoothstep(0.08 * eh, 0.46 * eh, below), sclera_shade)
    f.mix(0.88 * (1.0 - smoothstep(0.06 * eh, 0.16 * eh, below + 0.04 * eh * np.sin(f.x * 0.45))), (172, 150, 164))
    mid_y = 0.5 * (float(spec["visible_top"]) + float(spec["visible_bottom"]))
    f.mix(0.68 * f.spot((in_x + 0.06 * ew, mid_y + 0.18 * eh), (0.12 * ew, 0.28 * eh)), inner_blush)
    f.mix(0.36 * f.spot((out_x - 0.04 * ew, mid_y - 0.10 * eh), (0.12 * ew, 0.28 * eh)), inner_blush)

    ic = tuple(spec["iris_centre"])
    rx, ry = (float(v) for v in spec["iris_radii"])
    vt, vb = float(spec["visible_top"]), float(spec["visible_bottom"])
    vh = max(1.0, vb - vt)

    iris = Iris(f, ic, (rx, ry))
    row_stops = [(vt + float(t) * vh, c) for t, c in stops]
    iris.rows(row_stops, ic[0], bend=0.014 * (20.0 / max(rx, 4.0)), tremble=0.045 * vh, grain=10.0 / max(rx, 4.0))
    # Luminous translucent lower-iris glow pool + bright side accent glints
    iris.glow(0.95, (ic[0] - 0.08 * rx, vt + 0.74 * vh), (0.64 * rx, 0.25 * vh), glow_color)
    iris.glow(0.97, (ic[0] + 0.62 * rx, vt + 0.56 * vh), (0.24 * rx, 0.13 * vh), glint_color, turn=-0.42, gain=1.50)
    iris.glow(0.95, (ic[0] - 0.64 * rx, vt + 0.54 * vh), (0.22 * rx, 0.13 * vh), glint_color, turn=0.32, gain=1.40)
    # Warm halo + crisp piercing oval pupil
    pup_at = (ic[0] - 0.04 * rx, vt + 0.42 * vh)
    pup_r = (0.23 * rx, 0.33 * vh)
    iris.halo(0.58, pup_at, pup_r, 0.44, halo_color)
    iris.pupil(pup_at, pup_r, pupil, hard=1.8, glow=(0.52, vt + 0.45 * vh, vt + 0.68 * vh, pupil_glow))
    # Crisp dark limbal ring (strong under upper lid, delicate warm inner rim) + tight upper lid shadow
    iris.ring(
        ring_color,
        [(vt, 1.0), (vt + 0.44 * vh, 0.94), (vt + 0.74 * vh, 0.70), (vb, 0.48)],
        width=(0.052 * rx, 0.115 * rx),
        wide=0.065 * rx,
    )
    iris.rim(0.52, (0.08 * rx, 0.24 * rx), rim_color)
    iris.shade(0.76, below, (0.04 * eh, 0.19 * eh), (0.62, 0.46, 0.52), wave=(0.03 * eh, 0.55))
    # Iconic 2-layer upper catchlight (cool-gray lower rim + pure white bright core)
    iris.light((ic[0] - 0.08 * rx, vt + 0.24 * vh), (0.17 * rx, 0.17 * vh), catchlight_rim, hard=1.7)
    iris.light((ic[0] - 0.06 * rx, vt + 0.21 * vh), (0.14 * rx, 0.14 * vh), catchlight, hard=1.8)
    iris.put(density)
    return f.c


def paint_anime_face(
    field,
    *,
    blush,
    nose_row,
    mouth_row,
    mouth_hw,
    eye_spec=None,
    lip_color=(196, 62, 62),
    lip_edge=(158, 58, 50),
    nostril_color=(204, 106, 96),
    nose_shadow=None,
    highlight=(255, 250, 246),
    front_mask=None,
):
    """Paint clean anime face details onto a `Field`: soft cheek blush, eyelid glow, refined micro-nose, and M-curve lips.

    All mark sizes scale automatically from `u = mouth_hw / 5.9`, so it works identically in body or head-sheet scales.
    """
    u = max(float(mouth_hw) / 5.9, 0.25)
    fm = 1.0 if front_mask is None else np.asarray(front_mask, np.float32)
    ax = np.abs(field.x)
    if nose_shadow is None:
        base_skin = np.median(field.c.reshape(-1, 3), axis=0)
        nose_shadow = tuple(float(0.76 * s + 0.24 * b) for s, b in zip(base_skin, blush, strict=True))

    def _mix(k, c):
        field.mix(fm * k, c)

    # 1. Delicate cheek blush & eye-socket warmth (zero muddy dark cheek/jaw rims)
    if eye_spec is not None:
        in_x = float(eye_spec["opening"][0][0])
        out_x = float(eye_spec["opening"][len(eye_spec["opening"]) // 2][0])
        eye_hi = float(eye_spec["visible_top"])
        eye_lo = float(eye_spec["visible_bottom"])
        ew = max(out_x - in_x, u * 4.0)
        _mix(0.46 * field.spot((out_x - 0.06 * ew, eye_lo + 4.4 * u), (6.4 * u, 5.4 * u), both=True), blush)
        _mix(0.22 * field.spot((0.5 * (in_x + out_x), eye_lo + 4.8 * u), (6.8 * u, 3.6 * u), both=True), blush)
        _mix(0.42 * field.spot((out_x + 0.8 * u, eye_hi - 3.0 * u), (4.0 * u, 2.8 * u), both=True), blush)
        # Bright delicate upper-eyelid gleam
        _mix(0.86 * field.spot((in_x + 0.38 * ew, eye_hi - 1.5 * u), (1.6 * u, 0.42 * u), both=True), highlight)
    else:
        _mix(0.44 * field.spot((24.0 * u, nose_row - 1.0 * u), (7.0 * u, 4.5 * u), both=True), blush)

    # 2. Refined anime micro-nose (subtle skin-matched tip shadow, narrow porcelain highlight, delicate nostril hook — NO pink stripe!)
    ns = smoothstep(nose_row - 5.2 * u, nose_row - 2.4 * u, field.y) * (
        1.0 - smoothstep(nose_row + 0.8 * u, nose_row + 2.4 * u, field.y)
    )
    _mix(0.55 * np.exp(-(((field.x + 0.58 * u) / (0.54 * u)) ** 2)) * (field.x < 0.06 * u) * ns, nose_shadow)
    _mix(
        0.78
        * np.exp(-(((field.x - 0.62 * u) / (0.62 * u)) ** 2 + ((field.y - (nose_row - 1.4 * u)) / (2.4 * u)) ** 2)),
        highlight,
    )
    hook = [
        (-0.76 * u, nose_row + 1.8 * u),
        (-0.38 * u, nose_row + 2.2 * u),
        (-0.04 * u, nose_row + 2.6 * u),
        (0.06 * u, nose_row + 3.1 * u),
    ]
    _mix(0.84 * field.line(hook, (0.14 * u, 0.32 * u, 0.28 * u, 0.08 * u), soft=0.12 * u), nostril_color)

    # 3. Crisp delicate anime M-curve mouth + subtle lip warmth, twin lower-lip gloss dots & under-lip shadow
    _mix(0.45 * field.spot((0.0, mouth_row + 0.55 * u), (3.4 * u, 1.0 * u)), blush)
    for gx in (-0.9 * u, 1.5 * u):
        _mix(0.80 * field.spot((gx, mouth_row + 0.90 * u), (0.85 * u, 0.25 * u)), highlight)
    _mix(0.48 * field.spot((0.15 * u, mouth_row + 2.25 * u), (2.3 * u, 0.65 * u)), blush)
    m_pts = [
        (x * u, mouth_row + dy * u)
        for x, dy in (
            (-5.8, 0.08),
            (-4.2, 0.08),
            (-2.6, 0.00),
            (-1.2, -0.08),
            (0.0, 0.20),
            (1.2, -0.08),
            (2.6, 0.00),
            (4.2, 0.08),
            (5.8, 0.08),
        )
    ]
    m_ws = [w * u for w in (0.14, 0.34, 0.30, 0.34, 0.42, 0.34, 0.30, 0.34, 0.14)]
    m_line = field.line(m_pts, m_ws, soft=0.12 * u)
    e_m = smoothstep(2.5 * u, 5.2 * u, ax)
    _mix(m_line * (1.0 - e_m), lip_color)
    _mix(m_line * e_m, lip_edge)
    return field.c
