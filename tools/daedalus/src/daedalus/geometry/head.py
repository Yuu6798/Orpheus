"""Local relief on a head section. Rows are those of the sheet. Places across it count from the centre of the section."""

import numpy as np
from scipy.interpolate import PchipInterpolator


def _profile(value):
    """Constant or clamped PCHIP in full-sheet rows."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        if not np.isfinite(value):
            raise ValueError("nonfinite head profile")
        return lambda row: float(value)
    x, y = np.asarray(value, float).T
    curve = PchipInterpolator(x, y)
    return lambda row: curve(np.clip(row, x[0], x[-1]))


def _bump(at, radii, offset_px, mirror=False, tilt_deg=0):
    x, row = at
    width, height = radii
    if min(width, height) <= 0 or (mirror and x == 0):
        raise ValueError("invalid relief radii or mirror centre")
    a = np.deg2rad(tilt_deg)
    c, s = np.cos(a), np.sin(a)

    def sample(u, r):
        dx, dy = u - x, r - row
        return offset_px * np.exp(-(((c * dx + s * dy) / width) ** 2) - ((c * dy - s * dx) / height) ** 2)

    if mirror:
        return lambda u, r: sample(u, r) + sample(-u, r)
    return sample


def _ridge(profile, width_px, center_px=0):
    """A varying-width bridge, muzzle or other continuous vertical relief."""
    height = _profile(profile)
    width, center = _profile(width_px), _profile(center_px)

    def sample(x, row):
        radius = width(row)
        if np.any(np.asarray(radius) <= 0):
            raise ValueError("ridge width must stay positive")
        return height(row) * np.exp(-(((x - center(row)) / radius) ** 2))

    return sample


class Sculpt:
    """A superelliptic front, elliptic back and smooth relief sharing a single zero set.

    Distances, widths and offsets are in SSOT pixels. A bilateral pair is summed
    rather than reflected across |x|, preserving a smooth derivative down the nose.
    """

    def __init__(self, base, *, power=2, mid_shift_px=0, mid_px=None, jaw=None, bumps=(), ridges=()):
        if not getattr(base, "plain", True):
            raise ValueError("one sculpt holds all relief of a head: its base has relief of its own")
        self.base = base
        self.data = base.data
        self.start, self.end = base.start, base.end
        self.power = _profile(power)
        if mid_px is not None and mid_shift_px != 0:
            raise ValueError("use either mid_px or mid_shift_px, not both")
        self.shift = _profile(mid_shift_px)
        self.mid_target = None if mid_px is None else _profile(mid_px)
        self.jaw = jaw
        if jaw is not None:
            start, end, amount = jaw
            if not self.start <= start < end <= self.end or not 0 <= amount < 1:
                raise ValueError("jaw requires [start_row, end_row, narrowing fraction]")
        self.features = [_bump(**item) for item in bumps] + [_ridge(**item) for item in ridges]
        own = [mid_px is not None, np.ndim(power) or power != 2, np.ndim(mid_shift_px) or mid_shift_px != 0]
        self.plain = not (self.features or any(own))
        self.parameters(np.linspace(self.start, self.end, 128))

    def __call__(self, row):
        half, front, back, cheek, cx = self.base(row)
        if self.jaw is not None:
            start, end, amount = self.jaw
            t = np.clip((np.asarray(row) - start) / (end - start), 0, 1)
            half = half * (1 - amount * t * t * (3 - 2 * t))
        return half, front, back, cheek, cx

    def parameters(self, row):
        half, front, back, cheek, cx = self(row)
        mid = (cheek + back) * 0.5 + self.shift(row) if self.mid_target is None else self.mid_target(row)
        power = self.power(row)
        if (
            np.any(mid <= back)
            or np.any(mid >= cheek)
            or np.any(np.asarray(power) < 1.25)
            or np.any(np.asarray(power) > 8)
        ):
            raise ValueError("invalid front profile or superellipse power")
        return half, cx, mid, mid - back, cheek - mid, front - cheek, power

    def _front(self, x, row, u, depth, nose, power):
        # Fade local features out at the meridian. Keep an analytic implicit
        # surface for the volume solver even where the slope is vertical.
        k = np.clip(1 - np.minimum(1, abs(u)) ** power, 0, 1)
        v = k ** (1 / power)
        t = np.clip(v / 0.38, 0, 1)
        relief = sum(f(x, row) for f in self.features)
        radius = depth + nose * v**19 + relief * t * t * (3 - 2 * t) / np.maximum(v, 1e-12)
        if np.any(radius <= 0):
            raise ValueError("facial relief crosses section centre")
        return v, radius

    def surface(self, across, row):
        half, cx, mid, _, depth, nose, power = self.parameters(row)
        x = np.asarray(across) - cx
        v, radius = self._front(x, row, x / half, depth, nose, power)
        return mid + v * radius

    def radial(self, across, forward, row):
        half, cx, mid, back, depth, nose, power = self.parameters(row)
        x = np.asarray(across) - cx
        u = x / half
        _, radius = self._front(x, row, u, depth, nose, power)
        z = forward - mid
        norm = np.where(z < 0, np.hypot(u, z / back), (abs(u) ** power + abs(z / radius) ** power) ** (1 / power))
        return (norm - 1) * np.minimum(half, np.minimum(back, radius))

    def ring(self, row, angle):
        half, cx, mid, back, _, _, power = self.parameters(row)
        c, s = np.cos(angle), np.sin(angle)
        x = cx + half * np.where(c >= 0, np.sign(s) * abs(s) ** (2 / power), s)
        return x, np.where(c >= 0, self.surface(x, row), mid + back * c)

    def midline(self, row):
        """Exact side-profile forward coordinate along the section centreline cx(row)."""
        return self.surface(self(row)[4], row)

    def oblique_extent(self, row, yaw_deg=45.0, *, side=1, samples=361):
        """Maximum horizontal silhouette reach at an oblique yaw angle (degrees, 0=front, 90=profile).

        Measures max(side * x * cos(yaw) + forward * sin(yaw)) around each horizontal section ring,
        where side=+1 checks the +x side and side=-1 checks the -x side.
        """
        if not 0 <= yaw_deg <= 90 or side not in (-1, 1) or samples < 16:
            raise ValueError("yaw_deg must lie in [0, 90], side in (-1, 1), and samples >= 16")
        r = np.asarray(row, float)
        scalar = r.ndim == 0
        r_col = np.atleast_1d(r)[:, None]
        angle = np.linspace(-np.pi, np.pi, samples)[None, :]
        x, fwd = self.ring(r_col, angle)
        rad = np.deg2rad(yaw_deg)
        extent = np.max(side * x * np.cos(rad) + fwd * np.sin(rad), axis=1)
        return float(extent[0]) if scalar else extent

    def solve_mid_px(self, rows, target_extent, yaw_deg=45.0, *, side=1, margin_px=0.45, samples=361, iters=24):
        """Solve per-row `mid_px` directly from oblique silhouette reach targets in one pass (no render loop).

        Exploits the strict monotonicity of `side * x * cos(yaw) + forward * sin(yaw)` with respect to `mid`
        on [back + margin_px, cheek - margin_px]. Returns `[[row, mid_px], ...]` ready for `Sculpt(base, mid_px=...)`.
        """
        if not 0 < yaw_deg < 90 or side not in (-1, 1) or margin_px <= 0 or samples < 16 or iters < 4:
            raise ValueError("solve_mid_px requires 0 < yaw_deg < 90, side in (-1, 1), positive margin_px")
        r_arr = np.atleast_1d(np.asarray(rows, float))
        t_arr = np.atleast_1d(np.asarray(target_extent, float))
        if r_arr.shape != t_arr.shape or r_arr.ndim != 1 or len(r_arr) == 0:
            raise ValueError("rows and target_extent must be matching 1D arrays")
        if np.any(r_arr < self.start) or np.any(r_arr > self.end):
            raise ValueError("rows must lie within [start, end]")
        half, front, back, cheek, cx = self(r_arr)
        lo = back + margin_px
        hi = cheek - margin_px
        if np.any(lo >= hi):
            raise ValueError("margin_px leaves no feasible interval between back and cheek")
        power = np.broadcast_to(np.asarray(self.power(r_arr), float), r_arr.shape)
        nose = front - cheek
        angle = np.linspace(-np.pi, np.pi, samples)[None, :]
        c, s = np.cos(angle), np.sin(angle)
        p_col = power[:, None]
        x_rel = half[:, None] * np.where(c >= 0, np.sign(s) * np.abs(s) ** (2.0 / p_col), s)
        x = cx[:, None] + x_rel
        u = x_rel / half[:, None]
        k = np.clip(1.0 - np.minimum(1.0, np.abs(u)) ** p_col, 0.0, 1.0)
        v = k ** (1.0 / p_col)
        t_fade = np.clip(v / 0.38, 0.0, 1.0)
        relief = sum(f(x_rel, r_arr[:, None]) for f in self.features) if self.features else 0.0
        extra = nose[:, None] * v**19 + relief * t_fade * t_fade * (3.0 - 2.0 * t_fade) / np.maximum(v, 1e-12)
        rad = np.deg2rad(yaw_deg)
        x_proj = side * x * np.cos(rad)
        sin_y = np.sin(rad)

        def _reach(mid_vec):
            m = mid_vec[:, None]
            fwd_f = m + v * (cheek[:, None] - m + extra)
            fwd_b = m + (m - back[:, None]) * c
            fwd = np.where(c >= 0, fwd_f, fwd_b)
            return np.max(x_proj + fwd * sin_y, axis=1)

        a, b = lo.copy(), hi.copy()
        for _ in range(iters):
            mid = 0.5 * (a + b)
            over = _reach(mid) > t_arr
            b = np.where(over, mid, b)
            a = np.where(over, a, mid)
        solved = 0.5 * (a + b)
        return [[round(float(r), 4), round(float(m), 4)] for r, m in zip(r_arr, solved, strict=True)]


def front_uv(part, coords, box, rear_uv=None):
    """Project a finished face map. Split UVs at rear triangles without introducing a shading seam."""
    x0, r0, x1, r1 = box
    if not (x0 < x1 and r0 < r1):
        raise ValueError("invalid front_uv box")
    x, _, row = coords.from_xyz(part.vertices)
    uv = np.clip(np.column_stack(((x - x0) / (x1 - x0), (r1 - row) / (r1 - r0))), 0, 1)
    if rear_uv is None:
        part.uv = uv
        return part
    from .mesh import PartMesh, area_vectors

    faces = part.faces.copy()
    rear = area_vectors(part.vertices, faces)[:, 1] >= 0
    # Re-use rear-only vertices. Duplicate just the shared boundary.
    border = np.intersect1d(faces[rear], faces[~rear])
    index = np.r_[np.arange(len(x)), border]
    lookup = np.arange(len(x))
    lookup[border] = len(x) + np.arange(len(border))
    faces[rear] = lookup[faces[rear]]
    uv = uv[index]
    uv[faces[rear]] = rear_uv
    seam = part.seam if part.seam is not None else np.arange(len(x))
    return PartMesh(
        part.part_id,
        part.vertices[index],
        faces,
        uv,
        part.line_width[index],
        part.sdf_ref,
        part.ao[index],
        seam[index],
        part.material,
        shares=part.shares and {bone: np.broadcast_to(v, len(x))[index] for bone, v in part.shares.items()},
        moves={name: move[index] for name, move in part.moves.items()},
        owner=part.owner,
    )
