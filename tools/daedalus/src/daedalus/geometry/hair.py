"""An angular guide fitted to both section radii, followed by closed, tapered locks."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BPoly, CubicSpline, PchipInterpolator
from scipy.spatial import KDTree

from ..tables import Sections
from .loft import ring, surface
from .mesh import unit


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _lift(delta, blend):
    """C1 positive part when a blending interval is requested."""
    offset = np.maximum(delta, 0)
    if blend:
        offset += np.maximum(0, blend - abs(delta)) ** 2 / (4 * blend)
    return offset


def _latitude(t, start, hem):
    """Identical rings around the crown. Only the lower part responds to a sharp hem."""
    common = np.min(hem)
    return start + (common - start) * t + (hem - common) * _ease((t - 0.40) / 0.60)


@dataclass(frozen=True)
class Lock:
    start_deg: float
    end_deg: float
    start_row: float
    end_row: float
    width_px: float
    depth_px: float
    lift_px: float = 0
    bend_deg: float = 0


class _Fringe(ABC):
    hem: PchipInterpolator

    @abstractmethod
    def _section(self, row):
        """Section centre and lateral and frontal radii at a given row."""

    def clear_front(self, across, forward, row, *, gap_px=0, blend_px=1):
        """Lift only the segments of the fringe hidden behind a cap."""
        if gap_px < 0 or blend_px < 0:
            raise ValueError("invalid fringe clearance")
        cx, mid, half, depth = self._section(row)
        u = (np.asarray(across) - cx) / np.maximum(half, 1e-12)
        v = np.sqrt(np.maximum(0, 1 - u * u))
        threshold = mid + depth * v + gap_px
        present = (abs(u) < 1) & (half > 0) & (np.asarray(row) <= self.hem(np.arctan2(u, v)))
        return np.where(present, forward + _lift(threshold - forward, blend_px), forward)


class Guide(_Fringe):
    """The cap, fringe, sides and back share one meridian profile and may end on different rows."""

    def __init__(self, coords, table, hem):
        angles, rows = np.asarray(hem, float).T
        if (
            angles[0] != -180
            or angles[-1] != 180
            or not np.isclose(rows[0], rows[-1])
            or rows.min() <= table.start
            or rows.max() > table.end
        ):
            raise ValueError("hem must close at ±180° within the guide rows")
        self.hem = PchipInterpolator(np.deg2rad(angles), rows)
        self.coords, self.table = coords, table
        self.rise = min(table.data[1, 0] - table.start, (rows.min() - table.start) * 0.5)
        h = 1e-5 * self.rise
        half, front, back, _, _ = table(table.start + self.rise + np.array([-h, 0, h]))
        self.crown = []
        # Match radius and slope at the first section. Quadratic squared radii
        # give a horizontal tangent at the pole, even if the first radius is tiny.
        for r in (half, (front - back) * 0.5):
            slope = (r[2] - r[0]) / (2 * h)
            self.crown.append((r[1], np.clip(2 * self.rise * slope / r[1] - 1, -1, 0.85)))

    @classmethod
    def scalp(cls, coords, head, hem, *, clearance_px=1.5):
        """An inner hair liner following the skull, underneath independent fringe curves.

        Fit the full row widths and front/back planes separately. Start the pole
        above the first skull row so a parting cannot expose an open cap.
        The liner is an ellipse. A head with a full front (power over 2) or with
        relief under the hair needs more clearance, and is refused until it has it.
        """
        if clearance_px <= 0:
            raise ValueError("scalp clearance must be positive")
        gap = clearance_px
        rows = np.unique(np.r_[head.data[:, 0], np.linspace(head.start, head.end, 64)])
        half, front, back, _, x = head(rows)
        f = front + gap
        table = np.column_stack((rows, half + gap, f, back - gap, f, x))
        pole = table[0].copy()
        pole[0] -= gap
        guide = cls(coords, Sections(np.vstack((pole, table))), hem)
        row = np.linspace(head.start, head.end, 160)[:, None]
        across, forward = ring(head, row, np.linspace(-np.pi, np.pi, 181))
        cx, mid, wide, deep = guide._section(row)
        u, v = (across - cx) / wide, (forward - mid) / deep
        bare = (np.hypot(u, v) > 1) & (row <= guide.hem(np.arctan2(u, v)))
        if bare.any():
            rows = row[bare.any(axis=1), 0]
            rows = f"{rows[0]:.0f} to {rows[-1]:.0f}"
            raise ValueError(f"the head comes through its scalp in rows {rows}, raise clearance_px")
        return guide

    def _section(self, row):
        d = np.clip((row - self.table.start) / self.rise, 0, 1)
        half, front, back, _, cx = self.table(row)
        x, y = (
            np.where(d < 1, r * np.sqrt(d * (1 + a * (d - 1))), original)
            for (r, a), original in zip(self.crown, (half, (front - back) * 0.5), strict=True)
        )
        return cx, (front + back) * 0.5, x, y

    def point(self, angle, row):
        cx, mid, half, depth = self._section(row)
        return self.coords.to_xyz(cx + half * np.sin(angle), mid + depth * np.cos(angle), row)

    def shell(self, name, *, rows=24, sides=64, thickness_px=1.0, uv_layout="split", line=1):
        u = np.linspace(-np.pi, np.pi, sides + 1)
        t = np.linspace(0, 1, rows + 1)[1:, None]
        r = _latitude(t**1.5, self.table.start, self.hem(u))
        return surface(
            name,
            self.point(u, r),
            thickness=thickness_px * self.coords.px_to_m,
            line=np.asarray(line) * np.clip(4 * t, 0, 1),
            apex=self.point(0, self.table.start),
            uv_layout=uv_layout,
        )

    def buried(self, p):
        x, f, row = self.coords.from_xyz(p)
        cx, mid, half, depth = self._section(row)
        a, b = (x - cx) / np.maximum(half, 1e-12), (f - mid) / np.maximum(depth, 1e-12)
        return (row > self.table.start) & (row <= self.hem(np.arctan2(a, b))) & (np.hypot(a, b) < 1 - 1e-6)

    def sweep(self, name, lock, *, rows=18, sides=10):
        if min(lock.width_px, lock.depth_px) <= 0 or lock.end_row <= lock.start_row:
            raise ValueError("invalid lock")
        t = np.linspace(0, 1, rows)
        row = lock.start_row + (lock.end_row - lock.start_row) * t
        theta = np.deg2rad(lock.start_deg + (lock.end_deg - lock.start_deg) * t + lock.bend_deg * 4 * t * (1 - t))
        center = self.point(theta, row)
        half, front, back, _, _ = self.table(row)
        right = np.stack(
            (half * np.cos(theta), (front - back) * 0.5 * np.sin(theta), np.zeros_like(theta)), axis=-1
        )
        down = unit(np.gradient(center, axis=0))
        outward = unit(np.cross(down, right))
        right = unit(np.cross(outward, down))
        px = self.coords.px_to_m
        center += outward * (px * lock.lift_px)
        taper = (0.035 + 0.965 * (1 - t**4)) * (0.64 + 0.36 * np.sin(np.pi * t))
        width, depth = (px * taper[:, None] * r for r in (lock.width_px, lock.depth_px))
        a = np.linspace(-np.pi, np.pi, sides + 1)[None, :, None]
        ring = (
            center[:, None, :] + np.sin(a) * (right * width)[:, None, :] + np.cos(a) * (outward * depth)[:, None, :]
        )
        fade = np.minimum(np.clip(t * 6, 0, 1), np.clip((1 - t) * 7, 0, 1))
        part = surface(name, ring, caps=True, line=fade[:, None])
        part.line_width[self.buried(part.vertices)] = 0
        return part, (center, right, outward, width[:, 0], depth[:, 0])


def locks(guide, name, descriptions, **sampling):
    """Evaluate neighbouring elliptical sweeps at the closest point of each candidate segment."""
    made = [guide.sweep(f"{name}.{i:03}", item, **sampling) for i, item in enumerate(descriptions)]
    return _occlusion(made)


def _ratio(axis, radius, ii, j, t, diff):
    """Signed transverse distance in units of the interpolated radius."""
    direction = unit(axis[ii, j] * (1 - t[:, None]) + axis[ii, j + 1] * t[:, None])
    return (diff * direction).sum(1) / np.maximum(radius[ii, j] * (1 - t) + radius[ii, j + 1] * t, 1e-12)


def _occlusion(made):
    if len(made) < 2:
        return [part for part, _ in made]
    parts, frames = zip(*made, strict=True)
    c, u, v, w, d = (np.stack(attribute) for attribute in zip(*frames, strict=True))
    centers = (c[:, 1:] + c[:, :-1]) * 0.5
    reach = np.linalg.norm(np.diff(c, axis=1), axis=2).max() * 0.5 + max(w.max(), d.max()) * 1.35
    tree = KDTree(centers.reshape(-1, 3), leafsize=16)
    for owner, part in enumerate(parts):
        p = part.vertices
        near = tree.query_ball_point(p, reach, return_sorted=True)
        count = np.array([len(a) for a in near])
        i = np.repeat(np.arange(len(p)), count)
        ii, j = np.divmod(np.concatenate(near).astype(int), centers.shape[1])
        keep = ii != owner
        i, ii, j = i[keep], ii[keep], j[keep]
        start = c[ii, j]
        delta = c[ii, j + 1] - start
        t = ((p[i] - start) * delta).sum(1) / np.maximum((delta * delta).sum(1), 1e-16)
        diff = p[i] - start - delta * t[:, None]

        distance = np.hypot(_ratio(u, w, ii, j, t, diff), _ratio(v, d, ii, j, t, diff))
        closest = np.full(len(p), 2.0)
        np.minimum.at(closest, i, np.where((t >= 0) & (t <= 1), distance, 2.0))
        part.ao = 0.65 + 0.35 * np.clip((closest - 0.75) / 0.6, 0, 1)
        part.line_width *= np.clip((closest - 1) * 5, 0, 1)
    return list(parts)


class Dome(_Fringe):
    """Ellipsoidal crown with a single pole and a row-defined hairline."""

    def __init__(self, coords, center_px, radii_px, hem=None, back_radius_px=None):
        self.coords = coords
        self.cx, self.cf, self.row = center_px
        self.rx, self.rf, self.rz = radii_px
        self.rb = self.rf if back_radius_px is None else back_radius_px
        if min(self.rx, self.rf, self.rz, self.rb) <= 0:
            raise ValueError("dome radii must be positive")
        a, r = np.array(hem if hem is not None else [[-180, self.row], [180, self.row]], float).T
        if a[0] != -180 or a[-1] != 180 or not np.isclose(r[0], r[-1]) or np.max(abs(r - self.row)) >= self.rz:
            raise ValueError("dome hem must close at ±180° and stay between poles")
        self.hem = PchipInterpolator(np.deg2rad(a), r)

    def _section(self, row):
        t = (np.asarray(row) - self.row) / self.rz
        k = np.sqrt(np.maximum(0, 1 - t * t))
        return self.cx, self.cf, self.rx * k, self.rf * k

    def clear_radial(self, across, forward, row, *, gap_px=0, blend_px=1, release_px=12):
        """Keep temple and rear strands on the crown, returning smoothly to the free curve.

        Preserve the drawing row and the azimuth about the dome axis. Apply
        before fitting a Strand so its cut root can still be tucked inside.
        """
        if gap_px < 0 or blend_px < 0 or release_px <= 0:
            raise ValueError("invalid radial clearance")
        x, f, r = np.broadcast_arrays(across, forward, row)
        dx, df = x - self.cx, f - self.cf
        u, v = dx / self.rx, df / np.where(df >= 0, self.rf, self.rb)
        rho = np.hypot(u, v)
        length = np.hypot(dx, df)
        lat = np.sqrt(np.maximum(0, 1 - ((r - self.row) / self.rz) ** 2))
        radius = lat * length / np.maximum(rho, 1e-12)
        delta = _lift(radius - length + gap_px, blend_px)
        hem = self.hem(np.arctan2(u, v))
        offset = np.where((lat > 0) & (rho > 1e-12), delta * _ease(1 - (r - hem) / release_px), 0)
        factor = offset / np.maximum(length, 1e-12)
        return x + dx * factor, f + df * factor

    def plant(self, center, tangent, pad_px, blend_px):
        """Hide a cut root inside the ellipsoid without moving the free end.

        A ball of radius pad_px fits at the new root by the triangle inequality
        in scaled coordinates. Fade the small translation by distance along
        the strand, with zero derivative at both ends of the transition.
        """
        px = self.coords.px_to_m
        origin = self.coords.to_xyz(self.cx, self.cf, self.row)
        delta = center[0] - origin
        radii = np.array([self.rx, self.rf if delta[1] <= 0 else self.rb, self.rz])
        limit = 1 - pad_px / min(radii.min(), self.rf, self.rb)
        if limit <= 0 or blend_px <= 0:
            raise ValueError("root is too wide or blend distance is not positive")
        rho = np.linalg.norm(delta / (radii * px))
        if rho <= limit:
            return center, tangent
        offset = delta * (limit / rho - 1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
        span = min(blend_px * px, s[-1])
        if 1.5 * np.linalg.norm(offset) >= span:
            raise ValueError("root too far outside dome for root_blend_px")
        u = np.clip(s[:, None] / span, 0, 1)
        derivative = -6 * u * (1 - u) * np.linalg.norm(tangent, axis=1, keepdims=True) / span
        return center + (1 - _ease(u)) * offset, tangent + derivative * offset

    def shell(self, name, *, rows=28, sides=64, thickness_px=1.0, line=1, uv_layout="shared"):
        if thickness_px >= min(self.rx, self.rf, self.rz, self.rb):
            raise ValueError("dome thickness exceeds radius")
        u = np.linspace(-np.pi, np.pi, sides + 1)
        t = np.linspace(0, 1, rows + 1)[1:, None]
        limit = np.arccos((self.row - self.hem(u)) / self.rz)
        phi = _latitude(t, 0, limit)
        ring = np.sin(phi)
        f = np.cos(u)
        p = self.coords.to_xyz(
            self.cx + self.rx * ring * np.sin(u),
            self.cf + np.where(f >= 0, self.rf, self.rb) * ring * f,
            self.row - self.rz * np.cos(phi),
        )
        apex = self.coords.to_xyz(self.cx, self.cf, self.row - self.rz)
        return surface(
            name,
            p,
            thickness=thickness_px * self.coords.px_to_m,
            apex=apex,
            line=np.asarray(line) * _ease(t * 4),
            uv_layout=uv_layout,
        )

    def buried(self, points):
        x, f, row = self.coords.from_xyz(points)
        u = (x - self.cx) / self.rx
        v = (f - self.cf) / np.where(f >= self.cf, self.rf, self.rb)
        z = (row - self.row) / self.rz
        return (row <= self.hem(np.arctan2(u, v))) & (u * u + v * v + z * z < 1 - 1e-6)


def _transport(tangent, hint):
    """Minimal rotations between consecutive tangents survive straight segments and S-inflections."""
    first = tangent[0]
    n = hint - first * (hint @ first)
    if np.linalg.norm(n) < 1e-8:
        axis = np.eye(3)[np.argmin(abs(first))]
        n = axis - first * (axis @ first)
    n = unit(n)
    result = [n]
    for t, nxt in zip(tangent[:-1], tangent[1:], strict=True):
        denom = 1 + t @ nxt
        if denom < 1e-8:
            raise ValueError("strand reverses at a cusp")
        n = unit(n - (t + nxt) * ((n @ nxt) / denom))
        result.append(n)
    return np.array(result)


@dataclass(frozen=True)
class Strand:
    """Independent spatial spline. Sizes are radii in SSOT pixels, specified at control points."""

    points: list
    width_px: float | list
    depth_px: float | list
    normal: tuple | list = (0, 1, 0)
    roll_deg: float | list = 0
    line: float = 1
    back_scale: float = 1
    taper: bool = True
    interpolation: str = "spline"
    section: str = "ellipse"
    root_blend_px: float = 0

    def sweep(self, name, coords, *, rows=36, sides=12, guide=None):
        points = coords.points(self.points)
        if points.ndim != 2 or len(points) < 2 or rows < 3 or sides < 5:
            raise ValueError("a strand requires at least two controls and 3×5 samples")
        ds = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if ds.min() < 1e-10 or not 0 < self.back_scale <= 1:
            raise ValueError("repeated strand point or invalid back scale")
        controls = np.r_[0, np.cumsum(ds)]
        controls /= controls[-1]
        t = np.linspace(0, 1, rows)
        if self.interpolation == "bezier":
            if (len(points) - 1) % 3:
                raise ValueError("piecewise cubic Bezier strands need 3n+1 controls")
            controls = np.linspace(0, 1, len(points))
            handles = np.arange(4)[:, None] + np.arange(0, len(points) - 1, 3)
            path = BPoly(points[handles], controls[::3])
            center, tangent = path(t), path(t, 1)
        elif self.interpolation == "spline":
            path = CubicSpline(controls, points, axis=0, bc_type="natural")
            center, tangent = path(t), path(t, 1)
        elif self.interpolation == "sampled" and len(points) == rows:
            controls = t
            center, tangent = points, np.gradient(points, axis=0)
        else:
            raise ValueError("use spline, bezier or sampled with one point per row")
        if np.linalg.norm(tangent, axis=1).min() < 1e-9:
            raise ValueError("strand spline must have a tangent everywhere")
        if self.root_blend_px:
            if not isinstance(guide, Dome) or guide.coords != coords:
                raise ValueError("root_blend_px needs a dome in the same coordinate system")
            root = np.hypot(np.ravel(self.width_px)[0], np.ravel(self.depth_px)[0])
            center, tangent = guide.plant(center, tangent, root + 0.1, self.root_blend_px)
        tangent = unit(tangent)
        hint = np.asarray(self.normal, float) * [1, -1, -1]
        if hint.ndim == 1:
            outward = _transport(tangent, hint)
        else:
            ref = PchipInterpolator(controls, hint)(t)
            outward = ref - tangent * np.sum(tangent * ref, axis=1)[:, None]
            if np.linalg.norm(outward, axis=1).min() < 1e-8:
                raise ValueError("strand normals cannot be parallel to the curve")
            outward = unit(outward)
        side = unit(np.cross(outward, tangent))

        def values(data):
            return PchipInterpolator(controls, np.broadcast_to(data, controls.shape))(t)

        roll = np.deg2rad(values(self.roll_deg))[:, None]
        outward, side = (np.cos(roll) * outward + np.sin(roll) * side, np.cos(roll) * side - np.sin(roll) * outward)
        w, d = values(self.width_px), values(self.depth_px)
        if min(w.min(), d.min()) < -1e-10 or min(w[1:-1].min(), d[1:-1].min()) <= 0:
            raise ValueError("a strand needs positive radii except at the ends")
        profile = (0.68 + 0.32 * _ease(t * 4)) * (1 - 0.98 * t**3) if self.taper else 1
        w, d = (coords.px_to_m * np.maximum(r * profile, 0.005) for r in (w, d))
        a = np.linspace(-np.pi, np.pi, sides + 1)[None, :, None]
        z = np.cos(a)
        lateral = np.sin(a)
        if self.section == "lens":
            lateral = np.sign(lateral) * abs(lateral) ** 0.9
            z = np.where(z >= 0, np.maximum(0, z) ** 1.15, z)
        elif self.section != "ellipse":
            raise ValueError("strand section must be ellipse or lens")
        cross = np.where(z < 0, self.back_scale * z, z)
        ring = (
            center[:, None, :]
            + lateral * (side * w[:, None])[:, None, :]
            + cross * (outward * d[:, None])[:, None, :]
        )
        fade = _ease((t - 0.03) / 0.15) * _ease((0.98 - t) / 0.20) * self.line
        part = surface(name, ring, caps=True, line=fade[:, None])
        if self.root_blend_px and guide is not None and not np.all(guide.buried(ring[0])):
            raise ValueError("strand root crosses dome hem")
        return part, (center, side, outward, w, d)

    def mesh(self, name, coords, *, guide=None, **sampling):
        part, _ = self.sweep(name, coords, guide=guide, **sampling)
        if guide is not None:
            part.line_width[guide.buried(part.vertices)] = 0
        return part


def strands(name, coords, descriptions, *, guide=None, **sampling):
    """Neighbour occlusion on free curves. An optional dome can also anchor the roots."""
    made = [item.sweep(f"{name}.{i:03}", coords, guide=guide, **sampling) for i, item in enumerate(descriptions)]
    parts = _occlusion(made)
    if guide is not None:
        for part in parts:
            part.line_width[guide.buried(part.vertices)] = 0
    return parts
