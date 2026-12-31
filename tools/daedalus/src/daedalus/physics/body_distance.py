"""Bounded signed distances in the rest axes of a rigid carrier, in millimetres.

The bake uses oriented scan conversion and two Euclidean distance transforms.
Near closed surfaces we refine the grid sites against the triangles, including
thin tips with no interior sites. Between sites the query is still interpolated.
Queries never extrapolate beyond the padded volume. Inspection of posed triangles
is independent of this approximation.
"""

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ..recast.samples import _runs

VERSION = b"carrier-distance-v3"
MAX_VOXELS = 32_000_000
DEFAULT_GRID_MM = 1.5
MAX_GRID_MM = 1.8
# Width of the exact band in cells. It has to exceed sqrt(3), the diagonal of one
# cell, and stay inside the padding of the volume.
BAND = 3.0
BLOCK = 1 << 16


def reliable_clearance(pitch):
    """Half-cell diagonal bounds overestimation for a point inside a closed carrier.

    Each outside corner is at most one cell diagonal from the surface, so
    its distance is refined. Its contribution is bounded by the distance
    to the query. Their weighted RMS is at most half a cell diagonal.
    """
    return math.sqrt(0.75) * pitch


def grid_pitch(value):
    if type(value) not in (int, float) or not 1.0 <= value <= MAX_GRID_MM:
        raise ValueError(f"grid_mm must be between 1 and {MAX_GRID_MM}")
    return float(value)


def _hash(*arrays):
    h = hashlib.sha256(VERSION)
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def closed(triangles):
    """Weld repeated seam vertices and require a closed, oriented two-manifold."""
    tri = np.asarray(triangles, dtype=np.float64)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri) or not np.isfinite(tri).all():
        raise ValueError("receiver needs finite triangles")
    _, faces = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    pairs, order, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    sign = np.sign(edges[:, 0] - edges[:, 1])
    if np.any(pairs[:, 0] == pairs[:, 1]) or np.any(counts != 2) or np.any(np.bincount(order, weights=sign)):
        raise ValueError("receiver must be closed and consistently oriented")
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.any(np.linalg.norm(normal, axis=1) < 1e-16):
        raise ValueError("degenerate receiver face")
    if np.sum((tri[:, 0] - tri[0, 0]) * normal) <= 0:
        raise ValueError("receiver must face outwards")
    return tri


def _intersections(tri):
    """One segment per XY lattice site. Use the same half-open rule on shared edges."""
    a, b, c = tri.transpose(1, 0, 2)
    u, v = b - a, c - a
    normal = np.cross(u, v)
    lower = np.ceil(tri[:, :, :2].min(1)).astype(np.int64)
    count = np.floor(tri[:, :, :2].max(1)).astype(np.int64) - lower + 1
    for faces, offset in _runs(np.where(abs(normal[:, 2]) > 1e-13, count.prod(1), 0)):
        x = lower[faces, 0] + offset // count[faces, 1]
        y = lower[faces, 1] + offset % count[faces, 1]
        nz = normal[faces, 2]
        inside = np.ones(len(x), dtype=bool)
        for p, q in ((a, b), (b, c), (c, a)):
            start, end = p[faces], q[faces]
            # Always start at the lower endpoint so a shared edge uses identical arithmetic.
            flip = (start[:, 1] > end[:, 1]) | ((start[:, 1] == end[:, 1]) & (start[:, 0] > end[:, 0]))
            lo = np.where(flip[:, None], end, start)
            d = np.where(flip[:, None], start, end) - lo
            cross = d[:, 0] * (y - lo[:, 1]) - d[:, 1] * (x - lo[:, 0])
            inside &= (cross >= 0) == ((nz > 0) ^ flip)
        x, y, f = x[inside], y[inside], faces[inside]
        z = a[f, 2] - ((x - a[f, 0]) * normal[f, 0] + (y - a[f, 1]) * normal[f, 1]) / normal[f, 2]
        yield (x, y, np.ceil(z).astype(np.int64)), normal[f, 2]


def _interior(tri, shape):
    changes = np.zeros(shape, np.int16)
    for index, direction in _intersections(tri):
        np.add.at(changes, index, np.sign(direction).astype(np.int16))
    np.cumsum(changes, axis=2, out=changes)
    if changes[:, :, -1].any() or not changes.any():
        raise ValueError("unresolved receiver at this grid spacing")
    return changes != 0


def _bounded(tri, shape, *, outer=False):
    # An open mesh has no global inside. Count only samples with an entry
    # behind and an exit ahead along at least two of three independent axes.
    votes = np.zeros(shape, np.uint8)
    for axes in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        volume = votes.transpose(axes)
        events = np.zeros_like(volume, order="C")
        for index, normal in _intersections(tri[:, :, axes]):
            np.bitwise_or.at(events, index, np.where(normal > 0, 2, 1).astype(np.uint8))
        # Opposite crossings in the same voxel are ambiguous. Neither direction
        # gets a vote there. A gap with no second surface never counts.
        left = np.zeros(volume.shape[:2], np.uint8)
        bracket = np.empty(volume.shape, bool)
        for k in range(volume.shape[2]):
            hit = events[:, :, k]
            if outer:
                left |= hit & 1
            else:
                left = np.where(hit, hit, left)
            bracket[:, :, k] = left == 1
        right = np.zeros_like(left)
        for k in reversed(range(volume.shape[2])):
            volume[:, :, k] += bracket[:, :, k] & (right == 2)
            hit = events[:, :, k]
            if outer:
                right |= hit & 2
            else:
                right = np.where(hit, hit, right)
    if votes.max() < 2:
        raise ValueError("no bounded volume on two axes")
    return votes >= 2


def receiver(triangles, enclosure):
    if enclosure == "closed":
        return closed(triangles)
    tri = np.asarray(triangles, dtype=np.float64)
    if (
        enclosure not in ("two_axes", "outer_shell")
        or tri.ndim != 3
        or tri.shape[1:] != (3, 3)
        or not len(tri)
        or not np.isfinite(tri).all()
    ):
        raise ValueError("expected finite triangles and enclosure closed, two_axes or outer_shell")
    return tri


def grid_identity(tri, pitch, enclosure):
    return _hash(np.asarray(tri, dtype=np.float64), np.asarray([float(pitch)]), np.asarray(enclosure))


def _pieces(tri, limit=8.0):
    """Halve long triangles. The box around a slanted one would otherwise fill the volume."""
    while True:
        wide = np.ptp(tri, axis=1).max(1) > limit
        if not wide.any():
            return tri
        t = tri[wide]
        rows = np.arange(len(t))
        longest = np.linalg.norm(np.roll(t, -1, axis=1) - t, axis=2).argmax(1)
        a, b, c = (t[rows, (longest + k) % 3] for k in range(3))
        middle = (a + b) / 2
        tri = np.concatenate((tri[~wide], np.stack((a, middle, c), 1), np.stack((middle, b, c), 1)))


def _squared(sites, tri):
    """Squared point/triangle distances. The sites of a block separate into x, y and z."""

    def column(values):
        return values[:, None, None, None]

    def dot(origin, direction):
        x, y, z = ((sites[k] - column(origin[:, k])) * column(direction[:, k]) for k in range(3))
        return x + y + z

    a, b, c = tri.transpose(1, 0, 2)
    u, v = b - a, c - a
    normal = np.cross(u, v)
    area = column(np.sum(normal * normal, axis=1))
    h, k = dot(a, np.cross(v, normal)), dot(a, np.cross(normal, u))
    # A very narrow piece can collapse in cell coordinates. In that case
    # only its edges contribute, even though the source face was valid.
    inside = (area > 0) & (h >= 0) & (k >= 0) & (h + k <= area)
    best = np.where(inside, dot(a, normal) ** 2 / np.where(area > 0, area, 1), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        length = column(np.sum((q - p) ** 2, axis=1))
        along = dot(p, q - p)
        t = np.clip(along / np.where(length > 0, length, 1), 0, 1)
        x, y, z = ((sites[k] - column(p[:, k])) ** 2 for k in range(3))
        best = np.minimum(best, x + y + z - t * (2 * along - t * length))
    return np.maximum(best, 0)


def _surface(tri, shape):
    """Distance in cells from every site to its nearest triangle, infinite beyond the band.

    Triangles whose padded boxes have the same size share one array expression.
    """
    tri = _pieces(tri)
    low = np.ceil(tri.min(1) - BAND).astype(np.int64)
    sizes, kind = np.unique(np.floor(tri.max(1) + BAND).astype(np.int64) - low + 1, axis=0, return_inverse=True)
    kind = kind.reshape(-1)
    groups = np.split(np.argsort(kind, kind="stable"), np.cumsum(np.bincount(kind))[:-1])
    near = np.full(math.prod(shape), np.inf, np.float32)
    for size, rows in zip(sizes.tolist(), groups, strict=True):
        step = max(1, BLOCK // math.prod(size))
        for start in range(0, len(rows), step):
            ids = rows[start : start + step]
            sites = [
                (low[ids, k, None] + np.arange(n)).reshape(len(ids), *(n if i == k else 1 for i in range(3)))
                for k, n in enumerate(size)
            ]
            squared = _squared(sites, tri[ids])
            use = squared <= BAND * BAND
            index = np.broadcast_to((sites[0] * shape[1] + sites[1]) * shape[2] + sites[2], use.shape)
            np.minimum.at(near, index[use], squared[use].astype(np.float32))
    return np.sqrt(near, out=near).reshape(shape)


def _bake(tri, pitch, enclosure):
    # Unequal sub-voxel phases avoid aligning all three axes with common seams.
    origin = tri.min((0, 1)) - pitch * np.array([3.27, 3.41, 3.53])
    local = (tri - origin) / pitch
    shape = tuple(math.ceil(n) + 5 for n in local.max((0, 1)))
    if math.prod(shape) > MAX_VOXELS:
        raise ValueError("carrier grid too large; split the receiver or increase spacing")
    inside = (
        _interior(local, shape)
        if enclosure == "closed"
        else _bounded(local, shape, outer=enclosure == "outer_shell")
    )
    distance = distance_transform_edt(~inside).astype(np.float32)
    distance[~inside] -= 0.5
    distance[inside] = 0.5 - distance_transform_edt(inside)[inside]
    if enclosure == "closed":
        # A cut in an open receiver has no triangles to measure. Keep the
        # interior depth estimate at faces buried in overlapping shells.
        # The margin bound only depends on the refined outside corners.
        near = _surface(local, shape)
        exact = (near <= BAND) & (~inside | (near >= -distance - 1.25))
        np.copysign(near, distance, out=distance, where=exact)
        del near, exact
    distance *= pitch
    gradient = np.empty((*shape, 3), np.int8)
    for axis in range(3):
        d = np.gradient(distance, float(pitch), axis=axis)
        gradient[..., axis] = np.rint(np.clip(d, -1, 1) * 127).astype(np.int8)
    return origin, distance, gradient


def _read(path, key):
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = tuple(data[k] for k in ("origin", "distance", "gradient"))
            if data["key"].item() != key or data["sha256"].item() != _hash(*arrays):
                raise ValueError("carrier cache hash mismatch")
    except (BadZipFile, KeyError, EOFError, ValueError) as error:
        raise ValueError("invalid carrier distance cache") from error
    origin, d, g = arrays
    if (
        origin.shape != (3,)
        or d.ndim != 3
        or min(d.shape) < 2
        or g.shape != (*d.shape, 3)
        or d.dtype != np.float32
        or g.dtype != np.int8
        or not np.isfinite(d).all()
        or not np.isfinite(origin).all()
    ):
        raise ValueError("invalid carrier distance grid")
    return arrays


@dataclass(frozen=True)
class Grid:
    origin: np.ndarray
    distance: np.ndarray
    gradient: np.ndarray
    pitch: float
    key: str

    @classmethod
    def build(cls, triangles_mm, pitch_mm=DEFAULT_GRID_MM, cache=None, *, enclosure="closed"):
        pitch = grid_pitch(pitch_mm)
        tri = receiver(triangles_mm, enclosure)
        key = grid_identity(tri, pitch, enclosure)
        if cache is None:
            return cls(*_bake(tri, pitch, enclosure), pitch, key)
        directory = Path(cache)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (key + ".npz")
        if path.is_symlink() or path.is_junction():
            raise ValueError("link in carrier cache")
        if path.exists():
            return cls(*_read(path, key), pitch, key)
        arrays = _bake(tri, pitch, enclosure)
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            name = Path(temp.name)
        try:
            with name.open("wb") as stream:
                np.savez(
                    stream, key=key, sha256=_hash(*arrays), origin=arrays[0], distance=arrays[1], gradient=arrays[2]
                )
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)
        return cls(*arrays, pitch, key)

    def query(self, local_mm, normal_band_mm=math.inf):
        """Return finite distances only in the grid. One fixed-order trilinear gather."""
        xyz = (local_mm - self.origin) / self.pitch
        # order=1 performs the same eight taps in C for each point. Constant
        # boundaries ensure a remote point cannot inherit the last grid cell.
        distance = map_coordinates(self.distance, xyz.T, order=1, prefilter=False, cval=np.inf, output=np.float64)
        gradient = np.zeros_like(xyz, dtype=np.float64)
        ids = np.flatnonzero(np.isfinite(distance) & (distance <= normal_band_mm))
        if len(ids):
            coords = xyz[ids].T
            n = np.column_stack(
                [
                    map_coordinates(self.gradient[..., axis], coords, order=1, prefilter=False, output=np.float64)
                    for axis in range(3)
                ]
            )
            gradient[ids] = normalize(n)
        return distance, gradient


def normalize(normals):
    size = np.linalg.norm(normals, axis=1, keepdims=True)
    # The medial axis can have a zero gradient. Choose a stable escape direction.
    return np.divide(normals, size, where=size > 1e-10, out=np.broadcast_to([1.0, 0, 0], normals.shape).copy())


def smooth_min(a, b, width):
    """Polynomial smooth union. Preserve disjoint supports and never interpolate infinities."""
    da, na = a
    db, nb = b
    second = db < da
    d = np.minimum(da, db)
    n = np.where(second[:, None], nb, na)
    if width > 0:
        i = np.flatnonzero(np.isfinite(da) & np.isfinite(db))
        i = i[abs(da[i] - db[i]) < width]
        blend = 0.5 + 0.5 * (db[i] - da[i]) / width
        d[i] = db[i] + blend * (da[i] - db[i]) - width * blend * (1 - blend)
        n[i] = normalize(blend[:, None] * na[i] + (1 - blend[:, None]) * nb[i])
    return d, n
