"""Contact between two indexed triangle surfaces at a single instant, in metres."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Tolerate roundoff conservatively. Exact touching is a review candidate too.
EPS = 1e-9
# An open shell that covers less than this share of the view does not hold the point.
OPEN_SHELL = 0.25


def overlap(a, b):
    """Separating axes for two batches of triangle pairs, including in-plane axes.

    A test of vertices against a solid misses a triangle edge piercing a thin,
    open panel. Project both triangles on both normals and all nine edge
    crosses. In-plane edge normals also separate disjoint coplanar triangles.
    Zero axes cannot separate anything.
    """
    u = np.roll(a, -1, axis=1) - a
    v = np.roll(b, -1, axis=1) - b
    p = np.cross(u[:, 0], u[:, 1])
    q = np.cross(v[:, 0], v[:, 1])
    axes = np.concatenate(
        (
            p[:, None],
            q[:, None],
            np.cross(u[:, :, None], v[:, None, :]).reshape(-1, 9, 3),
            np.cross(u, p[:, None]),
            np.cross(v, q[:, None]),
        ),
        axis=1,
    )
    # Work near the origin, independent of any stage translation.
    x = np.einsum("nij,nkj->nik", axes, a - a[:, :1])
    y = np.einsum("nij,nkj->nik", axes, b - a[:, :1])
    pad = EPS * np.linalg.norm(axes, axis=-1)
    apart = (x.max(-1) + pad < y.min(-1)) | (y.max(-1) + pad < x.min(-1))
    return ~apart.any(axis=1)


def _order(centres, ids):
    # The ordering only affects speed. Refit every box from the actual pose.
    if len(ids) <= 32:
        return ids
    axis = np.ptp(centres[ids], axis=0).argmax()
    mid = len(ids) // 2
    ids = ids[np.argpartition(centres[ids, axis], mid)]
    return np.concatenate((_order(centres, ids[:mid]), _order(centres, ids[mid:])))


def _layers(lo, hi):
    levels = [(lo, hi)]
    while len(lo) > 1:
        lo = np.minimum.reduceat(lo, np.arange(0, len(lo), 2), axis=0)
        hi = np.maximum.reduceat(hi, np.arange(0, len(hi), 2), axis=0)
        levels.append((lo, hi))
    return levels


def _pairs(left, right):
    # A depth-first batched traversal bounds memory even for completely
    # coincident surfaces. Child boxes are conservative on both sides.
    todo = [(len(left) - 1, len(right) - 1, np.array([0]), np.array([0]))]
    while todo:
        i, j, a, b = todo.pop()
        lo, hi = left[i]
        low, high = right[j]
        valid = (a < len(lo)) & (b < len(low))
        a, b = a[valid], b[valid]
        keep = ((lo[a] <= high[b] + EPS) & (low[b] <= hi[a] + EPS)).all(axis=1)
        if not keep.any():
            continue
        a, b = a[keep], b[keep]
        if not i and not j:
            yield a, b
            continue
        for start in range(0, len(a), 1024):
            p, q = a[start : start + 1024], b[start : start + 1024]
            if i >= j:
                todo.append((i - 1, j, np.r_[2 * p, 2 * p + 1], np.tile(q, 2)))
            else:
                todo.append((i, j - 1, np.tile(p, 2), np.r_[2 * q, 2 * q + 1]))


def _touches(point, triangles):
    """Whether the point lies on one of the triangles, to roundoff."""
    u, v, w = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], point - triangles[:, 0]
    n = np.cross(u, v)
    size = np.einsum("ij,ij->i", n, n)
    flat = np.where(size > 0, size, 1.0)
    height = np.abs(np.einsum("ij,ij->i", w, n)) / np.sqrt(flat)
    s = np.einsum("ij,ij->i", np.cross(w, v), n) / flat
    t = np.einsum("ij,ij->i", np.cross(u, w), n) / flat
    pad = EPS / np.maximum(size, EPS**4) ** 0.25 + EPS
    return bool(np.any((size > 0) & (height <= 10 * EPS) & (s >= -pad) & (t >= -pad) & (s + t <= 1 + pad)))


def _inside(point, triangles):
    """Odd ray crossings for a closed component. Retry a ray on a seam."""
    for direction in ((1.0, 0.37241, 0.7193), (0.54, 1.0, -0.1632), (-0.2342, 0.753, 1.0)):
        a = triangles[:, 0]
        e, f = triangles[:, 1] - a, triangles[:, 2] - a
        h = np.cross(direction, f)
        dot = lambda p, q: np.einsum("ij,ij->i", p, q)
        det = dot(e, h)
        ok = np.abs(det) > 1e-18
        s = point - a
        q = np.cross(s, e)
        den = np.where(ok, det, 1.0)
        u = dot(s, h) / den
        v = (q @ direction) / den
        t = dot(f, q) / den
        edge = np.minimum(np.minimum(u, v), 1 - u - v)
        hit = ok & (edge >= -EPS) & (t > 0)
        if not np.any(hit & (edge <= EPS)):
            return bool(hit.sum() % 2)
    # Indeterminate rays must never produce a clear receipt.
    raise ValueError("ambiguous closed surface containment")


def _weld_open(faces, points):
    """Join vertices that share a position where a surface was split along a seam, but only on its open edges."""
    edges, times = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    border = np.unique(edges[times == 1])
    index = np.arange(len(points))
    if len(border):
        size = max(float(np.ptp(points, axis=0).max()), EPS)
        _, first, group = np.unique(np.round(points[border] / size / 1e-6), axis=0, return_index=True, return_inverse=True)
        index[border] = border[first[group.ravel()]]
    welded = index[faces]
    # A sliver that would collapse keeps its own vertices. Its shell then stays open and is reported as undecided.
    thin = np.any(np.diff(np.sort(welded, axis=1), axis=1) == 0, axis=1)
    return np.where(thin[:, None], faces, welded)


def _shares_volume(solid, part):
    """Two closed surfaces lying on each other: probe just inside the largest faces of the part."""
    normal = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
    size = np.linalg.norm(normal, axis=1)
    for k in np.argsort(-size)[:8]:
        step = max(np.sqrt(size[k]) * 1e-3, 100 * EPS) * normal[k] / size[k]
        for probe in (part[k].mean(axis=0) - step, part[k].mean(axis=0) + step):
            if _inside(probe, part) and _inside(probe, solid):
                return True
    return False


def _covered(points, triangles):
    """The smallest share of the view that an open shell covers from a few of the points."""
    shares = []
    for point in points[np.linspace(0, len(points) - 1, 8).astype(int)]:
        a, b, c = (triangles[:, k] - point for k in range(3))
        x, y, z = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        det = np.einsum("ij,ij->i", a, np.cross(b, c))
        dot = lambda p, q: np.einsum("ij,ij->i", p, q)
        den = x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y
        shares.append(abs(np.arctan2(np.abs(det), den).sum()) / (2 * np.pi))
    return min(shares)


class Patch:
    """Static indexed topology. Split disconnected solids for containment tests."""

    def __init__(self, faces, vertices):
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or faces.dtype.kind not in "iu"
            or faces.min() < 0
            or faces.max() >= len(vertices)
        ):
            raise ValueError("expected nonempty indexed triangles")
        if np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
            raise ValueError("repeated index in triangle")
        self.ids, local = np.unique(faces.ravel(), return_inverse=True)
        f = _weld_open(local.reshape(-1, 3), vertices[self.ids])
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(self.ids),) * 2)
        labels = connected_components(graph, directed=False)[1]
        # Welding leaves unused indices behind, so number the components that own a face.
        labels = np.unique(labels[f], return_inverse=True)[1].reshape(-1, 3)
        count = int(labels.max()) + 1
        self.parts = [np.unique(faces[labels[:, 0] == k]) for k in range(count)]
        # Only closed components have an interior. Open panels still get every surface comparison.
        links, times = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        closed = np.ones(count, bool)
        closed[labels[np.isin(f, links[times != 2].ravel())]] = False
        self.solids = [faces[labels[:, 0] == k] for k in np.flatnonzero(closed)]
        self.shells = [faces[labels[:, 0] == k] for k in np.flatnonzero(~closed)]
        self.order = _order(vertices[faces].mean(axis=1), np.arange(len(faces)))
        self.faces = faces[self.order]

    def refit(self, vertices):
        self.vertices = vertices
        points = vertices[self.ids]
        self.low, self.high = points.min(0), points.max(0)
        # Reject a collapsed patch even outside the other object's bounding
        # box. Missing geometry must not look like a successful separation.
        a, b, c = (vertices[ids] for ids in self.faces.T)
        normals = np.cross(b - a, c - a)
        if np.any(np.einsum("ij,ij->i", normals, normals) <= EPS**4):
            raise ValueError("degenerate triangle in evaluated surface")
        self.boxes = None

    def tree(self):
        if self.boxes is None:
            a, b, c = (self.vertices[ids] for ids in self.faces.T)
            self.boxes = _layers(np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c))
        return self.boxes

    def _holds(self, faces, part, other):
        """Whether every vertex of a component of the other surface is inside this solid. Points on its surface do not decide."""
        tri = self.vertices[faces]
        points = other.vertices[part]
        if np.any(points < tri.min(axis=(0, 1)) - EPS) or np.any(points > tri.max(axis=(0, 1)) + EPS):
            return False
        inner = False
        for p in points:
            if not _touches(p, tri):
                if not _inside(p, tri):
                    return False
                inner = True
        if inner:
            return True
        # Every vertex lies on the solid. A closed part shares its volume unless it is a panel laid on the surface.
        return any(
            not _touches(c, tri) and _inside(c, tri)
            for c in other.vertices[other.faces[np.isin(other.faces, part).all(axis=1)]].mean(axis=1)
        ) or any(np.array_equal(np.unique(solid), part) and _shares_volume(tri, other.vertices[solid]) for solid in other.solids)

    def contains(self, other):
        return any(self._holds(faces, part, other) for faces in self.solids for part in other.parts)

    def unsure(self, other):
        """Whether an open component surrounds a whole part of the other surface, so containment cannot be decided."""
        for faces in self.shells:
            tri = self.vertices[faces]
            low, high = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
            for part in other.parts:
                points = other.vertices[part]
                if np.all(points >= low) and np.all(points <= high) and _covered(points, tri) > OPEN_SHELL:
                    return True
        return False

    def contacts(self, other):
        """Every kind of contact at this instant. A surface hit never stands in for the containment test."""
        if np.any(self.high + EPS < other.low) or np.any(other.high + EPS < self.low):
            return []
        found = []
        for ia, ib in _pairs(self.tree(), other.tree()):
            hit = overlap(self.vertices[self.faces[ia]], other.vertices[other.faces[ib]])
            if hit.any():
                k = int(hit.argmax())
                found.append({"kind": "surface", "triangles": [int(self.order[ia[k]]), int(other.order[ib[k]])]})
                break
        if self.contains(other) or other.contains(self):
            found.append({"kind": "containment"})
        return found

    def contact(self, other):
        return next(iter(self.contacts(other)), None)
