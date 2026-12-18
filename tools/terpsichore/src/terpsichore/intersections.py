"""Contact between two indexed triangle surfaces at a single instant, in metres."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Tolerate roundoff conservatively. Exact touching is a review candidate too.
EPS = 1e-9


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
        f = local.reshape(-1, 3)
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(self.ids),) * 2)
        count, labels = connected_components(graph, directed=False)
        self.seeds = self.ids[np.unique(labels, return_index=True)[1]]
        # Only closed components have an interior. Open panels still get every surface comparison.
        links, times = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        closed = np.ones(count, bool)
        closed[labels[links[times != 2, 0]]] = False
        face_groups = labels[f[:, 0]]
        self.solids = [faces[face_groups == k] for k in np.flatnonzero(closed)]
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

    def contains(self, other):
        for faces in self.solids:
            tri = self.vertices[faces]
            low, high = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
            for seed in other.seeds:
                p = other.vertices[seed]
                if np.all(p >= low) and np.all(p <= high) and _inside(p, tri):
                    return True
        return False

    def contact(self, other):
        if np.any(self.high + EPS < other.low) or np.any(other.high + EPS < self.low):
            return None
        for ia, ib in _pairs(self.tree(), other.tree()):
            hit = overlap(self.vertices[self.faces[ia]], other.vertices[other.faces[ib]])
            if hit.any():
                k = int(hit.argmax())
                return {"kind": "surface", "triangles": [int(self.order[ia[k]]), int(other.order[ib[k]])]}
        if self.contains(other) or other.contains(self):
            return {"kind": "containment"}
        return None
