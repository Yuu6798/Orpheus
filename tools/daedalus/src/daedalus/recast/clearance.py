"""Maximum intrusion into a linearly tapered capsule over whole cloth triangles.

For a fixed sphere centre the closest point on a triangle is a vertex, an
edge projection or a face projection. On each region maximize r(t) - d(t).
An extremum at a region boundary is also tested on the lower-dimensional
feature. No uniform edge or vertex sampling is involved.
"""

import numpy as np

from ..rig.skinning import LEVELS, blend


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def closest(q, d, growth):
    """Minimize |q - t*d| - t*growth over 0..1, including a stationary centre."""
    length2 = dot(d, d)
    axial = dot(q, d) / np.maximum(length2, 1e-30)
    off = np.linalg.norm(q - axial[..., None] * d, axis=-1)
    shift = growth * off / np.sqrt(np.maximum(length2 * (length2 - growth**2), 1e-30))
    return np.where(length2 > growth**2, np.clip(axial + shift, 0, 1), float(growth > 0))


def margin(q, d, r, growth):
    t = closest(q, d, growth)
    return r + growth * t - np.linalg.norm(q - t[..., None] * d, axis=-1)


def edges(tri, d, r, growth):
    v = tri.reshape(-1, 3)
    line = np.roll(tri, -1, axis=1).reshape(-1, 3) - v
    size = np.maximum(dot(line, line), 1e-30)
    start, delta = dot(v, line) / size, dot(d, line) / size
    q = v - start[:, None] * line
    step = d - delta[:, None] * line
    t = closest(q, step, growth)
    inside = (delta * t - start >= 0) & (delta * t - start <= 1)
    depth = r + growth * t - np.linalg.norm(q - t[:, None] * step, axis=1)
    return float(depth[inside].max(initial=0))


def plane(tri, d, r, growth):
    v, b, c = tri.transpose(1, 0, 2)
    normal = np.cross(b - v, c - v)
    size = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(size[:, None], 1e-30)
    start, delta = dot(v, normal), dot(d, normal)
    best = 0.0
    # Distance to the plane is piecewise linear. Test both caps and the kink.
    for t in (0.0, 1.0, np.clip(np.divide(start, delta, out=np.zeros_like(start), where=delta != 0), 0, 1)):
        offset = t * delta - start
        point = np.asarray(t)[..., None] * d - offset[:, None] * normal
        inside = size > 1e-18
        for x, y in ((v, b), (b, c), (c, v)):
            inside &= dot(np.cross(y - x, point - x), normal) >= -1e-15
        depth = r + growth * t - np.abs(offset)
        best = max(best, float(depth[inside].max(initial=0)))
    return best


def intrusion(triangles, a, b, ra, rb):
    """Metres. A centroid sphere is a conservative rejection test since distance is 1-Lipschitz."""
    d, growth = b - a, rb - ra
    tri = triangles - a
    center = tri.mean(axis=1)
    radius = np.linalg.norm(tri - center[:, None], axis=2).max(axis=1)
    tri = tri[margin(center, d, ra, growth) + radius >= -1e-12]
    if not len(tri):
        return 0.0
    return max(
        float(margin(tri, d, ra, growth).max(initial=0)), edges(tri, d, ra, growth), plane(tri, d, ra, growth)
    )


def checks(mesh, sk, sway, rules):
    """Clearance is the declared extra padding of the solver bar, in metres."""
    rows = []
    if not isinstance(rules, list) or not rules:
        raise ValueError("declare the collision bars and garment parts to verify")
    for item in rules:
        names = item["cloth"]
        if not isinstance(names, list) or not names or len(set(names)) != len(names):
            raise ValueError("expected unique cloth part names")
        which = [mesh["part_names"].tolist().index(name) for name in names]
        faces = mesh["faces"]
        faces = faces[np.isin(mesh["part"][faces], which).all(axis=1)]
        bars = [bar for bar in sway.bars if bar["name"] == item["bar"]]
        if not len(faces) or not bars:
            raise ValueError("empty cloth or unknown bar")
        padding = item.get("clearance_m", 0)
        for bar in bars:
            if type(padding) not in (int, float) or not 0 <= padding < min(bar["ra"], bar["rb"]):
                raise ValueError("invalid collision padding")
            rows.append((faces, sk.index(bar["bone"]), bar, padding))
    return rows


class SurfaceCheck:
    def __init__(self, mesh, sk, sway, rules):
        rows = checks(mesh, sk, sway, rules)
        select = np.unique(np.concatenate([row[0] for row in rows]))
        self.vertices = mesh["vertices"][select]
        self.joints = mesh["joints"][select]
        self.shares = mesh["weights"][select] / LEVELS
        self.rows = [(np.searchsorted(select, f), i, b, p) for f, i, b, p in rows]

        self.groups = []
        start = 0
        for rule in rules:
            stop = start + sum(b["name"] == rule["bar"] for b in sway.bars)
            self.groups.append(list(range(start, stop)))
            start = stop

    def links(self, group, sk, sway):
        start = len(sk.names) - len(sway.bones)
        ids = np.unique(self.rows[group[0]][0])
        active = np.unique(self.joints[ids][self.shares[ids] > 0])
        names = {sway.bones[i - start]["chain"] for i in active if i >= start}
        if not names:
            raise ValueError("no adjustable chains on the affected cloth")
        return np.asarray([start + i for i, b in enumerate(sway.bones) if b["chain"] in names])

    def depths(self, transforms, group=None):
        points = blend(self.vertices, self.joints, self.shares, transforms)
        results = []
        for index in range(len(self.rows)) if group is None else group:
            faces, i, bar, padding = self.rows[index]
            pose = transforms[i]
            a, b = (pose[:3, :3] @ bar[k] + pose[:3, 3] for k in ("a", "b"))
            results.append(intrusion(points[faces], a, b, bar["ra"] - padding, bar["rb"] - padding))
        return 1000 * np.asarray(results)
