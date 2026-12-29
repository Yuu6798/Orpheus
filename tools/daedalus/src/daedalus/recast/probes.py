"""Pose named parts of a bound mesh without starting a renderer."""

from typing import Any

import numpy as np

from ..craft.sway import Solver
from ..rig.skinning import LEVELS
from .samples import _inverse_depth, covered_by, inside_mm, visible_rays


def _indices(a, n):
    return a.dtype.kind in "iu" and a.size and a.min() >= 0 and a.max() < n


def _point(m, v):
    return np.einsum("...ij,...j->...i", m[..., :3, :3], v) + m[..., :3, 3]


class Contacts:
    """Read the solver's bar and relief probes back from skinning matrices.

    labels(kind, chain, carrier) may assign a sample to several checks.
    Keep the solver's tap positions, radii, relief bands and bind allowances.
    """

    def __init__(self, sk, sway, fps, labels=None):
        if not sway.bones or sk.names[-len(sway.bones) :] != [b["name"] for b in sway.bones]:
            raise ValueError("skeleton and sway bones disagree")
        solver = Solver(sway, sk, fps)
        self.count = len(sk.names)
        self.head, self.tail = solver.head0, solver.tail0
        self.rows: list[tuple[str, dict[str, Any], dict[str, list[int]]]] = []
        names = set()
        sources: dict[str, list[dict[str, Any]]] = {"bar": solver.bars, "relief": solver.faces}
        for kind, probes in sources.items():
            for c in probes:
                groups = {}
                for j, i in enumerate(c["bones"]):
                    chain = sway.bones[i]["chain"]
                    carrier = sk.names[c["bone"]]
                    keys = labels(kind, chain, carrier) if labels is not None else (kind,)
                    if not isinstance(keys, (tuple, list)) or any(not isinstance(k, str) or not k for k in keys):
                        raise ValueError("expected a sequence of check names")
                    for k in keys:
                        groups.setdefault(k, []).append(j)
                if groups:
                    self.rows.append((kind, c, groups))
                    names.update(groups)
        if not names:
            raise ValueError("no contact probes in selection")
        self.names = tuple(sorted(names))

    def __call__(self, poses):
        if poses.ndim != 4 or poses.shape[1:] != (self.count, 4, 4):
            raise ValueError("expected a batch of pose matrices")
        readings = {k: np.zeros(len(poses)) for k in self.names}
        links = poses[:, -len(self.head) :]
        heads = _point(links, self.head)
        directions = _point(links, self.tail) - heads
        for kind, c, groups in self.rows:
            m = poses[:, c["bone"]]
            indices = c["bones"]
            p = heads[:, indices] + c["at"] * directions[:, indices]
            if kind == "bar":
                offset = p - _point(m, c["a"])[:, None]
                direction = (m[:, :3, :3] @ c["d"])[:, None]
                length2 = np.maximum(1e-12, np.sum(direction**2, axis=-1))
                t = np.clip(np.sum(offset * direction, axis=-1) / length2, 0, 1)
                radius = c["ra"] + (c["rb"] - c["ra"]) * t + c["off"]
                depth = radius - np.linalg.norm(offset - t[..., None] * direction, axis=-1)
            else:
                local = (p - m[:, None, :3, 3]) @ m[:, :3, :3]
                gap = c["shape"].gap(local.reshape(-1, 3))[0].reshape(len(m), len(indices))
                depth = c["off"] - gap
            for k, columns in groups.items():
                readings[k] = np.maximum(readings[k], 1000 * depth[:, columns].max(axis=1))
        return readings


class BendLimits:
    """Read each limited joint in degrees, including the angle in the bind pose.

    A rigid tilt must not cost a previously folded joint a few extra floating
    point bits. Report angles at 10^-8 degree resolution, including the limits.
    """

    def __init__(self, sk, sway, fps, *, prefix="bend"):
        if not isinstance(prefix, str) or not prefix:
            raise ValueError("expected a joint label")
        if not sway.bones or sk.names[-len(sway.bones) :] != [b["name"] for b in sway.bones]:
            raise ValueError("skeleton and sway bones disagree")
        solver = Solver(sway, sk, fps)
        self.count = len(sk.names)
        self.child = np.flatnonzero((solver.above >= 0) & (solver.bend < np.pi))
        if not len(self.child):
            raise ValueError("no limited joints")
        self.parent = solver.above[self.child]
        self.rest = solver.d0
        self.limits = {f"{prefix}_joint_{i}": round(float(np.rad2deg(solver.bend[i])), 8) for i in self.child}

    def __call__(self, poses):
        if poses.ndim != 4 or poses.shape[1:] != (self.count, 4, 4):
            raise ValueError("expected a batch of pose matrices")
        links = poses[:, -len(self.rest) :, :3, :3]
        direction = np.einsum("...ij,...j->...i", links, self.rest)
        a = direction[:, self.parent]
        b = direction[:, self.child]
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), np.sum(a * b, axis=2))
        degrees = np.round(np.rad2deg(angle), 8)
        return dict(zip(self.limits, degrees.T, strict=True))


class BoundPart:
    """A selection of whole, independently bound parts. Faces use local indices."""

    def __init__(self, mesh, names):
        labels = list(mesh["part_names"])
        if isinstance(names, str) or not names or len(names) != len(set(names)) or not set(names) <= set(labels):
            raise ValueError("specify distinct, known part names")
        part, faces = np.asarray(mesh["part"]), np.asarray(mesh["faces"])
        if part.ndim != 1 or not _indices(part, len(labels)):
            raise ValueError("invalid part indices")
        if faces.ndim != 2 or faces.shape[1] != 3 or not _indices(faces, len(part)):
            raise ValueError("invalid triangle indices")
        mask = np.isin(part, [labels.index(n) for n in names])
        flags = mask[faces]
        if (flags.any(axis=1) != flags.all(axis=1)).any():
            raise ValueError("selection cuts through a mesh face")
        rows = np.flatnonzero(mask)
        self.indices = rows
        self.vertex_count = len(part)
        chosen = faces[flags[:, 0]]
        if len(np.unique(part[chosen])) != len(names):
            raise ValueError("expected triangles for every selected part")
        self.faces = np.searchsorted(rows, chosen)
        self.vertices = np.asarray(mesh["vertices"][rows], float)
        self.joints = np.asarray(mesh["joints"][rows])
        self.weights = np.asarray(mesh["weights"][rows])
        if self.vertices.shape != (len(rows), 3) or not np.isfinite(self.vertices).all():
            raise ValueError("expected finite rest vertices")
        if (
            self.joints.ndim != 2
            or self.joints.dtype.kind not in "iu"
            or self.joints.min() < 0
            or self.weights.shape != self.joints.shape
            or self.weights.dtype.kind not in "iu"
            or self.weights.min() < 0
            or self.weights.max() > LEVELS
            or (self.weights.sum(1) != LEVELS).any()
        ):
            raise ValueError("invalid skin binding")
        self.active = np.unique(self.joints[self.weights > 0])

    def at(self, pose, *, offsets=None):
        """Skin vertices in stored influence order, normalizing once at the end."""
        if pose.ndim != 3 or pose.shape[1:] != (4, 4) or self.joints.max() >= len(pose):
            raise ValueError("mesh and pose disagree")
        result = np.zeros_like(self.vertices)
        for j, w in zip(self.joints.T, self.weights.T, strict=True):
            m = pose[j]
            result += (np.einsum("nij,nj->ni", m[:, :3, :3], self.vertices) + m[:, :3, 3]) * w[:, None]
        result /= LEVELS
        if offsets is not None:
            ids, delta = map(np.asarray, offsets)
            if (
                ids.ndim != 1
                or not _indices(ids, self.vertex_count)
                or len(ids) != len(np.unique(ids))
                or delta.shape != (len(ids), 3)
                or delta.dtype.kind != "f"
                or not np.isfinite(delta).all()
            ):
                raise ValueError("expected distinct mesh rows and finite offsets")
            at = np.searchsorted(self.indices, ids)
            rows = np.flatnonzero(at < len(self.indices))
            chosen = rows[self.indices[at[rows]] == ids[rows]]
            result[at[chosen]] += delta[chosen]
        return result


class SurfacePair:
    """Extra intrusion since bind, measured at the same vertices and optional face centres."""

    def __init__(self, mesh, cloth, shell, *, centroids=True):
        if set(cloth) & set(shell) or type(centroids) is not bool:
            raise ValueError("use disjoint parts and a boolean centroid flag")
        self.cloth = BoundPart(mesh, cloth)
        self.shell = BoundPart(mesh, shell)
        self.centroids = centroids
        self.active = np.union1d(self.cloth.active, self.shell.active)
        count = int(max(self.cloth.joints.max(), self.shell.joints.max())) + 1
        self.rest_mm = self._measure(np.broadcast_to(np.eye(4), (count, 4, 4)))

    def _measure(self, pose):
        points = self.cloth.at(pose)
        if self.centroids:
            points = np.concatenate([points, points[self.cloth.faces].mean(1)])
        return inside_mm(points, self.shell.at(pose)[self.shell.faces])

    def depths(self, pose):
        """Clamp at zero after subtracting each sample's own rest depth in mm."""
        return np.maximum(self._measure(pose) - self.rest_mm, 0)

    def peaks(self, poses):
        """One maximum additional depth per frame for use in an adjust.Check."""
        return np.asarray([self.depths(pose).max() for pose in poses])


class IrisPair:
    """A fixed projection of two bound irises, their face and named occluders.

    Project each posed vertex to x_px, y_px and positive camera depth.
    'left' and 'right' are persistent part identifiers. They never swap
    when the head turns. Use follow=True for a grid centred between eyes.
    """

    def __init__(self, left, right, face, obstacles, project, *, size, samples=8, follow=False):
        if (
            not callable(project)
            or type(follow) is not bool
            or not isinstance(obstacles, dict)
            or not obstacles
            or any(not isinstance(k, str) or not k for k in obstacles)
        ):
            raise ValueError("expected a projection and named occluders")
        parts = (left, right, face, *obstacles.values())
        if not all(isinstance(part, BoundPart) for part in parts):
            raise ValueError("expected bound mesh parts")
        self.eyes = {"iris_left": left, "iris_right": right}
        self.face = face
        self.obstacles = dict(obstacles)
        self.active = np.unique(np.concatenate([part.active for part in parts]))
        self.names = tuple(eye + suffix for eye in self.eyes for suffix in ("", *("_" + k for k in obstacles)))
        self.project = project
        self.size, self.samples, self.follow = size, samples, follow

    def _view(self, pose, offsets=None):
        """Count visible and hidden samples, optionally after sparse post-skin displacements.

        Supply a pair (mesh vertex ids, world translations in metres). The eye,
        face and obstacle bindings must refer to the same complete mesh.
        """

        def screen(part, matrices):
            if offsets is not None and part.vertex_count != self.face.vertex_count:
                raise ValueError("all parts must refer to one mesh")
            position = part.at(matrices, offsets=offsets)
            points = np.asarray(self.project(position), float)
            if points.shape != part.vertices.shape or not np.isfinite(points).all():
                raise ValueError("expected projected points with depths")
            if (points[:, 2] <= 0).any():
                raise ValueError("clip geometry before the near plane")
            return points

        points = {k: screen(part, pose) for k, part in self.eyes.items()}
        origin = (0.0, 0.0)
        if self.follow:
            origin = np.mean([p[:, :2].mean(0) for p in points.values()], axis=0)
        # Reuse one conservative crop for both eyes. A single far triangle
        # represents a part entirely outside the crop, with zero coverage.
        bounds = np.concatenate(list(points.values()))[:, :2]
        low, high = bounds.min(0), bounds.max(0)

        def crop(part, matrices):
            tri = screen(part, matrices)[part.faces]
            xy = tri[:, :, :2]
            keep = ((xy.min(axis=1) <= high) & (xy.max(axis=1) >= low)).all(axis=1)
            return tri[keep] if keep.any() else tri[:1]

        shell = crop(self.face, pose)
        parts = {k: crop(part, pose) for k, part in self.obstacles.items()}
        eyes = {}
        for name, other in (("iris_left", "iris_right"), ("iris_right", "iris_left")):
            iris = points[name][self.eyes[name].faces]
            face = np.concatenate([shell, points[other][self.eyes[other].faces]])
            eyes[name] = iris, face
        return origin, eyes, parts, crop

    def at(self, pose, *, offsets=None):
        """Return visible and obscured samples for each eye, after optional cloth motion."""
        origin, eyes, parts, _ = self._view(pose, offsets)
        visible, blocked = {}, {}
        for name, (iris, face) in eyes.items():
            visible[name], blocked[name], counts = covered_by(
                iris, face, parts, size=self.size, samples=self.samples, origin=origin
            )
            blocked.update({name + "_" + key: v for key, v in counts.items()})
        return visible, blocked

    def variants(self, pose, moving):
        """Cache visible samples for a fixed view and a set of moving bones.

        The projection must be pure. Verify unaffected matrices each time and
        fall back to a full query if a guide moves or the crop is too large.
        The returned function has the same result as at, including per-part counts.
        """
        dynamic = {k: part for k, part in self.obstacles.items() if np.isin(part.active, moving).any()}
        others = [self.face, *self.eyes.values(), *(p for k, p in self.obstacles.items() if k not in dynamic)]
        stable = np.unique(np.concatenate([p.active for p in others]))
        if np.isin(stable, moving).any() or not dynamic:
            return self.at
        initial = pose[stable].copy()
        origin, eyes, parts, crop = self._view(pose)
        for key in dynamic:
            del parts[key]
        seen, counts, batches = {}, {}, []
        for name, (iris, face) in eyes.items():
            seen[name] = 0
            for key in parts:
                counts[name + "_" + key] = 0
            for xy, depth in visible_rays(iris, face, size=self.size, samples=self.samples, origin=origin):
                seen[name] += len(depth)
                if sum(seen.values()) > 262144:
                    return self.at
                mask = np.zeros(len(depth), bool)
                for key, tri in parts.items():
                    hidden = _inverse_depth(xy, tri) > depth
                    mask |= hidden
                    counts[name + "_" + key] += int(hidden.sum())
                batches.append((name, xy, depth, mask))

        def inspect(matrices):
            if matrices.shape != pose.shape or not np.array_equal(matrices[stable], initial):
                return self.at(matrices)
            varying = {k: crop(p, matrices) for k, p in dynamic.items()}
            blocked = counts.copy()
            for name in eyes:
                blocked[name] = 0
                for key in varying:
                    blocked[name + "_" + key] = 0
            for name, xy, depth, mask in batches:
                combined = mask.copy()
                for key, tri in varying.items():
                    hidden = _inverse_depth(xy, tri) > depth
                    blocked[name + "_" + key] += int(hidden.sum())
                    combined |= hidden
                blocked[name] += int(combined.sum())
            return seen.copy(), blocked

        return inspect

    def __call__(self, poses):
        out = {k: [] for k in self.names}
        for pose in poses:
            visible, blocked = self.at(pose)
            if not all(visible.values()):
                raise ValueError("unobservable iris in selected frames")
            for name in out:
                out[name].append(blocked[name])
        return {k: np.asarray(v) for k, v in out.items()}
