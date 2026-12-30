"""Build the sparse surface of a sealed shot before asking for its first drawing."""

import re
from dataclasses import dataclass

import numpy as np

from ..deform import _morph
from ..skin import LEVELS, validate_skin
from ..skin import names as part_names
from .followers import response
from .projection import marker_frame, stratified


@dataclass(frozen=True)
class Surface:
    points: np.ndarray
    parts: np.ndarray
    face: np.ndarray | None
    followers: tuple[np.ndarray, np.ndarray] | None

    def span(self, start, end):
        """Views into one in-memory projection, including both key exposures."""
        segment = slice(start, end + 1)
        arrays = dict(points=self.points[segment], parts=self.parts)
        if self.face is not None:
            arrays["face"] = self.face[segment]
        if self.followers is not None:
            lag, mix = self.followers
            arrays.update(lag=lag[segment], mix=mix)
        return arrays


def _project(points, shots):
    screen = np.empty((*points.shape[:2], 2))
    for xy, xyz, camera in zip(screen, points, shots, strict=True):
        p = (xyz - camera.position) @ camera.basis
        if np.any(p[:, 2] <= 0) or not np.isfinite(p).all():
            raise ValueError("landmark behind the camera")
        xy[:] = camera.principal + camera.focal * p[:, :2] / p[:, 2:]
    return screen


def _landmarks(mesh, skeleton, poses, shots):
    """Use authored eye, brow and face surfaces in the head's rigid frame, if present."""
    if "Head" not in skeleton["names"]:
        return None
    labels = mesh["part_names"].tolist()

    def find(pattern):
        ids = [i for i, name in enumerate(labels) if re.fullmatch(pattern, name, re.I)]
        return mesh["vertices"][np.isin(mesh["part"], ids)]

    skin = find(r"face(?:[._-]skin)?")
    if not len(skin):
        skin = find(r"head")
    pairs = [find(r"(?:face[._-])?" + kind + r"[._-]" + side) for kind in ("iris", "(?:eye)?brow") for side in "LR"]
    if not len(skin) or not all(map(len, pairs)):
        return None
    left, right, brow_l, brow_r = (v.mean(0) for v in pairs)
    marks = np.stack([left, right, skin[skin[:, 2].argmin()], skin[skin[:, 1].argmin()], brow_l, brow_r])
    head = poses[:, [skeleton["names"].index("Head")]]
    xyz = (head[:, :, :3, :3] @ marks[None, :, :, None])[..., 0] + head[:, :, :3, 3]
    return _project(xyz, shots)


def _followers(skeleton, poses, shots, keys, joints, weights):
    sway = skeleton.get("sway", {})
    if not sway:
        return None
    names = skeleton["names"]
    if not isinstance(sway, dict) or any(not isinstance(chain, list) for chain in sway.values()):
        raise ValueError("invalid skeleton sway chains")
    drivers, chains = [], []
    for name, chain in sorted(sway.items()):
        driver = "Head" if name.lower().startswith(("hair", "deco")) else "Hips"
        if driver not in names:
            raise ValueError(f"sway driver missing: {driver}")
        if names.index(driver) not in drivers:
            drivers.append(names.index(driver))
        chains.append((drivers.index(names.index(driver)), [names.index(link) for link in chain]))
    rest = np.asarray(skeleton["rest"], float)
    if rest.shape != (len(names), 3):
        raise ValueError("invalid rest joints")
    xyz = (poses[:, :, :3, :3] @ rest[None, :, :, None])[..., 0] + poses[:, :, :3, 3]
    return response(_project(xyz, shots), keys, shots[0].fps, drivers, chains, joints, weights, LEVELS)


def project(shared, skeleton, static, track, shots, keys):
    """Only the mesh and the actual motion used for rendering can supply the pins."""
    mesh = shared.model
    first = shots[0].T - 1
    poses = track.poses[first : first + len(shots)]
    names = skeleton["names"]
    if not isinstance(names, list) or len(names) != poses.shape[1] or len(set(names)) != len(names):
        raise ValueError("expected distinct bone names matching the poses")
    if "names" in shared.poses and shared.poses["names"].tolist() != names:
        raise ValueError("pose and skeleton bone order differ")

    vertices, parts = mesh["vertices"], mesh["part"]
    validate_skin(mesh, len(vertices), source=True)
    if parts.max(initial=0) >= len(part_names(mesh, "part_names")):
        raise ValueError("invalid surface part")
    chosen = stratified(vertices, parts)
    joints, weights = mesh["joints"][chosen], mesh["weights"][chosen]
    points = np.empty((len(shots), len(chosen), 3), np.float32)
    rest = vertices[chosen]
    which = slots = None
    if track.cloth is not None:
        # Cloth.from_arrays checked the vertex ids and frame count for this mesh.
        _, which, slots = np.intersect1d(chosen, shared.cloth["ids"], assume_unique=True, return_indices=True)
    if np.any(track.weights):
        if "move_names" not in mesh or not np.array_equal(mesh["move_names"], static["move_names"]):
            raise ValueError("surface and splat morph order differ")
    for frame, camera in enumerate(shots):
        matrix, acting = track.at(camera.T)
        local = _morph(dict(mesh, mu=vertices), acting)[chosen] if acting.any() else rest
        axes = camera.basis.T * np.array([[1], [-1], [-1]])
        view = camera.position, axes, camera.focal, camera.principal
        delta = None if track.cloth is None else track.cloth.offsets[camera.T - 1, slots]
        points[frame] = marker_frame(local, joints, weights, LEVELS, matrix, view, which, delta)
    return Surface(
        points,
        parts[chosen],
        _landmarks(mesh, skeleton, poses, shots),
        _followers(skeleton, poses, shots, keys, joints, weights),
    )
