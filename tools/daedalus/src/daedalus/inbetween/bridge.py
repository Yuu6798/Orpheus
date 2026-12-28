"""Extract sparse landmarks and corresponding ink from a sealed Daedalus take."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..contract import MANIFEST, hashes, read, relative
from ..coords import VIEWS
from ..look.paint import Atlas
from ..render import render
from ..rig.jacobian import deform
from ..rig.skinning import LEVELS
from .motion import follow_chain, follower, spline
from .warp import Surface, blank, meshgrid


def sealed(take):
    """Check the data, never import the take's assembly script."""
    take = Path(take)
    manifest = read(take / "manifest.json")
    files = hashes(take)
    files.pop("manifest.json")
    if manifest["schema_version"] != MANIFEST or manifest["accepted"] is not False or files != manifest["files"]:
        raise ValueError("input file mismatch")
    for entry in read(take / "materials.json").values():
        if "image" in entry and relative(entry["image"]).as_posix() not in files:
            raise ValueError("unknown texture")
    with np.load(take / "model.npz", allow_pickle=False) as model:
        mesh = dict(model)
    return mesh, read(take / "skeleton.json"), Atlas.load(take)


def project_pins(skeleton, matrices, project):
    names = skeleton["names"]
    if matrices.shape[1:] != (len(names), 4, 4) or not np.isfinite(matrices).all():
        raise ValueError("expected finite key transforms")
    for name in ("Head", "Hips"):
        m = matrices[:, names.index(name)]
        angle = np.unwrap(np.arctan2(-m[:, 0, 1], m[:, 1, 1]))
        if np.ptp(angle) > np.deg2rad(15) + 1e-10:
            raise ValueError("turn exceeds 15 degrees, use 3D")
    world = np.einsum("tkij,kj->tki", matrices[:, :, :3, :3], skeleton["rest"]) + matrices[:, :, :3, 3]
    points = project(world)
    edges = []
    for i, parent in enumerate(skeleton["parent"]):
        helper = skeleton.get("helpers", {}).get(names[i])
        if helper and (
            helper["kind"] in {"ball", "bend"}
            or (helper["kind"] == "wrist" and (helper["twist"] < 1 or helper["swing"] > 0))
        ):
            continue
        if parent >= 0:
            edges.append([parent, i])
    chains = [[names.index(n) for n in chain] for chain in skeleton.get("sway", {}).values()]
    return points, np.asarray(edges, np.int32).reshape(-1, 2), chains


def trajectory(keys, points, skeleton, chains, fps, omega, damping):
    times = np.arange(keys[0], keys[-1] + 1)
    curve = spline(keys, points)(times)
    # Remove camera / root travel before computing a secondary response.
    names = skeleton["names"]
    head = points[:, names.index("Head")] - points[:, names.index("Hips")]
    lag = follower(keys, head, fps, omega, damping)
    shift = np.zeros_like(curve)
    for frame, delta in enumerate(lag):
        if not np.any(delta):
            continue
        for chain in chains:
            rest = curve[frame, chain]
            shift[frame, chain] = follow_chain(rest, delta) - rest
    curve[np.asarray(keys) - keys[0]] = points
    return curve + shift, shift


def barycentric(triangles, samples):
    a, b, c = triangles.transpose(1, 0, 2)
    bx, by = (b - a).T
    cx, cy = (c - a).T
    x, y = (samples - a).T
    det = bx * cy - by * cx
    if np.any(abs(det) < 1e-12):
        raise ValueError("degenerate visible face")
    s, t = (x * cy - y * cx) / det, (y * bx - x * by) / det
    return np.column_stack((1 - s - t, s, t))


@dataclass
class Patch:
    surface: Surface
    vertices: np.ndarray
    weights: np.ndarray

    def draw(self, delta, output, best):
        shift = np.einsum("ij,ijk->ik", self.weights, delta[self.vertices])
        self.surface.draw(self.surface.points + shift, output, best)


@dataclass
class Drawing:
    pixels: np.ndarray
    screen: np.ndarray
    which: np.ndarray
    parts: np.ndarray
    patches: list[Patch]

    def warp(self, screen):
        output, best = blank(self.pixels.shape[1::-1])
        delta = screen - self.screen
        for patch in self.patches:
            patch.draw(delta, output, best)
        return output


def drawing(mesh, paint, matrix, coords, view, size, origin, scale):
    """Draw each triangle once, retaining occluded ink in cropped part buffers."""
    posed, normals = deform(mesh, matrix)
    faces = mesh["faces"]
    screen = coords.project(posed, view, origin, scale)
    c, s = VIEWS[view]
    depth = posed @ np.array([s, -c, 0])
    priority = (depth - depth.min()) / max(np.ptp(depth), 1e-9)
    best = np.full(size[::-1], -np.inf)
    visible = np.full(size[::-1], -1, np.int32)
    pixels = np.zeros((*size[::-1], 4), np.uint8)
    patches = []
    labels = mesh["part"][faces[:, 0]]
    for part in np.unique(labels):
        ids = np.flatnonzero(labels == part)
        xy = screen[faces[ids]].reshape(-1, 2)
        offset = np.maximum(-420, np.floor(xy.min(0)).astype(int))
        upper = np.minimum(np.asarray(size) + 420, np.ceil(xy.max(0)).astype(int))
        extent = upper - offset
        if min(extent) <= 0:
            continue
        local_ids = np.empty(extent[::-1], np.int32)
        z = np.empty(extent[::-1])
        subset = dict(mesh, vertices=posed, normals=normals, faces=faces[ids])
        local = np.asarray(
            render(subset, paint, coords, view, extent, origin - offset, scale, which=local_ids, depth=z)
        )
        mask = local_ids >= 0
        if not np.any(mask):
            continue
        if not np.array_equal(mask, local[..., 3] > 0):
            raise ValueError("part and opacity masks disagree")
        whole_ids = ids[local_ids]
        lo, hi = np.maximum(0, offset), np.minimum(size, upper)
        if np.all(lo < hi):
            dst = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1], strict=True))
            src = tuple(slice(a, b) for a, b in zip((lo - offset)[::-1], (hi - offset)[::-1], strict=True))
            win = mask[src] & ((z[src] > best[dst]) | ((z[src] == best[dst]) & (whole_ids[src] > visible[dst])))
            pixels[dst][win] = local[src][win]
            visible[dst][win] = whole_ids[src][win]
            best[dst][win] = z[src][win]
        points, triangles = meshgrid(mask)
        # Extend the boundary motion, not the ink, outside each part.
        y, x = points.astype(int).T[::-1]
        nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        y, x = nearest[:, y.clip(0, mask.shape[0] - 1), x.clip(0, mask.shape[1] - 1)]
        vertices = faces[whole_ids[y, x]]
        weights = barycentric(screen[vertices], np.column_stack((x, y)) + offset + 0.5)
        rank = np.einsum("ij,ij->i", weights, priority[vertices]) * 0.4
        surface = Surface(points + offset, triangles, rank, local, offset)
        patches.append(Patch(surface, vertices, weights))
    parts = np.where(visible >= 0, labels[visible].astype(np.int32), -1)
    return Drawing(pixels, screen, visible, parts, patches)


def soft_offsets(mesh, shift):
    # Rigid face, mouth, eyes, etc. have no sway weights and receive no lag.
    return np.einsum("ij,ijk->ik", mesh["weights"] / LEVELS, shift[mesh["joints"]])
