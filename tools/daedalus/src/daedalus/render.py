"""Deterministic orthographic reference raster. The drawing never participates in shading."""

import numpy as np
from PIL import Image

from .coords import VIEWS
from .geometry.mesh import area_vectors, unit
from .look.paint import Atlas, batches


def fragments(screen, faces, width, height):
    """Yield pixel-centre samples and barycentric coordinates, in face order."""
    for first in range(0, len(faces), 1024):
        tri = screen[faces[first : first + 1024]]
        lo = np.maximum(np.floor(tri.min(1)).astype(int), 0)
        hi = np.minimum(np.ceil(tri.max(1)).astype(int), [width, height])
        span = np.maximum(0, hi - lo)
        counts = span[:, 0] * span[:, 1]
        batch = int(counts.sum())
        if batch > 1500000 and len(tri) > 1:
            block = len(tri) // 2
            for j in range(0, len(tri), block):
                for idx, i, w in fragments(
                    screen, faces[first + j : first + min(j + block, len(tri))], width, height
                ):
                    yield idx, i + first + j, w
            continue
        if not batch:
            continue
        i = np.repeat(np.arange(len(tri)), counts)
        q = np.arange(batch) - (np.cumsum(counts) - counts)[i]
        x, y = q % span[i, 0] + lo[i, 0], q // span[i, 0] + lo[i, 1]
        a, b, c = tri.transpose(1, 0, 2)
        bx, by = (b - a).T
        cx, cy = (c - a).T
        det = bx * cy - by * cx
        px, py = x + 0.5 - a[i, 0], y + 0.5 - a[i, 1]
        den = np.where(abs(det[i]) < 1e-12, 1, det[i])
        u = (px * cy[i] - py * cx[i]) / den
        v = (py * bx[i] - px * by[i]) / den
        keep = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10) & (abs(det[i]) >= 1e-12)
        yield (y * width + x)[keep], i[keep] + first, np.column_stack((1 - u - v, u, v))[keep]


def render(mesh, paint, coords, view, size, origin, scale=1.0, *, clay=None, which=None, depth=None):
    """which: an array of whole numbers, (height, width). It takes the number of the face in every pixel, or -1."""
    width, height = size
    if min(size) < 1 or max(size) > 4096 or not (0 < scale < 1e5):
        raise ValueError("invalid review frame")
    vertices, faces = mesh["vertices"], mesh["faces"]
    screen = coords.project(vertices, view, origin, scale)
    c, s = VIEWS[view]
    eye = np.array([s, -c, 0])
    vertex_depth = vertices @ eye
    z = np.full(height * width, -np.inf)
    pixels = np.zeros((height * width, 4), np.uint8)
    visible = np.full(height * width, -1, dtype=np.int32)
    if clay is not None:
        light = unit(eye + np.array([-0.38 * c, -0.38 * s, 0.92]))
    if isinstance(paint, Atlas):
        draws = batches(mesh, paint.materials)
        maps = {"paint.png": paint.pixels, **paint.images}
    else:
        draws, maps = [(0, len(faces), "paint.png", 0)], {"paint.png": paint}
    for first, end, key, cutoff in draws:
        source = maps[key]
        h, w = source.shape[:2]
        for flat, idx, bc in fragments(screen, faces[first:end], width, height):
            idx += first
            f = faces[idx]
            d = (vertex_depth[f] * bc).sum(1)
            if cutoff:
                keep = solid(mesh, source, cutoff, f, bc)
                flat, idx, f, d, bc = (a[keep] for a in (flat, idx, f, d, bc))
            np.maximum.at(z, flat, d)
            win = d == z[flat]
            tri, bary = f[win], bc[win]
            visible[flat[win]] = idx[win]
            ao = (mesh["ao"][tri] * bary).sum(1)
            if clay is None:
                u, v = texels(mesh["uv"], tri, bary, w, h)
                rgb = source[h - 1 - v, u, :3]
            else:
                normal = unit(np.einsum("ij,ijk->ik", bary, mesh["normals"][tri]))
                rgb = (0.46 + 0.54 * np.maximum(0, normal @ light))[:, None] * [241, 233, 221]
            pixels[flat[win], :3] = np.rint(rgb * ao[:, None]).astype(np.uint8)
            pixels[flat[win], 3] = 255
    if which is not None:
        which[:] = visible.reshape(height, width)
    if depth is not None:
        depth[:] = z.reshape(height, width)
    if clay is not None:
        seen = np.unique(visible[visible >= 0])
        back = seen[area_vectors(vertices, faces[seen]) @ eye < 0]
        names, counts = np.unique(mesh["part"][faces[back, 0]], return_counts=True)
        clay.update(
            faces_seen=len(seen),
            back_faces_seen=len(back),
            by_part={str(mesh["part_names"][i]): int(n) for i, n in zip(names, counts, strict=True)},
        )
    return Image.fromarray(pixels.reshape(height, width, 4))


def closeup_layers(mesh, paint, coords, size, origin, scale, groups):
    """Render registered front plates and z_relief_m, positive towards the viewer.

    Render each group without its occluders. Extend only depth at empty texels so a
    bilinear derivative cannot pull a thin silhouette all the way to the zero plane.
    """
    from scipy.ndimage import distance_transform_edt

    ids = mesh["part"][mesh["faces"][:, 0]]
    names = mesh["part_names"].tolist()
    if not groups:
        raise ValueError("expected at least one closeup group")
    depths = []
    images = []
    for selection in groups:
        if not selection or not set(selection) <= set(names):
            raise ValueError("empty or unknown closeup group")
        group = mesh["faces"][np.isin(ids, [names.index(n) for n in selection])]
        if not len(group):
            raise ValueError("missing triangles for closeup")
        depth = np.empty(tuple(size[::-1]), float)
        layer = render(dict(mesh, faces=group), paint, coords, "front", size, origin, scale, depth=depth)
        empty = ~np.isfinite(depth)
        if empty.all():
            raise ValueError("closeup group is outside the frame")
        nearest = distance_transform_edt(empty, return_distances=False, return_indices=True)
        depths.append(depth[tuple(nearest)].astype("<f4"))
        images.append(layer)
    return images, np.stack(depths)


def solid(mesh, source, cutoff, faces, barycentric):
    """Which of the samples lie where a cut-out texture is not cut away."""
    h, w = source.shape[:2]
    u, v = texels(mesh["uv"], faces, barycentric, w, h)
    return source[h - 1 - v, u, 3] >= 255 * cutoff


def texels(uv, faces, barycentric, w, h):
    coords = np.einsum("ij,ijk->ik", barycentric, uv[faces])
    return np.clip((coords * [w, h]).astype(int), [0, 0], [w - 1, h - 1]).T
