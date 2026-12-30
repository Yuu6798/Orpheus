"""Deterministic sampling of a painted, rigged triangular surface in metres."""

import numpy as np
from scipy import sparse

from .contract import keys, load_npz, number, read
from .lighting import unit
from .materials import bilinear as bilinear
from .materials import paint, part_ink_table
from .skin import array, interpolate_moves, interpolate_skin, names, validate_skin

STATIC = "aether-static/0.1"
CM2_PER_M2 = 10000
MIN_FACE_AREA_M2 = 1e-12
EDGE_CORNERS = np.array([[1, 2], [2, 0], [0, 1]])


def _mesh(design, mesh=None):
    take = design.data["take"]
    # Normalizing the bake table must not replace arrays used for projection.
    mesh = load_npz(design.files[f"{take}/model.npz"]) if mesh is None else mesh.copy()
    table = read(design.files[f"{take}/materials.json"])
    n, f = len(mesh["vertices"]), len(mesh["faces"])
    if not n or not f:
        raise ValueError("empty character surface")
    parts = names(mesh, "part_names")
    if "materials" not in mesh:
        mesh["materials"] = np.repeat(next(iter(table)), len(parts)) if len(table) == 1 else parts
    materials = mesh["materials"]
    if materials.shape != parts.shape or any(m not in table for m in materials):
        raise ValueError("expected a material per part")
    mesh["vertices"] = array(mesh, "vertices", (n, 3))
    array(mesh, "line_width", (n,))
    if "ao" in mesh:
        ao = array(mesh, "ao", (n,))
        if np.any((ao < 0) | (ao > 1)):
            raise ValueError("vertex ao must be in [0,1]")
    array(mesh, "uv", (n, 2))
    faces = array(mesh, "faces", (f, 3), integer=True)
    part = array(mesh, "part", (n,), integer=True)
    if np.any((faces < 0) | (faces >= n)) or np.any((part < 0) | (part >= len(parts))):
        raise ValueError("invalid face or part indices")
    if not np.all(part[faces] == part[faces[:, :1]]):
        raise ValueError("one triangle cannot span multiple materials")
    if "seam" in mesh:
        seam = array(mesh, "seam", (n,), integer=True)
        if np.any((seam < 0) | (seam >= n)) or not np.array_equal(mesh["vertices"][seam], mesh["vertices"]):
            raise ValueError("invalid UV seam")
    validate_skin(mesh, n, source=True)
    return mesh, table


def _settings(mesh, table, config):
    keys(
        config,
        (
            "density_per_cm2",
            "sigma_scale",
            "eps_n_m",
            "alpha_cutoff",
            "feather_steps",
            "feather_parts",
            "feather_step_m",
            "preview",
        ),
        "bake",
    )
    names = mesh["part_names"].tolist()
    groups = [table[m].get("group", "body") for m in mesh["materials"]]
    density = config.get("density_per_cm2", 0.25)
    if not isinstance(density, dict):
        density = {"default": density}
    keys(density, ["default", *names, *groups], "density_per_cm2")
    for value in density.values():
        number(value, "density_per_cm2", positive=True)
    rho = [density.get(n, density.get(g, density.get("default", 0.25))) for n, g in zip(names, groups, strict=True)]
    steps = config.get("feather_steps", 2)
    if type(steps) is not int or not 0 <= steps <= 65535:
        raise ValueError("feather_steps must be a nonnegative uint16")
    labels = config.get("feather_parts")
    if labels is None:
        feather = [
            g in ("hair", "thin_cloth", "cloth") or n.startswith(("hair", "thin_cloth"))
            for n, g in zip(names, groups, strict=True)
        ]
    else:
        if not isinstance(labels, list) or not set(labels) <= set(names + groups):
            raise ValueError("feather_parts must name parts or material groups")
        feather = [n in labels or g in labels for n, g in zip(names, groups, strict=True)]
    return np.array(rho, float), np.array(feather, bool), steps


def grid(orders):
    """Centres of the m(m+1)/2 upright subtriangles, in original face order."""
    counts = orders * (orders + 1) // 2
    offsets = np.cumsum(counts) - counts
    face = np.repeat(np.arange(len(orders)), counts)
    bary = np.empty((len(face), 3))
    for m in np.unique(orders):
        i, j = np.triu_indices(m)
        rule = (np.column_stack([i, j - i, m - 1 - j]) + 1 / 3) / m
        bary[offsets[orders == m, None] + np.arange(len(i))] = rule
    return face, bary


def _boundary(mesh, faces):
    """Weld UV copies for the boundary test only. Retain the face and opposite corner of each open edge."""
    canonical = mesh["seam"][faces] if "seam" in mesh else faces
    edges = np.sort(canonical[:, EDGE_CORNERS].reshape(-1, 2), axis=1)
    _, first, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    return np.divmod(np.sort(first[counts == 1]), 3)


def _preview_density(mesh, part, density, boundary_faces, preview):
    """Reduce only the named interiors in rest space, so the selection cannot shimmer with the camera."""
    keys(preview, ("part_prefixes", "density_scale"), "bake.preview")
    prefixes = preview.get("part_prefixes")
    names = mesh["part_names"].tolist()
    if not isinstance(prefixes, list) or not prefixes:
        raise ValueError("preview.part_prefixes must list part name prefixes")
    for prefix in prefixes:
        if not isinstance(prefix, str) or not prefix or not any(name.startswith(prefix) for name in names):
            raise ValueError("preview.part_prefixes must match existing part names")
    scale = number(preview.get("density_scale"), "preview.density_scale", positive=True, upper=1)
    selected = np.array([name.startswith(tuple(prefixes)) for name in names])[part]
    selected[boundary_faces] = False
    density[selected] *= scale


def _feathers(mesh, faces, orders, parts, steps, boundary):
    """The opposite vertex selects the outward side."""
    fi, opposite = boundary
    select = parts[mesh["part"][faces[fi, 0]]]
    fi, opposite = fi[select], opposite[select]
    subdivisions = orders[fi]
    face = np.repeat(fi, subdivisions)
    corner = np.repeat(opposite, subdivisions)
    along = np.arange(len(face)) - np.repeat(np.cumsum(subdivisions) - subdivisions, subdivisions)
    u = (along + 0.5) / orders[face]
    bary = np.zeros((len(face), 3))
    bary[np.arange(len(face))[:, None], EDGE_CORNERS[corner]] = np.column_stack((1 - u, u))
    verts = mesh["vertices"]
    a, b = verts[faces[face[:, None], EDGE_CORNERS[corner]]].transpose(1, 0, 2)
    edge = unit(b - a)
    inside = verts[faces[face, corner]] - a
    outward = unit(edge * (edge * inside).sum(axis=1, keepdims=True) - inside)
    return (
        np.repeat(face, steps),
        np.repeat(bary, steps, axis=0),
        np.repeat(outward, steps, axis=0),
        np.tile(np.arange(1, steps + 1), len(face)),
    )


def _samples(mesh, table, config):
    rho, feather, steps = _settings(mesh, table, config)
    faces = mesh["faces"]
    a, b, c = mesh["vertices"][faces].transpose(1, 0, 2)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(area).all():
        raise ValueError("non-finite triangle area")
    # A discarded tip must neither emit feathers nor hide an adjacent valid boundary edge.
    active = np.flatnonzero(area >= MIN_FACE_AREA_M2)
    if not len(active):
        raise ValueError("no non-degenerate triangles remain")
    faces, area = faces[active], area[active]
    part = mesh["part"][faces[:, 0]]
    density = rho[part]
    feathers = steps and feather.any()
    if feathers or "preview" in config:
        boundary = _boundary(mesh, faces)
    if "preview" in config:
        _preview_density(mesh, part, density, boundary[0], config["preview"])
    orders = np.maximum(1, np.ceil(np.sqrt(2 * area * CM2_PER_M2 * density)))
    if not np.isfinite(orders).all() or np.sum(orders * (orders + 1) / 2) > np.iinfo(np.int32).max:
        raise ValueError("sampling exceeds the int32 splat index range")
    orders = orders.astype(np.int64)
    face, bary = grid(orders)
    k = np.zeros(len(face), np.uint16)
    outward = np.zeros((len(face), 3))
    if feathers:
        f, coords, direction, level = _feathers(mesh, faces, orders, feather, steps, boundary)
        face = np.concatenate([face, f])
        bary = np.vstack([bary, coords])
        outward = np.vstack([outward, direction])
        k = np.concatenate([k, level.astype(np.uint16)])
    sigma = number(config.get("sigma_scale", 0.78), "sigma_scale", positive=True)
    spacing = np.sqrt(area / (orders * (orders + 1) / 2))
    return active[face], bary, outward, k, sigma * spacing[face], steps


def _tangents(mesh, samples, vertices):
    normals = samples @ mesh["normals"]
    bad = np.linalg.norm(normals, axis=1) < 1e-8
    normals[bad] = mesh["normals"][vertices[bad, 0]]
    normals = unit(normals)
    tangent = samples @ mesh["tangent"]
    tangent -= normals * (normals * tangent).sum(axis=1, keepdims=True)
    bad = np.linalg.norm(tangent, axis=1) < 1e-8
    n = normals[bad]
    tangent[bad] = np.cross(np.eye(3)[np.argmin(abs(n), axis=1)], n)
    return normals, unit(tangent)


def sample(design, *, mesh=None):
    config = design.data.get("bake", {})
    mesh, table = _mesh(design, mesh)
    face, bary, outward, k, radius, steps = _samples(mesh, table, config)
    vertices = mesh["faces"][face]
    part = mesh["part"][vertices[:, 0]]
    uv = np.einsum("ij,ijk->ik", bary, mesh["uv"][vertices])
    rgba, keep, maps = paint(design, mesh, table, config, part, uv)
    face, bary, vertices, k, outward, radius = (x[keep] for x in (face, bary, vertices, k, outward, radius))
    samples = sparse.csr_matrix(
        (bary.ravel(), vertices.ravel(), np.arange(0, 3 * len(face) + 1, 3)),
        shape=(len(face), len(mesh["vertices"])),
    )
    if "ao" in mesh:
        rgba[:, :3] *= np.clip(samples @ mesh["ao"], 0, 1)[:, None]
    normal, tangent = _tangents(mesh, samples, vertices)
    direction = unit(outward - normal * (normal * outward).sum(axis=1, keepdims=True))
    step = number(config.get("feather_step_m", 0.002), "feather_step_m", positive=True)
    mu = samples @ mesh["vertices"] + direction * (step * k[:, None])
    opacity = rgba[:, 3] * (1 - k.astype(float) / (steps + 1)) ** 2
    return dict(
        schema_version=np.array(STATIC),
        mu=mu,
        # Match the layout of the separately saved RGB array when baking inline.
        rgb=rgba[:, :3].copy(),
        opacity=opacity,
        normals=normal,
        tangent=tangent,
        du=radius,
        dv=radius,
        eps_n=np.array(number(config.get("eps_n_m", 0.0006), "eps_n_m", positive=True)),
        part=part[keep],
        part_names=mesh["part_names"],
        part_ink=part_ink_table(mesh, table),
        line_width=samples @ mesh["line_width"],
        uv=uv[keep],
        face=face.astype(np.int32),
        barycentric=bary,
        feather=k,
        **({"preview": np.array(True)} if "preview" in config else {}),
        **maps,
        **interpolate_skin(mesh, samples, tangent, normal),
        **interpolate_moves(mesh, samples),
    )


def bake(design, folder):
    splats = sample(design)
    np.savez(folder / "splats_static.npz", **splats)
    return dict(
        splats=len(splats["mu"]),
        feathers=int(np.count_nonzero(splats["feather"])),
        parts=len(splats["part_names"]),
        moves=len(splats["move_names"]),
        **({"preview": True} if "preview" in splats else {}),
    )
