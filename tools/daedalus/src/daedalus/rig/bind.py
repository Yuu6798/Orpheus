"""One binding per part, or shares per vertex from the recipe. Any number of layers can use one height field."""

from fnmatch import fnmatchcase

import numpy as np

from ..crew import together
from ..geometry.mesh import normals
from .jacobian import bake
from .laplace import height_weights, solve
from .skinning import LEVELS, blend, quantize, top_four


def _rule(bindings, name):
    # The name itself comes first, then the one pattern that fits it
    if name in bindings:
        return bindings[name]
    found = [value for pattern, value in bindings.items() if fnmatchcase(name, pattern)]
    if len(found) > 1:
        raise ValueError(f"ambiguous skin binding {name}")
    return found[0] if found else None


def rule(part, config):
    """What a part goes with: the name of a bone, or a table with shares, seeds or rows."""
    bindings = config.get("bindings", {})
    if part.shares is not None:
        if part.part_id in bindings:
            raise ValueError(f"{part.part_id} has both a binding and shares")
        return dict(shares=part.shares)
    found = _rule(bindings, part.part_id)
    if found is None and part.owner is not None:
        found = _rule(bindings, part.owner)
    if found is None:
        found = config.get("default", "Hips")
    return config.get("groups", {}).get(found, found) if isinstance(found, str) else found


def bind(mesh, parts, coords, sk, config):
    joints, weights = [], []
    for part in parts:
        how = rule(part, config)
        if isinstance(how, str):
            bones = [sk.index(how)]
            w = np.ones((len(part.vertices), 1))
        elif "shares" in how:
            bones = [sk.index(name) for name in how["shares"]]
            w = np.stack([np.broadcast_to(v, len(part.vertices)) for v in how["shares"].values()], axis=1)
        elif "seeds" in how:
            segments = []
            bones = []
            for seed in how["seeds"]:
                bone = sk.index(seed["bone"])
                bones.append(bone)
                a = coords.points(seed["a"]) if "a" in seed else sk.rest[bone]
                b = coords.points(seed["b"]) if "b" in seed else a
                segments.append((a, b, seed["radius"] * coords.px_to_m))
            field = solve(part, segments, how["step_px"] * coords.px_to_m)
            w = field.sample(part.vertices)
        else:
            keys, names = zip(*how["rows"], strict=True)
            bones = [sk.index(n) for n in names]
            w = height_weights(coords.from_xyz(part.vertices)[2], keys)
        if len(set(bones)) != len(bones):
            raise ValueError("repeated bone in binding")
        j, shares = top_four(w)
        joints.append(np.array(bones, np.uint16)[j])
        weights.append(quantize(shares))
    mesh.update(joints=np.vstack(joints), weights=np.vstack(weights), weight_levels=np.array(LEVELS, np.uint16))
    mesh.update(bake(mesh))


def _separation(mesh, inner, outer, frames):
    """Separate whole poses, never the floating-point sum at a vertex."""
    related = mesh["faces"][mesh["part"][mesh["faces"][:, 0]] == mesh["part"][inner[0]]]
    ids, local = np.unique(related.ravel(), return_inverse=True)
    idx = np.searchsorted(ids, inner)
    if np.any(idx == len(ids)) or not np.array_equal(ids[idx], inner):
        raise ValueError("layer correspondence needs an inner face")
    seam = np.searchsorted(ids, mesh["seam"][ids]) if "seam" in mesh else None
    points = np.r_[ids, outer]
    vertices, joints = mesh["vertices"][points], mesh["joints"][points]
    weights = mesh["weights"][points] / LEVELS
    triangles = local.reshape(-1, 3)

    def measure(pose):
        v = vertices if pose is None else blend(vertices, joints, weights, pose)
        n = normals(v[: len(ids)], triangles, seam)[idx]
        gaps = np.sum((v[len(ids) :] - v[idx]) * n, axis=1)
        if not np.isfinite(gaps).all():
            raise ValueError("non-finite layer separation")
        return int(np.count_nonzero(gaps < -1e-8)), float(gaps.min())

    # Keep only the count and minimum per frame. Small panels cost less
    # to check in sequence. The crew returns results in frame order.
    inversions, minimum = measure(None)
    poses = together(measure, frames) if len(inner) >= 1024 else map(measure, frames)
    for count, gap in poses:
        inversions += count
        minimum = min(minimum, gap)
    return inversions, minimum * 1000


def layer_report(mesh, checks, frames):
    """Signed separation of homologous surfaces at rest and in every supplied pose.

    Each pair must reference correspondingly sampled surfaces. Never infer pairs from world distance.
    """
    report = []
    names = mesh["part_names"].tolist()
    for check in checks:
        inner, outer = [np.flatnonzero(mesh["part"] == names.index(check[k])) for k in ("inner", "outer")]
        if "pairs" in check:
            pairs = np.asarray(check["pairs"])
            if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu" or (pairs < 0).any():
                raise ValueError("invalid layer correspondences")
            inner, outer = inner[pairs[:, 0]], outer[pairs[:, 1]]
        elif "count" in check:
            count = check["count"]
            if count < 1 or count > min(len(inner), len(outer)):
                raise ValueError("invalid correspondence count")
            inner, outer = inner[:count], outer[:count]
        if not len(inner) or len(inner) != len(outer):
            raise ValueError("declare explicit pairs for different layer topologies")
        inversions, minimum = _separation(mesh, inner, outer, frames)
        report.append(
            dict(
                inner=check["inner"],
                outer=check["outer"],
                pairs=len(inner),
                frames=len(frames),
                inversions=inversions,
                min_mm=minimum,
            )
        )
    return report
