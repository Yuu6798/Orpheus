"""Registered RGBA layers on a metric head relief. All samples enter the normal depth sort."""

import math

import numpy as np
from PIL import Image
from scipy import ndimage

from .contract import keys, load_npz, number, vector
from .deform import Motion, Surface, _rate
from .lighting import unit
from .raster import SUPPORT, Gaussians, MoteGuard, expose, project
from .skin import array, names

KINDS = {"face", "iris", "eye", "lid", "mouth", "hair", "fringe", "strand", "collar", "paint"}
MAX_SAMPLES = 4_000_000


def sources(config):
    keys(
        config,
        (
            "relief",
            "acting",
            "layers",
            "width_m",
            "center_m",
            "density_cm2",
            "breath_px",
            "hair_sway_px",
            "yaw_deg",
            "pitch_deg",
            "relight",
            "protect_eyes",
        ),
        "closeup25d",
    )
    layers = config.get("layers")
    if type(config.get("protect_eyes", True)) is not bool:
        raise ValueError("protect_eyes must be boolean")
    if not isinstance(layers, list) or not 1 <= len(layers) <= 128:
        raise ValueError("expected 1 to 128 closeup25d layers")
    paths = [config["relief"]]
    if "acting" in config:
        paths.append(config["acting"])
    parts = []
    for layer in layers:
        keys(
            layer,
            ("part", "kind", "rgba", "mask", "part_id", "offset_m", "pivot_px", "lines", "sway_px"),
            "closeup layer",
        )
        name = layer.get("part")
        if not isinstance(name, str) or not name or name in parts or layer.get("kind") not in KINDS:
            raise ValueError("use unique part names and supported closeup25d kinds")
        parts.append(name)
        paths.append(layer["rgba"])
        if "mask" in layer:
            paths.append(layer["mask"])
    return paths


def _image(files, layer, shape, relief):
    with Image.open(files[layer["rgba"]]) as picture:
        if picture.size != shape[::-1] or picture.mode not in ("RGB", "RGBA"):
            raise ValueError("all paints and masks must match the relief")
        rgba = np.asarray(picture.convert("RGBA"), float) / 255
    if "mask" in layer:
        with Image.open(files[layer["mask"]]) as mask:
            if mask.mode != "L" or mask.size != shape[::-1]:
                raise ValueError("use a matching grayscale mask")
            rgba[..., 3] *= np.asarray(mask, float) / 255
    if "part_id" in layer:
        label = layer["part_id"]
        if type(label) is not int or label < 0:
            raise ValueError("invalid relief part_id")
        rgba[..., 3] *= array(relief, "part_id", shape, integer=True) == label
    return rgba


def _grid(alpha, step, budget):
    y, x = np.nonzero(alpha > 0)
    if not len(x):
        raise ValueError("empty closeup25d layer")
    lo = np.floor(np.array([y.min(), x.min()]) / step).astype(int)
    hi = np.ceil((np.array([y.max(), x.max()]) + 1) / step).astype(int)
    if math.prod(map(int, hi - lo)) > MAX_SAMPLES * 2:
        raise ValueError("reduce the physical width or density of the artwork")
    v, u = np.mgrid[lo[0] : hi[0], lo[1] : hi[1]].reshape(2, -1)
    u, v = (u + 0.5) * step, (v + 0.5) * step
    keep = (v < alpha.shape[0]) & (u < alpha.shape[1])
    u, v = u[keep], v[keep]
    ix, iy = u.astype(int), v.astype(int)
    keep = alpha[iy, ix] > 0
    # Include unhit contour texels even if the metric spacing is wider than a stray hair.
    edge = (alpha > 0) & ~ndimage.binary_erosion(alpha > 0, structure=np.ones((3, 3), bool))
    edge[iy, ix] = False
    fy, fx = np.nonzero(edge)
    if np.count_nonzero(keep) + len(fx) > budget:
        raise ValueError("too many closeup25d samples")
    return np.column_stack([np.r_[u[keep], fx + 0.5], np.r_[v[keep], fy + 0.5]])


def _sample_layer(rgba, z, pitch, spacing, offset, center, budget):
    h, w = z.shape
    active = rgba[..., 3] > 0
    edge = active & ~ndimage.binary_erosion(active, structure=np.ones((3, 3), bool))
    uv = _grid(rgba[..., 3], spacing / pitch, budget)
    u, v = uv.T
    x, y = uv.astype(int).T
    edge = edge[y, x]

    def sample(im):
        return ndimage.map_coordinates(im, [v - 0.5, u - 0.5], order=1, mode="nearest")

    # Premultiply before interpolation so hidden colour cannot leak into hair edges.
    alpha = sample(rgba[..., 3])
    rgb = np.column_stack([sample(rgba[..., k] * rgba[..., 3]) for k in range(3)])
    rgb /= np.maximum(alpha[:, None], 1e-12)
    mu = center + np.column_stack([(u - w / 2) * pitch, -sample(z) - offset, (h / 2 - v) * pitch])
    sy, sx = np.gradient(z, pitch)
    du = np.column_stack([np.ones(len(u)), -np.clip(sample(sx), -2, 2), np.zeros(len(u))])
    dv = np.column_stack([np.zeros(len(u)), np.clip(sample(sy), -2, 2), np.ones(len(u))])
    normal = unit(np.cross(du, dv))
    # Keep one-texel tips fine. The depth axis still needs nonzero variance edge-on.
    sigma = np.where(edge, min(0.55 * pitch, 0.8 * spacing), 0.83 * spacing)
    axes = np.stack([du * sigma[:, None], dv * sigma[:, None], normal * (0.08 * spacing)], axis=2)
    return dict(
        mu=mu, rgb=rgb, relief_axes=axes, feather=edge.astype(np.uint8), opacity=np.minimum(0.996, alpha), uv_px=uv
    )


def _sheet(design, config):
    resource = load_npz(design.files[config["relief"]])
    z = resource["z_relief_m"]
    layers = config["layers"]
    if (
        z.ndim not in (2, 3)
        or (z.ndim == 3 and len(z) != len(layers))
        or not 2 <= min(z.shape[-2:]) <= max(z.shape[-2:]) <= 8192
    ):
        raise ValueError("z_relief_m must be H×W or layers×H×W")
    z = array(resource, "z_relief_m", z.shape)
    width = number(config["width_m"], "width_m", lower=0.01, upper=2)
    pitch = width / z.shape[-1]
    density = number(config.get("density_cm2", 128), "density_cm2", lower=1, upper=1024)
    spacing = 0.01 / math.sqrt(density)
    center = np.array(vector(config["center_m"], 3, "center_m"))
    if type(config.get("relight", False)) is not bool:
        raise ValueError("relight must be a boolean")
    ranges = [0]
    parts = []
    for i, layer in enumerate(layers):
        offset = number(layer.get("offset_m", i * 0.0005), "offset_m", lower=-1, upper=1)
        rgba = _image(design.files, layer, z.shape[-2:], resource)
        part = _sample_layer(
            rgba, z if z.ndim == 2 else z[i], pitch, spacing, offset, center, MAX_SAMPLES - ranges[-1]
        )
        part["part"] = np.full(len(part["mu"]), i, np.int32)
        ranges.append(ranges[-1] + len(part["mu"]))
        parts.append(part)
    arrays = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    return dict(
        **arrays,
        part_names=np.array([layer["part"] for layer in layers]),
        part_index=np.array(ranges),
        pitch=np.array(pitch),
        center=center,
        size=np.array(z.shape[-2:][::-1]),
        density_cm2=np.array(density),
        relight=np.array(config.get("relight", False)),
    )


def _lines(static, layers, move_names):
    """A line moves along its given vector, with a smooth radial falloff on each side.

    Store a sparse displacement and its derivative together for the Gaussian axes.
    """
    coords = static["uv_px"]
    by_move = [[] for _ in move_names]
    ranges = static["part_index"]
    for i, layer in enumerate(layers):
        specs = layer.get("lines", [])
        if not isinstance(specs, list):
            raise ValueError("expected a list of expression lines")
        for line in specs:
            keys(line, ("move", "a", "b", "delta_px", "sigma_px"), "expression line")
            name = line["move"]
            if name not in move_names:
                raise ValueError(f"unknown acting control {name}")
            a, b, delta = [np.array(vector(line[k], 2, k)) for k in ("a", "b", "delta_px")]
            sigma = number(line["sigma_px"], "sigma_px", positive=True)
            direction = b - a
            d = coords[ranges[i] : ranges[i + 1]] - a
            t = np.clip((d @ direction) / max(1e-12, direction @ direction), 0, 1)
            distance = d - t[:, None] * direction
            falloff = np.exp(-0.5 * np.sum(distance**2, axis=1) / sigma**2)
            near = falloff > 1e-5
            offset = falloff[near, None] * [delta[0], 0.0, -delta[1]]
            grad = -distance[near] / sigma**2
            jac = offset[:, :, None] * np.column_stack([grad[:, 0], np.zeros(len(grad)), -grad[:, 1]])[:, None, :]
            by_move[move_names.index(name)].append(
                (np.flatnonzero(near) + ranges[i], offset * static["pitch"], jac)
            )
    all_rows = [row for move in by_move for row in move]
    if not all_rows:
        return
    sizes = [sum(len(item[0]) for item in move) for move in by_move]
    static["move_index"] = np.cumsum([0, *sizes])
    for i, k in enumerate(("move_vertex", "move_offset", "move_gradient")):
        static[k] = np.concatenate([item[i] for item in all_rows])


def _keys(config, name, count):
    value = config.get(name, 0)
    name = f"{name} (±15 degrees)"
    if not isinstance(value, list):
        return np.full(count, number(value, name, lower=-15, upper=15))
    return np.array(vector(value, count, name, lower=-15, upper=15))


def _acting(design, config, fps, count):
    if "acting" not in config:
        return [], np.empty((count, 0)), "zero"
    data = load_npz(design.files[config["acting"]])
    if not math.isclose(_rate(data["fps"]), fps, rel_tol=1e-7):
        raise ValueError("acting and camera fps disagree")
    labels = names(data, "move_names").tolist()
    weights = array(data, "morph_track", (count, len(labels)))
    if np.any((weights < 0) | (weights > 1)):
        raise ValueError("acting weights must lie in [0,1]")
    return labels, weights, "acting.npz"


def _rotation(yaw, pitch):
    u, v = np.deg2rad([yaw, pitch])
    c, s, q, r = math.cos(u), math.sin(u), math.cos(v), math.sin(v)
    return np.array([[c, -s * q, s * r], [s, c * q, -c * r], [0, r, q]])


def _layer(layer, height, controls, t, amount, index):
    kind = layer["kind"]
    shift = np.zeros(3)
    scale = np.eye(3)
    manual = {line["move"] for line in layer.get("lines", [])}
    blink = controls.get("blink", 0) if "blink" not in manual else 0
    if kind in ("iris", "eye"):
        scale[2, 2] = 1 - 0.975 * blink
    if kind == "lid":
        shift[2] = -(height + 0.5) * blink
    if kind == "mouth" and "mouth_open" not in manual:
        scale[2, 2] = 1 + 1.4 * controls.get("mouth_open", 0)
    if kind in ("hair", "strand", "fringe"):
        amp = number(layer.get("sway_px", amount), "sway_px", lower=-256, upper=256)
        scale[0, 2] = -amp * math.sin(t * math.tau * 0.86 + index * 2.399963) / max(1, height)
    return scale, shift


def _poses(config, static, shots, labels, weights):
    layers = config["layers"]
    frames = len(weights)
    center = static["center"]
    pitch = float(static["pitch"])
    breath = number(config.get("breath_px", 0), "breath_px", lower=0, upper=256)
    sway = number(config.get("hair_sway_px", 0), "hair_sway_px", lower=-256, upper=256)
    yaw, angle = [_keys(config, k, frames) for k in ("yaw_deg", "pitch_deg")]
    poses = np.tile(np.eye(4), (frames, len(layers), 1, 1))
    centers = np.empty((frames, 3))
    rotations = []
    for i in range(frames):
        t = i / shots[0].fps
        centers[i] = center + [0.0, 0.0, breath * pitch * math.sin(math.tau * 0.32 * t)]
        rotations.append(_rotation(yaw[i], angle[i]))
    for camera in shots:
        i = camera.T - 1
        # Panning can change the framing without changing which surfaces are visible.
        x, y, z = (centers[i] - camera.position) @ rotations[i]
        if (
            not all(map(math.isfinite, (x, y, z)))
            or y <= 0
            or max(abs(math.atan2(x, y)), abs(math.atan2(z, math.hypot(x, y)))) > math.radians(15) + 1e-8
        ):
            raise ValueError(f"closeup25d view exceeds 15 degrees relative to the artwork at T={camera.T}")
    for index, layer in enumerate(layers):
        a, b = static["part_index"][index : index + 2]
        uv = static["uv_px"][a:b]
        positions = static["mu"][a:b]
        target = (uv.min(0) + uv.max(0)) / 2
        if layer["kind"] in ("hair", "fringe", "strand"):
            target[1] = uv[:, 1].min()
        if "pivot_px" in layer:
            target = vector(layer["pivot_px"], 2, "pivot_px")
        pivot = int(np.argmin(np.sum((uv - target) ** 2, axis=1)))
        origin = positions[pivot]
        height = np.ptp(uv[:, 1])
        for i in range(frames):
            t = i / shots[0].fps
            controls = dict(zip(labels, weights[i], strict=True))
            linear, shift = _layer(layer, height, controls, t, sway, index)
            rotation = rotations[i]
            poses[i, index, :3, :3] = rotation @ linear
            poses[i, index, :3, 3] = centers[i] + rotation @ (origin - linear @ origin + shift * pitch - center)
    return poses


def portrait(design, shots):
    config = design.data["closeup25d"]
    static = _sheet(design, config)
    count = shots[-1].T
    if count * len(config["layers"]) > 2_000_000:
        raise ValueError("closeup25d take is too long")
    labels, weights, source = _acting(design, config, shots[0].fps, count)
    static["move_names"] = np.asarray(labels, dtype=str)
    _lines(static, config["layers"], labels)
    poses = _poses(config, static, shots, labels, weights)
    return static, Motion(poses, weights, shots[0].fps, source)


def _moves(static, weights, mu, axes):
    if "move_index" not in static or weights is None:
        return
    for i, value in enumerate(weights):
        if value == 0:
            continue
        span = slice(*static["move_index"][i : i + 2])
        ids = static["move_vertex"][span]
        # Two overlapping line handles may contribute to the same sample.
        np.add.at(mu, ids, value * static["move_offset"][span])
        if axes is not None:
            np.add.at(axes, ids, value * static["move_gradient"][span] @ static["relief_axes"][ids])


def place(static, transforms, weights, *, centers_only=False):
    mu = static["mu"].copy()
    axes = None if centers_only else static["relief_axes"].copy()
    _moves(static, weights, mu, axes)
    for i, matrix in enumerate(transforms):
        span = slice(*static["part_index"][i : i + 2])
        mu[span] = mu[span] @ matrix[:3, :3].T + matrix[:3, 3]
        if axes is not None:
            axes[span] = matrix[:3, :3] @ axes[span]
    if not np.isfinite(mu).all():
        raise ValueError("non-finite closeup25d positions")
    if axes is None:
        return mu
    du, dv = axes[:, :, 0], axes[:, :, 1]
    cross = np.cross(du, dv)
    normal = unit(cross)
    collapsed = np.linalg.norm(cross, axis=1) < 1e-15
    cov = axes @ axes.transpose(0, 2, 1)
    flipped = np.einsum("ij,ij->i", cross, axes[:, :, 2]) <= 0
    if not np.isfinite(cov).all() or collapsed.any() or flipped.any():
        raise ValueError("folded or degenerate expression, reduce the line motion")
    return Surface(mu, du, dv, normal, cov)


def eye_guards(config, static, char, camera, lens, count):
    """Protect the complete projected iris supports. Never thin the samples near an eye."""
    if not config.get("protect_eyes", True) or not count:
        return ()
    result = []
    for i, layer in enumerate(config["layers"]):
        if layer["kind"] != "iris":
            continue
        start, end = static["part_index"][i : i + 2]
        mu, cov = expose(start, char.mu[start:end], char.cov[start:end], char.exposures)
        subset = Gaussians(mu, cov, char.rgb[start:end], char.opacity[start:end])
        uv, z, sigma, _, _ = project(subset, camera, lens)
        if not len(z):
            continue
        # Every ellipse lies inside its axis-aligned rectangle, including the
        # camera filter and defocus. A disk covers all these rectangles.
        r = SUPPORT * np.sqrt(sigma.diagonal(axis1=1, axis2=2))
        low, high = (uv - r).min(0), (uv + r).max(0)
        center = (low + high) * 0.5
        extent = float(np.linalg.norm(high - low) * 0.5 + 1)
        result.append(
            MoteGuard(0, count, center, float(z.max()) + 0.002, extent, max(2.0, 0.15 * extent), 0.001, 1.0)
        )
    return tuple(result)
