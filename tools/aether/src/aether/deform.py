"""Frame-indexed sparse morphs, linear blend skinning and analytic tangent-plane covariance."""

from dataclasses import dataclass, replace

import numpy as np

from .bake import STATIC
from .cloth import Cloth
from .contract import keys, load_npz, number, read
from .lighting import unit
from .materials import base_rgb, validate_ink, validate_matcaps
from .raster import Gaussians, clip_at_eye, shutter_gain
from .skin import LEVELS, array, validate_skin


def validate_static(data, bones):
    if "relief_axes" in data:
        raise ValueError("closeup25d requires its own registered artwork")
    if data["schema_version"].item() != STATIC or not len(data["mu"]):
        raise ValueError(f"expected {STATIC}")
    if "preview" in data and (data["preview"].shape != () or data["preview"].item() is not True):
        raise ValueError("expected preview marker to be true")
    n = len(data["mu"])
    validate_skin(data, n)
    validate_matcaps(data, n)
    validate_ink(data, n)
    if data["joints"].max() >= bones or (data["gradient_extra"][:, 0] >= bones).any():
        raise ValueError("bone index outside poses")
    array(data, "mu", (n, 3))
    for key, shape in (("rgb", (n, 3)), ("opacity", (n,))):
        values = array(data, key, shape)
        if np.any((values < 0) | (values > 1)):
            raise ValueError(f"invalid {key}")
    for key in ("du", "dv"):
        if (array(data, key, (n,)) <= 0).any():
            raise ValueError("invalid tangent radius")
    number(data["eps_n"].item(), "eps_n", positive=True)
    if (array(data, "feather", (n,), integer=True) < 0).any():
        raise ValueError("invalid feather levels")


def _rate(values):
    fps = np.asarray(values)
    if fps.shape != (2,) or fps.dtype.kind not in "iuf" or not np.isfinite(fps).all() or (fps <= 0).any():
        raise ValueError("expected fps [numerator, denominator]")
    return float(fps[0]) / float(fps[1])


def _acting(path, names, frames, fps):
    data = load_npz(path)
    if "fps" in data and _rate(data["fps"]) != fps:
        raise ValueError("acting and poses have different fps")
    order = data.get("move_names", names).tolist()
    if not isinstance(order, list) or len(order) != len(names) or set(order) != set(names.tolist()):
        raise ValueError("acting move_names do not match model")
    # The take uses morph_track. A minimal producer can also supply a weights matrix.
    key = "morph_track" if "morph_track" in data else "weights"
    track = array(data, key, (frames, len(order)))
    return track[:, [order.index(name) for name in names]]


def _json_track(path, names, frames):
    data = read(path)
    if not isinstance(data, dict) or data.get("schema_version") != "aether-morph-weights/0.1":
        raise ValueError("expected aether-morph-weights/0.1")
    if not isinstance(data["frames"], list):
        raise ValueError("expected morph frames")
    weights = np.zeros((frames, len(names)))
    indices = {name: i for i, name in enumerate(names)}
    seen = set()
    for row in data["frames"]:
        keys(row, ("T", "weights"), "morph frame")
        t = row["T"]
        if type(t) is not int or not 1 <= t <= frames or t in seen:
            raise ValueError("invalid morph T")
        seen.add(t)
        keys(row["weights"], indices, "morph")
        for name, value in row["weights"].items():
            weights[t - 1, indices[name]] = number(value, name)
    return weights


@dataclass(frozen=True)
class Motion:
    poses: np.ndarray
    weights: np.ndarray
    fps: float
    source: str
    cloth: Cloth | None = None

    def at(self, t):
        if not 1 <= t <= len(self.poses):
            raise ValueError(f"poses missing T={t}")
        return self.poses[t - 1], self.weights[t - 1]


def load_poses(path, *, expected_names=None):
    data = load_npz(path)
    if expected_names is not None and "names" in data and not np.array_equal(data["names"], expected_names):
        raise ValueError("pose bone names must match skeleton order")
    return _pose_arrays(data)


def _pose_arrays(data):
    poses = data["matrices"]
    if poses.ndim != 4 or poses.shape[2:] != (4, 4) or not poses.shape[0] or not poses.shape[1]:
        raise ValueError("expected poses.matrices [frames, bones, 4, 4]")
    poses = array(data, "matrices", poses.shape)
    if not np.allclose(poses[:, :, 3, :], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("expected affine pose matrices")
    return poses, _rate(data["fps"])


@dataclass(frozen=True)
class MeshInputs:
    """Share decoded input arrays when both the renderer and surface projection need them."""

    model: dict
    poses: dict
    cloth: dict | None

    @classmethod
    def load(cls, design):
        data, files = design.data, design.files
        take = data["take"]
        return cls(
            load_npz(files[f"{take}/model.npz"]),
            load_npz(files[data.get("poses", f"{take}/poses.npz")]),
            load_npz(files[data["cloth"]]) if "cloth" in data else None,
        )


def motion(design, static, *, shared=None):
    take = design.data["take"]
    if shared is None:
        poses, fps = load_poses(design.files[design.data.get("poses", f"{take}/poses.npz")])
    else:
        poses, fps = _pose_arrays(shared.poses)
    validate_static(static, poses.shape[1])
    names = static["move_names"]
    if (acting := f"{take}/acting.npz") in design.files:
        weights = _acting(design.files[acting], names, len(poses), fps)
        source = "acting.npz"
    elif "morph_weights" in design.data:
        weights = _json_track(design.files[design.data["morph_weights"]], names, len(poses))
        source = "morph_weights"
    else:
        weights = np.zeros((len(poses), len(names)))
        source = "zero"
    if shared is None:
        cloth = Cloth.bind(design, static, len(poses))
    elif shared.cloth is not None:
        cloth = Cloth.from_arrays(shared.model, static, shared.cloth, len(poses))
    else:
        cloth = None
    return Motion(poses, weights, fps, source, cloth)


@dataclass(frozen=True)
class Surface:
    mu: np.ndarray
    d_u: np.ndarray
    d_v: np.ndarray
    normal: np.ndarray
    cov: np.ndarray
    collapsed: int = 0


def _morph(data, weights):
    rest = data["mu"].astype(float, copy=True)
    for i in np.flatnonzero(weights):
        start, end = data["move_index"][i : i + 2]
        rest[data["move_vertex"][start:end]] += weights[i] * data["move_offset"][start:end]
    return rest


def _skin(data, transforms, rest, *, differentials):
    mu = np.empty_like(rest, dtype=float)
    if differentials:
        d_u, d_v = np.empty_like(mu), np.empty_like(mu)
    attributes = ("weights", "aU", "aV") if differentials else ("weights",)
    # Bound the temporary (samples, influences, 3, 4) gather, without truncating blended joints.
    for start in range(0, len(rest), 8192):
        s = slice(start, start + 8192)
        # Discard only trailing padding. A zero weight can still have a non-zero one-ring derivative.
        lanes = data["weights"].shape[1]
        while lanes > 1 and not any(data[key][s, lanes - 1].any() for key in attributes):
            lanes -= 1
        matrices = transforms[data["joints"][s, :lanes], :3, :]
        q = np.einsum("nsij,nj->nsi", matrices[:, :, :, :3], rest[s]) + matrices[:, :, :, 3]
        shares = data["weights"][s, :lanes] / LEVELS
        mu[s] = np.einsum("ns,nsi->ni", shares, q)
        if not differentials:
            continue
        linear = np.einsum("ns,nsij->nij", shares, matrices[:, :, :, :3])
        tangent = data["tangent"][s]
        bitangent = np.cross(data["normals"][s], tangent)
        delta = q - mu[s, None, :]
        for out, axis, name in ((d_u, tangent, "aU"), (d_v, bitangent, "aV")):
            out[s] = np.einsum("nij,nj->ni", linear, axis) + np.einsum("ns,nsi->ni", data[name][s, :lanes], delta)
    if not differentials:
        return mu
    extra = data["gradient_extra"]
    if len(extra):
        owner = np.repeat(np.arange(len(rest)), data["gradient_range"][:, 1].astype(int))
        matrices = transforms[extra[:, 0].astype(int)]
        delta = np.einsum("nij,nj->ni", matrices[:, :3, :3], rest[owner]) + matrices[:, :3, 3] - mu[owner]
        np.add.at(d_u, owner, extra[:, 1, None] * delta)
        np.add.at(d_v, owner, extra[:, 2, None] * delta)
    return mu, d_u, d_v


def positions_only(data, transforms, weights=None, *, cloth=None):
    """Skin neighbouring shutter samples without computing tangent frames or covariances."""
    if "relief_axes" in data:
        from .closeup25d import place

        return place(data, transforms, weights, centers_only=True)
    rest = data["mu"] if weights is None else _morph(data, weights)
    mu = _skin(data, transforms, rest, differentials=False)
    if cloth is not None:
        cloth[0].apply(cloth[1], mu)
    if not np.isfinite(mu).all():
        raise ValueError("non-finite deformation")
    return mu


def _shutter_motion(previous, following, camera, prev_cam, next_cam, depth, scale):
    # Project each sample with its own intrinsics. The difference includes zoom, lens shift
    # and perspective, even when the camera and the subject both move along the optical axis.
    start = previous[:, :2] / previous[:, 2:] * prev_cam.focal
    end = following[:, :2] / following[:, 2:] * next_cam.focal
    pixels = (end - start + (next_cam.principal - prev_cam.principal)) * scale
    # Lift the image displacement to the current constant-depth plane. Its projection
    # is exactly the same displacement, with no spurious change of sorting depth.
    metres = (pixels * (depth / camera.focal)[:, None]) @ camera.basis[:, :2].T
    return pixels, metres


def apply_motion_blur(
    cloud, prev_mu, next_mu, camera, prev_cam, next_cam, shutter_angle_deg, step_frames, *, lens=None
):
    """Integrate a uniform line segment in the current view while conserving its projected mass."""
    if not shutter_angle_deg or not step_frames:
        return cloud
    scale = shutter_angle_deg / 360.0 / step_frames
    lens = lens or {}
    cov = cloud.cov.astype(float, copy=True)
    opacity = cloud.opacity.astype(float, copy=True)
    for start in range(0, len(cov), 16384):
        s = slice(start, start + 16384)
        before = (prev_mu[s] - prev_cam.position) @ prev_cam.basis
        after = (next_mu[s] - next_cam.position) @ next_cam.basis
        local = (cloud.mu[s] - camera.position) @ camera.basis
        # A segment passing through the eye has no finite screen-space displacement.
        # Keep the original point for clipping and avoid extrapolating across that pole.
        valid = (before[:, 2] > 0) & (after[:, 2] > 0) & (local[:, 2] > 0)
        # A long streak is not physical support. Keep off-axis walls clipped at the eye.
        clip_at_eye(valid, local, cloud.cov[s], camera, lens)
        if not valid.any():
            continue
        if not valid.all():
            before, after, local = before[valid], after[valid], local[valid]
            s = start + np.flatnonzero(valid)
        pixels, delta = _shutter_motion(before, after, camera, prev_cam, next_cam, local[:, 2], scale)
        opacity[s] *= shutter_gain(local, cloud.cov[s], pixels, camera, lens)
        cov[s] += (delta[:, :, None] * delta[:, None, :]) / 12
    if not np.isfinite(cov).all() or not np.isfinite(opacity).all():
        raise ValueError("non-finite shutter footprint")
    return replace(cloud, cov=cov, opacity=opacity)


def _lbs_normals(data, transforms, mask):
    """Rotate rest normals without translations or weight gradients, only at collapsed samples."""
    rest = data["normals"][mask]
    joints = data["joints"][mask]
    shares = data["weights"][mask] / LEVELS
    rotated = np.zeros_like(rest, dtype=float)
    for ids, weight in zip(joints.T, shares.T, strict=True):
        rotated += weight[:, None] * np.einsum("nij,nj->ni", transforms[ids, :3, :3], rest)
    # Opposing rotations can cancel. A singular transform can erase even the dominant normal.
    lost = np.linalg.norm(rotated, axis=1) < 1e-15
    if lost.any():
        dominant = joints[lost, np.argmax(shares[lost], axis=1)]
        rotated[lost] = np.einsum("nij,nj->ni", transforms[dominant, :3, :3], rest[lost])
        lost = np.linalg.norm(rotated, axis=1) < 1e-15
        rotated[lost] = rest[lost]
    return unit(rotated)


def deform(data, transforms, weights=None, *, backend="numpy", cloth=None):
    if "relief_axes" in data:
        from .closeup25d import place

        return place(data, transforms, weights)
    rest = data["mu"] if weights is None else _morph(data, weights)
    if backend == "numba":
        from .fast import differentials

        mu, d_u, d_v = differentials(data, transforms, rest)
    else:
        mu, d_u, d_v = _skin(data, transforms, rest, differentials=True)
    if cloth is not None:
        cloth[0].apply(cloth[1], mu, d_u, d_v)
    cross = np.cross(d_u, d_v)
    collapsed = np.linalg.norm(cross, axis=1) < 1e-15
    normal = unit(cross)
    # Keep the stretch and shear in the two derivatives. Only the thickness axis is normalised.
    axes = np.stack((data["du"][:, None] * d_u, data["dv"][:, None] * d_v, data["eps_n"] * normal), axis=2)
    cov = axes @ axes.transpose(0, 2, 1)
    if collapsed.any():
        normal[collapsed] = _lbs_normals(data, transforms, collapsed)
        cov[collapsed] = np.eye(3) * data["eps_n"] ** 2
    if not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError("non-finite deformation")
    return Surface(mu, d_u, d_v, normal, cov, int(np.count_nonzero(collapsed)))


def _roll_off(color, knee):
    """Compress only lit character highlights. Scaling all channels together preserves their ratios."""
    peak = color.max(axis=1)
    high = peak > knee
    excess = peak[high] - knee
    shoulder = 1 - knee
    mapped = knee + shoulder * (excess / (excess + shoulder))
    color[high] *= (mapped / peak[high])[:, None]


def _trace_edges(data, color, base, gain, facing, look):
    """Mix the material ink only on the grazing, unfeathered part of the surface."""
    threshold = look.get("ink_threshold", 0.32) * np.sqrt(np.clip(data["line_width"], 0, 1))
    ids = np.flatnonzero((threshold > facing) & (data["feather"] == 0))
    t = 1 - facing[ids] / threshold[ids]
    weight = (look["ink_strength"] * t * t * (3 - 2 * t))[:, None]
    ink = base[ids] * 0.32
    if "part_ink" in data:
        traced = data["part_ink"][data["part"][ids]]
        ink = np.where(traced[:, :1] >= 0, traced, ink)
    color[ids] = color[ids] * (1 - weight) + (ink * gain[ids]) * weight


def illuminate(data, surface, camera, light, settings=None, *, look=None):
    """Tint with the SH probe, and add light travelling from behind the dancer towards the lens."""
    if "relief_axes" in data and not data["relight"].item():
        return Gaussians(surface.mu, surface.cov, data["rgb"], data["opacity"])
    view = unit(camera.position - surface.mu)
    source = np.array(light["backlight_direction"])
    back = np.array(light["backlight_rgb"])
    facing = np.clip(np.abs(np.einsum("ni,ni->n", surface.normal, view)), 0, 1)
    tint = light["light_tint"]
    shade = np.clip(0.35 + 0.65 * facing, 0, 1)
    gain = np.array(tint["shadow"]) + shade[:, None] * (np.array(tint["light"]) - tint["shadow"])
    rim = (1 - facing) ** 2 * np.clip(0.55 + 0.45 * (surface.normal @ source), 0, 1)
    forward = np.clip(-(view @ source), 0, 1) ** 6 * (data["feather"] > 0)
    settings = settings or {}
    scatter = (0.6 * settings.get("rim_gain", 1)) * rim + (0.45 * settings.get("forward_gain", 1)) * forward
    base = base_rgb(data, surface.normal, camera)
    look = look or {}
    rolloff = look.get("highlight_rolloff", 0)
    if rolloff:
        luma = base @ np.array([0.2126, 0.7152, 0.0722])
        scatter *= 1 - rolloff * 0.7 * np.clip((luma - 0.5) / 0.5, 0, 1)
    color = base * gain + scatter[:, None] * back
    if look.get("ink_strength", 0) and "line_width" in data:
        _trace_edges(data, color, base, gain, facing, look)
    if rolloff:
        span = 0.22 * rolloff
        knee = 1 - span
        above = color > knee
        color[above] = knee - span * np.expm1(-(color[above] - knee) / span)
    if "highlight_knee" in settings:
        _roll_off(color, settings["highlight_knee"])
    return Gaussians(surface.mu, surface.cov, color, data["opacity"])
