"""CPU EWA splatting. Model3d cameras are camera-to-world, looking along local -Z."""

from dataclasses import dataclass, replace

import numpy as np

from .contract import number, read, shot_id, vector
from .exposure import QuadraticExposure, expose

TILE = 8
SUPPORT = 4.0  # Mahalanobis radii
BATCH = 256
MAX_PAIRS = 262144
PROJECT_BATCH = 16384


@dataclass(frozen=True)
class Camera:
    T: int
    size: tuple[int, int]
    fps: float
    position: np.ndarray
    basis: np.ndarray  # columns right, down, forward
    focal: float
    principal: np.ndarray
    focus: float
    dancer: np.ndarray
    lens_mm: float | None
    source_frame: float | None = None
    sensor_height_mm: float | None = None
    shot_id: int | str | None = None

    @property
    def seconds(self):
        return (self.T - 1) / self.fps


def _camera(row, size, fps, sensor_height):
    if not isinstance(row, dict) or type(row.get("T")) is not int or row["T"] < 1:
        raise ValueError("camera T must be a positive integer")
    matrix = np.array([vector(r, 4, "camera matrix") for r in row["matrix"]])
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("expected a 4x4 camera matrix")
    basis = matrix[:3, :3] * [1, -1, -1]
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5) or np.linalg.det(basis) <= 0:
        raise ValueError("expected orthonormal camera axes")
    return Camera(
        row["T"],
        size,
        fps,
        matrix[:3, 3],
        basis,
        number(row["focal_px"], "focal_px", positive=True),
        np.array(vector(row["principal_px"], 2, "principal_px")),
        number(row["distance_m"], "distance_m", positive=True),
        np.array(vector(row["dancer"], 3, "dancer")),
        number(row["lens_mm"], "lens_mm", positive=True) if "lens_mm" in row else None,
        number(row.get("f", row["T"]), "camera f"),
        sensor_height,
        shot_id(row),
    )


def cameras(path, *, fallback_fps=30):
    record = read(path)
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != "model3d-cameras/0.1"
        or record.get("unit", "m") != "m"
    ):
        raise ValueError("expected model3d-cameras/0.1 in metres")
    size = record["resolution"]
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("resolution must be [width, height]")
    fps = number(record.get("fps", fallback_fps), "camera fps", positive=True)
    if not isinstance(record["frames"], list) or not record["frames"]:
        raise ValueError("missing camera frames")
    sensor = (
        number(record["sensor_height_mm"], "sensor_height_mm", positive=True)
        if "sensor_height_mm" in record
        else None
    )
    rows = [_camera(row, tuple(size), fps, sensor) for row in record["frames"]]
    if len({c.T for c in rows}) != len(rows):
        raise ValueError("duplicate camera T")
    return sorted(rows, key=lambda c: c.T)


@dataclass(frozen=True)
class MoteGuard:
    """A soft screen-space mask for a range of foreground light particles."""

    start: int
    stop: int
    center: np.ndarray
    depth: float
    radius_px: float
    fade_px: float
    fade_m: float
    strength: float

    def mask(self, pixels):
        radius = self.radius_px + self.fade_px
        if np.any(np.abs(pixels[0] - self.center) > radius + TILE):
            return None
        distance = np.linalg.norm(pixels - self.center, axis=1)
        t = np.clip((radius - distance) / self.fade_px, 0, 1)
        return self.strength * t * t * (3 - 2 * t)


@dataclass(frozen=True)
class Gaussians:
    mu: np.ndarray
    cov: np.ndarray
    rgb: np.ndarray
    opacity: np.ndarray
    guards: tuple[MoteGuard, ...] = ()
    exposures: tuple[QuadraticExposure, ...] = ()

    @classmethod
    def join(cls, *groups):
        offset, guards, exposures = 0, [], []
        for group in groups:
            for guard in group.guards:
                guards.append(replace(guard, start=offset + guard.start, stop=offset + guard.stop))
            exposures.extend(replace(e, start=offset + e.start) for e in group.exposures)
            offset += len(group.mu)
        arrays = [np.concatenate([getattr(g, key) for g in groups]) for key in ("mu", "cov", "rgb", "opacity")]
        return cls(*arrays, guards=tuple(guards), exposures=tuple(exposures))


def _aperture(camera, lens):
    if camera.lens_mm is not None:
        focal_mm = camera.lens_mm
    elif camera.sensor_height_mm is not None and "sensor_width_mm" not in lens:
        focal_mm = camera.focal * camera.sensor_height_mm / camera.size[1]
    else:
        focal_mm = camera.focal * lens.get("sensor_width_mm", 36) / camera.size[0]
    return focal_mm * 0.001 / lens["aperture_f"]


def coc(camera, z, lens):
    """Half the circle of confusion diameter in pixels. A recorded physical focal length takes priority."""
    if "aperture_f" not in lens:
        return np.zeros_like(z)
    diameter = _aperture(camera, lens)
    return 0.5 * camera.focal * diameter * np.abs(z - camera.focus) / (z * camera.focus)


def _tile_limit(camera):
    return ((np.asarray(camera.size) + TILE - 1) // TILE) * TILE


def clip_at_eye(valid, local, covariance, camera, lens):
    """Reject off-axis splats whose 4σ bounding sphere reaches Z=0, before division.

    For regular splats the projected EWA can legitimately extend past a 3D sphere.
    Keep its original padded-tile test. At the eye plane the Jacobian extrapolates
    through a pole. Bound those splats in metres instead, including defocus.
    """
    z = local[:, 2]
    # Trace bounds the largest eigenvalue. Avoid eigensolves in the normal case.
    bound = np.sqrt(np.maximum(0, np.trace(covariance, axis1=1, axis2=2)))
    near = np.flatnonzero(valid & (z <= SUPPORT * bound))
    if not len(near):
        return

    xy, depth = local[near, :2], z[near, None]
    sigma = np.sqrt(np.maximum(0, np.linalg.eigvalsh(covariance[near])[:, -1, None]))
    crosses = depth <= SUPPORT * sigma
    # Meter equivalent of the pixel box filter and the thin lens. No 1/z here.
    blur = np.sqrt(0.3) * depth / camera.focal
    if "aperture_f" in lens:
        blur = np.hypot(blur, 0.5 * _aperture(camera, lens) * (depth - camera.focus) / camera.focus)
    for sign, edge in ((-1, camera.principal), (1, _tile_limit(camera) - camera.principal)):
        slope = edge / camera.focal
        distance = sign * xy - slope * depth
        extent = SUPPORT * np.hypot(sigma * np.hypot(1, slope), blur)
        valid[near] &= ~np.any(crosses & (distance > extent), axis=1)


def _project_geometry(local, cov, camera):
    z = local[:, 2]
    xy = local[:, :2] / z[:, None]
    uv = xy * camera.focal + camera.principal
    jac = np.empty((len(z), 2, 3))
    jac[:, :, :2] = np.eye(2)
    jac[:, :, 2] = -xy
    jac *= (camera.focal / z)[:, None, None]
    # All rays share the same basis. Rotate their rows with a single matrix multiplication.
    world_jac = (jac.reshape(-1, 3) @ camera.basis.T).reshape(-1, 2, 3)
    cov = world_jac @ cov @ world_jac.transpose(0, 2, 1)
    return uv, cov, world_jac


def shutter_gain(local, cov, pixels, camera, lens):
    """Area ratio for a rank-one covariance update, before normal lens processing."""
    _, projected, _ = _project_geometry(local, cov, camera)
    # With an aperture, _footprint already pays for the pixel filter and CoC.
    # Without one the original footprint includes the uncompensated pixel filter.
    pad = 0.0 if "aperture_f" in lens else 0.3
    xx, yy = projected[:, 0, 0] + pad, projected[:, 1, 1] + pad
    xy = projected[:, 0, 1]
    dx, dy = pixels.T
    det = np.maximum(0, xx * yy - xy**2)
    extra = np.maximum(0, (yy * dx**2 + xx * dy**2 - 2 * xy * dx * dy) / 12)
    return np.sqrt(np.divide(det, det + extra, out=np.ones_like(det), where=extra > 0))


def _footprint(local, cov, opacity, camera, lens, original=None):
    z = local[:, 2]
    uv, cov, jac = _project_geometry(local, cov, camera)
    xx, yy = cov[:, 0, 0], cov[:, 1, 1]
    # Account for the area increase only once. Without a lens the reference
    # renderer already includes the pixel filter in the original area.
    base = cov if original is None else jac @ original @ jac.transpose(0, 2, 1)
    if "aperture_f" in lens:
        det = base[:, 0, 0] * base[:, 1, 1] - base[:, 0, 1] ** 2
    elif original is not None:
        det = (base[:, 0, 0] + 0.3) * (base[:, 1, 1] + 0.3) - base[:, 0, 1] ** 2
    else:
        det = None
    blur = coc(camera, z, lens) ** 2 + 0.3
    xx += blur
    yy += blur
    if det is not None:
        blurred_det = xx * yy - cov[:, 0, 1] ** 2
        opacity = opacity * np.sqrt(np.maximum(0.0, det) / blurred_det)
    if "near_fade_m" in lens:
        t = np.clip((z - lens["near_clip_m"]) / lens["near_fade_m"], 0, 1)
        opacity = opacity * (t * t * (3 - 2 * t))
    if not all(np.isfinite(a).all() for a in (uv, cov, opacity)):
        raise ValueError("non-finite projection")
    return uv, cov, opacity


def project(cloud, camera, lens, *, return_order=False, stats=None):
    """Clip per view before dividing by Z. Sort only visible footprints, preserving input order at ties."""
    n = len(cloud.mu)
    near = lens.get("near_clip_m", 0)
    limit = _tile_limit(camera)
    centers = np.empty((n, 2))
    depths = np.empty(n)
    covariance = np.empty((n, 2, 2))
    alpha = np.empty(n)
    visible = np.zeros(n, bool)
    in_front = near_clipped = 0
    if not np.isfinite(cloud.rgb).all():
        raise ValueError("non-finite projection")
    # Bound Jacobian scratch space and read consecutive covariance matrices before the depth sort.
    for start in range(0, n, PROJECT_BATCH):
        section = slice(start, start + PROJECT_BATCH)
        base = cloud.cov[section]
        mu, effective = expose(start, cloud.mu[section], base, cloud.exposures)
        moved = effective is not base
        local = (mu - camera.position) @ camera.basis
        valid = (local[:, 2] > 0) & (local[:, 2] >= near) & (cloud.opacity[section] > 0)
        if stats is not None:
            count = int(np.count_nonzero((local[:, 2] > 0) & (cloud.opacity[section] > 0)))
            in_front += count
            near_clipped += count - int(np.count_nonzero(valid))
        clip_at_eye(valid, local, effective, camera, lens)
        if not valid.any():
            continue
        if not valid.all():
            section = start + np.flatnonzero(valid)
            local = local[valid]
            effective = effective[valid]
        uv, cov, opacity = _footprint(
            local, effective, cloud.opacity[section], camera, lens, cloud.cov[section] if moved else None
        )
        # Include the full ellipse, CoC and pixel filter. Retain padded edge tiles for identical batches.
        extent = SUPPORT * np.sqrt(cov.diagonal(axis1=1, axis2=2))
        visible[section] = ((uv + extent > 0) & (uv - extent < limit)).all(axis=1)
        centers[section], depths[section] = uv, local[:, 2]
        covariance[section], alpha[section] = cov, opacity
    ids = np.flatnonzero(visible)
    if stats is not None:
        stats.update(
            total=n,
            near_clipped=near_clipped,
            frustum_culled=in_front - near_clipped - len(ids),
            visible=len(ids),
            behind_or_transparent=n - in_front,
        )
    order = ids[np.argsort(depths[ids], kind="stable")]
    projected = centers[order], depths[order], covariance[order], cloud.rgb[order], alpha[order]
    return (*projected, order) if return_order else projected


def project_with_stats(cloud, camera, lens):
    """Expose exactly the same visibility decisions as the full rasterizer."""
    stats = {}
    return (*project(cloud, camera, lens, stats=stats), stats)


def _tile_batch(samples, x0, y0, width, counts, nx):
    """Expand a bounded set of boxes in stable depth order, then group by tile."""
    ids = np.repeat(np.arange(len(counts)), counts)
    index = np.arange(len(ids)) - (np.cumsum(counts) - counts)[ids]
    rows, columns = np.divmod(index, width[ids])
    tile = (rows + y0[ids]) * nx + columns + x0[ids]
    order = np.argsort(tile, kind="stable")
    tile, ids = tile[order], samples[ids[order]]
    boundaries = np.r_[0, np.flatnonzero(np.diff(tile)) + 1, len(tile)]
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        y, x = divmod(int(tile[a]), int(nx))
        yield x * TILE, y * TILE, ids[a:b]


def _subset(ids, mask):
    # Avoid retaining a copy per level for very large splats that span the entire image.
    return ids if mask.all() else ids[mask]


def _tiles(uv, cov, size):
    """Split only the parent's candidates. A splat straddling the cut belongs to both children."""
    extent = SUPPORT * np.sqrt(cov.diagonal(axis1=1, axis2=2))
    nx, ny = (np.asarray(size) + TILE - 1) // TILE
    x0, y0 = np.clip(np.floor((uv - extent) / TILE), 0, (nx, ny)).astype(np.int64).T
    x1, y1 = np.clip(np.ceil((uv + extent) / TILE), 0, (nx, ny)).astype(np.int64).T
    bands = [(0, nx, 0, ny, np.flatnonzero((x1 > x0) & (y1 > y0)))]
    while bands:
        left, right, top, bottom, ids = bands.pop()
        if not len(ids):
            continue
        if bottom - top == right - left == 1:
            yield int(left) * TILE, int(top) * TILE, ids
            continue
        if len(ids) <= MAX_PAIRS:
            x, y = np.maximum(x0[ids], left), np.maximum(y0[ids], top)
            widths = np.minimum(x1[ids], right) - x
            counts = widths * (np.minimum(y1[ids], bottom) - y)
            if counts.sum() <= MAX_PAIRS:
                yield from _tile_batch(ids, x, y, widths, counts, nx)
                continue
        if bottom - top > 1:
            mid = (top + bottom) // 2
            bands.append((left, right, mid, bottom, _subset(ids, y1[ids] > mid)))
            bands.append((left, right, top, mid, _subset(ids, y0[ids] < mid)))
        else:
            mid = (left + right) // 2
            bands.append((mid, right, top, bottom, _subset(ids, x1[ids] > mid)))
            bands.append((left, mid, top, bottom, _subset(ids, x0[ids] < mid)))


def _alpha(xy, uv, inverse, opacity):
    dx = xy[None, :, 0] - uv[:, None, 0]
    dy = xy[None, :, 1] - uv[:, None, 1]
    a, b, c = inverse.T
    # Reuse the distance buffer for alpha, retaining the same evaluation order.
    q = a[:, None] * dx
    q += b[:, None] * dy
    q *= dx
    dy *= dy
    dy *= c[:, None]
    q += dy
    outside = q > SUPPORT**2
    q *= -0.5
    np.exp(q, out=q)
    q *= opacity[:, None]
    q[outside] = 0
    return q


def _unresolved(color, depth, transmission, peak, remaining):
    """Keep pixels whose Z16 hit or rounded RGB8 can still change. Never truncate at a fixed opacity."""
    # T_i * alpha_i = T_i - T_(i+1), so even with the background, the sum of all
    # remaining weights is T. Double the HDR bound and allow rounding slack per term.
    bound = 2 * np.minimum(1, transmission * peak) + 8 * (remaining + 1) * np.finfo(float).eps
    low = np.rint(np.minimum(color, 1) * 255)
    high = np.rint(np.minimum(color + bound[:, None], 1) * 255)
    return np.flatnonzero((depth == 0) | (low != high).any(axis=1))


def _protect(alpha, batch, order, z, active, masks):
    source = order[batch]
    for guard, mask in masks:
        rows = (source >= guard.start) & (source < guard.stop) & (z[batch] < guard.depth)
        if rows.any():
            # Attenuate coverage before computing transmittance, including the
            # defocused wings of off-axis motes. Leave every other layer intact.
            t = np.minimum(1, (guard.depth - z[batch[rows]]) / guard.fade_m)
            alpha[rows] *= 1 - (t * t * (3 - 2 * t))[:, None] * mask[active]


def _composite(ids, xy, uv, inverse, opacity, rgb, z, tau, peak=None, order=None, masks=(), eye=None):
    """Front-to-back transmittance, including threshold crossings at a batch boundary."""
    color = np.zeros((len(xy), 3))
    depth = np.zeros(len(xy))
    transmission = np.ones(len(xy))
    active = slice(None)
    for start in range(0, len(ids), BATCH):
        batch = ids[start : start + BATCH]
        alpha = _alpha(xy[active], uv[batch], inverse[batch], opacity[batch])
        if masks:
            _protect(alpha, batch, order, z, active, masks)
        if eye is not None:
            eye[0].protect(eye[1], alpha, batch, z, active)
            eye[0].audit(eye[1], alpha, batch, z, active)
        trans = np.empty((len(batch) + 1, alpha.shape[1]))
        trans[0] = transmission[active]
        np.subtract(1, alpha, out=trans[1:])
        np.cumprod(trans, axis=0, out=trans)
        alpha *= trans[:-1]
        # Contiguous channel rows allow vectorisation over pixels. Keep the original
        # scalar reduction order for a single pixel, including a partial edge tile.
        if alpha.shape[1] == 1:
            color[active] += np.einsum("ij,ik->jk", alpha, rgb[batch])
        else:
            color[active] += np.einsum("ij,ki->jk", alpha, rgb[batch].T.copy())
        hits = depth[active]
        crossed = (hits == 0) & (trans[-1] <= 1 - tau)
        if crossed.any():
            first = np.argmax(trans[1:, crossed] <= 1 - tau, axis=0)
            hits[crossed] = z[batch[first]]
            depth[active] = hits
        transmission[active] = trans[-1]
        if not trans[-1].any():
            break
        remaining = len(ids) - start - BATCH
        if peak is not None and remaining > 0 and trans[-1].min() < 1 / 255:
            active = _unresolved(color, depth, transmission, peak, remaining)
            if not len(active):
                break
    return color, depth, transmission


def rasterize(
    cloud,
    camera,
    *,
    depth_range_m=(0.1, 100),
    tau_occ=0.5,
    lens=None,
    background_rgb=(0, 0, 0),
    transparent=False,
    backend="numpy",
    stats=None,
    iris=None,
    projection=None,
    iris_ready=False,
):
    """RGB8 and near-white Z16. Uncovered pixels have the far code (zero)."""
    width, height = camera.size
    near, far = depth_range_m
    if projection is None:
        projection = project(cloud, camera, lens or {}, return_order=True, stats=stats)
    uv, z, cov, rgb, alpha, order = projection
    xx, xy, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    inverse = np.column_stack((yy, -2 * xy, xx)) / (xx * yy - xy**2)[:, None]
    if iris is not None and not iris_ready:
        iris.project(camera.size, order, uv, cov, inverse, alpha, z)
    if not cloud.guards:
        order = None
    background = np.asarray(background_rgb)
    if background.shape not in ((3,), (height, width, 3)):
        raise ValueError("expected one RGB colour or a camera-sized plate")
    frame = np.zeros((height, width, 4 if transparent else 3), dtype=np.uint8)
    # The byte bound applies only to nonnegative, opaque output. Straight RGBA needs full coverage.
    peak = None
    if not transparent:
        frame[:] = np.rint(np.asarray(background_rgb) * 255)
        if np.min(rgb, initial=0) >= 0 and np.max(alpha, initial=0) <= 1:
            peak = np.max(rgb, initial=1)
    depth = np.zeros((height, width), dtype=np.uint16)
    tile = np.indices((TILE, TILE)).transpose(1, 2, 0)[:, :, ::-1] + 0.5
    tiles = _tiles(uv, cov, camera.size)
    if backend == "numba" and rgb.dtype == np.float64 and 0 < 1 - tau_occ < 1 and np.max(alpha, initial=0) <= 1:
        from .fast import draw

        tiles = draw(
            uv,
            cov,
            inverse,
            alpha,
            rgb,
            z,
            order,
            cloud.guards,
            background_rgb,
            tau_occ,
            near,
            far,
            frame,
            depth,
            defer=None if iris is None else iris.defer,
        )
    for x, y, ids in tiles:
        h, w = min(TILE, height - y), min(TILE, width - x)
        pixels = tile[:h, :w].reshape(-1, 2) + [x, y]
        masks = [(g, m) for g in cloud.guards if (m := g.mask(pixels)) is not None]
        eye = (iris, iris.tiles[x, y]) if iris is not None and (x, y) in iris.tiles else None
        color, hit, trans = _composite(ids, pixels, uv, inverse, alpha, rgb, z, tau_occ, peak, order, masks, eye)
        if transparent:
            coverage = 1 - trans
            straight = np.divide(color, coverage[:, None], out=np.zeros_like(color), where=coverage[:, None] > 0)
            color = np.column_stack((straight, coverage))
        else:
            plate = background if background.ndim == 1 else background[y : y + h, x : x + w].reshape(-1, 3)
            color += trans[:, None] * plate
        normalized = np.where(hit > 0, np.clip((far - hit) / (far - near), 0, 1), 0)
        # Preserve values above display white through CoC attenuation and all depth layers.
        frame[y : y + h, x : x + w] = np.rint(np.clip(color, 0, 1) * 255).reshape(h, w, frame.shape[2])
        depth[y : y + h, x : x + w] = np.rint(normalized * 65535).reshape(h, w)
    return frame, depth


def options(data):
    return {key: data[key] for key in ("depth_range_m", "tau_occ", "lens", "background_rgb") if key in data}
