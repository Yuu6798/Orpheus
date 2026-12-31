"""Thin adapter from SAM 3D Body (MHR70 keypoints.npz) to Terpsichore solve inputs."""

from fractions import Fraction
from pathlib import Path

import numpy as np

from .camera import Camera
from .jobs import JOB, check_digest, new_output, read, version, write
from .motion import MAX_FRAMES, arrays, fingerprint, number, rate, require, sha256, state_hash
from .observe import RESULT
from .priors import contact_groups
from .skeleton import FITTED_ANKLE, Body

MAX_SOLVE_FRAMES = 6000

# MHR70 indices: 0 nose, 1-2 L/R eye, 3-4 L/R ear, 5-6 L/R shoulder, 7-8 L/R elbow,
# 9-10 L/R hip, 11-12 L/R knee, 13-14 L/R ankle, 15-17 L foot, 18-20 R foot,
# 21-41 R hand (41 R wrist), 42-62 L hand (62 L wrist).
COCO_FROM_MHR70 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14)
FEET_FROM_MHR70 = (15, 16, 17, 18, 19, 20)
LEFT_HAND_FROM_MHR70 = (62, 45, 44, 43, 42, 49, 48, 47, 46, 53, 52, 51, 50, 57, 56, 55, 54, 61, 60, 59, 58)
RIGHT_HAND_FROM_MHR70 = (41, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29, 36, 35, 34, 33, 40, 39, 38, 37)
FOOT_L = (13, 15, 16, 17)
FOOT_R = (14, 18, 19, 20)


def _fps_from_npz(data, override=None):
    if override is not None:
        raw = Fraction(override) if isinstance(override, str) else Fraction(*override)
        return rate([raw.numerator, raw.denominator])
    if "fps" not in data:
        if "t" in data:
            times = np.asarray(data["t"], dtype=float).reshape(-1)
            if len(times) >= 2 and np.isfinite(times).all():
                dt = float(np.median(np.diff(times)))
                if dt > 0:
                    rational = Fraction(1.0 / dt).limit_denominator(100000)
                    return rate([rational.numerator, rational.denominator])
        raise ValueError("keypoints.npz is missing fps (and has no valid t timestamps)")
    value = np.asarray(data["fps"])
    if value.shape == (2,) and value.dtype.kind in "iu":
        return rate([int(value[0]), int(value[1])])
    if value.size != 1:
        raise ValueError("fps must be a scalar or [numerator, denominator]")
    scalar = float(value.reshape(-1)[0])
    if not np.isfinite(scalar) or scalar <= 0:
        raise ValueError("fps must be a positive finite number")
    rational = Fraction(scalar).limit_denominator(100000)
    return rate([rational.numerator, rational.denominator])


def _infer_dimension(center):
    for candidate in (int(round(2.0 * center)), int(round(2.0 * center + 1.0))):
        if 8 <= candidate <= 4096 and candidate % 4 == 0 and abs(candidate - (2.0 * center + 0.5)) <= 1.5:
            return candidate
    raise ValueError("cannot infer a multiple-of-four image size from cam_int_fixed; pass --pixels W H")


def _parse_intrinsics(data, valid, pixels=None):
    if "cam_int_fixed" in data:
        matrix = np.asarray(data["cam_int_fixed"], dtype=float)
        if matrix.shape == (1, 3, 3):
            matrix = matrix[0]
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("cam_int_fixed must be a finite 3x3 matrix")
        fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
        cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
        if fx <= 0 or fy <= 0 or abs(fx - fy) / max(fx, fy) > 1e-2:
            raise ValueError("cam_int_fixed must have positive square pixels")
        if abs(matrix[0, 1]) > 1e-3 or not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-4):
            raise ValueError("cam_int_fixed is not a pinhole intrinsic matrix")
        focal = 0.5 * (fx + fy)
        if pixels is None:
            size = (_infer_dimension(cx), _infer_dimension(cy))
        else:
            size = tuple(pixels)
        return focal, cx, cy, size, matrix
    if "focal_length" in data:
        if pixels is None:
            raise ValueError("pixels must be specified when cam_int_fixed is absent")
        focals = np.asarray(data["focal_length"], dtype=float).reshape(-1)
        if len(focals) != len(valid) or not np.isfinite(focals[valid]).all():
            raise ValueError("invalid focal_length array")
        focal = float(np.median(focals[valid]))
        if focal <= 0:
            raise ValueError("focal_length must be positive")
        size = tuple(pixels)
        return focal, (size[0] - 1) * 0.5, (size[1] - 1) * 0.5, size, None
    raise ValueError("keypoints.npz requires cam_int_fixed or focal_length")


def _validate_pixels(pixels):
    if (
        not isinstance(pixels, (list, tuple))
        or len(pixels) != 2
        or not all(type(v) is int and 8 <= v <= 4096 and v % 4 == 0 for v in pixels)
    ):
        raise ValueError("analysis width and height must be multiples of four between 8 and 4096")
    return [int(pixels[0]), int(pixels[1])]


def _validate_source(source, n, matrix, fps=None):
    if not isinstance(source, dict) or not isinstance(source.get("video"), str):
        raise ValueError("source.json must contain a video SHA-256")
    video = check_digest(source["video"])
    if "frames" in source and source["frames"] != n:
        raise ValueError(f"source.json frames ({source['frames']}) differ from keypoints ({n})")
    if matrix is not None and "matrix" in source:
        declared = np.asarray(source["matrix"], dtype=float).reshape(3, 3)
        if not np.allclose(matrix, declared, rtol=1e-5, atol=1e-4):
            raise ValueError("source.json camera matrix disagrees with cam_int_fixed")
    if fps is not None and "fps" in source:
        declared_fps = float(source["fps"])
        if not np.isfinite(declared_fps) or abs(declared_fps - float(fps)) > 1e-2:
            raise ValueError(f"source.json fps ({declared_fps}) differs from keypoints ({float(fps)})")
    return video


def _bridge_invalid(array, valid):
    out = np.asarray(array, dtype=float).copy()
    if valid.all():
        return out
    good = np.flatnonzero(valid)
    bad = np.flatnonzero(~valid)
    flat = out.reshape(len(out), -1)
    for col in range(flat.shape[1]):
        flat[bad, col] = np.interp(bad, good, flat[good, col])
    return out


def _estimate_pitch(points_cam, valid, pitch_deg=None):
    """Estimate camera pitch theta (positive = tilted up, matching Camera tilt = tan(theta))."""
    if pitch_deg is not None:
        return float(np.deg2rad(number(pitch_deg, "pitch_deg", -45, 45))), "explicit"
    y_h = points_cam[valid, :, 2]
    z_h = -points_cam[valid, :, 1]
    feet_y, feet_z = [], []
    for foot in (FOOT_L, FOOT_R):
        idx = np.argmin(z_h[:, foot], axis=1)
        rows = np.arange(len(idx))
        f_idx = np.asarray(foot)[idx]
        feet_y.append(y_h[rows, f_idx])
        feet_z.append(z_h[rows, f_idx])
    fy = np.concatenate(feet_y)
    fz = np.concatenate(feet_z)
    span = float(np.percentile(fy, 90) - np.percentile(fy, 10))
    if span < 0.25 or len(fy) < 6:
        return 0.0, "level_fallback"
    keep = np.ones(len(fy), bool)
    slope = 0.0
    for _ in range(8):
        if keep.sum() < 4:
            break
        design = np.column_stack((fy[keep], np.ones(int(keep.sum()))))
        if np.linalg.matrix_rank(design) < 2:
            break
        fit = np.linalg.lstsq(design, fz[keep], rcond=None)[0]
        slope = float(fit[0])
        residual = fz - (fit[0] * fy + fit[1])
        next_keep = residual < np.percentile(residual, 45)
        if next_keep.sum() < 4:
            break
        keep = next_keep
    theta = float(np.clip(-np.arctan(slope), np.deg2rad(-25.0), np.deg2rad(25.0)))
    return theta, "fitted_floor"


def _level_world(points_cam, valid, theta, focal, cx, cy, size):
    """Convert camera-space MHR70 (X right, Y down, Z forward) to Terpsichore world + Camera."""
    c, s = float(np.cos(theta)), float(np.sin(theta))
    x_c, y_c, z_c = points_cam[..., 0], points_cam[..., 1], points_cam[..., 2]
    u_down = y_c * c - z_c * s
    y_abs = y_c * s + z_c * c
    foot_all = (*FOOT_L, *FOOT_R)
    floor_down = float(np.median(u_down[valid][:, foot_all].max(axis=1)))
    distance = float(np.median(0.5 * (y_abs[valid, 9] + y_abs[valid, 10])))
    if distance <= 0.1:
        raise ValueError("subject is behind or too close to the camera")
    world = np.stack([x_c, y_abs - distance, floor_down - u_down], axis=-1)
    horizon = cy + focal * float(np.tan(theta))
    camera = Camera(focal, floor_down, horizon, cx, distance, (size[0], size[1]))
    return world, camera


def _estimate_body(world, valid):
    """Measure median subject proportions from leveled 3D MHR70 points."""
    p = world[valid]

    def seg(a, b):
        return float(np.median(np.linalg.norm(p[:, a] - p[:, b], axis=-1)))

    hip_radius = float(np.clip(0.5 * seg(9, 10), 0.04, 0.30))
    thigh = float(np.clip(0.5 * (seg(9, 11) + seg(10, 12)), 0.15, 0.75))
    shank = float(np.clip(0.5 * (seg(11, 13) + seg(12, 14)), 0.15, 0.75))
    low_ankle = np.minimum(p[:, 13, 2], p[:, 14, 2])
    ankle_height = float(np.clip(np.median(low_ankle), FITTED_ANKLE[0], FITTED_ANKLE[1]))
    hip_mid = 0.5 * (p[:, 9] + p[:, 10])
    sh_mid = 0.5 * (p[:, 5] + p[:, 6])
    trunk = float(np.clip(np.median(np.linalg.norm(sh_mid - hip_mid, axis=-1)), 0.25, 0.85))
    sh_half = float(np.clip(0.5 * seg(5, 6), 0.08, 0.35))
    sternum = round(sh_half * 0.30, 5)
    collar = round(sh_half - sternum, 5)
    upper_arm = float(np.clip(0.5 * (seg(5, 7) + seg(6, 8)), 0.12, 0.55))
    forearm = float(np.clip(0.5 * (seg(7, 62) + seg(8, 41)), 0.12, 0.55))
    values = {
        "hip_radius": round(hip_radius, 5),
        "thigh": round(thigh, 5),
        "shank": round(shank, 5),
        "ankle_height": round(ankle_height, 5),
        "trunk": round(trunk, 5),
        "sternum": sternum,
        "collar": collar,
        "upper_arm": round(upper_arm, 5),
        "forearm": round(forearm, 5),
    }
    Body(**values)
    return values


def _build_marks(xy70, valid):
    """Map MHR70 2D image coordinates to Terpsichore COCO-17 + COCO-WholeBody-133 marks."""
    n = len(xy70)
    xy = xy70[:, COCO_FROM_MHR70].astype(float).copy()
    # Terpsichore's slot 0 is matched against the eye midpoint in bodyfit.py / camera.py.
    xy[:, 0] = 0.5 * (xy70[:, 1] + xy70[:, 2])
    quality = np.broadcast_to(valid.astype(float)[:, None], (n, 17)).copy()
    full = np.zeros((1, n, 133, 4), dtype=float)
    full[0, :, :17, :2] = xy
    full[0, :, :17, 3] = quality
    score = valid.astype(float)[:, None]
    full[0, :, 17:23, :2] = xy70[:, FEET_FROM_MHR70]
    full[0, :, 17:23, 3] = score
    full[0, :, 91:112, :2] = xy70[:, LEFT_HAND_FROM_MHR70]
    full[0, :, 91:112, 3] = score
    full[0, :, 112:133, :2] = xy70[:, RIGHT_HAND_FROM_MHR70]
    full[0, :, 112:133, 3] = score
    return {"xy": xy, "quality": quality, "full": full}


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(length, 1e-8)


def _blur(x, sigma):
    from .kinematics import blur

    return blur(x, sigma)


def _build_priors(world, body_dict, fps):
    """Derive 3D-informed Terpsichore solve priors directly from leveled MHR70 world points."""
    n = len(world)
    body = Body(**body_dict)
    hip_mid = 0.5 * (world[:, 9] + world[:, 10])
    sh_mid = 0.5 * (world[:, 5] + world[:, 6])
    root_depth = _blur(hip_mid[:, 1], 2.0)

    # Order [R, L] matches terpsichore.priors.pair().
    ankles = np.stack([world[:, 14], world[:, 13]], axis=1)
    foot_depth = _blur(ankles[..., 1], 2.0)
    z0 = body.ankle_height
    speed = np.linalg.norm(np.gradient(ankles[..., :2], axis=0), axis=-1) * float(fps)
    stable = (speed < 0.15) & (np.abs(ankles[..., 2] - z0) < 0.035)
    stamps = contact_groups(stable, max(2, round(float(fps) / 12)))
    anchors = ankles.copy()
    for side in range(2):
        for group in np.unique(stamps[:, side]):
            if group > 0:
                ix = stamps[:, side] == group
                anchors[ix, side] = np.median(anchors[ix, side], axis=0)
    contact = _blur((stamps > 0).astype(float), 1.4)
    height = np.maximum(z0, _blur(ankles[..., 2], 1.4))
    height[stamps > 0] = z0
    height_sigma = np.where(stamps > 0, 0.00055, 0.020)

    # Foot [yaw, pitch] per [R, L] from heel -> toe midpoint.
    foot_angles = np.zeros((n, 2, 2), dtype=float)
    for k, (big, small, heel) in enumerate(((18, 19, 20), (15, 16, 17))):
        vec = 0.5 * (world[:, big] + world[:, small]) - world[:, heel]
        horiz = np.hypot(vec[:, 0], vec[:, 1])
        yaw = np.clip(np.arctan2(vec[:, 0], np.maximum(1e-4, -vec[:, 1])), -1.2, 1.2)
        pitch = np.clip(np.arctan2(-vec[:, 2], np.maximum(1e-4, horiz)), -0.45, 0.65)
        pitch = np.where(stamps[:, k] > 0, 0.0, pitch)
        foot_angles[:, k, 0] = _blur(yaw, 1.5)
        foot_angles[:, k, 1] = _blur(pitch, 1.5)

    # 9 trunk/head angles: [hip_yaw, hip_roll, chest_yaw, lean, pitch, chest_roll, head_yaw, head_roll, head_pitch].
    v_hip = _unit(world[:, 9] - world[:, 10])
    v_sh = _unit(world[:, 5] - world[:, 6])
    axis = _unit(sh_mid - hip_mid)
    v_ear = _unit(world[:, 3] - world[:, 4])
    angles = np.zeros((n, 9), dtype=float)
    angles[:, 0] = np.arctan2(v_hip[:, 1], v_hip[:, 0])
    angles[:, 1] = np.arcsin(np.clip(-v_hip[:, 2], -0.7, 0.7))
    angles[:, 2] = np.arctan2(v_sh[:, 1], v_sh[:, 0])
    angles[:, 3] = np.arctan2(axis[:, 0], np.maximum(0.1, axis[:, 2]))
    angles[:, 4] = np.arcsin(np.clip(-axis[:, 1], -0.7, 0.7))
    angles[:, 5] = np.arcsin(np.clip(-v_sh[:, 2], -0.7, 0.7))
    angles[:, 6] = np.arctan2(v_ear[:, 1], v_ear[:, 0])
    angles[:, 7] = np.arcsin(np.clip(-v_ear[:, 2], -0.7, 0.7))
    angles = _blur(angles, 2.0)

    # Arm depth relative to shoulder centre (positive = in front of shoulder, i.e., smaller world Y).
    wrists_y = np.stack([world[:, 41, 1], world[:, 62, 1]], axis=1)
    elbows_y = np.stack([world[:, 8, 1], world[:, 7, 1]], axis=1)
    wrist_forward = np.clip(_blur(sh_mid[:, 1:2] - wrists_y, 2.0), -0.65, 0.65)
    elbow_forward = np.clip(_blur(sh_mid[:, 1:2] - elbows_y, 2.0), -0.55, 0.55)

    return {
        "angles": angles,
        "root_depth": root_depth,
        "shoulder_radius": np.array(body.sternum + body.collar),
        "foot": foot_angles,
        "height": height,
        "height_sigma": height_sigma,
        "stamps": stamps,
        "contact": contact,
        "anchors": anchors,
        "foot_depth": foot_depth,
        "lift_cm": (height - z0) * 100.0,
        "wrist_forward": wrist_forward,
        "elbow_forward": elbow_forward,
    }


def _relative_or_absolute(target: Path, base: Path) -> str:
    try:
        return target.relative_to(base).as_posix()
    except ValueError:
        return str(target)


def _load_keypoints(kp_file: Path):
    data = arrays(kp_file)
    require(data, "pred_keypoints_3d", "pred_cam_t")
    pts3d = np.asarray(data["pred_keypoints_3d"], dtype=float)
    cam_t = np.asarray(data["pred_cam_t"], dtype=float)
    if pts3d.ndim != 3 or pts3d.shape[1:] != (70, 3):
        raise ValueError(f"pred_keypoints_3d must have shape (N, 70, 3), got {pts3d.shape}")
    n = len(pts3d)
    if not 3 <= n <= min(MAX_FRAMES, MAX_SOLVE_FRAMES):
        raise ValueError(f"SAM 3D Body solve requires 3 to {MAX_SOLVE_FRAMES} frames, got {n}")
    if cam_t.shape != (n, 3):
        raise ValueError(f"pred_cam_t must have shape ({n}, 3), got {cam_t.shape}")
    if "valid" in data:
        valid = np.asarray(data["valid"]).reshape(-1)
        if len(valid) != n:
            raise ValueError("valid mask length disagrees with pred_keypoints_3d")
        valid = valid.astype(bool)
    else:
        valid = np.ones(n, dtype=bool)
    if int(valid.sum()) < 3:
        raise ValueError("at least 3 valid SAM 3D Body frames are required")
    if not np.isfinite(pts3d[valid]).all() or not np.isfinite(cam_t[valid]).all():
        raise ValueError("nonfinite values in valid SAM 3D Body keypoints or camera translation")
    if "frame_index" in data and not np.array_equal(np.asarray(data["frame_index"]), np.arange(n)):
        raise ValueError("frame_index must be contiguous 0..N-1")
    return data, pts3d, cam_t, valid


def _validate_timestamps(data, n, parsed_fps):
    if "t" not in data:
        return
    times = np.asarray(data["t"], dtype=float).reshape(-1)
    if len(times) != n or not np.isfinite(times).all():
        raise ValueError("t must be a finite 1D array matching frame count")
    step = 1.0 / float(parsed_fps)
    if not np.allclose(np.diff(times), step, atol=0.02 * step):
        raise ValueError("t timestamps do not match constant fps")


def _extract_2d_observations(data, projected_2d, valid, n):
    if "pred_keypoints_2d" not in data:
        return projected_2d, 0.0, 0.0, "projected_3d"
    obs_2d = np.asarray(data["pred_keypoints_2d"], dtype=float)
    if obs_2d.shape != (n, 70, 2) or not np.isfinite(obs_2d[valid]).all():
        raise ValueError("pred_keypoints_2d must be finite with shape (N, 70, 2)")
    xy70 = _bridge_invalid(obs_2d, valid)
    gap = np.linalg.norm(projected_2d[valid] - xy70[valid], axis=-1)
    return xy70, round(float(np.median(gap)), 3), round(float(np.percentile(gap, 95)), 3), "pred_keypoints_2d"


def _write_job_spec(
    job_path: Path,
    out: Path,
    marks_path: Path,
    obs_path: Path,
    priors_path: Path,
    parsed_fps,
    size,
    camera,
    body_dict,
    bind_path,
    profile_path,
    mass_kg,
    source_video,
):
    job_inputs = {
        "marks": marks_path.name,
        "observations": obs_path.name,
        "priors": priors_path.name,
    }
    if bind_path is not None:
        job_inputs["bind"] = _relative_or_absolute(bind_path.resolve(strict=True), out)
    if profile_path is not None:
        if bind_path is None:
            raise ValueError("--profile requires --bind")
        job_inputs["profile"] = _relative_or_absolute(profile_path.resolve(strict=True), out)
    job_spec = {
        "schema_version": JOB,
        "mode": "solve",
        "fps": [parsed_fps.numerator, parsed_fps.denominator],
        "pixels": [size[0], size[1]],
        "camera": [round(float(v), 6) for v in camera.parameters],
        "body": body_dict,
        "inputs": job_inputs,
    }
    if mass_kg is not None:
        job_spec["mass_kg"] = number(mass_kg, "mass_kg", 1, 1000)
    if source_video is not None:
        job_spec["source_sha256"] = source_video
    write(job_path, job_spec)


def ingest(
    keypoints_path: Path,
    folder: Path,
    *,
    source_path: Path | None = None,
    pixels=None,
    fps=None,
    pitch_deg=None,
    bind_path: Path | None = None,
    profile_path: Path | None = None,
    mass_kg=60.0,
):
    """Convert SAM 3D Body keypoints.npz into Terpsichore solve inputs (marks, priors, job)."""
    with new_output(folder) as work:
        return _ingest(
            keypoints_path, work, folder.resolve(), source_path, pixels, fps, pitch_deg, bind_path, profile_path, mass_kg
        )


def _ingest(keypoints_path, out, dest, source_path, pixels, fps, pitch_deg, bind_path, profile_path, mass_kg):
    environment = version()
    kp_file = keypoints_path.resolve(strict=True)
    if not kp_file.is_file():
        raise ValueError("keypoints input must be a file")
    kp_hash = sha256(kp_file)
    data, pts3d, cam_t, valid = _load_keypoints(kp_file)
    n = len(pts3d)
    parsed_fps = _fps_from_npz(data, fps)
    _validate_timestamps(data, n, parsed_fps)
    explicit_pixels = _validate_pixels(pixels) if pixels is not None else None
    focal, cx, cy, size, matrix = _parse_intrinsics(data, valid, explicit_pixels)
    _validate_pixels(size)

    inputs_hashes = {"keypoints": kp_hash}
    source_video = None
    if source_path is not None:
        src_file = source_path.resolve(strict=True)
        if not src_file.is_file():
            raise ValueError("source.json input must be a file")
        inputs_hashes["source"] = sha256(src_file)
        source_video = _validate_source(read(src_file), n, matrix, fps=parsed_fps if fps is None else None)

    points_cam = _bridge_invalid(pts3d + cam_t[:, None, :], valid)
    if np.any(points_cam[..., 2] <= 1e-4):
        raise ValueError("SAM 3D Body keypoints lie at or behind the camera")
    spread = np.ptp(points_cam[valid], axis=1).max(axis=1)
    if int(np.count_nonzero(spread < 1e-5)) * 2 >= int(valid.sum()):
        raise ValueError("SAM 3D Body keypoints are degenerate")

    theta, pitch_source = _estimate_pitch(points_cam, valid, pitch_deg=pitch_deg)
    world, camera = _level_world(points_cam, valid, theta, focal, cx, cy, size)
    xy70, reproj_median, reproj_p95, image_source = _extract_2d_observations(data, camera.project(world), valid, n)
    marks = _build_marks(xy70, valid)
    body_dict = _estimate_body(world, valid)
    priors = _build_priors(world, body_dict, parsed_fps)
    if sha256(kp_file) != kp_hash:
        raise ValueError("keypoints.npz changed during ingestion")

    marks_path, priors_path = out / "marks.npz", out / "priors.npz"
    obs_path, job_path = out / "observations.json", out / "job.json"
    np.savez_compressed(marks_path, **marks)
    np.savez_compressed(priors_path, **priors)
    marks_digest = state_hash(marks)
    measurement = {
        "mode": "sam3d",
        "layout": "MHR70",
        "image_source": image_source,
        "pitch_deg": round(float(np.rad2deg(theta)), 4),
        "pitch_source": pitch_source,
        "valid_frames": int(valid.sum()),
        "invalid_frames": int((~valid).sum()),
        "reprojection_px": {"median": reproj_median, "p95": reproj_p95},
    }
    if "used_full_image_box" in data:
        measurement["full_image_box_frames"] = int(np.asarray(data["used_full_image_box"], dtype=bool).sum())
    if source_video is not None:
        inputs_hashes["video"] = source_video
    write(
        obs_path,
        {
            "schema_version": RESULT,
            "scope": "local_review",
            "accepted": False,
            "inputs": inputs_hashes,
            "environment": environment,
            "frames": n,
            "fps": [parsed_fps.numerator, parsed_fps.denominator],
            "pixels": [size[0], size[1]],
            "measurement": measurement,
            "keypoints_sha256": fingerprint(data),
            "priors_sha256": sha256(priors_path),
            "marks_sha256": sha256(marks_path),
            "state_sha256": marks_digest,
            "reference_checked": False,
        },
    )
    _write_job_spec(
        job_path, dest, marks_path, obs_path, priors_path, parsed_fps, size,
        camera, body_dict, bind_path, profile_path, mass_kg, source_video,
    )
    return {
        "marks": str(dest / marks_path.name),
        "priors": str(dest / priors_path.name),
        "report": str(dest / obs_path.name),
        "job": str(dest / job_path.name),
        "frames": n,
        "fps": [parsed_fps.numerator, parsed_fps.denominator],
        "pixels": [size[0], size[1]],
        "state_sha256": marks_digest,
        "accepted": False,
    }
