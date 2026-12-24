import json
from fractions import Fraction

import numpy as np
import pytest

from terpsichore.camera import Camera
from terpsichore.cli import main
from terpsichore.generation import generate
from terpsichore.jobs import Job, read, write
from terpsichore.motion import DIGITS, arrays, mv
from terpsichore.observe import verify_observations
from terpsichore.pipeline import freeze, replay, run, verify
from terpsichore.sam3d import ingest
from terpsichore.skeleton import Body


def _world_to_camera(points, camera):
    """Exact inverse of sam3d._level_world for Terpsichore's Camera model."""
    tilt = (camera.horizon - (camera.pixels[1] - 1) * 0.5) / camera.focal
    theta = np.arctan(tilt)
    c, s = np.cos(theta), np.sin(theta)
    x = points[..., 0]
    v = camera.height - points[..., 2]
    yd = points[..., 1] + camera.distance
    return np.stack([x, v * c + yd * s, -v * s + yd * c], axis=-1)


def _mhr70_world(motion):
    """Synthesize a 70-point MHR70 trajectory from a Terpsichore neutral Motion."""
    n = motion.count
    pts = np.zeros((n, 70, 3), dtype=float)
    q_head = motion.rotation("Head")
    head = motion.point("Head")
    eye_mid = head + mv(q_head, [0.0, -0.087, 0.098])
    pts[:, 0] = eye_mid + mv(q_head, [0.0, -0.02, -0.03])
    pts[:, 1] = eye_mid + mv(q_head, [0.034, 0.0, 0.0])
    pts[:, 2] = eye_mid + mv(q_head, [-0.034, 0.0, 0.0])
    pts[:, 3] = eye_mid + mv(q_head, [0.069, 0.089, -0.017])
    pts[:, 4] = eye_mid + mv(q_head, [-0.069, 0.089, -0.017])
    for side, s_idx, e_idx, h_idx, k_idx, a_idx, w_idx in (
        ("L", 5, 7, 9, 11, 13, 62),
        ("R", 6, 8, 10, 12, 14, 41),
    ):
        pts[:, s_idx] = motion.point("UpperArm." + side)
        pts[:, e_idx] = motion.point("Forearm." + side)
        pts[:, w_idx] = motion.point("Hand." + side)
        pts[:, h_idx] = motion.point("Thigh." + side)
        pts[:, k_idx] = motion.point("Shin." + side)
        pts[:, a_idx] = motion.point("Foot." + side)
        q_foot = motion.rotation("Foot." + side)
        ankle = pts[:, a_idx]
        sign = 1.0 if side == "L" else -1.0
        big, small, heel = (15, 16, 17) if side == "L" else (18, 19, 20)
        pts[:, big] = ankle + mv(q_foot, [-0.03 * sign, -0.15, -0.112])
        pts[:, small] = ankle + mv(q_foot, [0.04 * sign, -0.13, -0.112])
        pts[:, heel] = ankle + mv(q_foot, [0.0, 0.045, -0.112])
        hand_base = 42 if side == "L" else 21
        q_hand = motion.rotation("Hand." + side)
        wrist = pts[:, w_idx]
        for fi, digit in enumerate(DIGITS):
            b0 = hand_base + 4 * fi
            p1 = motion.point(f"{digit}1.{side}")
            p2 = motion.point(f"{digit}2.{side}")
            tip = p2 + mv(motion.rotation(f"{digit}2.{side}"), [0.025 * sign, 0.0, 0.0])
            mid = 0.5 * (p2 + tip)
            pts[:, b0 + 3] = p1
            pts[:, b0 + 2] = p2
            pts[:, b0 + 1] = mid
            pts[:, b0] = tip
            if not np.isfinite(pts[:, b0 + 3]).all():
                pts[:, b0 + 3] = wrist + mv(q_hand, [0.07 * sign, 0.0, 0.0])
    # Fill unused MHR70 slots (63..69) with neck/trunk references so all 70 points stay inside the body.
    pts[:, 63:70] = motion.point("Chest")[:, None, :]
    return pts


def _write_s3d_fixture(path, motion, camera, *, valid=None, include_2d=True, include_source=True):
    world = _mhr70_world(motion)
    cam_pts = _world_to_camera(world, camera)
    cam_t = cam_pts[:, [9, 10]].mean(axis=1)
    rel_3d = cam_pts - cam_t[:, None, :]
    w, h = camera.pixels
    cx, cy = camera.center, (h - 1) * 0.5
    K = np.array([[camera.focal, 0.0, cx], [0.0, camera.focal, cy], [0.0, 0.0, 1.0]], dtype=float)
    n = motion.count
    payload: dict[str, np.ndarray] = {
        "pred_keypoints_3d": rel_3d.astype(np.float32),
        "pred_cam_t": cam_t.astype(np.float32),
        "cam_int_fixed": K.astype(np.float32),
        "fps": np.array(float(motion.fps), dtype=np.float64),
        "frame_index": np.arange(n, dtype=np.int32),
        "t": np.arange(n, dtype=np.float64) / float(motion.fps),
        "used_full_image_box": np.zeros(n, dtype=bool),
    }
    if include_2d:
        proj = camera.project(world)
        payload["pred_keypoints_2d"] = proj.astype(np.float32)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool)
        payload["valid"] = mask
        payload["pred_keypoints_3d"][~mask] = np.nan
        payload["pred_cam_t"][~mask] = np.nan
        if include_2d:
            payload["pred_keypoints_2d"][~mask] = np.nan
    kp_path = path / "keypoints.npz"
    if include_2d and valid is not None:
        np.savez_compressed(
            kp_path,
            pred_keypoints_3d=payload["pred_keypoints_3d"],
            pred_keypoints_2d=payload["pred_keypoints_2d"],
            pred_cam_t=payload["pred_cam_t"],
            cam_int_fixed=payload["cam_int_fixed"],
            fps=payload["fps"],
            frame_index=payload["frame_index"],
            t=payload["t"],
            used_full_image_box=payload["used_full_image_box"],
            valid=payload["valid"],
        )
    elif include_2d:
        np.savez_compressed(
            kp_path,
            pred_keypoints_3d=payload["pred_keypoints_3d"],
            pred_keypoints_2d=payload["pred_keypoints_2d"],
            pred_cam_t=payload["pred_cam_t"],
            cam_int_fixed=payload["cam_int_fixed"],
            fps=payload["fps"],
            frame_index=payload["frame_index"],
            t=payload["t"],
            used_full_image_box=payload["used_full_image_box"],
        )
    elif valid is not None:
        np.savez_compressed(
            kp_path,
            pred_keypoints_3d=payload["pred_keypoints_3d"],
            pred_cam_t=payload["pred_cam_t"],
            cam_int_fixed=payload["cam_int_fixed"],
            fps=payload["fps"],
            frame_index=payload["frame_index"],
            t=payload["t"],
            used_full_image_box=payload["used_full_image_box"],
            valid=payload["valid"],
        )
    else:
        np.savez_compressed(
            kp_path,
            pred_keypoints_3d=payload["pred_keypoints_3d"],
            pred_cam_t=payload["pred_cam_t"],
            cam_int_fixed=payload["cam_int_fixed"],
            fps=payload["fps"],
            frame_index=payload["frame_index"],
            t=payload["t"],
            used_full_image_box=payload["used_full_image_box"],
        )
    src_path = None
    if include_source:
        src_path = path / "source.json"
        write(
            src_path,
            {
                "video": "a" * 64,
                "frames": n,
                "matrix": K.tolist(),
            },
        )
    return kp_path, src_path, world


def test_sam3d_roundtrip_solve_replay_and_freeze(tmp_path):
    body = Body()
    motion = generate(body, Fraction(30, 1), bpm=120, beats=2, arrangement="step_touch")
    camera = Camera(520.0, 1.05, 319.5, 179.5, 2.4, (360, 640))
    kp_path, src_path, world = _write_s3d_fixture(tmp_path, motion, camera)

    out = tmp_path / "s3d"
    summary = ingest(kp_path, out, source_path=src_path)
    assert summary["frames"] == motion.count
    assert summary["pixels"] == [360, 640]
    assert summary["accepted"] is False

    obs = verify_observations(out)
    assert obs["measurement"]["mode"] == "sam3d"
    assert obs["measurement"]["reprojection_px"]["median"] < 0.05
    assert obs["inputs"]["video"] == "a" * 64

    job_spec = read(out / "job.json")
    assert job_spec["source_sha256"] == "a" * 64
    assert abs(job_spec["body"]["thigh"] - body.thigh) < 0.005
    assert abs(job_spec["body"]["upper_arm"] - body.upper_arm) < 0.005
    assert abs(job_spec["body"]["forearm"] - body.forearm) < 0.005

    job = Job(out / "job.json")
    take = tmp_path / "take"
    record = run(job, take)
    assert record == verify(take)
    assert not record["accepted"]
    assert set(record["arrays"]) == {"motion", "fit", "arms", "balance"}

    report = read(take / "report.json")
    for key in ("body_objective_per_frame", "arm_objective_per_frame"):
        assert len(report["solve"][key]) > 1 and np.all(np.diff(report["solve"][key]) < 0)

    # Check recovered neutral actor stays close to ground-truth MHR70 joints in 3D and image space.
    actor = arrays(take / "motion.npz")
    names = actor["names"].tolist()
    ankle_l = actor["points"][:, names.index("Foot.L")]
    ankle_r = actor["points"][:, names.index("Foot.R")]
    assert float(np.median(np.linalg.norm(ankle_l - world[:, 13], axis=-1))) < 0.04
    assert float(np.median(np.linalg.norm(ankle_r - world[:, 14], axis=-1))) < 0.04
    assert float(np.median(np.linalg.norm(actor["project"][:, 9] - camera.project(world[:, 62]), axis=-1))) < 5.0

    # Bit-identical replay and portable freeze.
    replayed = replay(job, take, tmp_path / "replayed")
    assert replayed["arrays"] == record["arrays"]
    frozen = freeze(job, take, tmp_path / "frozen")
    rebuilt = run(frozen, tmp_path / "rebuilt")
    assert rebuilt["arrays"] == record["arrays"]

    # Tampering with priors.npz is caught by verify_observations.
    priors = arrays(out / "priors.npz")
    np.savez(out / "priors.npz", **{**priors, "root_depth": priors["root_depth"] + 0.1})
    with pytest.raises(ValueError, match="priors changed"):
        verify_observations(out)


def test_sam3d_pitched_camera_and_invalid_frames_cli_with_bind(fitted, tmp_path, capsys):
    body = Body()
    motion = generate(body, Fraction(30, 1), bpm=120, beats=1, arrangement="study")
    # Tilted camera (horizon shifted below centre => camera tilted up by ~5 degrees).
    camera = Camera(520.0, 0.90, 365.0, 179.5, 2.5, (360, 640))
    valid = np.ones(motion.count, dtype=bool)
    valid[5] = False
    valid[6] = False
    kp_path, src_path, _ = _write_s3d_fixture(tmp_path, motion, camera, valid=valid, include_2d=False)
    bind = fitted.parent / "bind.npz"
    profile = fitted.parent / "profile.json"

    s3d_dir = tmp_path / "s3d_cli"
    rc = main([
        "sam3d",
        str(kp_path),
        str(s3d_dir),
        "--source",
        str(src_path),
        "--pitch-deg",
        str(float(np.rad2deg(np.arctan((365.0 - 319.5) / 520.0)))),
        "--bind",
        str(bind),
        "--profile",
        str(profile),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["command"] == "sam3d"

    assert main(["verify", str(s3d_dir)]) == 0
    capsys.readouterr()

    obs = read(s3d_dir / "observations.json")
    assert obs["measurement"]["invalid_frames"] == 2
    assert obs["measurement"]["image_source"] == "projected_3d"
    marks = arrays(s3d_dir / "marks.npz")
    assert np.all(marks["quality"][5:7] == 0.0)
    assert np.all(marks["quality"][0] == 1.0)

    take_dir = tmp_path / "take_cli"
    assert main(["run", str(s3d_dir / "job.json"), str(take_dir)]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["ok"] is True
    assert (take_dir / "target.npz").is_file()
    assert main(["verify", str(take_dir)]) == 0


def test_sam3d_rejects_bad_inputs(tmp_path):
    body = Body()
    motion = generate(body, Fraction(30, 1), bpm=120, beats=1, arrangement="study")
    camera = Camera(500.0, 1.0, 319.5, 179.5, 2.4, (360, 640))
    kp_path, src_path, _ = _write_s3d_fixture(tmp_path, motion, camera)

    # Profile without bind.
    prof = tmp_path / "profile.json"
    write(prof, {})
    with pytest.raises(ValueError, match="requires --bind"):
        ingest(kp_path, tmp_path / "bad_prof", profile_path=prof)

    # Mismatched source.json frame count.
    bad_src = tmp_path / "bad_source.json"
    write(bad_src, {"video": "b" * 64, "frames": motion.count + 5})
    with pytest.raises(ValueError, match="frames"):
        ingest(kp_path, tmp_path / "bad_src", source_path=bad_src)

    # Wrong keypoint shape.
    bad_kp = tmp_path / "bad_shape.npz"
    np.savez(bad_kp, pred_keypoints_3d=np.zeros((5, 17, 3)), pred_cam_t=np.zeros((5, 3)), fps=30.0)
    with pytest.raises(ValueError, match="70, 3"):
        ingest(bad_kp, tmp_path / "bad_shape")

    # Fewer than 3 valid frames.
    raw = arrays(kp_path)
    few = tmp_path / "few_valid.npz"
    v = np.zeros(motion.count, dtype=bool)
    v[:2] = True
    np.savez(
        few,
        pred_keypoints_3d=raw["pred_keypoints_3d"],
        pred_cam_t=raw["pred_cam_t"],
        cam_int_fixed=raw["cam_int_fixed"],
        fps=raw["fps"],
        valid=v,
    )
    with pytest.raises(ValueError, match="at least 3 valid"):
        ingest(few, tmp_path / "bad_few")

    # Points behind camera.
    behind = tmp_path / "behind.npz"
    t_neg = raw["pred_cam_t"].copy()
    t_neg[:, 2] = -1.0
    np.savez(
        behind,
        pred_keypoints_3d=raw["pred_keypoints_3d"],
        pred_cam_t=t_neg,
        cam_int_fixed=raw["cam_int_fixed"],
        fps=raw["fps"],
    )
    with pytest.raises(ValueError, match="behind the camera"):
        ingest(behind, tmp_path / "bad_behind")


def test_sam3d_auto_floor_pitch_and_focal_length_fallback(tmp_path):
    body = Body()
    motion = generate(body, Fraction(30, 1), bpm=120, beats=2, arrangement="march")
    # Walk forward in depth by 0.8 m so the floor plane pitch is observable.
    world = _mhr70_world(motion)
    shift_y = np.linspace(-0.4, 0.4, motion.count)[:, None]
    world[:, :, 1] += shift_y
    true_pitch_deg = -7.5
    focal = 540.0
    horizon = 319.5 + focal * float(np.tan(np.deg2rad(true_pitch_deg)))
    camera = Camera(focal, 1.15, horizon, 179.5, 2.8, (360, 640))
    cam_pts = _world_to_camera(world, camera)
    cam_t = cam_pts[:, [9, 10]].mean(axis=1)
    rel_3d = cam_pts - cam_t[:, None, :]

    kp = tmp_path / "focal_only.npz"
    np.savez_compressed(
        kp,
        pred_keypoints_3d=rel_3d.astype(np.float32),
        pred_cam_t=cam_t.astype(np.float32),
        focal_length=np.full(motion.count, focal, dtype=np.float32),
        fps=np.array(30.0, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="pixels"):
        ingest(kp, tmp_path / "missing_px")

    out = tmp_path / "auto_pitch"
    ingest(kp, out, pixels=[360, 640])
    obs = verify_observations(out)
    assert obs["measurement"]["pitch_source"] == "fitted_floor"
    assert abs(obs["measurement"]["pitch_deg"] - true_pitch_deg) < 0.5

    # Timestamp-only npz (no fps key, as in raw s3d outputs) infers fps from t.
    kp_t_only = tmp_path / "t_only.npz"
    np.savez_compressed(
        kp_t_only,
        pred_keypoints_3d=rel_3d.astype(np.float32),
        pred_cam_t=cam_t.astype(np.float32),
        focal_length=np.full(motion.count, focal, dtype=np.float32),
        t=np.arange(motion.count, dtype=np.float64) / 30.0,
    )
    out_t = tmp_path / "t_only_out"
    res_t = ingest(kp_t_only, out_t, pixels=[360, 640])
    assert res_t["fps"] == [30, 1]
    assert verify_observations(out_t)["fps"] == [30, 1]


