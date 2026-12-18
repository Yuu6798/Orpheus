"""Synthetic wrist transfer checks with fixed cameras and no manual landmarks."""

from fractions import Fraction

import numpy as np
import pytest

from terpsichore.camera import Camera
from terpsichore.generation import generate
from terpsichore.jobs import Job, read, write
from terpsichore.kinematics import dot, norm, unit
from terpsichore.motion import DIGITS, SIDES, mv, state_hash
from terpsichore.pipeline import freeze, replay, run
from terpsichore.retarget import retarget
from terpsichore.skeleton import Body
from terpsichore.wrist import align, distances

CAMERA = Camera(390.0, 0.85, 319.0, 179.5, 2.0, (360, 640))


def arm_bind(upper=0.22, lower=0.18):
    rig = generate(Body(upper_arm=upper, forearm=lower), Fraction(30), beats=1)
    keep = [i for i, name in enumerate(rig.names) if name != "UpperChest"]
    names = ["Root", *(rig.names[i] for i in keep)]
    rest = np.vstack([np.zeros(3), rig.rest[keep]])
    sole = np.array([[0.0, -0.112, 0.0], [-0.101, -0.112, 1.0]])
    return dict(names=np.array(names), rest=rest, L=sole, R=sole)


def test_different_arm_lengths_in_world_and_image():
    m = generate(Body(), Fraction(60), bpm=120, beats=16)
    before = state_hash(m.data)
    bind = arm_bind()
    baseline, default = retarget(m, bind, {})
    assert "wrist_alignment" not in default
    previous = np.stack([m.point("Hand." + s) for s in SIDES], 1)
    indices = bind["names"].tolist().index
    wrists = [indices("Hand." + s) for s in SIDES]
    legs = [indices(k + "." + s) for s in SIDES for k in ("Thigh", "Shin", "Foot", "Toe")]
    px, mm = {}, {}
    for mode in ("none", "world", "camera"):
        out, report = retarget(m, bind, {"wrist_alignment": mode}, camera=CAMERA)
        hands = out["points"][:, wrists].astype(float)
        shift = norm(CAMERA.project(hands) - CAMERA.project(previous))
        gap = norm(hands - previous) * 1000
        px[mode], mm[mode] = np.median(shift), np.median(gap)
        assert np.array_equal(out["mat"][:, legs], baseline["mat"][:, legs])
        if mode == "none":
            assert state_hash(out) == state_hash(baseline)
            assert report == default
            continue
        assert report["wrist_alignment"]["mode"] == mode
        for i, side in enumerate(SIDES):
            stats = report["wrist_alignment"]["from_actor"][side]
            assert stats["median_mm"] == pytest.approx(np.median(gap[:, i]), abs=0.0002)
            assert stats["median_px"] == pytest.approx(np.median(shift[:, i]), abs=0.0001)
            assert stats["max_px_frame"] == shift[:, i].argmax() + 1
            assert 0 < stats["beyond_ray_reach_frames"] <= stats["beyond_reach_frames"] < m.count
    # Compare against the motion, not an estimate of a human performer's wrists.
    assert px["camera"] < px["world"] < 0.2 * px["none"]
    assert mm["world"] < mm["camera"] < 0.5 * mm["none"]
    assert before == state_hash(m.data)


@pytest.mark.parametrize("lengths", [(0.22, 0.18), (0.31, 0.26)])
def test_arm_frames_preserve_length_and_transport_the_hand(dancer, lengths):
    bind = arm_bind(*lengths)
    out, report = retarget(dancer, bind, {"wrist_alignment": "world"})
    idx = out["names"].tolist().index
    for side in SIDES:
        assert "median_px" not in report["wrist_alignment"]["from_actor"][side]
        upper, elbow, wrist, finger = [
            idx(k + "." + side) for k in ("UpperArm", "Forearm", "Hand", DIGITS[1] + "1")
        ]
        p = out["points"].astype(float)
        q = out["mat"][:, :, :3, :3].astype(float)
        for start, end in [(upper, elbow), (elbow, wrist), (wrist, finger)]:
            offset = bind["rest"][end] - bind["rest"][start]
            np.testing.assert_allclose(p[:, end] - p[:, start], mv(q[:, start], offset), atol=2e-7)
        for start, end in [(elbow, wrist), (wrist, finger)]:
            a, b = (dancer.rotation(out["names"][j]) for j in (start, end))
            np.testing.assert_allclose(q[:, start].swapaxes(-1, -2) @ q[:, end], a.swapaxes(-1, -2) @ b, atol=3e-7)


def test_timed_edits_follow_alignment(dancer):
    bind = arm_bind()
    profile = {"wrist_alignment": "world"}
    before, _ = retarget(dancer, bind, profile)
    profile["arm_edits"] = [dict(bone="Forearm.R", axis="y", frames=[1, 5, 7, 11], angle=20)]
    edited, report = retarget(dancer, bind, profile)
    i = edited["names"].tolist().index("Hand.R")
    delta = norm(edited["points"][:, i] - before["points"][:, i])
    assert np.array_equal(np.flatnonzero(delta), np.arange(2, 11))
    gap = norm(edited["points"][:, i] - dancer.point("Hand.R")) * 1000
    assert report["wrist_alignment"]["from_actor"]["R"]["max_mm"] == pytest.approx(gap.max(), abs=0.0002)


def test_loop_has_neighbors_across_the_seam_and_correction_is_bounded():
    n = 90
    shoulder = np.zeros((n, 3))
    upper = np.tile([1.0, 0, 0], (n, 1))
    lower = np.tile([0.0, 1, 0], (n, 1))
    original = (upper, lower)
    goal = 0.25 * (upper + lower)
    goal[-2:, 2] = 0.10
    results = []
    for loop in (False, True):
        u, v = align(shoulder, original, (0.25, 0.25), goal, 60, loop=loop)
        results.append((u[0, 2] + v[0, 2]) * 0.25)
        assert np.all(dot(unit(np.cross(upper, lower)), np.cross(u, v)) > 0)
        assert np.all(dot(u, upper) > np.cos(np.pi / 4))
    assert abs(results[0]) < 1e-5
    assert results[1] > 0.01
    # A straight arm and an impossible goal must not trigger a half-turn.
    u, v = align(shoulder, (upper, upper), (0.2, 0.18), -upper, 30)
    assert np.all(dot(u, upper) > 0.7) and np.all(dot(v, upper) > 0.7)


def test_out_of_reach_in_space_or_also_in_the_image():
    shoulder = np.tile([0.0, 0.0, CAMERA.height], (3, 1))
    goal = shoulder + [[0, 0, 0.1], [0, 1, 0], [1, 0, 0]]
    stats = distances(shoulder, goal, shoulder, 0.4, CAMERA)
    assert stats["beyond_reach_frames"] == 2
    assert stats["beyond_ray_reach_frames"] == 1
    assert stats["max_px_frame"] == 3


def test_camera_profile_round_trips_including_stored_calibration(fitted, tmp_path):
    settings = read(fitted)
    settings["inputs"]["profile"] = "aligned.json"
    write(tmp_path / "aligned.json", {**read(tmp_path / "profile.json"), "wrist_alignment": "camera"})
    write(tmp_path / "aligned_job.json", settings)
    job = Job(tmp_path / "aligned_job.json")
    take = tmp_path / "take"
    expected = run(job, take)["state_sha256"]
    locked = freeze(job, take, tmp_path / "frozen")
    assert run(locked, tmp_path / "portable")["state_sha256"] == expected
    assert replay(job, take, tmp_path / "again")["state_sha256"] == expected
    path = tmp_path / "stored.json"
    write(
        path,
        dict(
            schema_version=settings["schema_version"],
            mode="replay",
            fps=settings["fps"],
            pixels=settings["pixels"],
            inputs=dict(actor="take/motion.npz", bind="bind.npz", profile="aligned.json"),
        ),
    )
    assert run(Job(path), tmp_path / "stored")["state_sha256"] == expected


def test_reject_unknown_mode_missing_camera_and_degenerate_arm(dancer):
    bind = arm_bind()
    with pytest.raises(ValueError, match="wrist_alignment"):
        retarget(dancer, bind, {"wrist_alignment": "strong"})
    with pytest.raises(ValueError, match="calibrated camera"):
        retarget(dancer, bind, {"wrist_alignment": "camera"})
    ix = bind["names"].tolist().index
    bind["rest"][ix("Hand.R")] = bind["rest"][ix("Forearm.R")]
    with pytest.raises(ValueError, match="nonzero arm lengths"):
        retarget(dancer, bind, {"wrist_alignment": "world"})
