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


@pytest.mark.parametrize("mode,anticipate", [("camera", True), ("world", False)])
def test_clavicle_assist_preserves_lengths_limbs_and_uncorrected_modes(mode, anticipate):
    m = generate(Body(), Fraction(30), beats=4)
    bind = arm_bind(upper=0.205, lower=0.17)
    before = state_hash(m.data), state_hash(bind)
    opts = dict(camera=CAMERA, anticipate=anticipate)
    settings = {"wrist_alignment": mode}
    old, old_report = retarget(m, bind, settings, **opts)
    unchanged, identical = retarget(m, bind, dict(settings, clavicle_limit_deg=0), **opts)
    assert state_hash(old) == state_hash(unchanged) and identical == old_report
    profile = dict(settings, clavicle_limit_deg=12)
    new, report = retarget(m, bind, profile, **opts)
    assert state_hash(retarget(m, bind, profile, **opts)[0]) == state_hash(new)
    assert before == (state_hash(m.data), state_hash(bind))
    joint = bind["names"].tolist().index
    fixed = [joint(part + "." + side) for side in SIDES for part in ("Thigh", "Shin", "Foot", "Toe")]
    fixed.extend(joint(b) for b in ("Hips", "Chest", "Head"))
    np.testing.assert_array_equal(new["mat"][:, fixed], old["mat"][:, fixed])
    metric = "median_px" if mode == "camera" else "median_mm"
    assert report["wrist_alignment"]["clearance_guides"] == {}
    for side in SIDES:
        info = report["wrist_alignment"]["from_actor"][side]
        assert 0 < info["max_clavicle_deg"] <= 12.00001
        assert info[metric] < old_report["wrist_alignment"]["from_actor"][side][metric]
        chain = [joint(f"{k}.{side}") for k in ("Clavicle", "UpperArm", "Forearm", "Hand", "Middle1", "Middle2")]
        points = new["points"][:, chain].astype(float)
        old_points = old["points"][:, chain].astype(float)
        actual = np.diff(points, axis=1)
        rest = np.diff(bind["rest"][chain], axis=0)
        np.testing.assert_allclose(actual, mv(new["mat"][:, chain[:-1], :3, :3], rest), atol=3e-7)
        np.testing.assert_allclose(norm(actual) - norm(rest), 0, atol=3e-7)
        assert dot(unit(actual[:, 0]), unit(old_points[:, 1] - old_points[:, 0])).min() >= np.cos(np.deg2rad(12.01))


def test_assisted_clearance_uses_both_hands_and_measures_after_edits():
    from terpsichore.reach import clearance_report, guides

    m = generate(Body(), Fraction(30), beats=3)
    bind = arm_bind()
    profile = {
        "wrist_alignment": "camera",
        "clavicle_limit_deg": 10,
        "arm_clearance": {
            "chest_spheres": [[0.0, 0.0, 0.14, 0.20]],
            "upper_start": 0.5,
            "hand_radius_m": 0.07,
        },
    }
    regular, _ = retarget(m, bind, profile, loop=True, camera=CAMERA)
    edit = {"bone": "Forearm.R", "axis": "z", "angle": 25, "frames": [0, 2, 6, 9]}
    result, report = retarget(m, bind, dict(profile, arm_edits=[edit]), loop=True, camera=CAMERA)
    joint = result["names"].tolist().index

    def point(name):
        return result["points"][:, joint(name)].astype(float)

    delta = norm(point("Hand.R") - regular["points"][:, joint("Hand.R")])
    np.testing.assert_array_equal(np.flatnonzero(delta), np.arange(1, 9))
    np.testing.assert_array_equal(point("Hand.L"), regular["points"][:, joint("Hand.L")])
    guards = guides(profile, point("Chest"), result["mat"][:, joint("Chest"), :3, :3])
    gaps = clearance_report(point, guards)
    recorded = report["wrist_alignment"]["clearance_guides"]
    assert set(gaps) == set(recorded) == {"hands", "upper", "lower"}
    for key in gaps:
        assert gaps[key]["minimum_gap_mm"] == pytest.approx(recorded[key]["minimum_gap_mm"], abs=0.001)
        assert gaps[key]["negative_frames"] == recorded[key]["negative_frames"]


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"chest_spheres": [[0, 0, 1, 0]]},
        {"chest_spheres": [[0, 0, 1, 0.1]] * 17},
        {"upper_start": 0.5, "hand_radius_m": 0.03},
        {"hand_radius_m": True},
        {"hand_radius_m": float("nan")},
        {"chest_spheres": [[0, 0, 1]]},
        {"clipping": False},
    ],
)
def test_clearance_requires_explicit_rig_geometry(value):
    from terpsichore.reach import guides

    with pytest.raises(ValueError):
        guides({"arm_clearance": value}, np.zeros((3, 3)), np.tile(np.eye(3), (3, 1, 1)))


def test_clavicle_limit_is_explicit_and_requires_a_real_link(dancer):
    settings = {"wrist_alignment": "world", "clavicle_limit_deg": 5}
    bind = arm_bind()
    for profile in (
        {"clavicle_limit_deg": 1},
        dict(settings, clavicle_limit_deg=16),
        dict(settings, clavicle_limit_deg=0.001),
        {"arm_clearance": {"hand_radius_m": 0.01}},
    ):
        with pytest.raises(ValueError, match="clavicle_limit_deg"):
            retarget(dancer, bind, profile)
    idx = bind["names"].tolist().index
    bind["rest"][idx("UpperArm.R")] = bind["rest"][idx("Clavicle.R")]
    with pytest.raises(ValueError, match="nonzero clavicle"):
        retarget(dancer, bind, settings)


@pytest.mark.parametrize("guards", [
    None,
    {"hand_radius_m": 0.18},
    {"chest_spheres": [[0.1, -0.05, 0.13, 0.25], [-0.05, 0.09, 0.05, 0.14]], "upper_start": 0.25},
    {"chest_spheres": [[0.0, 0.0, 0.14, 0.23]], "hand_radius_m": 0.2},
])
def test_paired_differences_equal_independent_columns_including_hand_contacts(guards, monkeypatch):
    from terpsichore import reach, temporal

    checks = []

    def checked(initial, terms, steps, limits, *, derivatives):
        def compare(x, values, epsilon):
            paired = derivatives(x, values, epsilon)
            original = temporal.differences(x, terms, values, epsilon)
            for actual, expected in zip(paired, original, strict=True):
                np.testing.assert_array_equal(actual, expected)
            if guards and "hand_radius_m" in guards:
                assert np.count_nonzero(paired[0][:, -25:, :9])
                assert np.count_nonzero(paired[0][:, -25:, 9:])
            checks.append(True)
            return paired

        return temporal.optimize(initial, terms, steps, limits, derivatives=compare)

    monkeypatch.setattr(reach, "optimize", checked)
    profile = {"wrist_alignment": "camera", "clavicle_limit_deg": 11}
    if guards:
        profile["arm_clearance"] = guards
    m = generate(Body(), Fraction(24), bpm=120, beats=4)
    retarget(m, arm_bind(0.25, 0.215), profile, camera=CAMERA, loop=True)
    assert checks


def test_framing_checks_each_group_in_pixel_center_coordinates():
    from terpsichore.reach import framing

    # At depth one and focal length one, x is already in pixels.
    camera = Camera(1.0, 0.0, 0.5, 0.0, 1.0, (100, 2))
    base = np.array([[-0.5, 0.0, 0.0], [99.499, 0.0, 0.0], [0.0, 0.0, 0.0]])
    tip = base.copy()
    tip[1:, 0] = [99.5, -2.25]
    report = framing(camera, lambda key: tip if key in ("Little2.L", "Index1.R") else base)
    assert report["wrists"] == {"first_frame": None, "outside_frames": 0, "max_overflow_px": 0.0}
    assert report["fingers"] == {"first_frame": 2, "outside_frames": 2, "max_overflow_px": 1.75}
    tip[0, 1] = -1
    report = framing(camera, lambda key: tip if key == "Index1.R" else base)
    assert report["fingers"] == {"unavailable": "projection_plane"}
    assert report["wrists"]["outside_frames"] == 0


def test_assist_framing_keeps_source_target_and_camera_separate():
    m = generate(Body(), Fraction(24), beats=4)
    bind = arm_bind()
    settings = {"wrist_alignment": "camera", "clavicle_limit_deg": 10}
    narrow = Camera(1700, 0.85, 319, 179.5, 2, (360, 640))
    source = state_hash(m.data)
    projected = []
    for camera in (narrow, CAMERA):
        out, report = retarget(m, bind, settings, camera=camera)
        projected.append(state_hash(out))
        counts = report["wrist_alignment"]["framing"]
        for part, pts, names in (("actor", "src", "snames"), ("target", "points", "names")):
            for group in ("wrists", "fingers"):
                keys = ("Hand.",) if group == "wrists" else tuple(DIGITS)
                idx = [i for i, name in enumerate(out[names]) if name.startswith(keys)]
                xy = camera.project(out[pts][:, idx].astype(float))
                outside = np.any((xy < -0.5) | (xy >= np.array(camera.pixels) - 0.5), axis=(1, 2))
                assert counts[part][group]["outside_frames"] == np.sum(outside)
                assert bool(np.any(outside)) == (camera == narrow)
    assert projected[0] == projected[1]
    assert source == state_hash(m.data)
    _, legacy = retarget(m, bind, {"wrist_alignment": "camera"}, camera=CAMERA)
    assert "framing" not in legacy["wrist_alignment"]
