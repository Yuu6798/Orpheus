"""Small numerical takes with known distances, silhouettes and key decisions."""

import json
from pathlib import Path

import numpy as np
import pytest

from daedalus.cli import main
from daedalus.contract import MANIFEST, digest, read, write
from daedalus.preflight import preflight
from daedalus.preflight_body import _sections, _segment_depth
from daedalus.preflight_risk import _crossings

NAMES = ["Hips", "Chest", "Head", "Hand.L", "Foot.L", "Foot.R", "lock.00", "lock.01"]
CAMERA = {"size": [128, 128], "pixels_per_m": 100, "origin": [64, 108]}


def poses(n):
    return np.tile(np.eye(4), (n, len(NAMES), 1, 1))


def seal(folder):
    entries = {
        p.relative_to(folder).as_posix(): digest(p)
        for p in folder.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    write(folder / "manifest.json", dict(schema_version=MANIFEST, files=entries, accepted=False))


@pytest.fixture
def take(tmp_path):
    root = tmp_path / "take"
    (root / "source").mkdir(parents=True)
    rest = [
        [0, 0, 0.4],
        [0, 0, 0.6],
        [0, 0, 0.8],
        [0.4, 0, 0.65],
        [0.05, 0, 0.1],
        [-0.05, 0, 0.1],
        [-0.03, -0.03, 0.6],
        [0.03, -0.03, 0.6],
    ]
    write(
        root / "skeleton.json",
        dict(names=NAMES, rest=rest, parent=[-1, 0, 1, 1, 0, 0, 2, 6], chains={"lock": NAMES[6:]}),
    )
    capsule = dict(bone="Chest", a=[0, 0, 350], b=[0, 0, 450], radius=10)
    write(
        root / "source/spec.json",
        dict(coords=dict(px_to_m=0.001, floor_row=1000), rig=dict(capsules=[capsule]), recipe="do_not_execute.py"),
    )
    (root / "source/do_not_execute.py").write_text("raise AssertionError", encoding="utf-8")
    vertices, joints, triangles, parts, labels = [], [], [], [], []

    def quad(name, bone, x, right, y, z=0.8, top=0.84):
        i = len(vertices)
        vertices.extend([[x, y, z], [right, y, z], [x, y, top], [right, y, top]])
        joints.extend([[bone]] * 4)
        triangles.extend([[i, i + 1, i + 2], [i + 1, i + 3, i + 2]])
        if name not in labels:
            labels.append(name)
        parts.extend([labels.index(name)] * 4)

    quad("iris.L", 2, -0.10, -0.06, -0.05)
    quad("iris.R", 2, 0.06, 0.14, -0.05)
    quad("hair", 6, -0.10, -0.08, -0.10)
    quad("lid", 3, -0.50, -0.48, -0.09)
    quad("shoe.L", 4, 0.04, 0.06, 0, 0, 0.05)
    quad("shoe.R", 5, -0.06, -0.04, 0, 0, 0.05)
    for depth in (-0.01, 0.01):
        quad("torso", 1, -0.04, 0.04, depth, 0.55, 0.65)
    np.savez(
        root / "model.npz",
        vertices=vertices,
        faces=triangles,
        part=parts,
        part_names=labels,
        joints=joints,
        weights=np.ones((len(joints), 1)),
    )
    np.savez(root / "poses.npz", matrices=poses(8), fps=[25, 1])
    (root / "preview.png").write_bytes(b"never read this file")
    seal(root)
    return root


def run(take, matrices=None, *, camera=None, beats=None, keys=None, **options):
    for name, value in (("camera", camera), ("beats", beats), ("keys", keys)):
        if value is not None:
            path = take.parent / f"{name}.json"
            write(path, value)
            options[name] = path
    if matrices is not None:
        path = take.parent / "motion.npz"
        np.savez(path, matrices=matrices, fps=20)
        options["poses"] = path
    return preflight(take, take.parent / "result", **options)


def check(report, name):
    return next(r for r in report["checks"] if r["check"] == name)


@pytest.mark.parametrize("mm,status", [(0.5, "pass"), (0.6, "warn"), (2, "warn"), (2.1, "fail")])
def test_interior_of_segment_and_thresholds(take, mm, status):
    m = poses(5)
    # Both endpoints clear the moving bar. Only the interior intersects it.
    m[1:3, 1, 1, 3] = -(0.020 + mm / 1000)
    result = run(take, m)
    bars = check(result, "collision_bars")
    assert bars["status"] == status
    assert result["technical_pass"] is False  # This fixture omits camera and beat measurements.
    metrics = bars["metrics"]
    assert metrics["max_mm"] == metrics["groups"]["lock"]["max_mm"] == mm
    assert metrics["over_limit_frames"] == (2 if mm > 0.5 else 0)
    assert metrics["over_fail_frames"] == (2 if mm > 2 else 0)
    assert result["accepted"] is False


def test_duplicate_hits_across_groups_count_as_one_frame(take):
    sk = read(take / "skeleton.json")
    sk["chains"]["second"] = ["Hand.L", "lock.01"]
    write(take / "skeleton.json", sk)
    seal(take)
    m = poses(5)
    m[:, 3, 0, 3] = -0.43
    m[1:4, 1, 1, 3] = -0.03
    m[1:3, 3, 1, 3] = -0.03
    metrics = check(run(take, m), "collision_bars")["metrics"]
    assert metrics["groups"]["lock"]["over_fail_frames"] == 3
    assert metrics["groups"]["second"]["over_fail_frames"] == 2
    assert metrics["over_fail_frames"] == metrics["over_limit_frames"] == 3


def test_degenerate_and_tapered_capsules():
    p = np.array([[0.0, 0.0, 0.0]])
    a = np.array([[1.0, 0.0, 0.0]])
    b = np.array([[1.0, 1.0, 0.0]])
    assert _segment_depth(p, p, a, a, 2, 2)[0] == 1
    assert _segment_depth(p, p, a, b, 1, 1.5)[0] == pytest.approx(1 - np.sqrt(0.75))
    assert _segment_depth(p, a, b, b, 0.1, 0.1)[0] < 0


def test_frozen_rig_uses_actual_tail_and_collision_pair(take):
    sk = read(take / "skeleton.json")
    sk["chains"] = {}
    sk["sway"] = {"fringe": ["lock.00"]}
    write(take / "skeleton.json", sk)
    link = dict(name="lock.00", head=sk["rest"][6], tail=sk["rest"][7], gap=0.001, avoid=["bar"])
    bar = dict(name="bar", bone="Chest", a=[0, 0, 0.55], b=[0, 0, 0.65], ra=0.01, rb=0.01)
    write(
        take / "recast.json",
        dict(
            schema_version="daedalus-recast-rig/0.1",
            accepted=False,
            bones=[link],
            bars=[bar, dict(bar, name="unrelated", ra=0.2, rb=0.2)],
        ),
    )
    seal(take)
    m = poses(2)
    m[1, 6, 1, 3] = 0.02
    group = check(run(take, m), "collision_bars")["metrics"]["groups"]["fringe"]
    assert group["max_mm"] == 1 and group["over_limit_frames"] == 1


def test_guide_ends_at_mesh_width(take):
    spec = read(take / "source/spec.json")
    spec["rig"] = {"preflight_guides": [{"chains": ["lock"], "part": "torso"}]}
    write(take / "source/spec.json", spec)
    seal(take)
    m = poses(3)
    m[:, 6:, 1, 3] = 0.03
    m[1:, 6:, 0, 3] = 1
    bars = check(run(take, m), "collision_bars")
    assert bars["metrics"]["pairs"] == {"capsule": 0, "guide": 1}
    assert bars["problems"] == [{"frame": 0, "mm": 10}]


def test_guide_does_not_fill_space_between_disjoint_sections():
    patches = np.array([[[0, y, 0], [1, y, 0], [0, y, 1]] for y in (-3, -2, 2, 3)])
    sample = np.array([[0.2, 0, 0.2]])
    sections = dict(_sections(patches, [sample, sample + [0, 2.25, 0]]))
    assert sections == {0: 0, 1: 0.25}


def test_iris_depth_exposure_and_weighted_samples(take):
    m = poses(3)
    m[1, 6, 1, 3] = 0.2  # same screen pixels, but behind both eyes
    m[2, 3, 0, 3] = 0.4  # half of L is now hidden by the lid even without hair
    result = run(take, m, camera=CAMERA, beats={"frames": [0, 1, 2]})
    iris = check(result, "iris_occlusion")
    assert result["status"] == iris["status"] == "fail"
    a, b, c = iris["metrics"]["frames"]
    assert a["eyes"]["L"] == dict(exposed=4 * 4 * 64, occluded=2 * 4 * 64, percent=50)
    assert a["eyes"]["R"]["percent"] == 0 and a["weighted_pct"] == pytest.approx(100 / 6)
    assert b["weighted_pct"] == c["weighted_pct"] == 0
    assert c["eyes"]["L"]["exposed"] == 2 * 4 * 64


@pytest.mark.parametrize("left,right,state", [(100, 100, "pass"), (50, 150, "fail"), (100, 50, "fail")])
def test_iris_thresholds_are_independent_and_inclusive(take, left, right, state):
    # Two quads of different widths. Exactly one column of the left eye is covered.
    with np.load(take / "model.npz", allow_pickle=False) as f:
        mesh = dict(f)
    v = mesh["vertices"]
    v[:4, 0] = [-0.1, -0.1 + left / 1000] * 2
    v[4:8, 0] = [0.06, 0.06 + right / 1000] * 2
    v[8:12, 0] = [-0.1, -0.099] * 2
    np.savez(take / "model.npz", **mesh)
    seal(take)
    camera = dict(CAMERA, pixels_per_m=125, origin=[64, 120])
    row = check(run(take, camera=camera, beats={"frames": [0]}), "iris_occlusion")
    assert row["status"] == state
    assert row["metrics"]["max_weighted_pct"] == pytest.approx(100 / (left + right))
    assert row["metrics"]["max_eye_pct"] == pytest.approx(100 / left)


def test_perspective_and_no_visible_samples(take):
    camera = {"width": 128, "height": 128, "eye": [0, -1, 0.8], "focal_px": 100}
    m = poses(2)
    m[1, 2, 0, 3] = 5
    iris = check(run(take, m, camera=camera, beats={"accent_frames": [0, 1]}), "iris_occlusion")
    assert iris["status"] == "fail" and iris["metrics"]["max_eye_pct"] > 0
    assert iris["metrics"]["skipped"][0]["frame"] == 1
    missing = check(run(take, m, camera=camera, beats={"accent_frames": [1]}), "iris_occlusion")
    assert missing["status"] == "not_run" and missing["metrics"]["max_eye_pct"] is None


def test_missing_inputs_never_pass_as_measured(take, capsys):
    report = run(take)
    assert report["technical_pass"] is False and report["status"] == "incomplete"
    assert [r["status"] for r in report["checks"]] == ["pass", "not_run", "not_run", "not_run"]
    assert report["inputs"]["poses"]["sha256"] == digest(take / "poses.npz")
    assert report["fps"] == 25 and report["images_opened"] == 0
    assert main(["preflight", str(take), str(take.parent / "incomplete")]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "incomplete" and result["ok"] is result["technical_pass"] is False
    assert check(run(take, camera=CAMERA, beats={"beats_s": [0]}), "iris_occlusion")["status"] == "not_run"
    spec = read(take / "source/spec.json")
    spec["rig"] = {"preflight": {"blockers": []}}
    write(take / "source/spec.json", spec)
    seal(take)
    checks = run(take, camera=CAMERA, beats={"frames": [0]})["checks"]
    assert [c["status"] for c in checks[:2]] == ["not_run", "not_run"]


def test_a_check_that_skips_itself_does_not_count_as_a_pass(take, monkeypatch):
    from daedalus import preflight as module
    from daedalus.preflight_data import row

    monkeypatch.setattr(module, "collision_bars", lambda *_: row("collision_bars", "skip", "no bars"))
    monkeypatch.setattr(module, "iris_occlusion", lambda *_: row("iris_occlusion", "pass", ""))
    monkeypatch.setattr(module, "grounding_and_motion", lambda *_, **__: row("grounding_and_motion", "pass", ""))
    monkeypatch.setattr(module, "interpolation_risk", lambda *_: (row("interpolation_risk", "pass", ""), {}))
    report = run(take)
    assert report["status"] == "incomplete" and not report["technical_pass"]


def test_ground_support_dead_intervals_and_scrub(take):
    m = poses(7)
    m[1:4, 4:6, 2, 3] = 0.006
    m[5:, 4, 0, 3] = 0.12
    g = check(run(take, m, beats={"beats": [0, 0.1, 0.3]}), "grounding_and_motion")
    assert g["status"] == "fail"
    assert g["metrics"]["unsupported_runs"] == [[1, 3]]
    assert g["metrics"]["hits"][1] == dict(frame=2, foot="L", clearance_mm=6, supported=False)
    assert g["metrics"]["scrub_mm"] == 120
    assert {v["kind"] for v in g["problems"]} == {"missed_beat", "unsupported", "scrub"}
    dead = check(run(take, poses(4), beats={"frames": [0]}), "grounding_and_motion")
    assert dead["status"] == "warn" and dead["metrics"]["motion"]["dead_intervals"] == [[0, 2]]
    assert check(run(take, poses(3), beats={"frames": [1]}), "grounding_and_motion")["status"] == "pass"


def test_designated_foot_and_only_continuing_contacts(take):
    m = poses(3)
    m[0, 5, 2, 3] = 0.004
    m[1, 5, 2, 3] = 0.005
    m[1, 5, 0, 3] = 0.2
    beats = {"beats": [{"frame": 0, "foot": "R"}, {"time_s": 0.05, "foot": "R", "accent": True}]}
    report = run(take, m, beats=beats, camera=CAMERA)
    ground = check(report, "grounding_and_motion")
    assert ground["status"] == "fail" and ground["metrics"]["unsupported_frames"] == 0
    assert ground["metrics"]["hits"][0]["supported"]
    assert ground["metrics"]["scrub_mm"] == 0
    assert [r["frame"] for r in check(report, "iris_occlusion")["metrics"]["frames"]] == [1]


@pytest.mark.parametrize("keys", [None, [], {"keys": []}])
def test_recommendations_without_scheduled_keys_are_not_a_complete_check(take, keys):
    m = poses(3)
    m[:, 6, 1, 3] = 0.2
    inputs = {} if keys is None else {"keys": keys}
    report = run(take, m, camera=CAMERA, beats={"frames": [0, 2]}, **inputs)
    assert [r["status"] for r in report["checks"]] == ["pass", "pass", "pass", "partial"]
    assert report["status"] == "incomplete" and not report["technical_pass"]
    risk = check(report, "interpolation_risk")
    assert risk["metrics"]["predicted_reach"] == "not_run"
    assert risk["metrics"]["unkeyed_count"] is None


def test_fast_motion_and_two_quiet_intervals(take):
    m = poses(8)
    m[:, 3, 0, 3] = np.cumsum([0, 0.45714, 0.16, 0.09, 0.17, 0.09, 0.08, 0.01])
    plan = run(take, m, camera=CAMERA)["key_plan"]
    assert plan["recommended_direct_frames"] == list(range(7))
    assert [e["frame"] for e in plan["events"] if e["rule"] == "settling"] == [2, 3, 4, 5, 6]
    assert check(run(take, m, camera=CAMERA), "interpolation_risk")["status"] == "partial"
    result = run(take, m, camera=CAMERA, keys={"keys": [0, 1, 2, 3, 4, 5, 7]})
    assert result["key_plan"]["unkeyed_risk_frames"] == [6]
    assert check(result, "interpolation_risk")["status"] == "warn"
    strict = run(take, m, camera=CAMERA, keys=[0, 7], strict_keys=True)
    assert strict["status"] == "fail" and not strict["technical_pass"]
    assert check(strict, "interpolation_risk")["status"] == "fail"


def test_peak_and_historical_reach_use_only_scheduled_keys(take):
    m = poses(8)
    m[:, 3, 0, 3] = np.cumsum([0, 0.36, 0.40, 0.36, 0, 0, 0, 0])
    plan = run(take, m, camera=CAMERA, keys=[0, 7])["key_plan"]
    assert [e["frame"] for e in plan["events"] if e["rule"] == "speed_peak"] == [2]
    assert [e["frame"] for e in plan["events"] if e["rule"] == "predicted_reach"] == [2, 3, 4]


def test_depth_order_needs_both_overlap_and_motion(take):
    m = poses(3)
    m[:, 3, 1, 3] = [-0.008, 0.008, -0.008]
    assert run(take, m, camera=CAMERA)["key_plan"]["events"] == []
    m[:, 3, 0, 3] = [-0.44, -0.36, -0.36]
    events = run(take, m, camera=CAMERA)["key_plan"]["events"]
    assert any(e["rule"] == "depth_reversal" and e["frame"] == 1 and e["depth_difference_mm"] == 8 for e in events)
    assert all(e["frame"] != 2 for e in events)


def test_reversal_after_equal_depth_uses_history_only_for_order():
    screen = np.zeros((5, 2, 3))
    screen[:, 1, 2] = [-0.01, 0, 0, 0, 0.01]
    screen[:, 1, 0] = [0, 0, 0, 0, 12]
    radius = np.ones((5, 2))
    speed = np.abs(np.diff(screen[..., 0], axis=0))
    assert list(_crossings(screen, radius, speed)) == [(4, 1, 0, 10)]
    # They cross in screen space only after the tie. The endpoints are apart.
    screen[:, 1, 0] -= 6
    assert not list(_crossings(screen, radius, speed))


def test_static_take_and_insufficient_temporal_data(take):
    (take / "poses.npz").unlink()
    seal(take)
    report = run(take, camera=CAMERA, beats={"beats_s": [0]})
    assert report["motion"] == "rest" and report["frames"] == 1 and report["fps"] == 30
    assert report["inputs"]["poses"] is None and report["status"] == "incomplete"
    assert check(report, "grounding_and_motion")["metrics"]["motion"]["status"] == "not_run"
    assert check(report, "interpolation_risk")["status"] == "not_run"


@pytest.mark.parametrize("camera", [[], {"size": [10, 12], "origin": [7]}, {"size": [10, 12], "focal_px": 0}])
def test_invalid_camera_is_a_cli_error(take, camera, capsys):
    path = take.parent / "camera.json"
    write(path, camera)
    out = take.parent / "report.json"
    assert main(["preflight", str(take), str(out), "--camera", str(path)]) == 2
    assert json.loads(capsys.readouterr().err)["accepted"] is False
    assert not out.exists()


def test_cli_bytes_are_repeatable_without_images_or_repair(take, monkeypatch, capsys):
    base = take.parent
    m = poses(3)
    m[:, 6, 1, 3] = 0.2
    for name, data in (
        ("camera", CAMERA),
        ("motion", {"matrices": m.tolist()}),
        ("beats", {"frames": [0, 2]}),
        ("keys", [0, 2]),
    ):
        write(base / (name + ".json"), data)
    original = Path.open

    def traced(path, *args, **kwargs):
        assert path.suffix not in (".png", ".py")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", traced)
    for out in (base / "one.json", base / "two"):
        code = main(
            [
                "preflight",
                str(take),
                str(out),
                "--poses",
                str(base / "motion.json"),
                "--camera",
                str(base / "camera.json"),
                "--beats",
                str(base / "beats.json"),
                "--keys",
                str(base / "keys.json"),
                "--fps",
                "24",
            ]
        )
        assert code == 0
        assert json.loads(capsys.readouterr().out)["accepted"] is False
    assert (base / "one.json").read_bytes() == (base / "two/preflight.json").read_bytes()
    data = read(base / "one.json")
    assert data["schema_version"] == "daedalus-preflight/0.1" and data["status"] == "pass"
    assert data["frames"] == 3 and data["fps"] == 24 and data["accepted"] is False
    assert data["inputs"]["poses"] == dict(name="motion.json", sha256=digest(base / "motion.json"))
    assert data["inputs"]["keys"]["sha256"] == digest(base / "keys.json")
    assert str(base) not in json.dumps(data)


def test_input_integrity_and_invalid_frames(take):
    with pytest.raises(ValueError, match="frame"):
        run(take, keys=[True])
    with pytest.raises(ValueError, match="frame"):
        run(take, beats={"frames": [50]})
    with pytest.raises(ValueError, match="outside"):
        preflight(take, take / "bad.json")
    (take / "model.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        run(take)
