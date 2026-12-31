"""A generated, anatomically consistent stick rig and a two-cut ledger."""

import json

import numpy as np
import pytest

from terpsichore.anticipate import NAMES, PARENT, phase
from terpsichore.cli import main
from terpsichore.motion import Motion, arrays, sha256
from terpsichore.recast import recast


def save(path, **data):
    path.write_text(json.dumps(data), encoding="utf8")
    return path


def setup(root):
    source = root / "table"
    take = root / "take"
    source.mkdir()
    take.mkdir()
    body = [[0, 0, v] for v in (0.86, 0.9, 1.1, 1.17, 1.22, 1.28)]
    for s in (-1, 1):
        body.extend(
            [
                [s * x, y, z]
                for x, y, z in [
                    (0.07, 0, 1.17),
                    (0.16, 0, 1.15),
                    (0.35, -0.04, 1.01),
                    (0.52, -0.07, 0.91),
                    (0.09, 0, 0.88),
                    (0.09, -0.06, 0.49),
                    (0.09, 0, 0.1),
                    (0.09, -0.11, 0.02),
                ]
            ]
        )
    rest = np.array(body)
    target = rest * 0.86
    save(take / "skeleton.json", names=list(NAMES), parent=PARENT.tolist(), rest=target.tolist())
    foot = np.array([[0, -0.086, 0.0], [-0.04, -0.082, 1.0]])
    np.savez(take / "bind.npz", names=NAMES, rest=target, R=foot, L=foot)
    save(take / "playback.json", soles={"R": "skinned_vertices", "L": "skinned_vertices"})
    save(
        take / "manifest.json",
        schema_version="daedalus-manifest/0.1",
        accepted=False,
        files={f.name: sha256(f) for f in take.iterdir()},
    )
    anchors = source / "key_anchors.npz"
    poses = np.tile(rest, (3, 1, 1))
    poses[1, 9] += [0.21, -0.17, 0.18]
    poses[2, :, 0] += 0.35
    np.savez(
        anchors,
        joint_names=NAMES,
        frame=[0, 15, 16],
        shot_id=[1, 1, 2],
        pose_id=["a", "b", "c"],
        rest_m=rest,
        joints_m=poses,
        confidence=np.ones((3, len(NAMES))),
    )
    camera = save(source / "cameras.json", frames=[])
    one = [dict(frame=t, pose_id=k, contacts=["R", "L"]) for t, k in [(0, "a"), (15, "b"), (16, "c")]]
    shots = [
        dict(shot_id=i, frame_range=span, key_anchors=keys, mode_basis="reviewed_landmarks")
        for i, span, keys in [(1, [0, 15], one[:2]), (2, [16, 21], one[2:])]
    ]
    save(
        source / "video_ledger.json",
        schema_version="orpheus-video-ledger/0.1",
        accepted=False,
        shots=shots,
        anchors_sha256=sha256(anchors),
        cameras_sha256=sha256(camera),
        source_provenance=dict(
            fps=30, total_frames=22, category="self_rendered", creator_signature="local-example"
        ),
    )
    profile = save(root / "plan.json", schema_version="orpheus-recast/0.1", mass_kg=47, inertia_kg_m2=7.5)
    return source, take, profile


def test_recast_keeps_contact_length_and_cut_boundaries(tmp_path, capsys):
    args = setup(tmp_path)
    first, second = tmp_path / "one", tmp_path / "two"
    assert main(["recast", *map(str, args), str(first)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["accepted"] is False and report["leg_scale"]["L"] == pytest.approx(0.86)
    assert report["support_samples"] == 44 and report["max_support_error_mm"] < 1e-8
    recast(*args, second)
    for file in first.iterdir():
        assert file.read_bytes() == (second / file.name).read_bytes()
        assert b"local-example" not in file.read_bytes()
    motion = Motion(arrays(first / "motion.npz"))
    assert motion.fk_error_m < 1e-10
    assert np.max(abs(motion.point("Foot.L")[:, 2] - 0.086)) < 1e-9
    assert np.max(np.ptp(motion.point("Foot.R")[:16], axis=0)) < 1e-9
    assert motion.point("Hips")[16, 0] - motion.point("Hips")[15, 0] == pytest.approx(0.35 * 0.86)
    assert np.array_equal(motion.support[[15, 16]], [[1, 1], [2, 2]])
    assert motion.data["u_ant"][[0, 15, 16]].tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="new or empty"):
        recast(*args, first)


def test_body_turn_rotates_free_and_planted_ankles_around_the_translated_hips(tmp_path):
    source, take, profile = setup(tmp_path)
    path = source / "video_ledger.json"
    doc = json.loads(path.read_text(encoding="utf8"))
    for shot in doc["shots"]:
        for key in shot["key_anchors"]:
            key.update(body_yaw_deg=90, contacts=["R"])
    save(path, **doc)
    out = tmp_path / "turned"
    recast(source, take, profile, out)
    motion = Motion(arrays(out / "motion.npz"))
    assert motion.point("Hips")[16, 0] == pytest.approx(0.35 * 0.86)
    assert np.ptp(motion.point("Foot.R")[:16], axis=0).max() < 1e-9
    for side, sign in (("R", -1), ("L", 1)):
        relative = motion.point("Foot." + side) - motion.point("Hips")
        assert np.allclose(relative[:, 0], 0, atol=1e-9)
        assert np.allclose(relative[:, 1], sign * 0.09 * 0.86, atol=1e-9)
        assert np.allclose(motion.point("Foot." + side)[:, 2], 0.086, atol=1e-9)


def test_anticipation_reverses_the_arm_without_stretching_the_wrist_target(tmp_path):
    source, take, profile = setup(tmp_path)
    path = source / "video_ledger.json"
    doc = json.loads(path.read_text(encoding="utf8"))
    anchors = source / "key_anchors.npz"
    data = arrays(anchors)
    poses = data["joints_m"]
    # Rotate a reachable arm through 90 degrees about the shoulder.
    arm = poses[0, 8:10] - poses[0, 7]
    quarter_turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    poses[1, 8:10] = poses[1, 7] + arm @ quarter_turn
    np.savez(anchors, **data)
    doc["anchors_sha256"] = sha256(anchors)
    save(path, **doc)
    out = tmp_path / "anticipation"
    recast(source, take, profile, out)
    motion = Motion(arrays(out / "motion.npz"))
    wrist = motion.point("Hand.R") - motion.point("UpperArm.R")
    assert np.allclose(wrist[[0, 15]], 0.86 * (poses[:2, 9] - poses[:2, 7]))
    assert wrist[:15, 1].max() > wrist[0, 1] > wrist[15, 1]
    assert motion.data["wrist_error_m"].max() <= 1.01e-5


def test_countermove_is_earlier_and_deeper_with_load():
    def curve(mass, inertia):
        return phase(np.array([0, 60]), np.arange(61), 60, dict(mass_kg=mass, inertia_kg_m2=inertia))

    _, _, u, light = curve(30, 3)
    _, _, v, heavy = curve(108, 26)
    assert v[0] == u[0] == 0 and u[-1] == v[-1] == 1
    assert heavy.max() > light.max() and heavy.argmax() < light.argmax()
    assert curve(30, 20)[3].max() > light.max()


@pytest.mark.parametrize("mode", ["ledger", "unsigned", "pose", "model", "mass"])
def test_invalid_inputs_dont_publish(tmp_path, mode):
    source, take, profile = setup(tmp_path)
    path = source / "video_ledger.json"
    doc = json.loads(path.read_text(encoding="utf8"))
    if mode == "ledger":
        (source / "key_anchors.npz").write_bytes(b"changed")
    if mode == "unsigned":
        doc["source_provenance"]["creator_signature"] = " "
    if mode == "pose":
        doc["shots"][0]["key_anchors"][0]["pose_id"] = "other"
    if mode == "model":
        save(take / "skeleton.json", names=[])
    if mode == "mass":
        save(profile, schema_version="orpheus-recast/0.1", mass_kg=-1, inertia_kg_m2=1)
    save(path, **doc)
    with pytest.raises(ValueError):
        recast(source, take, profile, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_sway_reads_a_reviewed_joint_only_on_the_requested_shot(tmp_path):
    from terpsichore.sway import TRACK, sway

    ledger, _, _ = setup(tmp_path)
    path = ledger / "video_ledger.json"
    data = json.loads(path.read_text(encoding="utf8"))
    data["source_provenance"]["source_sha256"] = "c" * 64
    save(path, **data)
    track = save(
        tmp_path / "track.json",
        schema_version=TRACK,
        source_sha256="c" * 64,
        shot_id=1,
        limit_m=0.5,
        joint=dict(name=NAMES[9], axis_xyz=[1, 0, 0]),
    )
    out = tmp_path / "out"
    sway(ledger, track, out)
    plan = json.loads((out / "plan.json").read_text(encoding="utf8"))
    assert plan["frames"] == 128 and plan["observations"] == []
    assert plan["pins"] == [[0, -1, 0.0], [120, -1, pytest.approx(0.21)]]
