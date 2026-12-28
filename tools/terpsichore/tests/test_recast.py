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
