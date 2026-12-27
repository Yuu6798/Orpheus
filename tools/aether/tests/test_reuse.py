"""Frame reuse must be indistinguishable from a fresh build, including the viewer and seal."""

import json
import shutil

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract, render
from aether.reuse import Previous


def build(spec, target, old=None):
    result = cli.dispatch("render", spec=spec, target=target, reuse=old)
    assert result["accepted"] is False
    return result


def test_reuse_copies_both_images_and_regenerates_every_index(character, tmp_path, monkeypatch, capsys):
    old, new, whole = [tmp_path / n for n in ("old", "reuse", "whole")]
    build(character, old)
    old = old.rename(tmp_path / "移動後")
    pose = tmp_path / "take/poses.npz"
    track = contract.load_npz(pose)
    track["matrices"][1, :, 0, 3] += 0.005
    np.savez(pose, **track)
    build(character, whole)

    called = []
    scene = render._scene

    def watch(data, static, motion, camera, *args, **kwargs):
        called.append(camera.T)
        return scene(data, static, motion, camera, *args, **kwargs)

    monkeypatch.setattr(render, "_scene", watch)
    assert cli.main(["render", str(character), str(new), "--reuse", str(old)]) == 0
    assert json.loads(capsys.readouterr().out)["reused"] == 1
    assert called == [2]
    assert contract.hashes(new) == contract.hashes(whole)
    assert contract.verify(new, character)["technical_pass"]
    assert build(character, tmp_path / "all", new)["reused"] == 2 and called == [2]
    assert contract.hashes(tmp_path / "all") == contract.hashes(whole)
    for layer in ["frames_beauty", "frames_depth"]:
        name = layer + "/0001.png"
        assert not (new / name).samefile(old / name)


@pytest.mark.parametrize(
    "changed, hits",
    [
        ("camera", 1),
        ("shot", 1),
        ("trail_cut", 0),
        ("trail", 0),
        ("acting", 1),
        ("morph", 1),
        ("background", 1),
        ("sequence", 1),
        ("paint", 0),
        ("lens", 0),
        ("light", 0),
        ("transform", 0),
        ("depth", 0),
        ("fields", 0),
    ],
)
def test_only_frames_using_the_changed_input_are_rebuilt(character, tmp_path, changed, hits):
    old, new, whole = [tmp_path / n for n in ("old", "reuse", "whole")]
    data = contract.read(character)
    if changed in ("trail", "trail_cut"):
        data["fields"] = [dict(kind="ribbon_trail", count=3)]
    if changed == "background":
        shutil.copyfile(tmp_path / "bg.npz", tmp_path / "bg2.npz")
        data["stage"] = dict(frames=[dict(T=1, file="bg.npz"), dict(T=2, file="bg2.npz")])
    contract.write(character, data)
    build(character, old)
    if changed in ("camera", "trail", "shot", "trail_cut"):
        file = tmp_path / "cameras.json"
        shots = contract.read(file)
        if changed in ("shot", "trail_cut"):
            shots["frames"][0]["shot_id"] = "a"
        else:
            shots["frames"][0]["dancer"][0] += 0.01
        contract.write(file, shots)
    elif changed == "acting":
        np.savez(tmp_path / "take/acting.npz", morph_track=[[0.2, 0], [0, 0]])
    elif changed == "morph":
        data["morph_weights"] = "weights.json"
        contract.write(
            tmp_path / "weights.json",
            dict(schema_version="aether-morph-weights/0.1", frames=[dict(T=2, weights=dict(lift=0.4))]),
        )
    elif changed == "background":
        path = tmp_path / "bg2.npz"
        arrays = contract.load_npz(path)
        arrays["colors"][0] = [0, 0.8, 0]
        np.savez(path, **arrays)
    elif changed == "sequence":
        path = tmp_path / "bg.npz"
        arrays = contract.load_npz(path)
        # The entire NPZ changed, including the order of its rows. Only T=2 moved.
        positions = np.stack([arrays["positions"] + 0.01, arrays["positions"]])
        arrays["positions"] = positions
        np.savez(path, T=[2, 1], **arrays)
    elif changed == "paint":
        Image.new("RGBA", (2, 2), (10, 20, 30, 255)).save(tmp_path / "take/strand.png")
    elif changed == "lens":
        data["lens"] = dict(aperture_f=1.4)
    elif changed == "light":
        data["character_light"] = dict(rim_gain=1.5)
    elif changed == "transform":
        data["transform"] = dict(scale=1.2)
    elif changed == "depth":
        data["tau_occ"] = 0.84
    elif changed == "fields":
        data["fields"] = [dict(kind="bokeh_motes", count=2)]
    contract.write(character, data)
    assert build(character, new, old)["reused"] == hits
    build(character, whole)
    assert contract.hashes(new) == contract.hashes(whole)


def test_poses_with_the_same_numbers_but_different_memory_order_are_redrawn(character, tmp_path):
    # Some NumPy builds sum the three terms of each rotation differently for
    # C and Fortran arrays. At this Z16 boundary that can affect five pixels.
    from scipy.spatial.transform import Rotation

    contract.write(
        character, dict(contract.read(character), depth_range_m=[0.0332708315340147, 0.14927083153401471])
    )
    np.savez(tmp_path / "take/acting.npz", weights=[[1.0, 0.0], [1.0, 0.0]])
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec([0.447, 0.1921, 0.335]).as_matrix()
    poses = np.tile(matrix, (2, 3, 1, 1))
    path = tmp_path / "take/poses.npz"
    np.savez(path, matrices=poses, fps=[24, 1])
    old, new, whole = [tmp_path / n for n in ("old", "reuse", "whole")]
    build(character, old)
    np.savez(path, matrices=np.asfortranarray(poses), fps=[24, 1])
    build(character, whole)
    assert build(character, new, old)["reused"] == 0
    assert contract.hashes(new) == contract.hashes(whole)
    assert build(character, tmp_path / "same", new)["reused"] == 2


def test_only_prior_render_may_be_used_and_reference_cannot_be_overwritten(character, tmp_path):
    old = tmp_path / "old"
    build(character, old)
    with pytest.raises(ValueError, match="outside"):
        build(character, old / "new", old)
    assert contract.verify(old, character)["technical_pass"]
    baked = tmp_path / "bake"
    cli.dispatch("bake", spec=character, target=baked)
    with pytest.raises(ValueError, match="previous render"):
        build(character, tmp_path / "bad", baked)
    (old / "frames_depth/0001.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="file mismatch"):
        build(character, tmp_path / "bad", old)
    assert not (tmp_path / "bad").exists()


def test_changed_depth_between_verify_and_copy_prevents_publication(character, tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    build(character, old)
    copy = Previous.copy

    def change(self, t, key, folder):
        (old / "frames_depth/0001.png").write_bytes(b"changed")
        return copy(self, t, key, folder)

    monkeypatch.setattr(Previous, "copy", change)
    with pytest.raises(ValueError, match="changed during reuse"):
        build(character, new, old)
    assert not new.exists()


def test_reuse_a_slice_from_a_moved_freeze(character, tmp_path):
    old, snapshot, new, whole = [tmp_path / n for n in ("old", "frozen", "reuse", "whole")]
    build(character, old)
    cli.dispatch("freeze", spec=character, ref=old, target=snapshot)
    moved = snapshot.rename(tmp_path / "移動先")
    shots = contract.read(tmp_path / "cameras.json")
    shots["frames"] = shots["frames"][1:]
    contract.write(tmp_path / "cameras.json", shots)
    assert build(character, new, moved)["reused"] == 1
    build(character, whole)
    assert contract.hashes(new) == contract.hashes(whole)
    assert [row["T"] for row in contract.read(new / "frames.json")["frames"]] == [2]


@pytest.mark.parametrize("change", ["pose", "acting", "camera", "zoom", "shift", "stage", "before_cut"])
def test_shutter_rebuilds_neighbours_when_one_frame_changes(character, tmp_path, change):
    old, new, whole = [tmp_path / n for n in ("old", "reuse", "whole")]
    data = contract.read(character)
    data["lens"] = {"shutter_angle_deg": 180}
    contract.write(character, data)
    cameras = tmp_path / "cameras.json"
    shots = contract.read(cameras)
    shots["frames"] = [dict(shots["frames"][0], T=i) for i in range(1, 5)]
    if change == "before_cut":
        for row in shots["frames"]:
            row["x_shot_id"] = int(row["T"] > 2)
    contract.write(cameras, shots)
    poses = tmp_path / "take/poses.npz"
    track = contract.load_npz(poses)
    track["matrices"] = np.repeat(track["matrices"][:1], 4, axis=0)
    np.savez(poses, **track)
    build(character, old)

    if change == "pose":
        track["matrices"][1, :, 0, 3] += 0.02
        np.savez(poses, **track)
    elif change == "acting":
        weights = np.zeros((4, 2))
        weights[1, 1] = 0.9
        np.savez(tmp_path / "take/acting.npz", morph_track=weights)
    elif change in ("camera", "zoom", "shift", "before_cut"):
        shots = contract.read(cameras)
        edit = shots["frames"][1]
        if change == "zoom":
            edit["focal_px"] *= 1.5
        elif change == "shift":
            edit["principal_px"][0] += 4
        else:
            edit["matrix"][0][3] += 0.04
        contract.write(cameras, shots)
    else:
        stage = tmp_path / "bg.npz"
        arrays = contract.load_npz(stage)
        positions = np.repeat(arrays["positions"][None], 4, axis=0)
        positions[1, :, 0] += 0.3
        arrays["positions"] = positions
        np.savez(stage, T=[1, 2, 3, 4], **arrays)

    build(character, whole)
    expected = [1, 2] if change == "before_cut" else [1, 2, 3]
    assert build(character, new, old)["reused"] == 4 - len(expected)
    assert contract.hashes(new) == contract.hashes(whole)
    assert build(character, tmp_path / "all", new)["reused"] == 4
    before, after = [contract.read(p / "render.json")["samples"] for p in (old, new)]
    changed = [a["T"] for a, b in zip(before, after, strict=True) if a["input_sha256"] != b["input_sha256"]]
    assert changed == expected
    if change in ("zoom", "shift"):
        # T=1 and T=3 keep their own camera. Only the exposure can change these pixels.
        for i in (0, 2):
            assert before[i]["sha256"] != after[i]["sha256"]
