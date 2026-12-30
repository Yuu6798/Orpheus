"""Exercise the public film route with a tiny skinned mesh, never production material."""

import hashlib
import json
import os

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract, keypasses, render, workers

pytest.importorskip("numba")

KEYS = [1, 3, 4, 7]


@pytest.fixture
def shot(character):
    root = character.parent
    n = 7
    cameras = contract.read(root / "cameras.json")
    cameras["frames"] = [dict(cameras["frames"][0], T=i + 1, focal_px=60 + i) for i in range(n)]
    contract.write(root / "cameras.json", cameras)
    names = ["Hips", "Head", "Tip"]
    skeleton = dict(names=names, rest=[[0, 0, 0], [0.01, 0.02, 0], [0.02, 0.02, 0]], sway={"hair": ["Tip"]})
    contract.write(root / "take/skeleton.json", skeleton)
    matrices = np.tile(np.eye(4), (n, 3, 1, 1))
    matrices[:, 0, 0, 3] = np.arange(n) * 0.0004
    matrices[:, 1, 1, 3] = np.arange(n) * 0.0007
    np.savez(root / "pose.npz", matrices=matrices, names=names, fps=[24, 1])
    np.savez(root / "cloth.npz", ids=[0], offsets=np.zeros((n, 1, 3)))
    np.savez(root / "anchors.npz", anchors=np.ones((n, 3, 3)), bones=np.arange(3))
    source = dict(
        camera="cameras.json",
        poses="pose.npz",
        anchors="anchors.npz",
        model="take/model.npz",
        skeleton="take/skeleton.json",
    )
    plan = dict(
        schema_version=keypasses.SCHEMA,
        accepted=False,
        images_opened=0,
        fps=24,
        resolution=[24, 24],
        keys=KEYS,
        anchors="anchors.npz",
        sha256={k: contract.digest(root / v) for k, v in source.items()},
    )
    contract.write(root / "keys.json", plan)
    spec = contract.read(character)
    spec["bake"]["feather_steps"] = 0
    spec.update(poses="pose.npz", cloth="cloth.npz", background_rgb=[0.2, 0.7, 0.9])
    contract.write(root / "full.json", spec)
    contract.write(character, dict(spec, key_plan="keys.json", key_layers={"front": ["strand"]}))
    return character


def run(shot, folder, **options):
    return cli.dispatch("keyflow", spec=shot, target=folder, **options)


def test_keys_match_production_without_writing_transient_passes(shot, tmp_path, monkeypatch, capsys):
    full, output = tmp_path / "full", tmp_path / "film"
    assert cli.main(["render", str(tmp_path / "full.json"), str(full), "--backend", "numba"]) == 0
    assert contract.verify(full)["technical_pass"]
    assert len(list(full.glob("frames_depth/*.png"))) == 7
    assert len(list(full.glob("frames_beauty/*.png"))) == 7
    capsys.readouterr()
    drawn, saved, loaded = [], [], []
    original = render._Session.pixels
    save = Image.Image.save
    load = np.load

    def capture(session, index, *args):
        assert session.layers is None
        drawn.append(session.shots[index].T)
        return original(session, index, *args)

    def observe(image, path, *args, **kwargs):
        saved.append((path.parent.name, path.name))
        return save(image, path, *args, **kwargs)

    def record_load(path, *args, **kwargs):
        if path in (tmp_path / "take/model.npz", tmp_path / "pose.npz", tmp_path / "cloth.npz"):
            loaded.append(path.name)
        return load(path, *args, **kwargs)

    monkeypatch.setattr(render._Session, "pixels", capture)
    monkeypatch.setattr(np, "load", record_load)
    monkeypatch.setattr(np, "savez_compressed", lambda *a, **k: pytest.fail("unexpected trajectory file"))
    monkeypatch.setattr(Image.Image, "save", observe)
    monkeypatch.setattr(np, "savez", lambda *a, **k: pytest.fail("unexpected trajectory file"))
    monkeypatch.setattr(np, "save", lambda *a, **k: pytest.fail("unexpected array file"))
    assert cli.main(["keyflow", str(shot), str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["accepted"] is False and result["method"] == "surface"
    assert sorted(loaded) == ["cloth.npz", "model.npz", "pose.npz"]
    assert drawn == KEYS and saved == [("frames_beauty", f"{t:04d}.png") for t in range(1, 8)]
    assert {p.name for p in output.iterdir()} == {
        "frames_beauty",
        "keyflow.json",
        "frames.json",
        "finish.json",
        "manifest.json",
    }
    report = contract.read(output / "keyflow.json")
    assert report["keys"] == KEYS and report["projected_markers"] == 4
    assert report["followers"] and not report["face_protection"]
    assert report["background_rgb"] == [51, 178, 230]
    assert report["accepted"] is False
    assert contract.read(output / "finish.json")["frames"] == "frames.json"
    frames = contract.read(output / "frames.json")
    assert frames["missing"] == [] and frames["accepted"] is False
    assert [r["T"] for r in frames["frames"]] == list(range(1, 8))
    for row, drawing in zip(frames["frames"], report["drawings"], strict=True):
        assert row["sha256"] == contract.digest(output / row["file"]) == drawing["sha256"]
        assert (drawing["z16_sha256"] is not None) == drawing["direct"] == (row["T"] in KEYS)
        if drawing["direct"]:
            assert row["sha256"] == contract.digest(full / row["file"])
            with Image.open(full / "frames_depth" / f"{row['T']:04d}.png") as image:
                assert drawing["z16_sha256"] == hashlib.sha256(image.tobytes()).hexdigest()
    manifest = contract.read(output / "manifest.json")
    assert manifest["accepted"] is False
    assert manifest["files"] == {p: h for p, h in contract.hashes(output).items() if p != "manifest.json"}


def test_reuse_needs_only_rgb_and_invalidates_nonkey_cloth(shot, tmp_path, monkeypatch):
    first = tmp_path / "first"
    run(shot, first)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    monkeypatch.setattr(workers, "available_memory", lambda: 8 * 1024**3)
    parallel = tmp_path / "parallel"
    assert run(shot, parallel, jobs=2)["workers"] == 2
    assert contract.hashes(first) == contract.hashes(parallel)
    copied = tmp_path / "copied"
    result = run(shot, copied, reuse=first)
    assert result["reused_intervals"] == 3 and result["rendered_keys"] == 0
    assert contract.hashes(first) == contract.hashes(copied)
    offsets = np.zeros((7, 1, 3))
    offsets[1, 0, 0] = 0.003
    np.savez(tmp_path / "cloth.npz", ids=[0], offsets=offsets)
    changed = tmp_path / "changed"
    result = run(shot, changed, reuse=first)
    assert result["reused_intervals"] == 2 and result["rendered_keys"] == 2
    run(shot, tmp_path / "cold")
    assert contract.hashes(changed) == contract.hashes(tmp_path / "cold")
    assert contract.digest(first / "frames_beauty/0002.png") != contract.digest(changed / "frames_beauty/0002.png")


@pytest.mark.parametrize("bad", ["frames_beauty/0002.png", "keyflow.json", "manifest.json"])
def test_corrupt_reuse_does_not_publish(shot, tmp_path, bad):
    first = tmp_path / "first"
    run(shot, first)
    (first / bad).write_bytes(b'{"files":[],"accepted":false}' if bad == "manifest.json" else b"x")
    with pytest.raises(ValueError, match="mismatch"):
        run(shot, tmp_path / "bad", reuse=first)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "source", ["pose.npz", "cameras.json", "anchors.npz", "take/skeleton.json", "take/model.npz"]
)
def test_stale_input_stops_before_exposure(shot, tmp_path, monkeypatch, source):
    path = tmp_path / source
    with path.open("ab") as stream:
        stream.write(b" ")
    monkeypatch.setattr(render._Session, "pixels", lambda *args: pytest.fail("drew an unsealed key"))
    with pytest.raises(ValueError, match="stale key plan"):
        run(shot, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_reject_missing_plan_and_cross_cut(shot, tmp_path):
    with pytest.raises(ValueError, match="key_plan"):
        run(tmp_path / "full.json", tmp_path / "bad")
    cameras = contract.read(tmp_path / "cameras.json")
    for r in cameras["frames"]:
        r["shot_id"] = int(r["T"] > 3)
    contract.write(tmp_path / "cameras.json", cameras)
    plan = contract.read(tmp_path / "keys.json")
    plan["sha256"]["camera"] = contract.digest(tmp_path / "cameras.json")
    contract.write(tmp_path / "keys.json", plan)
    with pytest.raises(ValueError, match="continuous shot"):
        run(shot, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_surface_uses_absolute_times_and_morphs_without_cloth(shot, tmp_path):
    """Populate a shorter shot from a longer motion. Only the middle morph changes."""
    from aether.keyframes import interpolate

    spec = contract.read(shot)
    del spec["cloth"]
    spec.update(morph_weights="expressions.json", splats_static="bake/splats_static.npz")
    contract.write(shot, spec)
    assert cli.dispatch("bake", spec=tmp_path / "full.json", target=tmp_path / "bake")["splats"] > 0
    camera = contract.read(tmp_path / "cameras.json")
    camera["frames"] = camera["frames"][1:-1]
    contract.write(tmp_path / "cameras.json", camera)
    plan = contract.read(tmp_path / "keys.json")
    plan["keys"] = [2, 4, 6]
    plan["sha256"]["camera"] = contract.digest(tmp_path / "cameras.json")
    contract.write(tmp_path / "keys.json", plan)
    expressions = dict(schema_version="aether-morph-weights/0.1", frames=[])
    contract.write(tmp_path / "expressions.json", expressions)
    first = tmp_path / "still"
    fresh = interpolate(shot, first)
    assert fresh["keys"] == [2, 4, 6] and fresh["frames"] == 5
    expressions["frames"] = [dict(T=5, weights=dict(corner=0.35))]
    contract.write(tmp_path / "expressions.json", expressions)
    changed = tmp_path / "changed"
    result = interpolate(shot, changed, reuse=first)
    assert result["reused_intervals"] == 1 and result["rendered_keys"] == 2
    a, b = (contract.read(p / "keyflow.json") for p in (first, changed))
    assert a["tracks_sha256"] != b["tracks_sha256"]
    assert [row["T"] for row in b["drawings"]] == [2, 3, 4, 5, 6]
    assert [x["T"] for x, y in zip(a["drawings"], b["drawings"], strict=True) if x != y] == [5]
    interpolate(shot, tmp_path / "fresh")
    assert contract.hashes(changed) == contract.hashes(tmp_path / "fresh")


def test_face_tracks_in_the_rigid_head_frame(shot, tmp_path):
    from aether.keyflow.rig import _landmarks
    from aether.raster import cameras

    mesh = dict(
        part_names=np.array(["head", "iris.L", "iris.R", "brow.L", "brow.R"]),
        part=np.array([0, 0, 1, 2, 3, 4]),
        vertices=np.array([[0, 0, 0], [0, -1, 1], [-1, 1, 1], [1, 1, 1], [-1, 1, 2], [1, 1, 2]]) * 0.01,
    )
    poses = np.tile(np.eye(4), (2, 2, 1, 1))
    poses[1, 0, 0, 3] = 0.1
    poses[1, 1, 0, 3] = 0.003
    camera = cameras(tmp_path / "cameras.json")[0]
    marks = _landmarks(mesh, {"names": ["Hips", "Head"]}, poses, [camera, camera])
    assert marks.shape == (2, 6, 2)
    np.testing.assert_allclose(marks[1, :, 0] - marks[0, :, 0], [2, 2, 1.8, 2, 2.25, 2.25])
    np.testing.assert_array_equal(marks[0, :, 1], marks[1, :, 1])


def test_disagreeing_bone_order_fails_even_if_sealed(shot, tmp_path, monkeypatch):
    pose = tmp_path / "pose.npz"
    data = contract.load_npz(pose)
    data["names"] = data["names"][::-1]
    np.savez(pose, **data)
    plan = contract.read(tmp_path / "keys.json")
    plan["sha256"]["poses"] = contract.digest(pose)
    contract.write(tmp_path / "keys.json", plan)
    monkeypatch.setattr(render._Session, "pixels", lambda *args: pytest.fail("unregistered pose"))
    with pytest.raises(ValueError, match="bone order"):
        run(shot, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_changed_source_during_exposure_is_not_published(shot, tmp_path, monkeypatch):
    original = render._Session.pixels

    def drift(session, index, *args):
        if index == 0:
            with (tmp_path / "cloth.npz").open("ab") as stream:
                stream.write(b" ")
        return original(session, index, *args)

    monkeypatch.setattr(render._Session, "pixels", drift)
    with pytest.raises(ValueError, match="inputs changed"):
        run(shot, tmp_path / "drift")
    assert not (tmp_path / "drift").exists()
