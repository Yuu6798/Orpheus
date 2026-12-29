"""Closed boxes and flat panels, independent of the drawing engine."""

import json
import os

import numpy as np
import pytest

from daedalus import cli, workers
from daedalus.contract import MANIFEST, hashes, read, write
from daedalus.physics.body_distance import Grid, smooth_min
from daedalus.physics.contact import contact
from daedalus.preflight import preflight
from daedalus.preflight_surface import samples

BOX = (
    np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    * 0.02
)
FACES = np.array(
    [
        [0, 2, 1],
        [2, 0, 3],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
)


def test_trilinear_bounded_grid_cache_and_normal(tmp_path, monkeypatch):
    from daedalus.physics import body_distance

    mesh = BOX[FACES] * 1000
    field = Grid.build(mesh, 1, tmp_path)
    distance, normals = field.query(np.array([[12.0, 0, 0], [12.25, 0, 0], [22.0, 0, 0], [200, 0, 0]]))
    assert np.allclose(distance[:3], [-8, -7.75, 2], atol=0.5)
    assert distance[1] - distance[0] == pytest.approx(0.25)
    assert np.isinf(distance[-1])
    assert np.allclose(normals[:3], [1, 0, 0]) and not normals[-1].any()
    second = Grid.build(mesh, 2, tmp_path)
    assert field.key != second.key
    monkeypatch.setattr(body_distance, "_bake", lambda *args: pytest.fail("baked twice"))
    restored = Grid.build(mesh, 1, tmp_path)
    assert np.array_equal(field.distance, restored.distance)
    assert np.array_equal(field.gradient, restored.gradient)
    path = tmp_path / (field.key + ".npz")
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cache"):
        Grid.build(mesh, 1, tmp_path)
    with pytest.raises(ValueError, match="closed"):
        Grid.build(mesh[:-1], 2)
    with pytest.raises(ValueError, match="outwards"):
        Grid.build(mesh[:, ::-1], 2)
    with pytest.raises(ValueError, match="grid_mm"):
        Grid.build(mesh, 0.1)


def test_join_uses_both_bones_only_in_the_shared_band():
    a = np.array([2.0, 5.0, np.inf]), np.array([[1.0, 0, 0]] * 3)
    b = np.array([2.0, 1.0, np.inf]), np.array([[0.0, 1, 0]] * 3)
    depth, n = smooth_min(a, b, 2)
    assert np.allclose(depth[:2], [1.5, 1.0]) and np.isinf(depth[2])
    assert np.allclose(n[0], [2**-0.5, 2**-0.5, 0])
    assert np.array_equal(n[1], [0, 1, 0])


@pytest.fixture
def scene(tmp_path):
    root = tmp_path / "take"
    root.mkdir()
    names = ["Hips", "Chest", "Tail", "Foot.L", "Foot.R"]
    write(
        root / "skeleton.json",
        dict(
            names=names,
            parent=[-1, 0, 0, 0, 0],
            rest=[[0, 0, 0], [0, 0.02, 0], [0.011, 0, 0], [0.1, 0, 0], [-0.1, 0, 0]],
            chains={"tip": ["Tail"]},
        ),
    )
    verts, faces, parts, labels, joints = [], [], [], [], []

    def add(label, points, triangles, bone):
        faces.extend(np.asarray(triangles) + len(verts))
        parts.extend([len(labels)] * len(points))
        labels.append(label)
        joints.extend([[bone]] * len(points))
        verts.extend(points)

    add("body", BOX, FACES, 0)
    add("joint", BOX + [0, 0.03, 0], FACES, 1)
    groups = {}
    panel = np.array(
        [[0.011, -0.003, -0.003], [0.011, 0.003, -0.003], [0.011, 0.003, 0.003], [0.011, -0.003, 0.003]]
    )
    for i in range(5):
        name = f"panel{i}"
        add(name, panel + [0, i * 0.001, 0], [[0, 1, 2], [0, 2, 3]], 2 if not i else 0)
        groups[name] = dict(parts=[name], receivers=["a", "b"] if i < 2 else ["a"])
    groups["panel0"]["chains"] = ["tip"]
    for k in (3, 4):
        add(names[k], [[0.1, 0, 0], [0.1, 0.01, 0], [0.1, 0, 0.01]], [[0, 1, 2]], k)
    np.savez(
        root / "model.npz",
        vertices=verts,
        faces=faces,
        part=parts,
        part_names=labels,
        joints=joints,
        weights=np.ones((len(verts), 1)),
    )
    poses = np.tile(np.eye(4), (6, len(names), 1, 1))
    for i in range(len(poses)):
        c, s = np.cos(i / 10), np.sin(i / 10)
        poses[i, :3, :2, :2] = [[c, -s], [s, c]]
        poses[i, :3, 0, 3] = i * 0.001
    np.savez(root / "poses.npz", matrices=poses, fps=[24, 1], names=names)
    write(root / "manifest.json", dict(schema_version=MANIFEST, files=hashes(root), accepted=False))
    plan = tmp_path / "contact.json"
    write(
        plan,
        dict(
            schema_version="daedalus-contact/0.1",
            receivers={"a": dict(parts=["body"], bone="Hips"), "b": dict(parts=["joint"], bone="Chest")},
            groups=groups,
        ),
    )
    return root, plan


def test_contact_determinism_and_independent_surface_check(scene, tmp_path, monkeypatch, capsys):
    root, plan = scene
    first, second = tmp_path / "a", tmp_path / "b"
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    monkeypatch.setattr(workers, "available_memory", lambda: 2**32)
    for j, output in enumerate((first, second), 1):
        assert (
            cli.main(
                ["contact", str(root), str(plan), str(output), "--jobs", str(j), "--cache", str(tmp_path / "cache")]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["workers"] == j
    assert hashes(first) == hashes(second)
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2
    result = read(first / "contact.json")
    assert result["accepted"] is False and len(result["groups"]) == 5
    with np.load(first / "poses.npz") as a, np.load(root / "poses.npz") as b:
        assert np.array_equal(a["matrices"][:, :2], b["matrices"][:, :2])
        assert not np.array_equal(a["matrices"][:, 2], b["matrices"][:, 2])
    before = preflight(root, tmp_path / "before", surface_plan=plan)
    assert before["status"] == "fail" and before["checks"][0]["metrics"]["max_mm"] == pytest.approx(9.0)
    options = dict(poses=first / "poses.npz", cloth=first / "cloth.npz", surface_plan=plan, sample_mm=1.5)
    after = preflight(root, tmp_path / "after", **options)
    assert after["profile"] == "surface" and after["images_opened"] == 0 and not after["accepted"]
    assert after["status"] == "incomplete"
    check = after["checks"][0]
    assert check["status"] == "pass" and len(check["metrics"]["pairs"]) == 7
    assert check["metrics"]["max_mm"] <= 1.0
    assert min(pair["samples"] for pair in check["metrics"]["pairs"]) > 100
    assert preflight(root, tmp_path / "other", **options) == after
    assert not list(root.glob("*.png"))


def test_coupling_and_invalid_offsets_are_rejected(scene, tmp_path):
    root, plan = scene
    data = read(plan)
    data["groups"]["panel1"]["parts"] = ["panel0"]
    write(plan, data)
    with pytest.raises(ValueError, match="disjoint"):
        contact(root, plan, tmp_path / "forbidden")
    np.savez(tmp_path / "bad.npz", ids=[2, 2], offsets=np.zeros((6, 2, 3)))
    with pytest.raises(ValueError, match="cloth"):
        preflight(root, tmp_path / "bad", cloth=tmp_path / "bad.npz")


def test_support_dead_time_and_energy_in_surface_mode(scene, tmp_path):
    root, plan = scene
    beats = tmp_path / "beats.json"
    write(beats, [0, 5])
    with np.load(root / "poses.npz") as data:
        poses = data["matrices"]
    poses[:] = np.eye(4)
    poses[4, 3:, 2, 3] = 0.01
    poses[5, 1, 0, 3] = 2.0
    poses[5, 1, :2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    path = tmp_path / "jump.npz"
    np.savez(path, matrices=poses, fps=24)
    result = preflight(root, tmp_path / "check", poses=path, beats=beats, surface_plan=plan, max_deg_s=1200)
    rows = {r["check"]: r for r in result["checks"]}
    assert rows["motion_limits"]["status"] == "fail"
    assert rows["motion_limits"]["problems"][-1]["mean_energy_j_kg"] > 50
    assert rows["motion_limits"]["problems"][-1]["peak_deg_s"] > 1200
    motion = rows["grounding_and_motion"]
    assert motion["status"] == "fail" and motion["metrics"]["unsupported_runs"] == [[4, 4]]
    assert motion["metrics"]["motion"]["dead_intervals"]


def test_surface_samples_include_panel_interior():
    tri = np.array([[0.0, 0, 0], [0.012, 0, 0], [0, 0.012, 0]])
    points = np.concatenate(list(samples(tri, np.array([[0, 1, 2]]), 1.0)))
    assert len(points) > 100
    assert np.allclose(points.sum(axis=1).max(), 0.012)


def test_open_ends_need_explicit_enclosure_and_two_bounded_axes(tmp_path):
    # Remove the caps. The sides still bracket the centre on X and Y.
    tri = BOX[FACES[4:]] * 1000
    with pytest.raises(ValueError, match="closed"):
        Grid.build(tri)
    grid = Grid.build(tri, 2, tmp_path, enclosure="two_axes")
    d, _ = grid.query(np.array([[0, 0, 0], [0, 0, 22], [500, 0, 0]]))
    assert d[0] < -17 and d[1] > 0 and np.isinf(d[2])
    # Two parallel planes can bracket only one direction.
    with pytest.raises(ValueError, match="two axes"):
        Grid.build(BOX[FACES[:4]] * 1000, 2, tmp_path, enclosure="two_axes")


def test_articulated_support_tracks_a_surface_moving_away_from_its_carrier(tmp_path):
    from daedalus.physics.contact import _Field

    grid = Grid.build(1000 * BOX[FACES], 2, tmp_path)
    pose = np.tile(np.eye(4), (2, 1, 1))
    pose[1, 0, 3] = 0.1
    bind = BOX, np.ones((len(BOX), 1), int), np.ones((len(BOX), 1))
    skin = _Field(0, np.zeros(3), grid, bind, pose)
    rest = _Field(0, np.zeros(3), grid, None, pose)
    probe = np.array([[0.116, 0.0, 0.0], [0.016, 0.0, 0.0]])
    d, n = skin.query(probe, 3)
    assert d[0] == pytest.approx(-4, abs=1.1)
    assert np.allclose(n[0], [1, 0, 0])
    assert np.isinf(d[1])
    assert np.isinf(rest.query(probe, 3)[0][0])


def test_panel_witnesses_repel_an_intersecting_face_with_free_corners():
    from daedalus.physics.contact import _Field, _push

    grid = Grid.build(1000 * BOX[FACES], 2)
    carrier = _Field(0, np.zeros(3), grid, None, np.eye(4)[None])
    triangles = np.array([[0, 1, 2]])
    x = np.array([[0.015, -0.04, -0.04], [0.015, 0.04, -0.04], [0.015, 0, 0.08]])
    assert not _push(x, [carrier], 1, 0)[0].any()
    moved, _, after = _push(x, [carrier], 1, 0, triangles)
    assert moved[:, 0].min() > 0.003 and after < 0.01


def test_outer_shell_needs_two_finite_crossings(tmp_path):
    tri = BOX[FACES] * 1000
    # A seam between nested shells remains within the same support.
    pair = np.concatenate((tri, tri * 0.8))
    volume = Grid.build(pair, 2, tmp_path, enclosure="outer_shell")
    assert volume.key != Grid.build(pair, 2, tmp_path, enclosure="two_axes").key
    d, _ = volume.query(np.array([[17.0, 0, 0], [60.0, 0, 0]]))
    assert d[0] < 0 and np.isinf(d[1])
    with pytest.raises(ValueError, match="bounded"):
        Grid.build(tri[:2], 2, enclosure="outer_shell")


def test_skinned_two_pass_cache_and_panel_are_order_invariant(scene, tmp_path, monkeypatch):
    take, plan = scene
    config = read(plan)
    config["receivers"]["a"].update(skin_step_mm=3, enclosure="outer_shell")
    config["groups"]["panel1"]["panel"] = True
    write(plan, config)
    monkeypatch.setattr(workers, "available_memory", lambda: 2**32)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    for jobs in (2, 1):
        contact(take, plan, tmp_path / f"run{jobs}", jobs=jobs, cache=tmp_path / "cache")
    assert hashes(tmp_path / "run1") == hashes(tmp_path / "run2")
    config["receivers"]["a"]["skin_step_mm"] = 0
    write(plan, config)
    with pytest.raises(ValueError, match="skin_step_mm"):
        contact(take, plan, tmp_path / "invalid")
