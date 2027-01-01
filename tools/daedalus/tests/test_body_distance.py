"""Closed boxes and flat panels, independent of the drawing engine."""

import json
import os

import numpy as np
import pytest

from daedalus import api, cli, workers
from daedalus.contract import MANIFEST, digest, hashes, read, write
from daedalus.physics.body_distance import BAND, Grid, reliable_clearance, smooth_min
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
    second = Grid.build(mesh, 1.8, tmp_path)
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
        Grid.build(mesh[:-1], 1.8)
    with pytest.raises(ValueError, match="outwards"):
        Grid.build(mesh[:, ::-1], 1.8)
    for invalid in (0.1, 1.80001, 2.0, True, float("nan")):
        with pytest.raises(ValueError, match="grid_mm"):
            Grid.build(mesh, invalid, tmp_path)


def horn(turn=0.0, radius=4.0, length=30.0, sides=10):
    """A closed cone in mm whose tip narrows below one grid cell."""
    angle = np.arange(sides) * 2 * np.pi / sides
    points = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), np.zeros(sides)))
    points = np.vstack((points, [[0, 0, 0], [0, 0, length]]))
    side = np.arange(sides)
    after = np.roll(side, -1)
    cone = np.column_stack((side, after, np.full(sides, sides + 1)))
    base = np.column_stack((after, side, np.full(sides, sides)))
    c, s = np.cos(turn), np.sin(turn)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return points[np.vstack((cone, base))] @ rotation.T, rotation


@pytest.mark.parametrize("pitch", [1.0, 1.5, 1.7, 1.8])
def test_sites_beside_a_closed_surface_keep_the_exact_triangle_distance(pitch):
    from daedalus.recast.samples import _distance

    box = BOX[FACES] * 1000
    for overlaps, tri in enumerate((horn(0.4)[0], np.concatenate((box, box * [0.2, 0.2, 1.3])))):
        grid = Grid.build(tri, pitch)
        # Select sites by the independent reference, including a missed tip
        # even if the approximate grid reports it to be far from the surface.
        index = np.indices(grid.distance.shape).reshape(3, -1).T
        points = grid.origin + index * pitch
        exact = np.full(len(points), np.inf)
        for face in tri:
            np.minimum(exact, _distance(points, np.broadcast_to(face, (len(points), 3, 3))), out=exact)
        value = grid.distance.ravel()
        beside = exact < BAND * pitch - 1e-6
        if overlaps:
            # Overlapping shells hide some faces. Test the exterior independently.
            outside = np.any(abs(points) > 20, axis=1) & np.any(abs(points) > [4, 4, 26], axis=1)
            assert (value[outside] >= 0).all()
            beside &= outside
        assert beside.sum() > 500
        np.testing.assert_allclose(abs(value[beside]), exact[beside], rtol=0, atol=1e-5)


def test_collapsed_grid_piece_uses_the_surviving_edge():
    from daedalus.physics.body_distance import _surface

    # In cell coordinates two corners can round to the same point.
    piece = np.array([[[4.0, 4, 4], [4, 4, 4], [4, 4, 6]]])
    with np.errstate(divide="raise", invalid="raise"):
        near = _surface(piece, (11, 11, 11))
    assert near[4, 4, 5] == 0 and near[6, 4, 5] == 2 and near[4, 4, 7] == 1
    assert np.isinf(near[0, 4, 5])


@pytest.mark.parametrize("pitch", [1.0, 1.5, 1.7, 1.8])
def test_a_point_inside_a_tip_is_never_reported_as_clear(pitch):
    from daedalus.physics.contact import _Field, _push

    rng = np.random.default_rng(4)
    height = rng.uniform(0, 1, 4000)
    spread, angle = np.sqrt(rng.uniform(0, 0.8, 4000)), rng.uniform(0, 2 * np.pi, 4000)
    inside = np.column_stack((spread * np.cos(angle), spread * np.sin(angle))) * 4 * (1 - height)[:, None]
    inside = np.column_stack((inside, 30 * height))
    limit = reliable_clearance(pitch)
    for turn in (0.0, 0.4, 0.9):
        tri, rotation = horn(turn)
        grid = Grid.build(tri, pitch)
        points = inside @ rotation.T
        assert grid.query(points)[0].max() <= limit
        carrier = _Field(0, np.zeros(3), grid, None, np.eye(4)[None])
        shift = _push(points / 1000, [carrier], max(1.5, 0.875 * pitch), 0)[0]
        assert np.linalg.norm(shift, axis=1).min() > 0


def test_buried_faces_do_not_make_the_union_of_two_shells_shallow():
    box = BOX[FACES] * 1000
    grid = Grid.build(np.concatenate((box, box + [15.0, 0, 0])), 1.8)
    # The right face of the first box lies 15 mm deep in the second one.
    depth, _ = grid.query(np.array([[19.0, 0, 0], [20.0, 0, 0], [21.0, 0, 0]]))
    assert np.all(depth < -13)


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


def test_report_says_whether_the_clearance_covers_the_grid(scene, tmp_path, capsys):
    root, plan = scene
    config = read(plan)
    args = ["contact", str(root), str(plan)]

    def margin(name, **changes):
        write(plan, dict(config, **changes))
        assert cli.main([*args, str(tmp_path / name)]) == 0
        report = read(tmp_path / name / "contact.json")
        assert json.loads(capsys.readouterr().out)["margin_covered"] is report["margin"]["covered"]
        return report["margin"]

    default = margin("default")
    assert default["covered"] and default["approximate_receivers"] == []
    assert default["clearance_mm"] == 1.5 and default["needed_mm"] == pytest.approx(1.5 * 3**0.5 / 2)
    assert margin("fine", grid_mm=1)["clearance_mm"] == 1.5
    assert margin("fine-enough", grid_mm=1.7, clearance_mm=1.5)["covered"]
    largest = margin("largest", grid_mm=1.8)
    assert largest["covered"] and largest["clearance_mm"] == pytest.approx(1.575)
    short = margin("short", grid_mm=1.8, clearance_mm=1.5)
    assert not short["covered"] and short["clearance_mm"] == 1.5
    assert not margin("boundary", clearance_mm=default["needed_mm"])["covered"]
    receivers = dict(config["receivers"], b=dict(config["receivers"]["b"], skin_step_mm=3))
    skinned = margin("skinned", receivers=receivers)
    assert not skinned["covered"] and skinned["approximate_receivers"] == ["b"]
    for mode in ("two_axes", "outer_shell"):
        receivers = dict(config["receivers"], a=dict(config["receivers"]["a"], enclosure=mode))
        opened = margin(mode, receivers=receivers)
        assert not opened["covered"] and opened["approximate_receivers"] == ["a"]


@pytest.mark.parametrize("project_keys", [False, True])
def test_gate_pipeline_checks_the_corrected_motion(scene, tmp_path, project_keys):
    take, plan = scene
    output = tmp_path / "corrected"
    gate = api.PreflightRequest(take, tmp_path / "report.json", surface_plan=plan)
    key_request = None
    if project_keys:
        matrix = np.eye(4)
        matrix[2, 3] = 2
        camera = dict(matrix=matrix.tolist(), focal_px=200, principal_px=[100, 70], distance_m=2, dancer=[0, 0, 0])
        frames = [dict(camera, T=i + 1) for i in range(6)]
        write(
            tmp_path / "camera.json",
            dict(schema_version="model3d-cameras/0.1", fps=24, resolution=[200, 140], frames=frames),
        )
        project = tmp_path / "project.json"
        write(project, dict(schema_version="daedalus-inbetween/0.3", camera="camera.json"))
        key_request = api.InbetweenPlanRequest(take, project, tmp_path / "schedule")
    result = api.run_motion_gate_pipeline(api.ContactRequest(take, plan, output), gate, inbetween_req=key_request)
    checked = result["preflight"]
    assert checked["status"] == "incomplete"  # No beat or iris measurements.
    assert result["technical_pass"] is checked["technical_pass"] is False and result["accepted"] is False
    assert checked["checks"][0]["status"] == "pass"
    assert checked["inputs"]["poses"]["sha256"] == digest(output / "poses.npz") != digest(take / "poses.npz")
    assert checked["inputs"]["cloth"]["sha256"] == digest(output / "cloth.npz")
    assert gate.poses is gate.cloth is gate.keys is None
    if project_keys:
        keys = tmp_path / "schedule/keys.json"
        assert checked["inputs"]["keys"]["sha256"] == digest(keys)
        assert read(keys)["sha256"]["poses"] == checked["inputs"]["poses"]["sha256"]
        assert checked["inputs"]["camera"]["sha256"] == digest(tmp_path / "camera.json")
    else:
        assert result["inbetween"] is None


def test_gate_pipeline_respects_explicit_poses_and_rejects_mixed_takes(scene, tmp_path):
    take, plan = scene
    request = api.ContactRequest(take, plan, tmp_path / "corrected")
    with pytest.raises(ValueError, match="same take"):
        api.run_motion_gate_pipeline(request, api.PreflightRequest(tmp_path / "other", tmp_path / "report"))
    assert not request.target.exists()
    original = api.PreflightRequest(take, tmp_path / "report", poses=take / "poses.npz", surface_plan=plan)
    result = api.run_motion_gate_pipeline(request, original)
    assert result["technical_pass"] is False
    assert result["preflight"]["checks"][0]["metrics"]["max_mm"] == pytest.approx(9.0)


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
    grid = Grid.build(tri, 1.8, tmp_path, enclosure="two_axes")
    d, _ = grid.query(np.array([[0, 0, 0], [0, 0, 22], [500, 0, 0]]))
    assert d[0] < -17 and d[1] > 0 and np.isinf(d[2])
    # Two parallel planes can bracket only one direction.
    with pytest.raises(ValueError, match="two axes"):
        Grid.build(BOX[FACES[:4]] * 1000, 1.8, tmp_path, enclosure="two_axes")


def test_articulated_support_tracks_a_surface_moving_away_from_its_carrier(tmp_path):
    from daedalus.physics.contact import _Field

    grid = Grid.build(1000 * BOX[FACES], 1.8, tmp_path)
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

    grid = Grid.build(1000 * BOX[FACES], 1.8)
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
    volume = Grid.build(pair, 1.8, tmp_path, enclosure="outer_shell")
    assert volume.key != Grid.build(pair, 1.8, tmp_path, enclosure="two_axes").key
    d, _ = volume.query(np.array([[17.0, 0, 0], [60.0, 0, 0]]))
    assert d[0] < 0 and np.isinf(d[1])
    with pytest.raises(ValueError, match="bounded"):
        Grid.build(tri[:2], 1.8, enclosure="outer_shell")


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


def test_contact_limits_are_in_the_ledger_and_reprojected_bones_get_fresh_cloth(scene, tmp_path):
    take, plan = scene
    first, hot = tmp_path / "first", tmp_path / "hot"
    config = read(plan)
    write(plan, dict(config, motion_limits=True))
    initial = api.run_contact(api.ContactRequest(take, plan, first))
    assert initial["motion_limits"]["clamped_intervals"] == 0
    repeated = contact(take, plan, hot, reuse=first, max_deg_s=2160)
    assert repeated["reused_chunks"] == 5 and hashes(first) == hashes(hot)
    bounded = tmp_path / "bounded"
    limit = 0.0003  # the uncorrected track fits, the chain pushed out of the receiver does not
    result = api.run_contact(api.ContactRequest(take, plan, bounded, reuse=hot, max_energy=limit))
    assert result["reused_chunks"] == 0 and result["computed_chunks"] == 5
    assert result["motion_limits"]["post_clamped_intervals"] > 0
    assert read(bounded / "contact.json")["motion_limits"] == result["motion_limits"]
    report = preflight(
        take,
        tmp_path / "checked",
        poses=bounded / "poses.npz",
        cloth=bounded / "cloth.npz",
        surface_plan=plan,
        max_energy=limit,
    )
    checks = {c["check"]: c for c in report["checks"]}
    assert checks["motion_limits"]["status"] == checks["surface_contacts"]["status"] == "pass"
    assert checks["motion_limits"]["metrics"]["max_mean_energy_j_kg"] <= limit
    restored = tmp_path / "restored"
    contact(take, plan, restored, reuse=bounded, max_energy=limit)
    assert hashes(restored) == hashes(bounded)


def test_contact_reuses_one_pool_but_not_the_old_poses_after_clamping(scene, tmp_path, monkeypatch):
    take, plan = scene
    write(plan, dict(read(plan), motion_limits=True))
    monkeypatch.setattr(workers, "available_memory", lambda: 2**32)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    opened = []
    pool = workers.pool
    writes = []
    mapped = workers.mapped

    def save(folder, arrays):
        writes.append(set(arrays))
        return mapped(folder, arrays)

    def record(count, start):
        opened.append(count)
        return pool(count, start)

    monkeypatch.setattr(workers, "pool", record)
    monkeypatch.setattr(workers, "mapped", save)
    for jobs in (1, 2):
        result = contact(
            take, plan, tmp_path / f"pass{jobs}", jobs=jobs, max_energy=0.0003, cache=tmp_path / "cache"
        )
        assert result["motion_limits"]["post_clamped_intervals"] > 0
    assert opened == [2]
    assert len(writes) == 2 and "rest" in writes[0] and writes[1] == {"matrices"}
    assert hashes(tmp_path / "pass1") == hashes(tmp_path / "pass2")


def test_contact_worker_failure_cleans_both_passes_and_does_not_publish(scene, tmp_path, monkeypatch):
    take, plan = scene
    write(plan, dict(read(plan), motion_limits=True))
    monkeypatch.setattr(workers, "available_memory", lambda: 2**32)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    mapped = workers.mapped
    files = []
    before = [os.environ.get(key) for key in workers.VARIABLES]

    def missing_second_pose(folder, arrays):
        paths = mapped(folder, arrays)
        files.append(paths["matrices"])
        if len(files) == 2:
            paths["matrices"] = tmp_path / "missing.npy"
        return paths

    monkeypatch.setattr(workers, "mapped", missing_second_pose)
    with pytest.raises(FileNotFoundError):
        contact(take, plan, tmp_path / "failed", jobs=2, max_energy=0.0003, cache=tmp_path / "cache")
    assert len(files) == 2 and all(not p.parent.exists() for p in files)
    assert not (tmp_path / "failed").exists()
    assert [os.environ.get(key) for key in workers.VARIABLES] == before


def test_reuse_requires_verified_bytes_and_skips_grid_bakes(scene, tmp_path, monkeypatch):
    take, plan = scene
    ref = tmp_path / "first"
    initial = contact(take, plan, ref)
    assert initial["computed_chunks"] == 5
    assert read(ref / "contact.json")["grid_mm"] == 1.5

    def unexpected(*args, **kw):
        pytest.fail("cache hit baked a receiver")

    monkeypatch.setattr(Grid, "build", unexpected)
    hot = tmp_path / "hot"
    result = contact(take, plan, hot, reuse=ref)
    assert result["computed_chunks"] == 0 and result["reused_chunks"] == 5
    assert hashes(hot) == hashes(ref)
    config = read(plan)
    write(plan, dict(config, grid_mm=2))
    with pytest.raises(ValueError, match="grid_mm"):
        contact(take, plan, tmp_path / "coarse", reuse=ref)
    with pytest.raises(ValueError, match="grid_mm"):
        preflight(take, tmp_path / "coarse-report", surface_plan=plan)
    write(plan, config)
    path = ref / "cloth.npz"
    path.write_bytes(path.read_bytes() + b"stale")
    with pytest.raises(ValueError, match="hash mismatch"):
        contact(take, plan, tmp_path / "stale", reuse=ref)


def test_resolved_driver_windows_cover_lead_and_preroll_only():
    from daedalus.physics.ledger import identities, windows

    fps = (30000, 1001)
    track = np.tile(np.eye(4), (330, 3, 1, 1))

    def index(joint, dynamic):
        return {span.first: key for span, key in identities(track, np.array([joint]), fps, "test", dynamic)}

    reference = index(1, True)
    stat = index(1, False)
    track[151, 1, 0, 3] = 0.03
    assert [f for f, k in index(1, True).items() if reference[f] != k] == [120, 150, 180, 210, 240]
    assert [f for f, k in index(1, False).items() if stat[f] != k] == [150]
    fixed = index(2, True)
    track[151, 1, 0, 3] = 0.0
    assert index(2, True) == fixed
    cuts = list(windows(3040, fps, dynamic=True))
    assert (cuts[100].warm, cuts[100].first, cuts[100].stop, cuts[100].end) == (2908, 2998, 3027, 3040)


@pytest.mark.parametrize("clock", [(30, 1), (30000, 1001), (24000, 1001), (24, 1)])
def test_changed_input_envelope_is_safe_at_subsecond_and_end_boundaries(clock):
    from daedalus.physics.ledger import windows

    rate, den = clock
    spans = list(windows(371, clock, dynamic=True))
    for t in range(371):
        affected = [s for s in spans if s.warm <= t < s.end]
        # Express the inverse read interval on the rational clock, without frame rounding.
        starts = [s.first * den // rate for s in affected]
        assert starts == [s for s in range(len(spans)) if (s - 3) * rate <= t * den < (s + 2) * rate]
        assert (t - affected[0].first) * den <= 2 * rate
        assert (affected[-1].stop - 1 - t) * den <= 4 * rate
    # A change just before 6 s affects the 4 s chunk, earlier than t-1.
    t = (6 * rate - 1) // den
    first = min(s.first for s in spans if s.warm <= t < s.end)
    assert first == (4 * rate + den - 1) // den and (t - first) * den > rate


def test_partial_contact_hits_match_clean_output_and_untouched_group(scene, tmp_path, monkeypatch):
    root, plan = scene
    with np.load(root / "poses.npz") as z:
        m = np.tile(z["matrices"], (4, 1, 1, 1))
    path = tmp_path / "pose.npz"
    np.savez(path, matrices=m, fps=[8, 1])
    ref = tmp_path / "first"
    assert contact(root, plan, ref, poses=path)["computed_chunks"] == 15
    m[10, 1, 0, 3] += 0.009
    np.savez(path, matrices=m, fps=[8, 1])
    monkeypatch.setattr(workers, "available_memory", lambda: 2**32)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    result = contact(root, plan, tmp_path / "second", poses=path, reuse=ref, jobs=2)
    assert (result["reused_chunks"], result["computed_chunks"]) == (13, 2)
    contact(root, plan, tmp_path / "clean", poses=path)
    assert hashes(tmp_path / "second") == hashes(tmp_path / "clean")


def numeric_rig(tmp_path):
    from daedalus.coords import Coords
    from daedalus.craft.pieces import Frame
    from daedalus.craft.sway import LONG_HAIR, Sway
    from daedalus.recast.rig import snapshot
    from daedalus.rig.skeleton import humanoid

    coords = Coords(0.005, 346)
    sway = Sway(Frame(coords), settle=0, rate=240)
    for i, n in enumerate(("Head", "Hand.L")):
        sway.chain(
            f"spring{i}", [[i * 12.0, 30, 25], [i * 12.0, 32, 60], [i * 12.0, 36, 100]], n, LONG_HAIR, follow=n
        )
    sway.bar("body", "Head", (0, 0, 156), (0, 0, 145), 3.0)
    sk = sway.grow(humanoid(coords, {}))
    take = tmp_path / "numeric"
    take.mkdir()
    write(take / "skeleton.json", sk.record())
    snapshot(take, sk, sway)
    points = np.vstack([BOX, [[0.014, 0, 0], [0.012, 0.006, 0], [0.011, 0, 0.006]]])
    joints = np.array([sk.index("Hips")] * 8 + [sk.index("Hand.L")] * 3)
    np.savez(
        take / "model.npz",
        vertices=points,
        part=np.array([0] * 8 + [1] * 3),
        part_names=["box", "panel"],
        joints=joints[:, None],
        weights=np.ones((11, 1)),
        faces=np.vstack([FACES, [8, 9, 10]]),
    )
    write(take / "manifest.json", dict(schema_version=MANIFEST, files=hashes(take), accepted=False))
    plan = tmp_path / "plan.json"
    write(
        plan,
        dict(
            schema_version="daedalus-contact/0.1",
            receivers={"box": dict(parts=["box"], bone="Hips")},
            groups={"cloth": dict(parts=["panel"], receivers=["box"])},
        ),
    )
    return sk, take, plan


def test_target_relay_selects_connected_components_without_shared_mutable_state(tmp_path, monkeypatch):
    from daedalus.exporters.terpsichore import TARGET

    sk, take, plan = numeric_rig(tmp_path)
    rest = np.vstack([np.zeros(3), [sk.rest[sk.index(n)] for n in TARGET[1:]]])
    points = np.tile(rest, (8, 1, 1))
    mat = np.tile(np.eye(4), (8, len(TARGET), 1, 1))
    source = tmp_path / "target.npz"
    np.savez(source, names=TARGET, points=points, mat=mat)
    with pytest.raises(ValueError, match="clock"):
        contact(take, plan, tmp_path / "err", motion=source)
    monkeypatch.setattr(workers, "available_memory", lambda: 2**32)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    kw = dict(motion=source, motion_fps=[24, 1])
    first = tmp_path / "first"
    assert contact(take, plan, first, jobs=2, **kw)["computed_chunks"] == 3
    old = read(first / "contact.json")["relay"]
    assert len(old["motion"]) == 2
    assert contact(take, plan, tmp_path / "identical", reuse=first, **kw)["reused_chunks"] == 3
    assert hashes(first) == hashes(tmp_path / "identical")
    j = TARGET.index("Hand.L")
    mat[4, j, 1, 3] += 0.012
    points[4, j, 1] += 0.012
    np.savez(source, names=TARGET, points=points, mat=mat)
    after = tmp_path / "after"
    edited = contact(take, plan, after, reuse=first, **kw)
    assert edited["computed_chunks"] == 2 and edited["reused_chunks"] == 1
    fresh = read(after / "contact.json")["relay"]
    assert [
        i
        for i, (a, b) in enumerate(zip(old["motion_frame_sha256"], fresh["motion_frame_sha256"], strict=True))
        if a != b
    ] == [4]
    contact(take, plan, tmp_path / "reference", jobs=2, **kw)
    assert hashes(after) == hashes(tmp_path / "reference")
    with np.load(first / "integration.npz") as before, np.load(after / "integration.npz") as new:
        assert not np.array_equal(before["matrices"][:, -2:], new["matrices"][:, -2:])
        assert np.array_equal(before["matrices"][:, -4:-2], new["matrices"][:, -4:-2])


@pytest.mark.parametrize("rigid", [False, True])
def test_actor_reader_and_cli_exclusive_inputs(tmp_path, rigid):
    from daedalus.physics.motion import ACTOR

    sk, take, plan = numeric_rig(tmp_path)
    if rigid:
        rig = read(take / "skeleton.json")
        rig.pop("sway")
        write(take / "skeleton.json", rig)
        (take / "recast.json").unlink()
        (take / "manifest.json").unlink()
        write(take / "manifest.json", dict(schema_version=MANIFEST, files=hashes(take), accepted=False))
    rest = np.array([sk.rest[sk.index(n)] for n in ACTOR])
    source = tmp_path / "motion.npz"
    np.savez(
        source,
        names=ACTOR,
        points=np.tile(rest, (4, 1, 1)),
        rest=rest,
        parent=[-1] + [0] * (len(ACTOR) - 1),
        rotations=np.tile(np.eye(3), (4, len(ACTOR), 1, 1)),
        fps=[24, 1],
    )
    target = tmp_path / "out"
    argv = ["contact", str(take), str(plan), str(target), "--motion", str(source)]
    assert cli.main([*argv, "--poses", str(source)]) != 0
    assert cli.main(argv) == 0
    assert len(read(target / "contact.json")["relay"]["motion_frame_sha256"]) == 4
    assert (target / "integration.npz").exists() is not rigid


def test_directed_panel_follows_rotating_receiver_and_invalidates_just_one_group(scene, tmp_path):
    root, plan = scene
    raw = read(plan)
    with np.load(root / "model.npz") as z:
        model = dict(z)
    # Two edges straddle the centre of a closed receiver. Independent
    # nearest normals will send them to opposite sides of the box.
    local = np.flatnonzero(model["part"] == model["part_names"].tolist().index("panel3"))
    model["vertices"][local, :2] = [[-0.008, -0.002], [0.008, -0.002], [0.008, 0.002], [-0.008, 0.002]]
    np.savez(root / "model.npz", **model)
    with np.load(root / "poses.npz") as z:
        poses = dict(z)
    poses["matrices"][-1, :3, :2, :2] = [[0, -1], [1, 0]]
    np.savez(root / "poses.npz", **poses)
    manifest = read(root / "manifest.json")
    manifest["files"] = {k: v for k, v in hashes(root).items() if k != "manifest.json"}
    write(root / "manifest.json", manifest)
    raw["groups"]["panel3"]["panel"] = True
    write(plan, raw)
    before, after = tmp_path / "local", tmp_path / "guided"
    contact(root, plan, before)

    def measure(folder):
        report = preflight(
            root,
            tmp_path / ("measure-" + folder.name),
            poses=folder / "poses.npz",
            cloth=folder / "cloth.npz",
            surface_plan=plan,
            sample_mm=2,
        )
        return report["checks"][0]["metrics"]["max_mm"]

    assert measure(before) > 5
    raw["groups"]["panel3"]["panel_axis"] = [2, 0, 0]
    write(plan, raw)
    summary = contact(root, plan, after, reuse=before)
    assert summary["computed_chunks"] == 1 and summary["reused_chunks"] == 4
    assert measure(after) < 1.0
    with np.load(after / "cloth.npz") as cloth:
        shifts = cloth["offsets"][:, np.isin(cloth["ids"], local)]
    assert np.all(shifts[0, :, 0] > 0) and np.all(shifts[-1, :, 1] > 0)
    assert np.allclose(shifts[-1, :, 0], 0, atol=1e-6)
    assert read(after / "contact.json")["groups"]["panel3"]["samples"][0]["before_mm"] > 5
    cold = tmp_path / "cold"
    contact(root, plan, cold)
    assert hashes(after) == hashes(cold)


@pytest.mark.parametrize(
    ("panel", "axis"), [(False, [1, 0, 0]), (True, [0, 0, 0]), (True, [1, 2]), (True, [True, 0, 0])]
)
def test_panel_axis_requires_a_direction_and_surface_correction(scene, tmp_path, panel, axis):
    root, plan = scene
    raw = read(plan)
    raw["groups"]["panel3"].update(panel=panel, panel_axis=axis)
    write(plan, raw)
    with pytest.raises(ValueError, match="panel_axis"):
        contact(root, plan, tmp_path / "rejected")


@pytest.mark.parametrize("step", [0, 1.5])
def test_compiled_surface_report_includes_every_sample_and_cloth_offset(scene, tmp_path, step):
    root, plan = scene
    corrected = tmp_path / "corrected"
    contact(root, plan, corrected)
    for index, options in enumerate(({}, dict(poses=corrected / "poses.npz", cloth=corrected / "cloth.npz"))):
        opts = dict(surface_plan=plan, sample_mm=step, **options)
        serial = preflight(root, tmp_path / f"reference-{index}", **opts)
        fast = preflight(root, tmp_path / f"fast-{index}", **opts, surface_backend="numba")
        preflight(root, tmp_path / f"replay-{index}", **opts, surface_backend="numba")
        assert hashes(tmp_path / f"fast-{index}") == hashes(tmp_path / f"replay-{index}")
        assert fast["accepted"] is False and serial["status"] == fast["status"]
        assert (fast["status"] == "fail") == (index == 0)
        expected, actual = (report["checks"][0]["metrics"] for report in (serial, fast))
        assert expected["backend"] == "numpy" and actual["backend"] == "numba"
        assert actual["max_mm"] == pytest.approx(expected["max_mm"], abs=1e-9)
        for a, b in zip(expected["pairs"], actual["pairs"], strict=True):
            assert a.pop("max_mm") == pytest.approx(b.pop("max_mm"), abs=1e-9)
            assert a == b


def test_compiled_surface_strictly_selects_the_requested_method(scene, tmp_path, capsys):
    root, plan = scene
    with pytest.raises(ValueError, match="surface-plan"):
        preflight(root, tmp_path / "missing", surface_backend="numba")
    with pytest.raises(ValueError, match="backend"):
        preflight(root, tmp_path / "invalid", surface_plan=plan, surface_backend="guess")
    args = [
        "preflight",
        str(root),
        str(tmp_path / "via-cli"),
        "--surface-plan",
        str(plan),
        "--surface-backend",
        "numba",
    ]
    assert cli.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["technical_pass"] and not report["accepted"]
    assert report["checks"][0]["metrics"]["backend"] == "numba"


def test_indexed_surface_handles_open_reversed_degenerate_and_overlapping_faces():
    from daedalus.preflight_kernel import Surface
    from daedalus.recast.samples import inside_mm

    x = np.arange(-4, 5) * 0.006
    points = np.array(np.meshgrid(x, x + 0.0003, x - 0.0002)).reshape(3, -1).T.copy()
    # Include vertex, edge, centre and points outside the last bin.
    points = np.vstack((points, BOX, BOX[FACES].mean(1), [0, 0, 0], [1.0, -1.0, 0]))
    box = BOX[FACES]
    c, s = np.cos(0.18), np.sin(0.18)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    meshes = [
        box,
        box @ rotation,
        box[:-2],
        box[:, ::-1],
        np.vstack((box, box[:, ::-1])),
        np.vstack((box, box * 0.3 + 0.002)),
        np.vstack((box, np.zeros((1, 3, 3)))),
        np.zeros((5, 3, 3)),
    ]
    for mesh in meshes:
        surface = Surface(np.ascontiguousarray(mesh))
        depths = inside_mm(points, mesh)
        np.testing.assert_allclose(surface.inside_mm(points), depths, rtol=0, atol=1e-9)
        np.testing.assert_allclose(surface.inside_mm(points[::2].copy()), depths[::2], rtol=0, atol=1e-9)


def test_projected_index_caps_the_working_set_when_many_triangles_span_the_grid():
    from daedalus.preflight_kernel import Surface

    mesh = np.tile(BOX[FACES], (128, 1, 1))
    surface = Surface(mesh)
    n, _, _, _, indices = surface.grid(0)
    assert n < int(np.sqrt(len(mesh))) and len(indices) <= max(32768, 16 * len(mesh))
    assert surface.inside_mm(np.array([[0.002, 0.0, 0.0]]))[0] == pytest.approx(18.0)


def test_refitted_support_matches_exhaustive_distances_and_resolves_ties():
    from daedalus.physics.contact_kernel import _boxes, _closest, support

    # Cross two limbs after building the rest-space permutation.
    i = np.arange(117)
    rest = np.column_stack((i % 13, i // 13, i % 5 / 3)).astype(float)
    indices = support(rest, np.ones((len(rest), 1), int), np.ones((len(rest), 1)))[-1]
    points = rest.copy()
    points[::2, 0] *= -1
    points[17] = points[2]
    boxes = _boxes(points, indices)
    assert np.array_equal(boxes[1, 0], points.min(axis=0))
    assert np.array_equal(boxes[1, 1], points.max(axis=0))
    stack, bounds = np.empty(64, np.int64), np.empty(64)
    for query in np.vstack([points[2], points + np.array([0.01, -0.017, 0.004])]):
        nearest = np.argmin(np.sum((points - query) ** 2, axis=1))
        for seed in (0, 17, 102):
            assert _closest(query, points, indices, boxes, stack, bounds, seed) == nearest


@pytest.mark.parametrize("join", [0.0, 2.0])
def test_compiled_grid_retains_finite_bounds_and_smooth_union(join):
    from daedalus.physics.contact import _distances, _Field
    from daedalus.physics.contact_kernel import Field, distances, support

    grid = Grid.build(BOX[FACES] * 1000, 1.8)
    pose = np.tile(np.eye(4), (2, 1, 1))
    c, s = np.cos(0.34), np.sin(0.34)
    pose[1, :2, :2] = [[c, -s], [s, c]]
    pose[1, :3, 3] = [0.01, 0.002, -0.003]
    joints = np.tile([0, 1], (len(BOX), 1))
    weights = np.tile([0.25, 0.75], (len(BOX), 1))
    bind = BOX, joints, weights
    center = np.zeros(3)
    standard = [_Field(0, center, grid, b, pose) for b in (None, bind)]
    fast = [Field(0, center, grid, b, pose) for b in (None, support(*bind))]
    p = np.linspace(-0.05, 0.05, 153)
    world = np.column_stack((p, 0.021 * np.cos(32 * p), 0.011 * np.sin(40 * p)))
    before = _distances(world, standard, 1.0, join)
    after = distances(world, fast, 1.0, join)
    assert np.isinf(after[0][0]) and np.isinf(after[0][-1])
    assert np.any(after[0] < 0)
    for a, b in zip(before, after, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


def test_tip_only_invalidates_users_of_its_bone(scene, tmp_path):
    root, plan = scene
    base, changed, clean = (tmp_path / n for n in ("no-tip", "changed", "clean"))
    contact(root, plan, base)
    config = read(plan)
    config["receivers"]["b"]["tip_spheres"] = [dict(center_mm=[21, -18.5, 1.5], radius_mm=1.5)]
    write(plan, config)
    result = contact(root, plan, changed, reuse=base)
    assert result["computed_chunks"] == 2 and result["reused_chunks"] == 3
    contact(root, plan, clean)
    assert hashes(changed) == hashes(clean)
    with np.load(base / "cloth.npz") as a, np.load(clean / "cloth.npz") as b:
        assert np.any(a["offsets"][:, :8] != b["offsets"][:, :8])
        np.testing.assert_array_equal(a["offsets"][:, 8:], b["offsets"][:, 8:])
    for tag, folder in (("old", base), ("new", clean)):
        report = preflight(
            root, tmp_path / tag, poses=folder / "poses.npz", cloth=folder / "cloth.npz", surface_plan=plan
        )
        pairs = report["checks"][0]["metrics"]["pairs"]
        sphere = [p for p in pairs if p["receiver"] == "b"]
        assert (max(p["tip_overlap_mm"] for p in sphere) > 0) == (tag == "old")
        assert (sum(p["tip_samples"] for p in sphere) > 0) == (tag == "old")
        assert all("tip_samples" not in p for p in pairs if p["receiver"] == "a")


def test_contact_backend_workers_and_reuse_are_isolated(scene, tmp_path, monkeypatch, capsys):
    import numba

    mask = numba.get_num_threads()
    root, plan = scene
    config = read(plan)
    config["receivers"]["a"]["skin_step_mm"] = 3
    config["receivers"]["a"]["tip_spheres"] = [dict(center_mm=[21, 1.5, 1.5], radius_mm=1.5)]
    config["groups"]["panel1"].update(panel=True, panel_axis=[1, 0, 0])
    write(plan, config)
    monkeypatch.setattr(workers, "available_memory", lambda: 4 * 1024**3)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    reference, first, second, hot = (tmp_path / name for name in ("reference", "first", "second", "hot"))
    contact(root, plan, reference)
    assert (
        cli.main(["contact", str(root), str(plan), str(first), "--backend", "numba", "--reuse", str(reference)])
        == 0
    )
    assert numba.get_num_threads() == mask
    stats = json.loads(capsys.readouterr().out)
    assert stats["computed_chunks"] == 5 and stats["reused_chunks"] == 0
    audit = read(first / "contact.json")
    assert audit["accepted"] is False and audit["backend"] == "numba"
    assert set(audit["runtime"]) == {"numba", "llvmlite"}
    assert contact(root, plan, second, backend="numba", jobs=2)["workers"] == 2
    assert contact(root, plan, hot, backend="numba", reuse=first)["reused_chunks"] == 5
    assert hashes(first) == hashes(second) == hashes(hot)
    for name in ("poses.npz", "cloth.npz"):
        with np.load(reference / name) as a, np.load(first / name) as b:
            for key in a.files:
                if a[key].dtype.kind == "f":
                    np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9)
                else:
                    assert np.array_equal(a[key], b[key])


def test_missing_accelerator_never_runs_a_different_backend(scene, tmp_path, monkeypatch):
    from importlib.metadata import PackageNotFoundError

    from daedalus.physics import contact as solver

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(solver, "version", missing)
    with pytest.raises(ValueError, match="fast extra"):
        contact(*scene, tmp_path / "out", backend="numba")
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="backend"):
        contact(*scene, tmp_path / "other", backend="unknown")
