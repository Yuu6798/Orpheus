"""別の形・別の面の割り方のメッシュどうしの対応（mesh.correspond）と、値の移し替え（mesh.transfer）。"""
import json

import numpy as np
import pytest
from m3d_parameters import validator
from model3d import contracts, correspondence
from model3d.io import ToolError, atomic_json
from model3d.mesh import Mesh


def tube(around, along, radius=.05, length=.6, x=0.0, part="arm", uv=False, flip=False):
    """z 方向の筒（四角形の面）。"""
    angle = 2 * np.pi * np.arange(around) / around
    height = np.linspace(0, length, along + 1)
    points = np.array([(x + radius * np.cos(a), radius * np.sin(a), z) for z in height for a in angle])
    faces = [[j * around + i, j * around + (i + 1) % around, (j + 1) * around + (i + 1) % around, (j + 1) * around + i] for j in range(along) for i in range(around)]
    faces = [face[::-1] for face in faces] if flip else faces
    coordinates = np.c_[points[:, 0], points[:, 2] / length] if uv else None
    return Mesh(points, faces, coordinates, parts={part: list(range(len(faces)))})


def joined(*meshes):
    points, faces, parts, base = [], [], {}, 0
    for mesh in meshes:
        for name, ids in mesh.parts.items():
            parts[name] = [i + len(faces) for i in ids]
        faces += [[i + base for i in face] for face in mesh.faces]
        points.append(mesh.vertices)
        base += mesh.vertex_count
    return Mesh(np.vstack(points), faces, parts=parts)


def bend_rig(mesh, length=.6):
    share = np.clip((mesh.vertices[:, 2] / length - .4) / .2, 0, 1)
    groups = {"upper": [[i, float(1 - w)] for i, w in enumerate(share) if w < 1], "lower": [[i, float(w)] for i, w in enumerate(share) if w > 0]}
    bones = [{"name": "upper", "parent": None}, {"name": "lower", "parent": "upper"}]
    return {"schema_version": "model3d-rig/0.1", "bones": bones,
            "weights": {"vertex_count": mesh.vertex_count, "topology_sha256": mesh.topology_hash(), "groups": groups}}


def weight_of(rig, name, count):
    out = np.zeros(count)
    for vertex, weight in rig["weights"]["groups"][name]:
        out[vertex] = weight
    return out


def test_nearest_on_surface_matches_a_dense_sampling_of_every_triangle():
    rng = np.random.default_rng(3)
    corners, points = rng.normal(size=(60, 3, 3)), rng.normal(size=(80, 3)) * 1.5
    index, where, distance = correspondence.nearest_on_surface(points, corners)
    grid = np.array([(1 - u - v, u, v) for u in np.linspace(0, 1, 41) for v in np.linspace(0, 1, 41) if u + v <= 1 + 1e-9])
    dense = np.linalg.norm(points[:, None, None] - np.einsum("gk,tkj->tgj", grid, corners)[None], axis=-1).min(2)
    assert (distance - dense.min(1)).max() < 1e-9 and (dense.min(1) - distance).max() < .08
    assert np.allclose(np.linalg.norm(np.einsum("ik,ikj->ij", where, corners[index]) - points, axis=1), distance)
    assert np.allclose(where.sum(1), 1) and where.min() > -1e-12


def test_nearest_on_surface_with_limits_matches_brute_force():
    rng = np.random.default_rng(5)
    corners = rng.normal(size=(700, 1, 3)) * 2 + rng.normal(size=(700, 3, 3)) * .2
    points = rng.normal(size=(900, 3)) * 2.5
    usable, within = rng.random((900, 700)) < .3, rng.random(900) * .5
    every = np.stack([np.linalg.norm(points - np.einsum("ki,ij->kj", correspondence.closest_on_triangles(points, *np.repeat(t[:, None], 900, 1)), t), axis=1)
                      for t in corners], 1)
    index, _, distance = correspondence.nearest_on_surface(points, corners)
    assert np.array_equal(index, every.argmin(1)) and np.allclose(distance, every.min(1), rtol=0, atol=1e-12)
    index, _, distance = correspondence.nearest_on_surface(points, corners, lambda ids, tris: usable[np.ix_(ids, tris)], within)
    masked = np.where(usable, every, np.inf)
    want = np.where(masked.min(1) <= within, masked.argmin(1), -1)
    assert np.array_equal(index, want) and 0 < (want >= 0).sum() < 900


def test_weights_and_uv_move_between_different_tessellations():
    donor, receiver = tube(24, 40, uv=True), tube(17, 23)
    mapping = correspondence.build(receiver, donor)                                 # 受け取る側を source に
    contracts.validate("correspondence", json.loads(json.dumps(mapping)))
    table = correspondence.Transfer(mapping, donor, receiver)
    moved, known = correspondence.transfer_weights(bend_rig(donor), table, donor, receiver)
    assert known.all() and table.direction == "gather"
    assert np.abs(weight_of(moved, "lower", receiver.vertex_count) - weight_of(bend_rig(receiver), "lower", receiver.vertex_count)).max() < .06
    uv, _ = table.values(donor.uv)
    assert np.abs(uv[:, 1] - receiver.vertices[:, 2] / .6).max() < 1e-9


def test_the_other_direction_leaves_unreached_vertices_undecided():
    donor, receiver = tube(8, 6), tube(24, 40)
    mapping = correspondence.build(donor, receiver)                                 # 粗い側が source: 細かい側に届かない頂点が残る
    table = correspondence.Transfer(mapping, donor, receiver)
    moved, known = correspondence.transfer_weights(bend_rig(donor), table, donor, receiver)
    assert table.direction == "scatter" and 0 < known.sum() < receiver.vertex_count
    assert all(known[v] for pairs in moved["weights"]["groups"].values() for v, _ in pairs)


def test_roles_keep_a_sleeve_from_taking_the_nearer_body():
    body, sleeve = tube(24, 20, .05, x=0, part="body"), tube(24, 20, .05, x=.13, part="sleeve")
    donor = joined(body, sleeve)
    receiver = joined(tube(15, 12, .05, x=0, part="body"), tube(15, 12, .05, x=.08, part="sleeve"))   # 袖が体に食い込むほど近い
    mapping = correspondence.build(receiver, donor)
    faces = donor.triangles()[1]
    sleeve_faces = set(donor.parts["sleeve"])
    assert all((faces[p["target_face"]] in sleeve_faces) == (p["role"] == "sleeve") for p in mapping["points"])
    with pytest.raises(ToolError, match="目印"):                                    # 近いだけの対応は作らない
        correspondence.build(receiver, donor, roles=[{"name": "whole"}])
    with pytest.raises(ToolError, match="同じ名前の parts"):
        correspondence.build(tube(8, 4, part="a"), tube(8, 4, part="b"))


def test_landmarks_place_a_turned_and_scaled_copy():
    donor, receiver = tube(24, 40), tube(24, 40)
    angle = np.radians(70)
    turn = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]) * 1.7
    receiver.vertices = receiver.vertices @ turn.T + [1, 2, 3]
    picks = [0, 6, 24 * 40 + 3, 24 * 20 + 11]
    marks = [{"source": receiver.vertices[i].tolist(), "target": donor.vertices[i].tolist()} for i in picks]
    mapping = correspondence.build(receiver, donor, [{"name": "whole"}], marks, "similarity")
    assert max(p["distance"] for p in mapping["points"]) < 1e-9 and mapping["x_alignment"]["whole"]["landmark_error_max"] < 1e-9
    # 形の動き（こぶ）も、向きと大きさを直して移る
    shape = donor.copy()
    shape.vertices[:, 0] += .01 * np.exp(-((shape.vertices[:, 2] - .3) / .1) ** 2)
    moved, known = correspondence.transfer_shape(shape, correspondence.Transfer(mapping, donor, receiver), mapping, donor, receiver)
    assert known.all() and np.allclose(moved.vertices - receiver.vertices, (shape.vertices - donor.vertices) @ turn.T, atol=1e-9)
    with pytest.raises(ToolError, match="一直線"):
        correspondence.fit(donor.vertices[[0, 24, 48]], donor.vertices[[0, 24, 48]], "similarity")
    with pytest.raises(ToolError, match="裏返し"):
        correspondence.fit(donor.vertices[picks], donor.vertices[picks] * [-1, 1, 1], "affine")


def test_copies_with_the_same_faces_are_told_apart_by_their_shape():
    """面の割り方が同じで形だけ違う 2 つ: donor を source にした対応も、向きを取り違えないこと。決められなければ止める。"""
    donor, receiver = tube(12, 10, part="a"), tube(12, 10, part="a")
    receiver.vertices = receiver.vertices * [2, 2, 1] + [0, 0, .013]                 # 太く、縦に少しずれた写し
    shape = donor.copy()
    shape.vertices[:, 0] += .01
    for build, side in (((donor, receiver), "source"), ((receiver, donor), "target")):
        mapping = correspondence.build(*build, align="bounds", max_normal_deg=180)
        table = correspondence.Transfer(mapping, donor, receiver)
        assert table.direction == {"source": "scatter", "target": "gather"}[side]
        moved, known = correspondence.transfer_shape(shape, table, mapping, donor, receiver)
        assert known.any() and np.allclose((moved.vertices - receiver.vertices)[known], [.02, 0, 0], atol=1e-9)
        edited = receiver.copy()
        edited.vertices[0, 2] += .001                                                # 片方だけ形が変わっても、残りの片方で決まる
        assert correspondence.Transfer(mapping, donor, edited).direction == table.direction
        moved = donor.copy()
        moved.vertices[0, 2] += .001
        with pytest.raises(ToolError, match="donor_side"):
            correspondence.Transfer(mapping, moved, edited)
        assert correspondence.Transfer(mapping, moved, edited, donor_side=side).direction == table.direction
    same = correspondence.build(donor, donor.copy())
    with pytest.raises(ToolError, match="donor_side"):
        correspondence.Transfer(same, donor, donor.copy())
    other = tube(9, 7, part="a")
    with pytest.raises(ToolError, match="source の側と違います"):
        correspondence.Transfer(correspondence.build(other, donor), donor, other, donor_side="source")


def test_a_lining_is_matched_by_facing_and_reported_as_ambiguous():
    outer, inner = tube(24, 20, .052, part="cloth"), tube(24, 20, .050, part="cloth", flip=True)
    donor = Mesh(np.vstack([outer.vertices, inner.vertices]), outer.faces + [[i + outer.vertex_count for i in f] for f in inner.faces],
                 parts={"cloth": list(range(len(outer.faces) + len(inner.faces)))})
    receiver = tube(24, 20, .0505, part="cloth")                                    # 位置は裏地に近いが、外を向いている
    faces = donor.triangles()[1]
    mapping = correspondence.build(receiver, donor)
    assert all(faces[p["target_face"]] < len(outer.faces) for p in mapping["points"])
    assert min(p["ambiguity"] for p in mapping["points"]) == 1.0                    # 裏地の方が近いので、まぎらわしい
    blind = correspondence.build(receiver, donor, max_normal_deg=180)
    assert any(faces[p["target_face"]] >= len(outer.faces) for p in blind["points"])


def test_a_changed_mesh_is_refused():
    donor, receiver = tube(12, 10), tube(9, 7)
    mapping = correspondence.build(receiver, donor)
    with pytest.raises(ToolError, match="作り直して"):
        correspondence.Transfer(mapping, tube(12, 11), receiver)
    shape = tube(12, 11)
    with pytest.raises(ToolError, match="donor と違います"):
        correspondence.transfer_shape(shape, correspondence.Transfer(mapping, donor, receiver), mapping, donor, receiver)


def test_the_operations_run_from_a_recipe(tmp_path):
    from model3d import executor
    donor, receiver = tube(24, 40, uv=True), tube(17, 23)
    donor.save(tmp_path / "donor.json")
    receiver.save(tmp_path / "receiver.json")
    atomic_json(tmp_path / "rig.json", bend_rig(donor))
    steps = [{"id": "map", "operation": "mesh.correspond", "inputs": {"source": "$inputs.receiver", "target": "$inputs.donor"},
              "parameters": {"max_distance": .01}, "outputs": {"map": "map.json", "report": "map_report.json"}},
             {"id": "move", "operation": "mesh.transfer", "parameters": {"bones_per_vertex": 2, "donor_side": "target"},
              "inputs": {"map": "$steps.map.map", "donor": "$inputs.donor", "receiver": "$inputs.receiver", "rig": "$inputs.rig"},
              "outputs": {"rig": "rig_out.json", "mesh": "mesh_out.json", "report": "move.json"}},
             {"id": "check", "operation": "check.structure", "inputs": {"rig": "$steps.move.rig", "mesh": "$inputs.receiver"}, "outputs": {"report": "check.json"}}]
    atomic_json(tmp_path / "recipe.json", {"schema_version": "model3d-recipe/0.1", "name": "move", "steps": steps,
                                           "inputs": {name: {"path": f"{name}.json"} for name in ("donor", "receiver", "rig")}})
    result = executor.run_recipe(tmp_path / "recipe.json", tmp_path / "runs")
    assert result["status"] == "succeeded", result
    assert result["steps"]["move"]["observations"][0]["missing"] == {"rig": 0, "mesh": 0}


@pytest.mark.parametrize("operation, parameters, message", [
    ("mesh.correspond", {"wobble": 1}, "知らないパラメーター"),
    ("mesh.correspond", {"align": "magic"}, "align"),
    ("mesh.correspond", {"roles": [{"source": ["arm"]}]}, "roles"),
    ("mesh.correspond", {"roles": [{"name": "x", "source": ["leg"], "target": ["arm"]}]}, "無い部品"),
    ("mesh.correspond", {"landmarks": [{"source": [0, 0], "target": [0, 0, 0]}]}, "landmarks"),
    ("mesh.correspond", {"max_normal_deg": 200}, "max_normal_deg"),
    ("mesh.transfer", {"bones_per_vertex": 0}, "bones_per_vertex"),
    ("mesh.transfer", {"donor_side": "left"}, "donor_side"),
])
def test_bad_settings_stop_before_writing(tmp_path, parameters, operation, message):
    from model3d.ops import get
    donor, receiver = tube(12, 10), tube(9, 7)
    donor.save(tmp_path / "d.json")
    receiver.save(tmp_path / "r.json")
    atomic_json(tmp_path / "m.json", correspondence.build(receiver, donor))
    atomic_json(tmp_path / "rig.json", bend_rig(donor))
    inputs = {"source": tmp_path / "r.json", "target": tmp_path / "d.json"} if operation == "mesh.correspond" else {
        "map": tmp_path / "m.json", "donor": tmp_path / "d.json", "receiver": tmp_path / "r.json", "rig": tmp_path / "rig.json"}
    out = {"map": tmp_path / "o.json"} if operation == "mesh.correspond" else {"rig": tmp_path / "o.json"}
    with pytest.raises(ToolError, match=message):
        get(operation).function(inputs, parameters, out, None)
    assert not (tmp_path / "o.json").exists()


def test_schemas_accept_the_documented_examples():
    validator("mesh.correspond").validate({"roles": [{"name": "袖", "source": ["sleeve"], "target": ["Sleeve_L"], "align": "similarity"}],
                                           "landmarks": [{"role": "袖", "source": [0, 0, 1], "target": [0, 0, 2]}], "max_distance": .02})
    validator("mesh.transfer").validate({"max_ambiguity": .5, "bones_per_vertex": 4, "allow_missing": True})
