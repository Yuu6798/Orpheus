"""1 枚のメッシュの下ごしらえ: 部品分け・uv・面の作り直し・骨と自動のウェイト（Blender は代役）。"""
import json

import numpy as np
import pytest
from m3d_helpers import stand_in_executable
from m3d_parameters import validator
from model3d import autorig, checks
from model3d.io import ToolError, read_json
from model3d.mesh import Mesh
from model3d.ops import get
from model3d.ops.prepare_ops import split_islands, uv_layout, with_corner_uv


def box(low, high, name=None):
    (x0, y0, z0), (x1, y1, z1) = low, high
    points = np.array([(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return Mesh(points, faces, name=name)


def together(*meshes):
    points, faces, base = [], [], 0
    for mesh in meshes:
        points.append(mesh.vertices)
        faces += [[i + base for i in face] for face in mesh.faces]
        base += mesh.vertex_count
    return Mesh(np.vstack(points), faces)


def tube(a, b, radius, around=16, along=10):
    a, b = np.array(a, float), np.array(b, float)
    axis = (b - a) / np.linalg.norm(b - a)
    u = np.cross(axis, [0, 1.0, 0]) if abs(axis[1]) < .9 else np.array([1.0, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    turn = 2 * np.pi * np.arange(around) / around
    ring = np.cos(turn)[:, None] * u + np.sin(turn)[:, None] * w
    points = np.vstack([a + (b - a) * t + radius * ring for t in np.linspace(0, 1, along + 1)] + [a[None], b[None]])
    faces = [[j * around + i, j * around + (i + 1) % around, (j + 1) * around + (i + 1) % around, (j + 1) * around + i] for j in range(along) for i in range(around)]
    end = along * around
    faces += [[len(points) - 2, (i + 1) % around, i] for i in range(around)] + [[len(points) - 1, end + i, end + (i + 1) % around] for i in range(around)]
    return Mesh(points, faces)


def figure(drop=10):
    """腕を drop 度下げて立つ合成の人型（筒の集まり）と、関節の正解。"""
    c, s = np.cos(np.radians(drop)), np.sin(np.radians(drop))
    shoulder, along = np.array([.17, 0, 1.38]), np.array([c, 0, -s])
    truth = {"hips": [0, 0, .95], "neck": [0, 0, 1.46], "head_top": [0, 0, 1.70], "shoulder_l": shoulder, "elbow_l": shoulder + .27 * along,
             "wrist_l": shoulder + .51 * along, "hand_tip_l": shoulder + .69 * along, "hip_l": [.09, 0, .90], "knee_l": [.09, 0, .49],
             "ankle_l": [.09, 0, .08], "toe_l": [.09, -.18, .02]}
    truth = {name: np.array(value, float) for name, value in truth.items()}
    parts = [tube([0, 0, .84], [0, 0, 1.43], .13), tube([0, 0, 1.40], [0, 0, 1.53], .045), tube([0, 0, 1.50], [0, 0, 1.70], .1)]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        parts += [tube([side * .10, 0, 1.38], truth["shoulder_l"] * flip, .045), tube(truth["shoulder_l"] * flip, truth["hand_tip_l"] * flip, .035),
                  tube([side * .09, 0, .88], [side * .09, 0, .0], .055), tube([side * .09, .04, .03], [side * .09, -.18, .03], .03)]
    return together(*parts), truth


@pytest.mark.parametrize("drop", [0, 10, 40])
def test_estimated_landmarks_are_near_the_joints(drop):
    mesh, truth = figure(drop)
    found = autorig.estimate(mesh.vertices, mesh.triangles()[0])
    away = {name: np.linalg.norm(np.array(found[name]) - truth[name]) for name in truth}
    assert max(away.values()) < .08 and away["hand_tip_l"] < .04 and away["head_top"] < 1e-6, away
    points = autorig.completed(found)
    assert np.allclose(points["wrist_r"] * [-1, 1, 1], points["wrist_l"])
    bones = autorig.humanoid(points)
    assert len(bones) == 22 and all(b["parent"] is None or b["parent"] in {x["name"] for x in bones[:k]} for k, b in enumerate(bones))


def test_shapes_that_cannot_be_measured_stop():
    straight = together(tube([0, 0, 0], [0, 0, 1.6], .1))
    with pytest.raises(ToolError, match="腕を広げた"):
        autorig.estimate(straight.vertices, straight.triangles()[0])
    skirt = together(tube([0, 0, 0], [0, 0, 1.6], .2), tube([-.8, 0, 1.3], [.8, 0, 1.3], .04))
    with pytest.raises(ToolError, match="脚の分かれ目"):
        autorig.estimate(skirt.vertices, skirt.triangles()[0])


def test_landmarks_are_checked():
    _, truth = figure()
    marks = {name: value.tolist() for name, value in truth.items()}
    assert np.allclose(autorig.completed(marks)["knee_r"], [-.09, 0, .49])
    with pytest.raises(ToolError, match="足りません"):
        autorig.completed(marks, mirror=False)
    with pytest.raises(ToolError, match="入れ替わって"):
        autorig.completed({**marks, "wrist_r": [2, 0, 1]})
    with pytest.raises(ToolError, match="目印の名前"):
        autorig.completed({**marks, "tail": [0, 0, 0]})
    with pytest.raises(ToolError, match="重なって"):
        autorig.humanoid(autorig.completed({**marks, "elbow_l": marks["shoulder_l"]}))


def test_weights_are_limited_normalised_and_filled():
    raw = np.array([[.4, .3, .2, .1, .05], [0, 0, 0, 0, 0], [0, 0, 1, 1, 0], [.2, .2, .2, .2, .2]])
    points = np.array([[0, 0, 0], [2, 0, 0], [2.1, 0, 0], [9, 0, 0]], float)
    out, bare = autorig.spread(raw, points, limit=4)
    assert bare == 1 and np.allclose(out.sum(1), 1) and (out > 0).sum(1).max() == 4 and np.array_equal(out[1], out[2])
    assert autorig.spread(raw, points, limit=4, fill=False)[0][1].sum() == 0


def test_islands_are_split_and_named(tmp_path):
    seam = box([0, 0, 0], [1, 1, 1])
    other = box([1.0004, 0, 0], [2, 1, 1])                                 # 0.4 mm の継ぎ目で離れた 2 つ
    speck = Mesh(np.array([[5, 5, 5], [5.1, 5, 5], [5, 5.1, 5]], float), [[0, 1, 2]])
    mesh = together(seam, other, box([0, 0, 3], [.5, .5, 3.5]), speck)
    assert [len(i) for i in split_islands(mesh)] == [6, 6, 6, 1] and [len(i) for i in split_islands(mesh, .001)] == [12, 6, 1]
    mesh.save(tmp_path / "m.json")

    def run(parameters):
        return get("mesh.split_parts").function({"mesh": tmp_path / "m.json"}, parameters, {"mesh": tmp_path / "o.json", "report": tmp_path / "r.json"}, None)
    result = run({"join_distance": .001, "min_faces": 2, "names": [{"name": "head", "at": [.2, .2, 3.6]}], "expected": 2})
    parts = Mesh.load(tmp_path / "o.json").parts
    assert not result.review and {name: len(faces) for name, faces in parts.items()} == {"island_000": 12, "head": 6, "island_small": 1}
    assert sorted(f for faces in parts.values() for f in faces) == list(range(19))
    assert run({"expected": 3}).review
    named = {"min_faces": 2, "names": [{"name": "island_small", "at": [.2, .2, 3.6]}]}
    with pytest.raises(ToolError, match="小さい島をまとめた部品"):
        run(named)
    run({**named, "prefix": "rest"})
    assert {name: len(faces) for name, faces in Mesh.load(tmp_path / "o.json").parts.items()} == {"rest_000": 6, "rest_001": 6, "island_small": 6, "rest_small": 1}
    with pytest.raises(ToolError, match="同じ部品"):
        run({"join_distance": .001, "names": [{"name": "a", "at": [0, 0, 0]}, {"name": "b", "at": [2, 0, 0]}]})


def test_seams_split_the_vertices_and_the_layout_is_measured():
    cube = box([0, 0, 0], [1, 1, 1])
    cube.parts = {"top": [1]}
    cells = [(c, r) for r in range(2) for c in range(3)]
    corner = np.array([[(c + dx * .9 + .05) / 3, (r + dy * .9 + .05) / 2] for c, r in cells for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))])
    out, source = with_corner_uv(cube, corner)
    assert out.vertex_count == 24 and out.parts == {"top": [1]} and np.array_equal(out.vertices, cube.vertices[source])
    assert [[int(source[i]) for i in face] for face in out.faces] == cube.faces
    layout = uv_layout(out, 256)
    assert layout["islands"] == 6 and layout["overlap"] == 0 and layout["coverage"] == pytest.approx(.81, abs=.03)
    cube.extra = {"x_vertex_colors": [[i / 8, 0, 1] for i in range(8)], "x_note": [1] * 8}
    colored, source = with_corner_uv(cube, corner)
    assert colored.extra["x_vertex_colors"] == [[i / 8, 0, 1] for i in source.tolist()] and colored.extra["x_note"] == [1] * 8
    piled, _ = with_corner_uv(cube, np.tile(corner[:4], (6, 1)))
    assert uv_layout(piled, 256)["overlap"] > .9


STAND_IN = '''
import json, sys
import numpy as np
args = sys.argv[1:]
if "--version" in args:
    print("Blender 5.2.4 LTS")
    raise SystemExit
def value(flag):
    return args[args.index(flag) + 1]
settings = json.load(open(value("--settings"), encoding="utf-8"))
data = np.load(value("--mesh"))
co, loops, starts = data["co"], data["loops"], data["starts"]
if settings["task"] == "unwrap":
    face = np.repeat(np.arange(len(starts)), np.diff([*starts, len(loops)]))
    grid = int(np.ceil(np.sqrt(len(starts))))
    local = np.arange(len(loops)) - starts[face]
    corner = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])[local]
    out = {"uv": (np.c_[face % grid, face // grid] + .05 + .9 * corner) / grid}
elif settings["task"] == "remesh":
    keep = len(starts) - DROP
    end = [*starts, len(loops)][keep]
    out = {"co": co, "loops": loops[:end], "starts": starts[:keep]}
elif settings["task"] == "weights":
    head = np.array([b["head"] for b in settings["bones"]]); tail = np.array([b["tail"] for b in settings["bones"]]); d = tail - head
    t = np.clip(((co[:, None] - head) * d).sum(-1) / (d * d).sum(-1), 0, 1)
    far = np.linalg.norm(co[:, None] - head - t[..., None] * d, axis=-1)
    weights = np.where(far <= far.min(1, keepdims=True) + 1e-9, 1.0, 0.0)
    weights[co[:, 2] > 1.69] = 0
    out = {"weights": weights}
else:
    out = {}
    open(value("--out-blend"), "w").write(json.dumps(settings))
np.savez(open(value("--out"), "wb"), **out)
'''


def run(tmp_path, operation, mesh, parameters, outputs, drop=0, inputs=None):
    blender = stand_in_executable(tmp_path, "blender", STAND_IN.replace("DROP", str(drop)))
    mesh.save(tmp_path / "in.json")

    class Context:
        tools, step_dir, recipe_dir = {}, tmp_path, tmp_path
    files = {name: tmp_path / f"out_{name}.json" for name in outputs}
    result = get(operation).function({"mesh": tmp_path / "in.json", **(inputs or {})}, {"blender": str(blender), **parameters}, files, Context())
    return result, files


def test_unwrap_carries_the_weights_over_the_seams(tmp_path):
    cube = box([0, 0, 0], [1, 1, 1])
    rig = {"schema_version": "model3d-rig/0.1", "bones": [{"name": "a", "parent": None}, {"name": "b", "parent": "a"}],
           "weights": {"vertex_count": 8, "topology_sha256": cube.topology_hash(), "groups": {"a": [[i, .25] for i in range(8)], "b": [[i, .75] for i in range(8)]}}}
    (tmp_path / "rig.json").write_text(json.dumps(rig), encoding="utf-8")
    result, files = run(tmp_path, "mesh.unwrap", cube, {}, ("mesh", "rig", "mapping", "report"), inputs={"rig": tmp_path / "rig.json"})
    out = Mesh.load(files["mesh"])
    assert not result.review and out.vertex_count == 24 and checks.structure(read_json(files["rig"]), mesh=out)["pass"]
    assert result.observations[0]["overlap"] == 0 and len(read_json(files["mapping"])["new_to_old"]) == 24
    with pytest.raises(ToolError, match="両方"):
        run(tmp_path, "mesh.unwrap", cube, {}, ("mesh", "rig"))


def test_remesh_reports_what_changed(tmp_path):
    cube = box([0, 0, 0], [1, 1, 1])
    result, files = run(tmp_path, "mesh.remesh", cube, {"method": "voxel", "voxel": .1}, ("mesh", "report"))
    assert not result.review and read_json(files["report"])["old_to_new_distance"]["max"] < 1e-12
    result, _ = run(tmp_path, "mesh.remesh", cube, {"method": "voxel", "voxel": .1}, ("mesh",), drop=1)
    assert "閉じていません" in result.unresolved[0]
    result, files = run(tmp_path, "mesh.remesh", cube, {"method": "quads", "target_faces": 100}, ("mesh",))
    assert np.allclose(Mesh.load(files["mesh"]).vertices, cube.vertices)      # 渡すときの拡大を戻す
    cube.extra = {"x_vertex_colors": [[i / 8, 0, 1] for i in range(8)]}                  # 色は、いちばん近い元の面から写す
    result, files = run(tmp_path, "mesh.remesh", cube, {"method": "voxel", "voxel": .1}, ("mesh", "report"))
    assert np.allclose(Mesh.load(files["mesh"]).extra["x_vertex_colors"], cube.extra["x_vertex_colors"])
    assert read_json(files["report"])["vertex_colors"] == "nearest_surface"
    with pytest.raises(ToolError, match="閉じた"):
        run(tmp_path, "mesh.remesh", Mesh(cube.vertices, cube.faces[1:]), {"method": "quads", "target_faces": 100}, ("mesh",))


def test_auto_rig_from_an_estimate_and_from_named_bones(tmp_path):
    mesh, truth = figure()
    result, files = run(tmp_path, "model.auto_rig", mesh, {"estimate": True, "landmarks": {"elbow_l": truth["elbow_l"].tolist()}}, ("rig", "report", "blend"))
    rig, report = read_json(files["rig"]), read_json(files["report"])
    assert result.review and checks.structure(rig, mesh=mesh)["pass"] and "elbow_l" not in report["estimated_landmarks"]
    assert report["landmarks"]["elbow_l"] == truth["elbow_l"].tolist() and report["unweighted_vertices"] > 0 and any("写した" in line for line in result.unresolved)
    assert len(json.loads(files["blend"].read_text())["bones"]) == 22
    bones = [{"name": "low", "head": [0, 0, 0], "tail": [0, 0, .5]}, {"name": "high", "parent": "low", "head": [0, 0, .5], "tail": [0, 0, 1]}]
    result, files = run(tmp_path, "model.auto_rig", box([0, 0, 0], [1, 1, 1]), {"bones": bones}, ("rig", "report"))
    assert [bone["name"] for bone in read_json(files["rig"])["bones"]] == ["low", "high"] and len(result.unresolved) == 1


@pytest.mark.parametrize("operation, parameters, message", [
    ("mesh.unwrap", {"angle_deg": 90}, "angle_deg"), ("mesh.unwrap", {"wobble": 1}, "知らないパラメーター"), ("mesh.remesh", {}, "method"),
    ("mesh.remesh", {"method": "voxel"}, "voxel だけ"), ("mesh.remesh", {"method": "voxel", "voxel": .1, "ratio": .5}, "voxel だけ"),
    ("mesh.remesh", {"method": "voxel", "voxel": 1e-6}, "細かすぎ"), ("mesh.remesh", {"method": "decimate", "ratio": 1}, "ratio"),
    ("model.auto_rig", {}, "どちらか一方"), ("model.auto_rig", {"estimate": True, "bones": []}, "どちらか一方"), ("model.auto_rig", {"landmarks": {"hips": [0, 0]}}, r"landmarks\.hips"),
    ("model.auto_rig", {"bones": [{"name": "a", "parent": "b", "head": [0, 0, 0], "tail": [0, 0, 1]}]}, "親が")])
def test_bad_settings_stop_before_blender(tmp_path, operation, parameters, message):
    with pytest.raises(ToolError, match=message):
        run(tmp_path, operation, box([0, 0, 0], [1, 1, 1]), parameters, ("rig", "report") if operation == "model.auto_rig" else ("mesh",))
    assert not (tmp_path / "tools_in.npz").exists()


def test_schemas():
    validator("mesh.split_parts").validate({"join_distance": .001, "names": [{"name": "head", "at": [0, 0, 1]}], "expected": 3})
    validator("mesh.unwrap").validate({"angle_deg": 60, "margin": .01})
    check = validator("mesh.remesh")
    check.validate({"method": "voxel", "voxel": .01})
    for bad in ({"method": "voxel"}, {"method": "voxel", "ratio": .5}, {"method": "quads", "target_faces": 100, "voxel": .1}):
        assert not check.is_valid(bad)
    validator("model.auto_rig").validate({"estimate": True, "landmarks": {"neck": [0, 0, 1.4]}, "bones_per_vertex": 3})
