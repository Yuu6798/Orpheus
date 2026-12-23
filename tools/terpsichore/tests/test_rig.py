"""World rotations to pose bones of an existing armature. The armatures are generated here."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from terpsichore import garment, rig
from terpsichore.blender import background
from terpsichore.cli import main
from terpsichore.contract import DIGITS, SIDES, TARGET
from terpsichore.jobs import JOB, Job, read, write
from terpsichore.motion import arrays, sha256
from terpsichore.pipeline import run
from terpsichore.retarget import retarget
from terpsichore.skeleton import Body


def styles():
    """The same humanoid in three naming conventions."""
    part = {
        "Clavicle": ("shoulder", "Shoulder", "Shoulder"),
        "UpperArm": ("upper_arm", "UpperArm", "Arm"),
        "Forearm": ("lower_arm", "LowerArm", "ForeArm"),
        "Hand": ("hand", "Hand", "Hand"),
        "Thigh": ("upper_leg", "UpperLeg", "UpLeg"),
        "Shin": ("lower_leg", "LowerLeg", "Leg"),
        "Foot": ("foot", "Foot", "Foot"),
        "Toe": ("toes", "ToeBase", "ToeBase"),
    }
    core = {"Hips": "Hips", "Spine": "Spine", "Neck": "Neck", "Head": "Head"}
    addon, vroid, mixamo = ({k: f(v) for k, v in core.items()} for f in (
        str.lower, lambda v: "J_Bip_C_" + v, lambda v: "mixamorig:" + v))  # fmt: skip
    addon["Chest"], vroid["Chest"], mixamo["Chest"] = "chest", "J_Bip_C_Chest", "mixamorig:Spine1"
    for side, word in (("L", "Left"), ("R", "Right")):
        for joint, (a, b, c) in part.items():
            addon[f"{joint}.{side}"] = f"{a}.{side}"
            vroid[f"{joint}.{side}"] = f"J_Bip_{side}_{b}"
            mixamo[f"{joint}.{side}"] = f"mixamorig:{word}{c}"
        for finger in DIGITS:
            for i, bone in enumerate(("proximal", "intermediate", "distal"), 1):
                addon[f"{finger}{i}.{side}"] = f"{finger.lower()}_{bone}.{side}"
                vroid[f"{finger}{i}.{side}"] = f"J_Bip_{side}_{finger}{i}"
                name = "Pinky" if finger == "Little" else finger
                mixamo[f"{finger}{i}.{side}"] = f"mixamorig:{word}Hand{name}{i}"
    return addon, vroid, mixamo


@pytest.mark.parametrize("expected", styles(), ids=["addon", "vroid", "mixamo"])
def test_names_are_recognised_and_extras_ignored(expected):
    extras = ["root", "eye.L", "hair0_0", "J_Sec_Hair1_01", "mixamorig:Spine2", "mixamorig:LeftHandThumb4"]
    assert rig.guess([*expected.values(), *extras]) == expected


def test_vrm1_thumb_starts_at_the_metacarpal_and_duplicates_stay_open():
    names = [f"thumb_{p}.L" for p in ("metacarpal", "proximal", "distal")]
    assert rig.guess(names) == {f"Thumb{i}.L": n for i, n in enumerate(names, 1)}
    assert "Head" not in rig.guess(["head", "Head"])


@pytest.mark.parametrize("seed", range(5))
def test_local_rotations_reproduce_world_poses_for_any_rest(seed):
    rng = np.random.default_rng(seed)
    count = 14
    # Shuffled order: a parent may come later in the list.
    parent = np.array([-1, *(int(rng.integers(0, i)) for i in range(1, count))])
    order = rng.permutation(count)
    place = np.argsort(order)
    parent = np.array([-1 if parent[i] < 0 else place[parent[i]] for i in order])
    world = Rotation.random(6 * count, rng).as_matrix().reshape(6, count, 3, 3)
    rest = Rotation.random(count, rng).as_matrix()
    local = rig.to_local(world, rest, parent)
    np.testing.assert_allclose(rig.to_world(local, rest, parent), world, atol=1e-12)
    # Independent composition in the way an armature evaluates: parent pose, rest offset, own basis.
    pose = np.empty_like(world)
    for _ in range(count):
        for i, p in enumerate(parent):
            pose[:, i] = rest[i] @ local[:, i] if p < 0 else pose[:, p] @ rest[p].T @ rest[i] @ local[:, i]
    np.testing.assert_allclose(pose @ rest.swapaxes(-1, -2), world, atol=1e-10)


def synthetic_probe(drop=()):
    """Rest matrices of the neutral skeleton with arbitrary bone rolls and a helper between two joints."""
    joints = {k: v for k, v in styles()[0].items() if k not in drop and not k.startswith(tuple(f"{d}3" for d in DIGITS))}
    points = {}
    for name, parent, offset, _ in Body().bones():
        points[name] = offset + (points[parent] if parent else 0)
    names, parent, rest = ["root"], [-1], [np.eye(4)]
    chain = {"Hips": "root", "Spine": "Hips", "Chest": "Spine", "Neck": "Chest", "Head": "Neck"}
    for side in SIDES:
        up = "Chest"
        for part in ("Clavicle", "UpperArm", "Forearm", "Hand"):
            chain[f"{part}.{side}"], up = up, f"{part}.{side}"
        for finger in DIGITS:
            chain[f"{finger}1.{side}"], chain[f"{finger}2.{side}"] = f"Hand.{side}", f"{finger}1.{side}"
        up = "Hips"
        for part in ("Thigh", "Shin", "Foot", "Toe"):
            chain[f"{part}.{side}"], up = up, f"{part}.{side}"
    rng = np.random.default_rng(3)
    where = {"root": 0}
    for joint, up in chain.items():
        if joint not in joints:
            continue
        if joint == "Neck":
            names.append("upper_chest_helper")
            parent.append(where["Chest"])
            rest.append(np.eye(4))
            where["Chest"] = len(names) - 1
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        matrix[:3, 3] = points[joint]
        names.append(joints[joint])
        parent.append(where[up])
        rest.append(matrix)
        where[joint] = len(names) - 1
    data = dict(names=np.array(names), parent=np.array(parent), rest=np.array(rest), skin_points=np.empty((0, 3)),
                skin_bones=np.empty((0, 4), int), skin_weights=np.empty((0, 4)))  # fmt: skip
    return data, joints


def test_bind_fills_missing_toes_and_fingers_and_drives_the_retarget(dancer):
    fingers = [f"{d}{i}.L" for d in DIGITS for i in (1, 2)]
    data, joints = synthetic_probe(drop=("Toe.L", "Toe.R", *fingers))
    bind, info = rig.bind_from(data, joints)
    assert set(info["filled_joints"]) == {"Toe.L", "Toe.R", *fingers}
    assert info["soles"] == {"L": "flat_substitute", "R": "flat_substitute"}
    neutral = {n: i for i, n in enumerate(dancer.names)}
    for name in ("Toe.L", *fingers):
        np.testing.assert_allclose(bind["rest"][TARGET.index(name)], dancer.rest[neutral[name]], atol=1e-9)
    target, report = retarget(dancer, bind, {})
    assert report["max_ankle_goal_error_m"] < 0.02
    np.testing.assert_allclose(rig.rest_of(target), bind["rest"], atol=1e-5)
    parent = rig.carriers(joints, data["names"].tolist(), data["parent"])
    order = list(joints)
    # The helper below the chest is skipped, the shoulder answers to the chest.
    assert order[parent[order.index("Neck")]] == "Chest" and parent[order.index("Hips")] == -1


def test_skinned_sole_keeps_the_underside_and_the_toe_share():
    data, joints = synthetic_probe()
    names = data["names"].tolist()
    foot, toe = names.index("foot.L"), names.index("toes.L")
    ankle = data["rest"][foot, :3, 3]
    rows = np.array([[0.02, -0.112, 0], [0.02, 0.01, 0], [-0.09, -0.111, 0.5], [-0.15, -0.11, 1.0]])
    data["skin_points"] = np.vstack([ankle + [0, y, z] for y, z, _ in rows])
    data["skin_bones"] = np.array([[foot, toe, -1, -1]] * 4)
    data["skin_weights"] = np.array([[1 - w, w, 0, 0] for *_, w in rows])
    points = {j: data["rest"][names.index(b), :3, 3] for j, b in joints.items()}
    found = rig.soles(data, joints, points, "L")
    np.testing.assert_allclose(found[np.argsort(-found[:, 0])], rows[[0, 2, 3]], atol=1e-12)
    assert rig.soles(data, joints, points, "R") is None


@pytest.mark.parametrize(
    "change",
    [{"Hips": None}, {"Head": "absent"}, {"Head": "neck"}, {"Tail": "root"}, {"Index1.L": None}],
)
def test_incomplete_or_contradictory_maps_are_refused(change):
    data, joints = synthetic_probe()
    with pytest.raises(ValueError):
        rig.check_map({"schema_version": rig.MAP, "joints": {**joints, **change}}, data["names"].tolist())


def test_mirrored_or_lying_armature_is_refused():
    data, joints = synthetic_probe()
    data["rest"][:, 0, 3] *= -1
    with pytest.raises(ValueError, match="left side at"):
        rig.bind_from(data, joints)


BUILD = """
import bpy, json, math, sys
from mathutils import Matrix, Vector
rows, out = json.load(open(sys.argv[-2], encoding="utf8")), sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
data = bpy.data.armatures.new("rig"); obj = bpy.data.objects.new("Actor", data)
bpy.context.scene.collection.objects.link(obj)
# Centimetres lying on their back, turned upright by the object: common for imported characters.
obj.matrix_world = Matrix.Rotation(math.pi / 2, 4, "X") @ Matrix.Scale(0.01, 4)
inverse = obj.matrix_world.inverted()
bpy.context.view_layer.objects.active = obj
bpy.ops.object.mode_set(mode="EDIT")
for i, (name, parent, head, tail) in enumerate(rows):
    bone = data.edit_bones.new(name)
    bone.head, bone.tail = inverse @ Vector(head), inverse @ Vector(tail)
    bone.roll = 0.7 * i
    if parent: bone.parent = data.edit_bones[parent]
bpy.ops.object.mode_set(mode="OBJECT")
def block(name, group, centre, size):
    mesh = bpy.data.meshes.new(name)
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    world = [Vector(centre) + Vector(c) * size for c in corners]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.from_pydata(world, [], faces)
    item = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(item)
    item.vertex_groups.new(name=group).add(range(8), 1.0, "REPLACE")
    item.modifiers.new("rig", "ARMATURE").object = obj
where = {name: head for name, _, head, _ in rows}
block("LeftHand", "hand.L", where["hand.L"], 0.04)
block("RightHand", "hand.R", where["hand.R"], 0.04)
block("Vest", "chest", [0, 0, where["chest"][2]], 0.05)
obj.pose.bones["head"].rotation_mode = "XYZ"
obj.pose.bones["head"].rotation_euler = (0.4, 0.2, 0.1)
obj.pose.bones["head"].keyframe_insert("rotation_euler", frame=1)
bpy.ops.wm.save_as_mainfile(filepath=out)
"""


@pytest.fixture
def blender_rig(tmp_path):
    program = os.environ.get("MODEL3D_TEST_BLENDER")
    if not program:
        pytest.skip("set MODEL3D_TEST_BLENDER to run against an installed Blender")
    data, joints = synthetic_probe(drop=("Toe.L", "Toe.R"))
    names, heads = data["names"].tolist(), data["rest"][:, :3, 3]
    parent = data["parent"].tolist()
    rows = []
    for i, name in enumerate(names):
        child = [heads[k] - heads[i] for k, p in enumerate(parent) if p == i and np.linalg.norm(heads[k] - heads[i]) > 0.01]
        tail = heads[i] + (child[0] if child else [0, -0.02, 0.05])
        rows.append([name, names[parent[i]] if parent[i] >= 0 else None, heads[i].tolist(), np.asarray(tail).tolist()])
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf8")
    (tmp_path / "build.py").write_text(BUILD, encoding="utf8")
    blend = tmp_path / "actor.blend"
    subprocess.run(
        [program, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(tmp_path / "build.py"), "--",
         str(tmp_path / "rows.json"), str(blend)], check=True, capture_output=True, timeout=300,
    )  # fmt: skip
    return Path(program), blend


def test_surfaces_need_the_same_faces_on_every_frame(blender_rig, tmp_path):
    program, blend = blender_rig
    parts = {"cloth_vest": {"object": "Vest"}}
    request = {"mode": "surfaces", "blend": str(blend), "sha256": sha256(blend), "parts": parts}
    (tmp_path / "same").mkdir()
    background(program, "_rig_worker.py", request, tmp_path / "same")
    assert arrays(tmp_path / "same/parts.npz")["cloth_vest"].shape == (12, 3)
    # The counts stay the same, only the diagonal of every quad changes at frame 2.
    code = """
import bpy, sys
bpy.ops.wm.open_mainfile(filepath=sys.argv[-2])
bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, 3
split = bpy.data.objects["Vest"].modifiers.new("split", "TRIANGULATE")
for frame, method in ((1, "FIXED"), (2, "FIXED_ALTERNATE")):
    split.quad_method = method
    split.keyframe_insert("quad_method", frame=frame)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
    (tmp_path / "split.py").write_text(code, encoding="utf8")
    changed = tmp_path / "changed.blend"
    subprocess.run([program, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(tmp_path / "split.py"),
                    "--", str(blend), str(changed)], check=True, capture_output=True, timeout=300)  # fmt: skip
    (tmp_path / "other").mkdir()
    with pytest.raises(ValueError, match="see"):
        background(program, "_rig_worker.py", {**request, "blend": str(changed), "sha256": sha256(changed)}, tmp_path / "other")
    assert "the faces change at frame 2" in (tmp_path / "other/blender.log").read_text("utf8", errors="replace")


SHAPES = """
import bpy, sys
source, path, how = sys.argv[-3:]
bpy.ops.wm.open_mainfile(filepath=source)
bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, 2
vest = bpy.data.objects["Vest"]
if how == "hidden":
    vest.hide_viewport = True
elif how == "nodes":
    tree = bpy.data.node_groups.new("Drawn", "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    tree.links.new(tree.nodes.new("NodeGroupInput").outputs[0], tree.nodes.new("NodeGroupOutput").inputs[0])
    tree.nodes.new("GeometryNodeIsViewport")
    vest.modifiers.new("nodes", "NODES").node_group = tree
elif how == "unit":
    bpy.context.scene.unit_settings.scale_length = 0.01
elif how == "bent":
    # Pull one corner of the first face past its diagonal at frame 2: the quad becomes concave.
    key = vest.shape_key_add(name="Basis"), vest.shape_key_add(name="bend")
    key[1].data[1].co = key[0].data[1].co.lerp(key[0].data[2].co, 0.8)
    for frame, value in ((1, 0), (2, 1)):
        key[1].value = value
        key[1].keyframe_insert("value", frame=frame)
else:
    split = vest.modifiers.new("split", "SUBSURF")
    split.subdivision_type, split.levels, split.render_levels = "SIMPLE", 0, 1
    fat = vest.modifiers.new("fat", "DISPLACE")
    fat.direction, fat.mid_level, fat.strength, fat.show_viewport = "X", 0, 0.5, False
    if how == "driver":
        fat.driver_add("show_viewport").driver.expression = "0"
bpy.ops.wm.save_as_mainfile(filepath=path)
"""


@pytest.mark.parametrize(("how", "message"), [
    ("levels", None), ("hidden", "hidden in the viewport"), ("nodes", "Is Viewport"), ("driver", "differs between"),
    ("unit", "set Unit Scale to 1"), ("bent", "splits a bent face another way at frame 2"),
])  # fmt: skip
def test_surfaces_follow_the_rendered_shape(blender_rig, tmp_path, how, message):
    program, blend = blender_rig
    (tmp_path / "shape.py").write_text(SHAPES, encoding="utf8")
    changed = tmp_path / "changed.blend"
    subprocess.run([program, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(tmp_path / "shape.py"),
                    "--", str(blend), str(changed), how], check=True, capture_output=True, timeout=300)  # fmt: skip
    points = {}
    for name, path in (("plain", blend), ("changed", changed)):
        request = {"mode": "surfaces", "blend": str(path), "sha256": sha256(path), "parts": {"cloth_vest": {"object": "Vest"}}}
        (tmp_path / name).mkdir()
        if name == "changed" and message:
            with pytest.raises(ValueError, match="see"):
                background(program, "_rig_worker.py", request, tmp_path / name)
            assert message in (tmp_path / name / "blender.log").read_text("utf8", errors="replace")
            return
        background(program, "_rig_worker.py", request, tmp_path / name)
        points[name] = np.load(tmp_path / name / "vertices.npy")[0]
    assert len(arrays(tmp_path / "changed/parts.npz")["cloth_vest"]) == 48
    assert set(read(tmp_path / "changed/scene.json")["matched_to_render"]) == {"Vest/split", "Vest/fat"}
    moved = points["changed"].mean(axis=0) - points["plain"].mean(axis=0)
    np.testing.assert_allclose(np.linalg.norm(moved), 0.5, atol=1e-3)


def test_scaled_and_turned_armature_round_trips_through_blender(blender_rig, tmp_path, capsys, monkeypatch):
    program, blend = blender_rig
    before = sha256(blend)
    out = tmp_path / "probe"
    assert main(["rig", "probe", str(blend), str(out), "--executable", str(program)]) == 0
    assert set(json.loads(capsys.readouterr().out)["filled_joints"]) == {"Toe.L", "Toe.R"}
    spec = {"schema_version": JOB, "mode": "generate", "fps": [30000, 1001], "score": {"beats": 4},
            "inputs": {"bind": "probe/bind.npz"}}  # fmt: skip
    write(tmp_path / "job.json", spec)
    frames = run(Job(tmp_path / "job.json"), tmp_path / "take")["frames"]
    args = ["rig", "apply", str(tmp_path / "take"), str(blend), str(tmp_path / "applied"),
            "--map", str(out / "map.json"), "--executable", str(program)]  # fmt: skip
    assert main(args) == 0
    report = read(tmp_path / "applied/applied.json")
    assert report["frames"] == frames and report["max_joint_mm"] < 0.1 and report["max_rotation_deg"] < 0.01
    assert not report["accepted"] and report["previous_action"]
    assert sha256(blend) == before
    found = arrays(tmp_path / "applied/evaluated.npz")["matrices"]
    assert found.shape == (frames, report["mapped"], 4, 4)
    # The evaluated meshes go straight to the garment check.
    movie = tmp_path / "clip.mp4"
    movie.write_bytes(b"clock tested in tests_video")
    parts = {"arm_L": {"object": "LeftHand", "bones": ["hand.L"]}, "arm_R": {"object": "RightHand"},
             "cloth_vest": {"object": "Vest"}}  # fmt: skip
    write(tmp_path / "parts.json", parts)
    folder = tmp_path / "meshes"
    assert main(["rig", "surfaces", *map(str, (tmp_path / "take", tmp_path / "applied", movie, tmp_path / "parts.json",
                 folder)), "--executable", str(program)]) == 0  # fmt: skip
    points = np.load(folder / "poses.npy")
    assert points.shape == (frames, 24, 3)
    target = arrays(tmp_path / "take/target.npz")
    # Each block is rigidly bound to its hand: its centre must follow the bone.
    wrist = target["points"][:, target["names"].tolist().index("Hand.L")]
    np.testing.assert_allclose(points[:, :8].mean(axis=1), wrist, atol=1e-4)
    monkeypatch.setattr(garment, "_clock", lambda *a: {"stub": True})
    checked = garment.handoff(tmp_path / "take", folder, movie, tmp_path / "checked")
    assert checked["frames_checked"] == frames
    capsys.readouterr()
    # A take for other proportions must not be forced onto this armature.
    data = arrays(out / "bind.npz")
    data["rest"][:, 2] *= 1.02
    np.savez(tmp_path / "other.npz", **data)
    spec["inputs"]["bind"] = "other.npz"
    write(tmp_path / "other.json", spec)
    run(Job(tmp_path / "other.json"), tmp_path / "other")
    args[2], args[4] = str(tmp_path / "other"), str(tmp_path / "refused")
    assert main(args) == 1
    assert "another bind" in json.loads(capsys.readouterr().err)["error"]
    assert not (tmp_path / "refused/applied.json").exists()
