"""書き出した VRM の揺れものの設定を読み、書くつもりだった設定と比べる（標準ライブラリと numpy。Blender なし）。

比べるのは、骨から見た数字ではなく、静止の姿勢の世界の位置（骨の軸の向きの取り違えも見つかる）。形は blender_adapter/vrm_write_springs.py の
snapshot と同じで、座標は Blender（Z が上、m）にそろえる。拡張（VRMC_springBone_extended_collider）のある当たりは、拡張の形を読む。"""
import numpy as np

from .glb import read_glb
from .io import ToolError
from .vrm import _dict, _items, _list, _node, world_matrices

EXTENDED = "VRMC_springBone_extended_collider"
VALUES = {"hit_radius": ("hitRadius", 0.0), "stiffness": ("stiffness", 1.0), "gravity_power": ("gravityPower", 0.0),
          "gravity_dir": ("gravityDir", [0.0, -1.0, 0.0]), "drag_force": ("dragForce", 0.5)}   # 仕様の既定（省かれたとき）


def _blender_axes(vector):
    """glTF（Y が上）の向き・位置を、Blender（Z が上）の並びにする。"""
    x, y, z = (float(value) for value in vector)
    return [x, -z, y]


def _collider(collider, nodes, matrices):
    extended = _dict(_dict(collider.get("extensions")).get(EXTENDED))
    shape = _dict((extended or collider).get("shape"))
    kind = next(iter(shape), "")
    body = _dict(shape.get(kind))
    matrix = matrices.get(collider.get("node"))
    if kind not in ("sphere", "capsule", "plane") or matrix is None:
        raise ToolError(f"VRM の当たり判定を読めません: {collider!r}")
    points = [body.get("offset", [0, 0, 0])] + ([body.get("tail", [0, 0, 0])] if kind == "capsule" else [])
    row = {"node": nodes[collider["node"]].get("name"), "shape": kind, "inside": bool(body.get("inside", False)), "extended": bool(extended),
           "points": [_blender_axes((matrix @ [*point, 1.0])[:3]) for point in points], "radius": float(body.get("radius", 0.0))}
    if kind == "plane":
        normal = np.linalg.inv(matrix[:3, :3]).T @ np.asarray(body.get("normal", [0, 0, 1]), dtype=float)
        row["normal"] = _blender_axes(normal / np.linalg.norm(normal))
    return row


def read(path):
    """VRM 1.0 のファイルの、揺れものの設定（当たり・組・揺れもの）。"""
    with open(path, "rb") as stream:
        document, _ = read_glb(stream.read(), str(path))
    nodes = _items(document, "nodes")
    spring = _dict(_dict(document.get("extensions")).get("VRMC_springBone"))
    rows, failures = [_dict(row) for row in _list(spring.get("colliders"))], []
    matrices = world_matrices(nodes, [row.get("node") for row in rows if _node(row.get("node"), len(nodes))], failures)
    if failures:
        raise ToolError("VRM の node を読めません: " + "; ".join(failures))
    groups = [{"name": group.get("name"), "colliders": _list(group.get("colliders"))}
              for group in (_dict(group) for group in _list(spring.get("colliderGroups")))]
    chains = []
    for chain in (_dict(chain) for chain in _list(spring.get("springs"))):
        joints = []
        for joint in (_dict(joint) for joint in _list(chain.get("joints"))):
            values = {name: joint.get(key, default) for name, (key, default) in VALUES.items()}
            joints.append({"node": nodes[joint["node"]].get("name"), **values, "gravity_dir": _blender_axes(values["gravity_dir"])})
        chains.append({"name": chain.get("name"), "groups": [groups[index]["name"] for index in _list(chain.get("colliderGroups"))],
                       "joints": joints})
    return {"colliders": [_collider(row, nodes, matrices) for row in rows], "groups": groups, "springs": chains}
