"""look.py が Blender の中で動かす台本: 形（doll.npz）と塗りの絵を、部品ごとのメッシュにして .blend に保存する。"""
import math
import sys

import bpy
import numpy as np

MATERIALS = {"head": "skin", "neck": "skin", "hair": "hair", "bangs": "hair", "dress": "cloth", "brow": "brow", "clasp": "gold"}

data, colours, metal, out = sys.argv[sys.argv.index("--") + 1:]
with np.load(data) as made:
    vertices, faces, uv, line = (made[key] for key in ("vertices", "faces", "uv", "line"))
    parts = {key.removeprefix("part_"): made[key] for key in made.files if key.startswith("part_")}

bpy.ops.wm.read_factory_settings(use_empty=True)
materials = {}
for name in set(MATERIALS.values()):
    material = materials[name] = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    picture = tree.nodes.new("ShaderNodeTexImage")
    picture.image = bpy.data.images.load(metal if name == "gold" else colours, check_existing=True)
    tree.links.new(picture.outputs["Color"], next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])

for part, ids in parts.items():
    corners = faces[ids]
    # 塗りの継ぎ目で分かれた頂点を、形の上では 1 つにする（分かれたままだと、陰に縦の筋が出る）。塗りの場所は、面の角ごとに持つ
    _, first, place = np.unique(np.round(vertices[corners.ravel()], 7), axis=0, return_index=True, return_inverse=True)
    used = corners.ravel()[first]
    mesh = bpy.data.meshes.new(part)
    mesh.from_pydata(vertices[used].tolist(), [], place.reshape(-1, 3).tolist())
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[corners.ravel()].astype("f").ravel())
    mesh.attributes.new("line", "FLOAT", "POINT").data.foreach_set("value", line[used].astype("f"))
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.set_sharp_from_angle(angle=math.radians(50))
    mesh.materials.append(materials[MATERIALS[part]])
    if mesh.validate(verbose=True):
        raise SystemExit(f"{part}: 面が壊れています")
    bpy.context.collection.objects.link(bpy.data.objects.new(part, mesh))
bpy.ops.wm.save_as_mainfile(filepath=out)
