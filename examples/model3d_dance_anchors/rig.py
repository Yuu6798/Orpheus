"""demo.py の出力先に、転写を試すための骨格と比較レシピを追加する。Blender のバックグラウンド専用。"""
import json
import sys
from pathlib import Path

import bpy


def make_rig():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    armature = bpy.data.armatures.new("Practice")
    rig = bpy.data.objects.new("Practice", armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = {}

    def bone(name, head, tail, parent, sign=1):
        b = bones[name] = armature.edit_bones.new("mixamorig:" + name)
        b.head, b.tail = (sign * head[0], *head[1:]), (sign * tail[0], *tail[1:])
        if parent:
            b.parent = bones[parent]

    previous = None
    z = [.94, 1.04, 1.17, 1.3, 1.47, 1.57, 1.77]
    for i, name in enumerate(("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")):
        bone(name, (0, 0, z[i]), (0, 0, z[i+1]), previous)
        previous = name
    for side, sign in (("Left", 1), ("Right", -1)):
        bone(side+"Shoulder", (.04, 0, 1.44), (.175, 0, 1.44), "Spine2", sign)
        bone(side+"Arm", (.175, 0, 1.44), (.46, 0, 1.44), side+"Shoulder", sign)
        bone(side+"ForeArm", (.46, 0, 1.44), (.71, 0, 1.44), side+"Arm", sign)
        bone(side+"Hand", (.71, 0, 1.44), (.795, 0, 1.44), side+"ForeArm", sign)
        for j, finger in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky")):
            parent = side+"Hand"
            for i in range(3):
                x, y = .78 + .028*i, (j-2)*.018
                name = side+"Hand"+finger+str(i+1)
                bone(name, (x, y, 1.44), (x+.028, y, 1.44), parent, sign)
                parent = name
        bone(side+"UpLeg", (.105, 0, .94), (.105, -.035, .5), "Hips", sign)
        bone(side+"Leg", (.105, -.035, .5), (.105, 0, .09), side+"UpLeg", sign)
        bone(side+"Foot", (.105, 0, .09), (.105, -.15, .025), side+"Leg", sign)
        bone(side+"ToeBase", (.105, -.15, .025), (.105, -.215, .01), side+"Foot", sign)
    bpy.ops.object.mode_set(mode="OBJECT")


def build(folder):
    if not bpy.app.background:
        raise RuntimeError("別プロセスの Blender で --background と --factory-startup を使ってください")
    recipe = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    output, rig = folder / "compare.json", folder / "practice.blend"
    if output.exists() or rig.exists():
        raise FileExistsError("compare.json と practice.blend のない新しい作例のフォルダーを指定してください")
    make_rig()
    bpy.ops.wm.save_as_mainfile(filepath=str(rig.resolve()))
    recipe["inputs"]["character"] = {"path": rig.name}
    for name, enabled in (("default_arm", False), ("swing_arm", True)):
        recipe["steps"].append({
            "id": name, "operation": "motion.retarget",
            "inputs": {"points": "$steps.smooth.points", "character": "$inputs.character"},
            "parameters": {"fps": 30, "transport_forearm": enabled},
            "outputs": {"blend": name+".blend", "pose": name+".npz", "report": name+".json"},
        })
    output.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[sys.argv.index("--") + 1]))
