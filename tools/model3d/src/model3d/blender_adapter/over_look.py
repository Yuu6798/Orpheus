"""look.lit の over: 前髪に隠れた眉や目尻を、髪の上へ薄く透かして見せる写し（lit_look.py から使う。Blender の中で動かす）。

- メッシュの写しを、見える位置を変えずにカメラの方へ distance_m だけ寄せ、絵の色を alpha の濃さで重ねる（半透明の重ね描き。影は
  落とさない）。寄せるのは、描くコマのカメラを読むジオメトリノードで、カメラが動いても付いて行く。
- 濃さは、alpha × 頂点ごとの属性 attribute（あれば。目尻だけを透かすときなど）× 面の向き（横を向く所ほど薄い）× 顔の向き。
  顔の向きは、カメラが顔の正面から turn_deg の 1 つ目の角度まで離れても濃いまま、2 つ目で消える（真横から、髪の上に眉が浮いて
  見えないように）。顔の正面は、基本の姿勢で -Y を向く目印（エンプティ）で、アーマチュアで動くメッシュなら頭の骨 bone に、
  そうでなければメッシュの物体に付いて回る。
- メッシュの中身と形のキー（まばたき）は元と分け合うので、元と一緒に動く。モディファイア（骨の変形など）は元の並びを写す。
"""
import math
import os
import sys

try:   # パッケージとして読むとき（テスト）
    from .painted_look import Graph, by_identifier, source_of
except ImportError:   # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from painted_look import Graph, by_identifier, source_of

OVER_MARK = "model3d_over"                               # 写しの印（値は元のメッシュの名前）と、濃さを入れる頂点の属性の名前
FRONT = "model3d_over_front"                             # 顔の正面の目印
DEFAULTS = {"distance_m": 0.03, "attribute": None, "bone": None, "turn_deg": [37.0, 60.0]}
FACING = (0.30, 0.62)                                    # 面の向きと見る向きの内積が、この範囲で 0 → 1


def material(bpy, source, alpha, name, source_color):
    """写しの材質: 絵の色を、alpha × 濃さの属性 × 面の向きの割合だけ重ねる。"""
    made = bpy.data.materials.new(name)
    if made.node_tree is None:
        made.use_nodes = True
    tree = made.node_tree
    tree.nodes.clear()
    g = Graph(tree)
    geometry, strength = g.new("ShaderNodeNewGeometry").outputs, g.new("ShaderNodeAttribute")
    strength.attribute_name = OVER_MARK
    facing = g.step(*FACING, g.vector("DOT_PRODUCT", geometry["Normal"], geometry["Incoming"]))
    shown = g.math("MULTIPLY", g.math("MULTIPLY", facing, by_identifier(strength.outputs, "Fac")), float(alpha))
    shown.node.name = shown.node.label = "alpha"         # 描く側で濃さを変えるときは、このノードの 2 つ目の値
    emission, mix, out = g.new("ShaderNodeEmission"), g.new("ShaderNodeMixShader"), g.new("ShaderNodeOutputMaterial")
    g.link(source_of(tree, source, source_color), emission.inputs["Color"])
    for i, value in enumerate((shown, g.new("ShaderNodeBsdfTransparent").outputs[0], emission.outputs[0])):
        g.link(value, mix.inputs[i])
    g.link(mix.outputs[0], out.inputs["Surface"])
    made.surface_render_method, made.show_transparent_back = "BLENDED", False
    return made


def rig_of(ob):
    """ob を動かすアーマチュア（モディファイアか親）。無ければ None。"""
    for modifier in ob.modifiers:
        if modifier.type == "ARMATURE" and modifier.object is not None:
            return modifier.object
    return ob.parent if ob.parent is not None and ob.parent.type == "ARMATURE" else None


def front_mark(bpy, ob, bone, made):
    """顔の正面の目印（Z 軸が、基本の姿勢でのキャラの正面 -Y を向くエンプティ）。頭の骨 bone か、骨で動かない物体 ob に付ける。
    made は作った物の控え（同じ骨の目印は 1 つにする）。"""
    rig = rig_of(ob)
    if rig is None and bone is not None:
        raise SystemExit(f"over.{ob.name}.bone は書けません（アーマチュアで動くメッシュではありません）")
    if rig is not None and (bone is None or bone not in rig.data.bones):
        raise SystemExit(f"over.{ob.name}.bone に、顔の向きを読む骨（頭の骨）の名前が要ります（{rig.name} にある名前。今の値: {bone!r}）")
    key = (rig.name, bone) if rig is not None else ob.name
    if key not in made:
        from mathutils import Matrix
        mark = made[key] = bpy.data.objects.new(FRONT, None)
        bpy.context.scene.collection.objects.link(mark)
        if rig is not None:
            mark.parent, mark.parent_type, mark.parent_bone = rig, "BONE", bone
            rest = rig.matrix_world @ rig.data.bones[bone].matrix_local
        else:
            mark.parent, rest = ob, ob.matrix_world
        mark.matrix_parent_inverse = rest.to_3x3().inverted_safe().to_4x4()                      # 親の倍率が軸ごとに違っても、正面がずれない
        mark.matrix_basis = Matrix.Rotation(math.radians(90), 4, "X")                            # Z 軸を -Y へ
    return made[key]


def push_group(bpy, name, spec, front, distance):
    """写しを（世界の長さで）distance だけカメラの方へ寄せ、濃さの属性 OVER_MARK を付けるジオメトリノード。向きと長さは世界の座標で決め、
    写しの行列の逆で写しの座標に戻す（倍率が軸ごとに違う物体でも、寄せる長さと、濃さを決める角度は変わらない）。"""
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    for in_out in ("INPUT", "OUTPUT"):
        tree.interface.new_socket("Geometry", in_out=in_out, socket_type="NodeSocketGeometry")
    g = Graph(tree)

    def info(target):
        """世界の中の物体の情報（位置 Location・行列 Transform など）。target は物体か、物体を出すソケット。"""
        node = g.new("GeometryNodeObjectInfo")
        node.transform_space = "ORIGINAL"
        g.put(node.inputs["Object"], target)
        return node.outputs

    def moved(kind, value, matrix):
        """点（TransformPoint）か向き（TransformDirection）の値 value を、行列 matrix で動かす。"""
        node = g.new("FunctionNode" + kind)
        g.put(node.inputs[0], value)
        g.link(matrix, node.inputs["Transform"])
        return node.outputs[0]

    def z_axis(target):
        return g.vector("NORMALIZE", moved("TransformDirection", (0.0, 0.0, 1.0), info(target)["Transform"]))

    camera, own = g.new("GeometryNodeInputActiveCamera").outputs[0], info(g.new("GeometryNodeSelfObject").outputs[0])["Transform"]
    here = moved("TransformPoint", g.new("GeometryNodeInputPosition").outputs[0], own)
    lens, towards = g.new("GeometryNodeCameraInfo"), g.new("GeometryNodeSwitch")
    towards.input_type = "VECTOR"
    g.link(camera, lens.inputs[0])
    g.link(lens.outputs["Is Orthographic"], towards.inputs["Switch"])
    g.link(g.vector("NORMALIZE", g.vector("SUBTRACT", info(camera)["Location"], here)), towards.inputs["False"])
    g.link(z_axis(camera), towards.inputs["True"])                                       # カメラの Z 軸は、カメラの後ろ向き
    full, gone = (math.cos(math.radians(v)) for v in spec["turn_deg"])
    strength = g.step(gone, full, g.vector("DOT_PRODUCT", towards.outputs[0], z_axis(front)))
    if spec["attribute"]:
        drawn = g.new("GeometryNodeInputNamedAttribute")
        drawn.data_type = "FLOAT"
        drawn.inputs["Name"].default_value = spec["attribute"]
        strength = g.math("MULTIPLY", strength, drawn.outputs["Attribute"], clamp=True)
    store, move, inverse = g.new("GeometryNodeStoreNamedAttribute"), g.new("GeometryNodeSetPosition"), g.new("FunctionNodeInvertMatrix")
    store.data_type, store.domain = "FLOAT", "POINT"
    store.inputs["Name"].default_value = OVER_MARK
    g.link(g.new("NodeGroupInput").outputs[0], store.inputs["Geometry"])
    g.link(strength, store.inputs["Value"])
    g.link(store.outputs[0], move.inputs["Geometry"])
    g.link(own, inverse.inputs["Matrix"])
    g.link(moved("TransformDirection", g.vector("SCALE", towards.outputs[0], float(distance)), inverse.outputs["Matrix"]), move.inputs["Offset"])
    g.link(move.outputs[0], g.new("NodeGroupOutput").inputs[0])
    return tree


def copies(bpy, specs, sources, source_color):
    """specs（元のメッシュの名前 → 設定）の写しを作る。塗りの材質に替える前に呼ぶ（枠の元の材質の名前で、絵の出どころ sources を引く）。
    戻り: 報告の並び。"""
    unit, marks, report = bpy.context.scene.unit_settings.scale_length, {}, []
    bpy.context.view_layer.update()                      # 物体の今の行列を読むため
    for name, given in specs.items():
        ob, spec = bpy.data.objects[name], {**DEFAULTS, **given}
        if spec["attribute"] and spec["attribute"] not in ob.data.attributes:
            raise SystemExit(f"over.{name}.attribute の属性 {spec['attribute']} が、メッシュにありません（あるのは {sorted(a.name for a in ob.data.attributes)}）")
        front = front_mark(bpy, ob, spec["bone"], marks)
        new = ob.copy()                                  # メッシュの中身は分け合う。モディファイア・親子付け・動きは写す
        new.name = "over_" + name
        for home in ob.users_collection:
            home.objects.link(new)
        for slot in new.material_slots:
            source = slot.material
            slot.link = "OBJECT"                         # 元のメッシュの枠は変えない
            slot.material = None if source is None else material(bpy, sources[source.name], spec["alpha"], f"{source.name}.over.{name}", source_color)
        push = new.modifiers.new("over", "NODES")
        push.node_group = push_group(bpy, new.name, spec, front, spec["distance_m"] / unit)
        new.visible_shadow = False
        new[OVER_MARK] = name
        report.append({"mesh": name, "copy": new.name, "alpha": spec["alpha"], "bone": spec["bone"]})
    return report
