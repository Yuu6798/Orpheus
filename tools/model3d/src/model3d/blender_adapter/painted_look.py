"""look.lit の、塗った絵をそのまま見せる塗り（lit_look.py から使う。Blender の中で動かす）。

陰影まで絵に描いてあるキャラ（設定画から色を取って塗った絵など）のための塗り。舞台の光の色と強さは乗せず、影の所だけを暗くする。
- painted: 絵の色 × 影の色（shade）を Emission で出す。影の割合は、白い Diffuse BSDF を Shader to RGB で読んだ明るさ（RGB のいちばん
  強い成分）を band の smoothstep で 0（影）〜1（絵の色のまま）にしたもの。EEVEE でだけ働く。
  - shadow_only が無ければ、面の向きによる陰と、落ちてくる影の両方を見る（布・靴など）。
  - shadow_only に光の名前を書くと、Diffuse の法線をその光の来る向きに固定する。面の向きの陰が消えて、落ちてくる影だけが残る
    （髪の束のように、面ごとの陰を絵に描き切った部品）。
- matcap: 絵を UV でなく、カメラから見た面の向きで引く（金属・真珠）。絵の真ん中がカメラを向いた面、縁が横を向いた面。光も影も受けない。
- skin: 肌の柔らかい陰（skin_group の説明）。陰は明るい所からゆるく回り込み、境の所だけ赤みを増し、照りと縁の光を足す。
- shadow_lights: 上の塗りが影を読むための太陽の光。組ごとに 1 つ置き、照らすメッシュ（receivers）と、影を落とすメッシュ（blockers）を
  Light Linking で絞る。強さは、光をまっすぐ向いた面の明るさが 1 になる値（π W/m²）に決めてあり、band はこの 0〜1 の上の位置になる。
  影の縁の段は、光に小さい広がり（angle_deg）を持たせ、影の絵を標本ごとにずらして重ねて消す（use_shadow_jitter）。
光の来る向きは、材質の CombineXYZ のノードに、光の物体の行列の 3 列目（光の Z 軸）をドライバーでつないで渡す（式は使わない SUM の
ドライバー。台本の自動実行の許可は要らない）。光を回すキーやフックがあっても、描くコマごとに付いて行く。
"""
import math

LOOK_MARK = "model3d_lit_look"                           # この塗りの材質の印（値は painted・matcap・skin）
LIGHT_MARK = "model3d_shadow_light"                      # shadow_lights で置いた光の印
PAINTED_BAND = (0.30, 0.42)                              # painted の band の既定
MATCAP_SCALE = 0.492                                     # 横を向いた面が、絵の縁の 1 画素より内側に入る倍率
LIGHT_DEFAULTS = {"angle_deg": 0.2, "resolution_m": 0.0002, "filter_px": 0.8}
SKIN_GROUP = "model3d_soft_skin"
SKIN_AMOUNTS = ("depth", "red", "sheen", "edge")         # skin の、陰の濃さ・境の赤み・照り・縁の光に掛ける倍率（既定 1）


def kinds(settings):
    """設定から、元の材質の名前 → 塗りの種類（painted・matcap・skin）。"""
    out = {name: "matcap" for name in settings.get("matcap") or []}
    for key in ("painted", "skin"):
        out.update({name: key for name in settings.get(key) or {}})
    return out


class Graph:
    """式を計算のノードにする道具。ノードの出力はつなぎ、ほか（数・組・物体）は入力の値に入れる。戻りはノードの出力。"""

    def __init__(self, tree):
        self.new, self.link = tree.nodes.new, tree.links.new

    def put(self, socket, value):
        if hasattr(value, "links"):                      # ノードの出力
            self.link(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, *values, clamp=False):
        node = self.new("ShaderNodeMath")
        node.operation, node.use_clamp = operation, clamp
        for i, value in enumerate(values):
            self.put(node.inputs[i], value)
        return node.outputs[0]

    def vector(self, operation, *values):
        node = self.new("ShaderNodeVectorMath")
        node.operation = operation
        for i, value in enumerate(values):
            self.put(node.inputs["Scale" if operation == "SCALE" and i else i], value)
        return node.outputs["Value" if operation in ("DOT_PRODUCT", "LENGTH") else "Vector"]

    def step(self, low, high, value):
        """value が low で 0、high で 1 になる smoothstep（low が high より大きくてもよい）。"""
        node = self.new("ShaderNodeMapRange")
        node.interpolation_type = "SMOOTHSTEP"
        node.inputs["From Min"].default_value, node.inputs["From Max"].default_value = float(low), float(high)
        self.put(node.inputs["Value"], value)
        return node.outputs[0]


def towards(azimuth, elevation):
    """光の来る向き（単位ベクトル）。azimuth 0 が正面（-Y）、正でキャラの左（+X）、elevation は正で上（度）。"""
    a, h = math.radians(azimuth), math.radians(elevation)
    return math.sin(a) * math.cos(h), -math.cos(a) * math.cos(h), math.sin(h)


def sun(bpy, name, where):
    """名前で指した太陽の光の物体。向きが 1 つに決まる光でないと、落ちる影だけを取り出せないので、ほかの種類は止める。"""
    light = bpy.data.objects.get(name)
    if light is None or light.type != "LIGHT":
        raise SystemExit(f"{where} の光がありません: {name}（shadow_lights に書くか、.blend に太陽の光を置いてください）")
    if light.data.type != "SUN":
        raise SystemExit(f"{where} の光は太陽（SUN）にしてください: {name} は {light.data.type}")
    return light


def light_direction(tree, light):
    """光の来る向き（世界の座標）を出すノード。光の行列の 3 列目を、軸ごとに SUM のドライバーで読む。"""
    node = tree.nodes.new("ShaderNodeCombineXYZ")
    for axis in range(3):
        driver = node.inputs[axis].driver_add("default_value").driver
        driver.type = "SUM"                              # 変数 1 つの和（Python の式を使わない）
        variable = driver.variables.new()
        variable.type = "SINGLE_PROP"
        variable.targets[0].id = light
        variable.targets[0].data_path = f"matrix_world[2][{axis}]"       # Blender の行列は、列 → 行の順に並ぶ
    return node.outputs[0]


def light_level(tree, normal=None):
    """白い面に当たる光の明るさ（RGB のいちばん強い成分）の出力。normal を渡すと、面の向きの代わりにその向きの面として測る。"""
    g = Graph(tree)
    diffuse, to_rgb, separate = g.new("ShaderNodeBsdfDiffuse"), g.new("ShaderNodeShaderToRGB"), g.new("ShaderNodeSeparateColor")
    diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
    if normal is not None:
        g.link(normal, diffuse.inputs["Normal"])
    g.link(diffuse.outputs[0], to_rgb.inputs[0])
    g.link(to_rgb.outputs["Color"], separate.inputs[0])
    red, green, blue = (separate.outputs[i] for i in range(3))
    return g.math("MAXIMUM", g.math("MAXIMUM", red, green), blue)


def by_identifier(sockets, identifier):
    """identifier で引いたソケット（名前は、同じ物が並ぶことも、Blender の版で変わることもある）。"""
    return next(s for s in sockets if s.identifier == identifier)


def shaded(tree, color, level, shade, band):
    """絵の色 color を、明るさ level が band より下の所だけ shade 倍にした出力。"""
    g = Graph(tree)
    tint = g.new("ShaderNodeMix")
    tint.data_type = "RGBA"                              # 型を決めてから、型の名前でソケットを引く
    g.link(g.step(*band, level), by_identifier(tint.inputs, "Factor_Float"))
    by_identifier(tint.inputs, "A_Color").default_value = (*(float(v) for v in shade), 1.0)
    by_identifier(tint.inputs, "B_Color").default_value = (1.0, 1.0, 1.0, 1.0)
    return g.vector("MULTIPLY", color, by_identifier(tint.outputs, "Result_Color"))


def matcap_picture(tree, source):
    """絵を、カメラから見た面の向きで引いた色の出力。source は絵の出どころの画像ノード（lit_look.color_source）。"""
    g = Graph(tree)
    to_camera, picture = g.new("ShaderNodeVectorTransform"), g.new("ShaderNodeTexImage")
    to_camera.vector_type, to_camera.convert_from, to_camera.convert_to = "NORMAL", "WORLD", "CAMERA"
    picture.image, picture.interpolation = source.image, source.interpolation
    g.link(g.new("ShaderNodeNewGeometry").outputs["Normal"], to_camera.inputs[0])
    # 向き -1〜1 を、絵の中の位置 0〜1 へ
    g.link(g.vector("MULTIPLY_ADD", to_camera.outputs[0], (MATCAP_SCALE, MATCAP_SCALE, 0.0), (0.5, 0.5, 0.0)), picture.inputs["Vector"])
    return picture.outputs["Color"]


def skin_group(bpy):
    """肌の柔らかい陰のノードグループ（全部の肌の材質で分け合う）。入力は絵の色・光の来る向き・光の届く割合（影）と、SKIN_AMOUNTS の倍率。

    - 陰の深さ d: 面を少し上へ起こして見た光の当たり方（空からの柔らかい明かりの分）と、落ちてくる影から決める。下を向く面と、横を
      向く縁で少し足す。光に背を向けた面では、落ちてくる影を見ない（陰の中に、影の形が重ねて出ないように）。
    - 色: 成分ごとに exp(-係数 × d) で沈める（赤はあまり沈まない）。当たり方や影が 0 と 1 の間の所（境）では、緑と青をさらに落として
      赤みを残す。
    - 照り（光と目の間を向く所）と縁の光（画面の右の少し後ろの上から来る光と、上を向く縁）を、白へ寄せて足す。絵に赤く塗った
      くぼみ（緑が赤の 0.50〜0.78 倍より低い所）には足さない。
    係数は、1 作目の設定画の肌に合わせて決めた値。"""
    group = bpy.data.node_groups.get(SKIN_GROUP)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(SKIN_GROUP, "ShaderNodeTree")
    for name, kind in (("Color", "NodeSocketColor"), ("Light", "NodeSocketVector"), ("Through", "NodeSocketFloat"),
                       *((name, "NodeSocketFloat") for name in SKIN_AMOUNTS)):
        group.interface.new_socket(name, in_out="INPUT", socket_type=kind)
    group.interface.new_socket("Shaded", in_out="OUTPUT", socket_type="NodeSocketColor")
    g = Graph(group)
    given, geometry = g.new("NodeGroupInput").outputs, g.new("ShaderNodeNewGeometry").outputs
    calc, vector, step = g.math, g.vector, g.step
    normal, eye, light, up = geometry["Normal"], geometry["Incoming"], given["Light"], (0.0, 0.0, 1.0)

    def dot(a, b):
        return vector("DOT_PRODUCT", a, b)

    def add(a, b):
        return calc("ADD", a, b)

    def mul(a, *others):
        for b in others:
            a = calc("MULTIPLY", a, b)
        return a

    def less(a, b):
        return calc("SUBTRACT", a, b)

    # 光の当たり方（0〜1）
    upward, side_on = dot(normal, up), less(1.0, calc("ABSOLUTE", dot(normal, eye)))
    through = add(1.0, mul(step(-0.04, 0.20, dot(normal, light)), less(calc("MINIMUM", given["Through"], 1.0), 1.0)))
    facing = dot(vector("NORMALIZE", vector("ADD", normal, (0.0, 0.0, 0.30))), light)
    form = mul(add(step(-0.30, 0.62, facing), step(-0.30, 1.04, facing)), 0.5)
    bright = mul(form, add(1.0, mul(less(through, 1.0), 0.83)))
    # 陰の深さと、境の赤み
    below, rim_shade = mul(step(0.3, -1.0, upward), 0.07), mul(step(0.45, 1.0, side_on), 0.11)
    depth = mul(add(add(mul(calc("MAXIMUM", less(0.95, bright), 0.0), 0.55), below), rim_shade), given["depth"])
    red = mul(add(mul(through, less(1.0, through), 0.40), mul(form, less(1.0, form), 0.22)), given["red"])
    colour, tone = g.new("ShaderNodeSeparateColor"), g.new("ShaderNodeCombineXYZ")
    g.link(given["Color"], colour.inputs[0])
    for i, (sink, drop) in enumerate(((0.30, 0.0), (1.0, 1.0), (0.97, 0.95))):
        left = calc("EXPONENT", mul(depth, -sink))
        g.link(mul(colour.outputs[i], mul(left, less(1.0, mul(red, drop))) if drop else left), tone.inputs[i])
    # 照りと縁の光
    right = vector("NORMALIZE", vector("CROSS_PRODUCT", up, eye))                        # 画面の右
    behind = vector("ADD", vector("ADD", vector("SCALE", right, 0.7796), vector("SCALE", vector("CROSS_PRODUCT", up, right), 0.4145)),
                    (0.0, 0.0, 0.4695))
    half = calc("MAXIMUM", dot(normal, vector("NORMALIZE", vector("ADD", light, eye))), 0.0)
    sheen = mul(add(mul(calc("POWER", half, 26.0), 0.26), mul(calc("POWER", half, 200.0), 0.42)), through, given["sheen"])
    edge = calc("MAXIMUM", mul(step(0.70, 0.96, side_on), step(-0.1, 0.7, dot(normal, behind)), 0.42),
                mul(step(0.58, 0.82, side_on), step(0.12, 0.55, upward), through, 0.50))
    unpainted = step(0.50, 0.78, calc("DIVIDE", colour.outputs[1], calc("MAXIMUM", colour.outputs[0], 0.02)))
    amount = calc("MULTIPLY", add(sheen, mul(edge, given["edge"])), unpainted, clamp=True)
    whiter = vector("SCALE", vector("SUBTRACT", (1.0, 0.985, 0.98), tone.outputs[0]), amount)
    g.link(vector("ADD", tone.outputs[0], whiter), g.new("NodeGroupOutput").inputs[0])
    return group


def source_of(tree, source, source_color):
    """絵の色の出力（lit_look.source_color のノード）。絵の端の扱い（extension）も元の画像ノードに合わせる。"""
    colour = source_color(tree, source)
    if source[0] == "image":
        colour.node.extension = source[1].extension
    return colour


def finish(tree, colour):
    """色を Emission で出して、材質の出力につなぐ。"""
    emission, out = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(colour, emission.inputs["Color"])
    tree.links.new(emission.outputs[0], out.inputs["Surface"])


def painted(bpy, tree, source, spec, source_color):
    """painted の材質のノード。spec は {shade, band, shadow_only}（band と shadow_only は省ける）。"""
    colour = source_of(tree, source, source_color)
    normal = None
    if spec.get("shadow_only") is not None:
        normal = light_direction(tree, sun(bpy, spec["shadow_only"], "painted の shadow_only"))
    finish(tree, shaded(tree, colour, light_level(tree, normal), spec["shade"], spec.get("band", PAINTED_BAND)))


def matcap(tree, source, name):
    """matcap の材質のノード。"""
    if source[0] != "image":
        raise SystemExit(f"matcap の材質 {name} には、面の向きで引く絵（画像ノード）が要ります")
    finish(tree, matcap_picture(tree, source[1]))


def soft_skin(bpy, tree, source, spec, source_color):
    """skin の材質のノード。spec は {light, depth, red, sheen, edge}（light のほかは倍率。省ける）。"""
    colour, direction = source_of(tree, source, source_color), light_direction(tree, sun(bpy, spec["light"], "skin の light"))
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = skin_group(bpy)
    for name, value in (("Color", colour), ("Light", direction), ("Through", light_level(tree, direction))):
        tree.links.new(value, node.inputs[name])
    for name in SKIN_AMOUNTS:
        node.inputs[name].default_value = float(spec.get(name, 1.0))
    finish(tree, node.outputs[0])


def _group(bpy, name, meshes, where):
    """Light Linking のコレクション（場面には入れない。光の側から指すだけ）。"""
    group = bpy.data.collections.new(name)
    for mesh in meshes:
        ob = bpy.data.objects.get(mesh)
        if ob is None or ob.type != "MESH":
            raise SystemExit(f"{where} のメッシュがありません: {mesh}")
        group.objects.link(ob)
    return group


def place_lights(bpy, specs):
    """shadow_lights の光を場面に置く。戻り: 報告の辞書（光の名前 → 向き・照らすメッシュの数・影を落とすメッシュの数か None）。"""
    from mathutils import Vector
    scene, report = bpy.context.scene, {}
    unit = scene.unit_settings.scale_length
    for name, spec in specs.items():
        if bpy.data.objects.get(name) is not None:
            raise SystemExit(f"shadow_lights の名前の物体が、もう .blend にあります: {name}")
        s: dict = {**LIGHT_DEFAULTS, **spec}
        data = bpy.data.lights.new(name, "SUN")
        data.energy = math.pi                            # 光をまっすぐ向いた白い面の明るさが 1
        data.angle = math.radians(s["angle_deg"])
        data.use_shadow_jitter = s["angle_deg"] > 0
        data.shadow_maximum_resolution = s["resolution_m"] / unit
        data.shadow_filter_radius = s["filter_px"]
        light = bpy.data.objects.new(name, data)
        light.rotation_euler = Vector(towards(*s["from"])).to_track_quat("Z", "Y").to_euler()
        light[LIGHT_MARK] = True
        scene.collection.objects.link(light)
        light.light_linking.receiver_collection = _group(bpy, f"{name}.receivers", s["receivers"], f"shadow_lights.{name}.receivers")
        if s.get("blockers") is not None:
            light.light_linking.blocker_collection = _group(bpy, f"{name}.blockers", s["blockers"], f"shadow_lights.{name}.blockers")
        report[name] = {"from": list(s["from"]), "receivers": len(s["receivers"]),
                        "blockers": None if s.get("blockers") is None else len(s["blockers"])}
    return report


def other_lights(bpy, meshes):
    """影を読む塗りのメッシュ meshes に、影のための光のほかに当たる光の名前（明るさが足されて、影が薄くなる）。
    照らす物を絞った光は、メッシュのどれかを照らすときだけ数える（空のコレクションで絞った光は、Blender では全部を照らす）。"""
    found = []
    for light in bpy.data.objects:
        if light.type != "LIGHT" or light.hide_render or light.get(LIGHT_MARK):
            continue
        group = light.light_linking.receiver_collection
        if group is None:
            found.append(light.name)
            continue
        linked = {ob.name: child.light_linking.link_state for ob, child in zip(group.objects, group.collection_objects, strict=True)}
        if "INCLUDE" in linked.values():
            lit = any(linked.get(name) == "INCLUDE" for name in meshes)
        else:                                            # 照らさない物だけを書いた光は、ほかを全部照らす
            lit = any(name not in linked for name in meshes)
        if lit:
            found.append(light.name)
    return sorted(found)
