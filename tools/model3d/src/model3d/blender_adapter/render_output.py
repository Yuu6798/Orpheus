"""描く工程（render.stage・render.show）で共通の、描画エンジン・合成・書き出しの形を決める部品（Blender の中で使う）。

- エンジン: "eevee" は版で名前が違う（4.2〜4.5 は BLENDER_EEVEE_NEXT、5.x は BLENDER_EEVEE）。"cycles" は CPU で描く。
  Shader to RGB（look.toon の塗り）は EEVEE だけの節で、Cycles では黒くなるので、使っている材質があれば止める（warn なら報告だけ）。
- 合成: 4.x は scene.node_tree と Composite の節、5.x は scene.compositing_node_group と Group Output。Glare・Alpha Over の
  入口の並びも版で違うので、ここで吸収する。
- 書き出し（output）: PNG の深さ（8・16）と、コマごとの多層の OpenEXR（線形・half か float）。EXR には、選んだパス（z・normal・
  position・vector・mist・emit など）、材質の AOV Output の節の値（aovs）、Cryptomatte（object・material・asset）を入れる。
  EXR は PNG と同じ描画の結果（1 回の描画）から書く。
"""
import os

EEVEE = {"old": "BLENDER_EEVEE_NEXT", "new": "BLENDER_EEVEE"}
PASSES = {"z": "use_pass_z", "normal": "use_pass_normal", "position": "use_pass_position", "vector": "use_pass_vector",
          "mist": "use_pass_mist", "emit": "use_pass_emit", "environment": "use_pass_environment", "shadow": "use_pass_shadow",
          "ambient_occlusion": "use_pass_ambient_occlusion", "uv": "use_pass_uv",
          "diffuse_direct": "use_pass_diffuse_direct", "diffuse_color": "use_pass_diffuse_color",
          "glossy_direct": "use_pass_glossy_direct", "glossy_color": "use_pass_glossy_color"}
CYCLES_ONLY = {"uv"}                                     # EEVEE には無いパス（求めると空の層になる）
EEVEE_LAYER = {"transparent": "use_pass_transparent"}    # view_layer.eevee の側にあるパス
CRYPTOMATTE = {"object": "use_pass_cryptomatte_object", "material": "use_pass_cryptomatte_material",
               "asset": "use_pass_cryptomatte_asset"}
CODECS = ("ZIP", "ZIPS", "PIZ", "RLE", "NONE")
OUTPUT_DEFAULTS = {"png_depth": 8, "exr": None}
EXR_DEFAULTS = {"depth": 16, "codec": "ZIP", "passes": [], "aovs": [], "cryptomatte": [], "cryptomatte_levels": 6}
CYCLES_DEFAULTS = {"samples": 128, "denoise": False, "seed": 0, "max_bounces": 12, "shader_to_rgb": "fail"}
SHADER_TO_RGB = "ShaderNodeShaderToRGB"


def is_v5(version):
    return tuple(version[:2]) >= (5, 0)


def eevee_name(version):
    """EEVEE の、その版での名前。"""
    return EEVEE["new"] if is_v5(version) else EEVEE["old"]


def merged_output(output):
    """書き出しの設定に既定を足す。exr を書かなければ None のまま。"""
    out = {**OUTPUT_DEFAULTS, **(output or {})}
    if out["exr"] is not None:
        out["exr"] = {**EXR_DEFAULTS, **out["exr"]}
    return out


def merged_cycles(cycles):
    return {**CYCLES_DEFAULTS, **(cycles or {})}


def trees_with_shader_to_rgb(materials):
    """Shader to RGB の節を（入れ子のグループの中も）使っている材質の名前。"""
    def uses(tree, seen):
        if tree is None or id(tree) in seen:
            return False
        seen.add(id(tree))
        return any(n.bl_idname == SHADER_TO_RGB or (n.type == "GROUP" and uses(getattr(n, "node_tree", None), seen))
                   for n in tree.nodes)
    return sorted(m.name for m in materials if uses(m.node_tree, set()))


def drawn_objects(bpy, scene):
    """このシーンの、使うビューレイヤーで描く物。複製して置く物（コレクションの複製・ジオメトリーノード）の元も含む。"""
    def inside(layer):
        if layer.exclude or layer.collection.hide_render:
            return
        yield from (ob for ob in layer.collection.objects if not ob.hide_render)
        for child in layer.children:
            yield from inside(child)
    found = {ob.name_full: ob for layer in scene.view_layers if layer.use for ob in inside(layer.layer_collection)}
    for item in bpy.context.evaluated_depsgraph_get().object_instances:
        if item.is_instance and item.parent is not None and item.parent.original.name_full in found and not item.object.original.hide_render:
            found.setdefault(item.object.original.name_full, item.object.original)
    return list(found.values())


def used_materials(bpy, scene):
    """描く物（描画に出る物体）が使っている材質。"""
    found = {}
    for ob in drawn_objects(bpy, scene):
        for slot in getattr(ob, "material_slots", ()):
            if slot.material is not None:
                found[slot.material.name] = slot.material
    return list(found.values())


def use_engine(bpy, scene, engine, cycles=None):
    """描画エンジンを決める。戻り: 報告に書く辞書。"""
    if engine != "cycles":
        scene.render.engine = eevee_name(bpy.app.version)
        return {"engine": scene.render.engine}
    cycles = merged_cycles(cycles)
    blocked = trees_with_shader_to_rgb(used_materials(bpy, scene))
    if blocked and cycles["shader_to_rgb"] == "fail":
        raise SystemExit("engine: cycles では、Shader to RGB の節（look.toon・look.lit の塗り）が黒くなります。使っている材質: "
                         f"{', '.join(blocked)}。engine を eevee にするか、Principled などの材質に替えてください"
                         "（承知で描くなら cycles.shader_to_rgb を \"warn\" に）")
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.device, c.samples, c.seed, c.max_bounces = "CPU", int(cycles["samples"]), int(cycles["seed"]), int(cycles["max_bounces"])
    c.use_denoising = bool(cycles["denoise"])
    c.use_animated_seed = False                          # 同じコマは、同じ種で描く
    return {"engine": "CYCLES", "device": c.device, "samples": c.samples, "seed": c.seed, "max_bounces": c.max_bounces,
            "denoise": c.use_denoising, "shader_to_rgb": blocked}


def set_png(scene, depth, color_mode="RGB", compression=15):
    image = scene.render.image_settings
    if hasattr(image, "media_type"):                     # 5.x: 先に「静止画」を選ばないと PNG を選べない
        image.media_type = "IMAGE"
    image.file_format, image.color_mode, image.color_depth, image.compression = "PNG", color_mode, str(depth), compression


def start_compositor(bpy, scene, name):
    """空の合成の木を用意する。戻り: (木, Render Layers の節, 絵の出口をつなぐ関数)。"""
    if is_v5(bpy.app.version):
        tree = bpy.data.node_groups.new(name, "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        layers, out = tree.nodes.new("CompositorNodeRLayers"), tree.nodes.new("NodeGroupOutput")
        scene.compositing_node_group = tree
    else:
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()
        layers, out = tree.nodes.new("CompositorNodeRLayers"), tree.nodes.new("CompositorNodeComposite")
    scene.render.use_compositing = True
    return tree, layers, lambda socket: tree.links.new(socket, out.inputs[0])


def stop_compositor(bpy, scene):
    if is_v5(bpy.app.version):
        scene.compositing_node_group = None
    else:
        scene.use_nodes = False


def add_bloom(bpy, tree, socket):
    """にじみ（Glare の Bloom・品質 High。ほかの値は節の既定）。"""
    glare = tree.nodes.new("CompositorNodeGlare")
    if is_v5(bpy.app.version):
        glare.inputs["Type"].default_value, glare.inputs["Quality"].default_value = "Bloom", "High"
    else:
        glare.glare_type, glare.quality = "BLOOM", "HIGH"
    tree.links.new(socket, glare.inputs["Image"])
    return glare.outputs["Image"]


def add_backdrop(bpy, tree, socket, linear):
    """透けの絵 socket を、線形の色 linear の上に重ねる。"""
    color = tree.nodes.new("CompositorNodeRGB")
    color.outputs[0].default_value = (*linear, 1.0)
    over = tree.nodes.new("CompositorNodeAlphaOver")
    below, above = (0, 1) if is_v5(bpy.app.version) else (1, 2)    # 4.x の 0 番は割合
    tree.links.new(color.outputs[0], over.inputs[below])
    tree.links.new(socket, over.inputs[above])
    return over.outputs["Image"]


def prepare_exr(bpy, scene, exr):
    """EXR に入れるパス・AOV・Cryptomatte を、描くビューレイヤー全部に頼む。戻り: 報告に書く辞書。"""
    eevee = scene.render.engine != "CYCLES"
    absent = sorted(set(exr["passes"]) & CYCLES_ONLY) if eevee else sorted(set(exr["passes"]) & set(EEVEE_LAYER))
    if absent:
        raise SystemExit(f"output.exr.passes の {', '.join(absent)} は {'EEVEE' if eevee else 'Cycles'} には無いパスです")
    names = {}                                           # AOV の名前 → 書いている材質
    for material in bpy.data.materials:
        if material.node_tree is not None:
            for node in material.node_tree.nodes:
                if node.bl_idname == "ShaderNodeOutputAOV" and node.aov_name:
                    names.setdefault(node.aov_name, []).append(material.name)
    missing = [a["name"] for a in exr["aovs"] if a["name"] not in names]
    if missing:                                          # 書く節が無い AOV は、黒いだけの層になる
        raise SystemExit(f"output.exr.aovs の {', '.join(missing)} を書く AOV Output の節が、どの材質にもありません"
                         f"（ある名前: {sorted(names) or 'なし'}）")
    for layer in scene.view_layers:
        if not layer.use:
            continue
        for name in exr["passes"]:
            if name in EEVEE_LAYER:
                setattr(layer.eevee, EEVEE_LAYER[name], True)
            else:
                setattr(layer, PASSES[name], True)
        have = {a.name for a in layer.aovs}
        for spec in exr["aovs"]:
            if spec["name"] not in have:
                aov = layer.aovs.add()
                aov.name = spec["name"]
            else:
                aov = layer.aovs[spec["name"]]
            aov.type = spec.get("type", "color").upper()
        for kind in exr["cryptomatte"]:
            setattr(layer, CRYPTOMATTE[kind], True)
        if exr["cryptomatte"]:
            layer.pass_cryptomatte_depth = int(exr["cryptomatte_levels"])
    return {"passes": list(exr["passes"]), "aovs": {a["name"]: names[a["name"]] for a in exr["aovs"]},
            "cryptomatte": list(exr["cryptomatte"]), "layers": [layer.name for layer in scene.view_layers if layer.use]}


def exr_name(frame):
    """コマの絵の名前 → 同じコマの EXR の名前。"""
    return os.path.splitext(frame)[0] + ".exr"


def save_exr(bpy, scene, path, exr):
    """いま描いた結果（Render Result）を、多層の OpenEXR に書く（描き直さない）。書き出しの設定は PNG の値へ戻す。"""
    image = scene.render.image_settings
    keep = {k: getattr(image, k) for k in ("file_format", "color_mode", "color_depth", "compression")}
    if hasattr(image, "media_type"):
        image.media_type = "MULTI_LAYER_IMAGE"
    image.file_format = "OPEN_EXR_MULTILAYER"
    image.color_mode, image.color_depth, image.exr_codec = "RGBA", str(exr["depth"]), exr["codec"]
    temporary = path + ".part.exr"
    try:
        bpy.data.images["Render Result"].save_render(temporary, scene=scene)
        if not os.path.isfile(temporary):
            raise SystemExit(f"EXR を書けませんでした: {path}")
        os.replace(temporary, path)
    finally:
        if hasattr(image, "media_type"):
            image.media_type = "IMAGE"
        for k, value in keep.items():
            setattr(image, k, value)


def write_frame(bpy, scene, path, exr=None):
    """1 コマを描いて path（PNG。scene.render.filepath に入れてある）へ書く。exr があれば、同じ結果を多層の EXR にも書く。
    EXR を先に書くので、PNG だけのコマは無い（続きから描くときは、両方あるコマだけをとばす）。"""
    if exr is None:
        bpy.ops.render.render(write_still=True)
        return
    bpy.ops.render.render(write_still=False)
    save_exr(bpy, scene, exr_name(path), exr)
    bpy.data.images["Render Result"].save_render(path, scene=scene)


def exr_channels(path):
    """OpenEXR の頭だけを読んで、層の名前の並び（重ならない・並べた順）と、チャンネルの数と、[幅, 高さ] を返す（1 部の
    ファイルと、多部のファイルの両方）。画素は読まない。外部の部品は使わない。"""
    import struct
    with open(path, "rb") as stream:
        magic, version = struct.unpack("<II", stream.read(8))
        if magic != 20000630:
            raise ValueError(f"OpenEXR ではありません: {path}")

        def text():
            out = bytearray()
            while True:
                c = stream.read(1)
                if c in (b"", b"\0"):
                    return out.decode("utf-8", "replace")
                out += c

        layers, count, size = [], 0, None
        while True:
            part, channels, any_attribute = "", [], False
            while True:
                name = text()
                if not name:
                    break
                any_attribute = True
                kind = text()
                data = stream.read(struct.unpack("<i", stream.read(4))[0])
                if name == "channels" and kind == "chlist":
                    at = 0
                    while data[at] != 0:
                        end = data.index(b"\0", at)
                        channels.append(data[at:end].decode("utf-8", "replace"))
                        at = end + 1 + 16
                elif name == "name":
                    part = data.decode("utf-8", "replace")
                elif name == "dataWindow":
                    x0, y0, x1, y1 = struct.unpack("<4i", data)
                    size = [x1 - x0 + 1, y1 - y0 + 1]
            if not any_attribute:                        # 多部のファイルの、頭の終わり
                break
            count += len(channels)
            for channel in channels:
                layer = channel.rpartition(".")[0]
                layer = ".".join(filter(None, (part, layer))) if part and not layer.startswith(part) else layer
                if layer and layer not in layers:
                    layers.append(layer)
            if not version & 0x1000:
                break
    return {"layers": layers, "channels": count, "size": size}
