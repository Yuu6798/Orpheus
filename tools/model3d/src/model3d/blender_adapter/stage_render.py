"""Blender の中で動かす: 塗りと輪郭線を付けたキャラを、舞台と 4 つのスポットの中で、コマごとに PNG に描く。

    blender --background --factory-startup --python stage_render.py -- --blend in.blend --settings settings.json \
        --frames-dir frames --report report.json [--track track.json]

settings.json（render.stage が書く）:
- resolution（幅・高さ）、samples（EEVEE の 1 画素の標本の数）、raytracing（画面の光線追跡）、bloom（光のにじみ）、
  bone_prefix（腰の骨 <prefix>Hips）、fps（省くとトラックの fps、それも無ければ .blend の値）
- camera: トラックにカメラの無いコマのカメラ。腰の通り道を follow_sigma コマのガウスでならし、その follow 倍の所の高さ
  aim を狙う。方位 az（度。0 で正面。キャラは -Y を向く）、水平の距離 dist、高さ height、レンズ lens、縦の受光の大きさ
  sensor_height（mm）
- outline: 輪郭線の写し（look.toon の model3d_outline の印）の太さを、カメラから腰までの距離で、高さ reference_height の
  画で line_px 画素になるように書き換える。scale は元のメッシュの名前 → 太さの倍率
- stage: enabled（舞台・光・空を作る）、stripe_floor（壁の暗い帯の明るさ。明るい帯の色に掛ける）、stripe_soft（帯の境の幅）
- background: 省くと舞台の空か .blend の空。"transparent" は透けの RGBA の PNG、{"color": [R, G, B]}（0〜255）はその色の背景
  （緑抜き用。透けで描いて合成で敷くので、背景の色で人物を照らさない。ディザーは 0）。どちらも stage.enabled を false にする
- push: 描く直前の押し出しの並び。各要素は meshes（動かすメッシュ。outlines が true なら、その輪郭線の写しも）、colliders
  （当たり。閉じたメッシュ）、groups（動かす頂点の組の名前と離す量 offset_mm。並べた順で最初に重みのある組の量）、smooth
  （動かす量をならす回数）。コマごとに、組の頂点のうち当たりの中か近くにある所を、当たりの面から offset_mm だけ外へ出す。
  中か外かは 5 本の光線が当たりの面と奇数回交わる向きの多さで決める。動かす量は面のつながりでならし、組の重みを掛け、骨で
  動かす前の差に直してシェイプキー model3d_push に書く（リポジトリ外の試作の帯の直しと同じ手順）
- only: 描くコマの T（省くと全部）
- engine（"eevee" か "cycles"）、cycles（samples・denoise・seed・max_bounces・shader_to_rgb）、output（png_depth と、パス・AOV・
  Cryptomatte 入りの多層の OpenEXR）: render_output が版の違いと合わせて扱う
track.json（model3d-stage-track/0.1）: 描くコマの並びと、コマごとのカメラ・舞台・光・塗りの値。省くと、.blend のシーンの
全コマを T = 1 から順に、既定のカメラと動かない光で描く。

舞台と光（リポジトリ外の試作と同じ組み方）:
- 床: 40 m の板。暗い Principled（Base 0.006・0.006・0.01、Roughness 0.24、Specular 0.6）で、EEVEE の画面の反射を受ける。
- LED の壁（y = 7 m、幅 32 m・高さ 7 m・厚さ 0.1 m）: 物体の座標の Wave（帯）を Color Ramp（0.66〜0.76）で帯にし、暗い帯と
  明るい帯の色を混ぜて Emission で出す。模様は scroll だけ横にずれる。stage の led は横の帯（Scale 1.6・Distortion 1.5）、
  led_diag は斜めの帯（Scale 3.0・Distortion 6.0）、void は壁・塔・トラスを描かない。
- 上のトラスと両脇の塔（金属の Principled）、光の柱 8 本（細い側を上にした長さ 12 m の円錐。発光と透明を足した半透明で、
  先へ向かって、また縁ほど暗い）。
- スポット 4 つ（どれも (0, 0, 1) を向き、ぼかし 0.5）: 主光（0.8, -5, 5）2600 W・影の半径 1.2 m、補助光（-1.5, -4, 1.2）
  650 W・影なし、左右の輪郭光（-4, 4.5, 5.5）・（4, 4.5, 5.5）。
- 空: ほぼ黒（0.002, 0.002, 0.004）。EEVEE、色の変換は Standard（Look なし）、合成で Glare の Bloom（質 High）。
長さ（トラックのカメラ、既定のカメラの距離と高さ、舞台）は m で、シーンの scale_length（1 Blender 単位が何 m か）で直す。
舞台のメッシュは 1/scale_length 倍の親 model3d_stage_root の下に m のまま作り、光は強さを 1/scale_length² 倍、影の半径を
1/scale_length 倍にする。カメラの写る範囲と画面の反射の厚みも直す（単位によらず同じに見えるように）。
コマごと: 動きのコマ f へ進め、トラックの値（壁の模様・明るさ・色、輪郭光、光の柱、塗りの共有グループ、カメラ）を入れ、
輪郭線の太さを書き換えて描く。書き出すファイルがすでにあるコマはとばす（続きから描ける）。
**検証**: 本物の Blender 4.5.15 で、リポジトリ外の試作と同じキャラ・同じ値から、同じ画素になることを確かめた（docs/model3d.md）。
5.2.4 では合成素材で描き、4.5.15 との差を記録した（docs/model3d/stage.md）。
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

try:   # パッケージとして読むとき（テスト）
    from . import render_output
    from .stage_push import (  # noqa: F401
        apply_pushes,
        armature_influence,
        blend_bone_rotations,
        clearly_outside,
        drift_step,
        make_pushes,
        masked_rotation,
        outward_polygons,
        push_correction,
        push_margin,
        push_overlap,
        push_weights,
        rest_offsets,
        shape_key_problem,
        signed_volume,
        spread_push,
        sync_to_render,
        unsupported_modifiers,
        vertex_count_problem,
        vertex_need,
        weld_groups,
        weld_mean,
    )
except ImportError:   # Blender が台本として動かすとき
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import render_output
    from stage_push import (  # noqa: F401
        apply_pushes,
        armature_influence,
        blend_bone_rotations,
        clearly_outside,
        drift_step,
        make_pushes,
        masked_rotation,
        outward_polygons,
        push_correction,
        push_margin,
        push_overlap,
        push_weights,
        rest_offsets,
        shape_key_problem,
        signed_volume,
        spread_push,
        sync_to_render,
        unsupported_modifiers,
        vertex_count_problem,
        vertex_need,
        weld_groups,
        weld_mean,
    )

DEFAULTS = {
    "resolution": [1080, 1920], "samples": 64, "raytracing": True, "bloom": True, "bone_prefix": "mixamorig:", "fps": None,
    "camera": {"sensor_height": 24.0, "lens": 35.0, "az": 0.0, "dist": 3.6, "height": 1.1, "aim": 0.95, "follow": 0.6,
               "follow_sigma": 6.0},
    "outline": {"line_px": 2.4, "reference_height": 1920, "scale": {}},
    "stage": {"enabled": True, "stripe_floor": 0.02, "stripe_soft": 0.0},
    "background": None,
    "push": [],
    "only": None, "engine": "eevee", "cycles": None, "output": None,
}
TONE = "model3d_stage_tone"
WAVE = {"led": ("X", 1.5, 1.6), "led_diag": ("DIAGONAL", 6.0, 3.0), "void": ("X", 1.5, 1.6)}   # 帯の向き・Distortion・Scale
VIOLET, PINK = (0.30, 0.09, 1.0), (1.0, 0.05, 0.45)       # 塗りの共有グループが無いときの、既定の縁の色
BEAMS = 8


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="stage_render.py")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--settings", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--track")
    return ap.parse_args(argv)


def merged(settings):
    """既定の数に settings を重ねる（camera・outline・stage は中の鍵ごと）。"""
    out = {**DEFAULTS, **{k: v for k, v in settings.items() if k not in ("camera", "outline", "stage")}}
    for key in ("camera", "outline", "stage"):
        out[key] = {**DEFAULTS[key], **settings.get(key, {})}
    out["output"] = render_output.merged_output(out["output"])
    return out


def frame_name(T):
    return f"f{int(T):04d}.png"


def motion_frame(f):
    """トラックの動きのコマ f。ちょうど整数なら int、そうでなければ float のまま（小数のコマ）。"""
    f = float(f)
    return int(f) if f.is_integer() else f


def split_frame(f):
    """動きのコマ f → (frame_set に渡すコマ, subframe)。小数のコマは前のコマと、そこからの割合（0 以上 1 未満）にする。"""
    whole = math.floor(f)
    return int(whole), float(f) - whole


def scene_range(frames):
    """描く動きのコマ（小数も）を含む、シーンのコマの範囲（整数。frame_start・frame_end は整数しか受けない）。"""
    return int(math.floor(min(frames))), int(math.ceil(max(frames)))


def set_frame(scene, f):
    """シーンを動きのコマ f へ進める（小数なら subframe で前後のコマの間の時刻）。"""
    whole, sub = split_frame(f)
    scene.frame_set(whole, subframe=sub)


def frame_plan(track, frame_start, frame_end):
    """描くコマの並び [(T, f, そのコマの値)]。トラックがあればその順、無ければシーンの全コマを T = 1 から。f は小数でもよい。"""
    if track is not None:
        return [(int(fr["T"]), motion_frame(fr["f"]), fr) for fr in track["frames"]]
    return [(k + 1, f, {}) for k, f in enumerate(range(frame_start, frame_end + 1))]


def gauss_smooth(values, sigma, radius=None):
    """(n, k) の列を、列ごとに σ のガウス（±radius。省くと ±round(2σ)。端は端の値で延ばす）でならす（試作と同じ）。"""
    values = np.asarray(values, float)
    r = int(round(2 * sigma)) if radius is None else int(radius)
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    return np.stack([np.convolve(np.pad(values[:, k], r, mode="edge"), w, mode="valid") for k in range(values.shape[1])],
                    axis=1)


def orbit(target, az_deg, dist, height):
    """狙う点 target から、方位 az（度。0 で -Y 側の正面、正で +X 側）・水平の距離 dist・高さ height のカメラの位置。"""
    r = math.radians(az_deg)
    return (target[0] + math.sin(r) * dist, target[1] - math.cos(r) * dist, height)


def outline_width(distance, lens, sensor_height, line_px, reference_height, res_y):
    """カメラから distance（m）の所で、高さ reference_height の画で line_px 画素になる線の太さ（m）。
    試作と同じ順に計算する（結果は解像度によらない）。"""
    px_per_m = res_y / 2 / (sensor_height / 2 / lens * distance)
    return line_px * (res_y / reference_height) / px_per_m


def light_energy(watts, unit):
    """m で決めた光の強さ（W）を、1 Blender 単位が unit m のシーンで同じ明るさにする強さ。光は Blender 単位の距離の 2 乗で
    弱まるので、1/unit² 倍にする。"""
    return watts / unit ** 2


def hull_strength(width_bu, unit, per, scale):
    """輪郭線の写しの Displace の強さ（中の単位。外へ太らせるので負）。width_bu は Blender 単位の太さ。unit（シーンの
    scale_length。1 Blender 単位が何 m か）で m に直してから、写しの換算 per（中の単位 1 が何 m か）で割る。"""
    return -(width_bu * unit / per) * scale


def tone_values(spec, initial):
    """そのコマの塗りの共有グループの値: .blend の最初の値に、トラックの値を重ねる（省いた値は、前のコマでなく最初の値に戻る）。"""
    return {**initial, **spec.get("tone", {})}


def static_values(tone_colors, stripe_floor):
    """トラックに無いコマの、動かない光と壁の値（色は塗りの共有グループの a・b）。"""
    a, b = (list(c) for c in tone_colors)
    return {"stage": "led",
            "wall": {"strength": 1.0, "color": a, "dark": [v * stripe_floor for v in a], "scroll": 0.0},
            "rims": [{"energy": 1500.0, "color": a}, {"energy": 1500.0, "color": b}],
            "beams": {"gain": 0.9, "rotations": [[math.radians(-18.0), math.radians(-12.0 if j < BEAMS // 2 else 12.0), 0.0]
                                                 for j in range(BEAMS)],
                      "colors": [b if j % 2 == 0 else a for j in range(BEAMS)]}}


def frame_values(spec, static, stripe_floor):
    """そのコマの舞台と光の値: 動かない値に、トラックの値を部分ごとに重ねる。暗い帯の色を省いて明るい帯の色を渡すと、
    明るい帯の色 × stripe_floor にする。"""
    out = {"stage": spec.get("stage", static["stage"])}
    wall = {**static["wall"], **spec.get("wall", {})}
    if "color" in spec.get("wall", {}) and "dark" not in spec["wall"]:
        wall["dark"] = [v * stripe_floor for v in wall["color"]]
    out["wall"] = wall
    out["rims"] = [{**s, **t} for s, t in zip(static["rims"], spec.get("rims", [{}, {}]))]
    out["beams"] = {**static["beams"], **spec.get("beams", {})}
    return out


def build_stage(bpy, stage, unit=1.0):
    """舞台（床・LED の壁・トラスと塔・光の柱）と光と空を作る。戻り: コマごとに書き換える物。
    大きさと置き場所は m で決めてある。メッシュは 1/unit 倍の親 model3d_stage_root の下に m のまま作り（模様は物体の中の座標で
    決まるので変わらない）、光は Blender 単位の場所に置いて、強さを 1/unit² 倍・影の半径を 1/unit 倍にする（距離の 2 乗で弱まる
    ため）。unit はシーンの scale_length（1 Blender 単位が何 m か）。"""
    from mathutils import Vector
    sc = bpy.context.scene
    coll = bpy.data.collections.new("model3d_stage")
    sc.collection.children.link(coll)
    vl = bpy.context.view_layer
    vl.active_layer_collection = vl.layer_collection.children[coll.name]
    root = bpy.data.objects.new("model3d_stage_root", None)
    coll.objects.link(root)
    root.scale = (1.0 / unit,) * 3

    def emit_mat(name, blend=False):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        if blend:
            add = nt.nodes.new("ShaderNodeAddShader")
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            nt.links.new(em.outputs[0], add.inputs[0])
            nt.links.new(tr.outputs[0], add.inputs[1])
            nt.links.new(add.outputs[0], out.inputs[0])
            m.surface_render_method = "BLENDED"
        else:
            nt.links.new(em.outputs[0], out.inputs[0])
        return m, em

    def box(name, loc, size, mat):
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        o = bpy.context.object
        o.name, o.scale = name, size
        bpy.ops.object.transform_apply(scale=True)
        o.data.materials.append(mat)
        o.parent = root
        return o

    def principled(name, values):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
        for key, value in values.items():
            b.inputs[key].default_value = value
        return m

    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = "stage_floor"
    floor.parent = root
    floor.data.materials.append(principled("stage_floor", {"Base Color": (0.006, 0.006, 0.01, 1), "Roughness": 0.24,
                                                           "Specular IOR Level": 0.6}))
    wall_m, wall_e = emit_mat("stage_led")
    nt = wall_m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    wv = nt.nodes.new("ShaderNodeTexWave")
    wv.bands_direction = "X"
    wv.inputs["Scale"].default_value = 1.6
    wv.inputs["Distortion"].default_value = 1.5
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.66 - stage["stripe_soft"]
    ramp.color_ramp.elements[1].position = 0.76 + stage["stripe_soft"]
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(tc.outputs["Object"], mp.inputs[0])
    nt.links.new(mp.outputs[0], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs[0], mix.inputs[0])          # Factor
    nt.links.new(mix.outputs[2], wall_e.inputs["Color"])  # Result（色）
    walls = [box("stage_wall", (0, 7.0, 3.5), (32.0, 0.1, 7.0), wall_m)]
    tm = principled("stage_truss", {"Base Color": (0.05, 0.05, 0.06, 1), "Metallic": 0.8, "Roughness": 0.4})
    walls += [box("stage_tower", (x, 6.5, 3.8), (0.4, 0.4, 7.6), tm) for x in (-16.5, 16.5)]
    walls += [box("stage_truss", (0, y, 7.6), (33.4, 0.4, 0.4), tm) for y in (6.5, 0.5)]
    walls += [box("stage_truss_side", (x, 3.5, 7.6), (0.4, 6.4, 0.4), tm) for x in (-16.5, -6.0, 6.0, 16.5)]
    beams = []
    for i in range(BEAMS):
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=1.0, radius2=0.05, depth=12.0, location=(0, 0, -6.0),
                                        end_fill_type="NOTHING")
        c = bpy.context.object
        bpy.ops.object.transform_apply(location=True)    # 器具（細い側）を原点にする
        c.name = f"stage_beam{i}"
        c.location = (-9.8 + i * 2.8, 6.2, 7.4)
        c.rotation_mode = "XYZ"
        c.parent = root
        m, em = emit_mat(f"stage_beam{i}", blend=True)
        n2 = m.node_tree
        gc = n2.nodes.new("ShaderNodeTexCoord")
        sep = n2.nodes.new("ShaderNodeSeparateXYZ")
        mr = n2.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = -7.5
        mr.inputs["From Max"].default_value = 0.0
        gain = n2.nodes.new("ShaderNodeMath")
        gain.operation = "MULTIPLY"
        n2.links.new(gc.outputs["Object"], sep.inputs[0])
        n2.links.new(sep.outputs["Z"], mr.inputs["Value"])
        sq = n2.nodes.new("ShaderNodeMath")              # 先へ向かって早く消える
        sq.operation = "POWER"
        sq.inputs[1].default_value = 1.6
        n2.links.new(mr.outputs[0], sq.inputs[0])
        lw = n2.nodes.new("ShaderNodeLayerWeight")       # 円錐の縁をやわらかくする
        lw.inputs["Blend"].default_value = 0.5
        inv = n2.nodes.new("ShaderNodeMath")
        inv.operation = "POWER"
        inv.inputs[1].default_value = 3.0
        one = n2.nodes.new("ShaderNodeMath")
        one.operation = "SUBTRACT"
        one.inputs[0].default_value = 1.0
        n2.links.new(lw.outputs["Facing"], one.inputs[1])
        n2.links.new(one.outputs[0], inv.inputs[0])
        both = n2.nodes.new("ShaderNodeMath")
        both.operation = "MULTIPLY"
        n2.links.new(sq.outputs[0], both.inputs[0])
        n2.links.new(inv.outputs[0], both.inputs[1])
        n2.links.new(both.outputs[0], gain.inputs[0])
        n2.links.new(gain.outputs[0], em.inputs["Strength"])
        c.data.materials.append(m)
        beams.append((c, em, gain))

    def spot(name, loc, energy, color, size):
        d = bpy.data.lights.new(name, "SPOT")
        d.energy, d.color, d.spot_size, d.spot_blend = light_energy(energy, unit), color, size, 0.5
        d.shadow_soft_size = d.shadow_soft_size / unit
        o = bpy.data.objects.new(name, d)
        coll.objects.link(o)
        o.location = Vector(loc) / unit
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat("-Z", "Y")
        return d

    key = spot("stage_key", (0.8, -5.0, 5.0), 2600, (1.0, 0.97, 0.95), 0.7)
    fill = spot("stage_fill", (-1.5, -4.0, 1.2), 500, (0.8, 0.8, 1.0), 1.2)
    rim_a = spot("stage_rimA", (-4.0, 4.5, 5.5), 1500, VIOLET, 0.9)
    rim_b = spot("stage_rimB", (4.0, 4.5, 5.5), 1500, PINK, 0.9)
    key.shadow_soft_size = 1.2 / unit                   # 硬い影が脚や顔の形の歪みに見えるので、やわらかくする
    fill.energy, fill.use_shadow = light_energy(650, unit), False
    world = bpy.data.worlds.new("model3d_world")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.002, 0.002, 0.004, 1)
    vl.active_layer_collection = vl.layer_collection
    return {"wall_emission": wall_e, "wall_mix": mix, "wall_mapping": mp, "wall_wave": wv, "walls": walls, "beams": beams,
            "rims": (rim_a, rim_b), "unit": unit}


def set_stage(handles, kind):
    for o in handles["walls"]:
        o.hide_render = (kind == "void")
    wave = handles["wall_wave"]
    wave.bands_direction, distortion, scale = WAVE[kind]
    wave.inputs["Distortion"].default_value = distortion
    wave.inputs["Scale"].default_value = scale


def set_lights(handles, values):
    w = values["wall"]
    handles["wall_emission"].inputs["Strength"].default_value = w["strength"]
    handles["wall_mix"].inputs[6].default_value = (*w["dark"], 1)       # A（暗い帯）
    handles["wall_mix"].inputs[7].default_value = (*w["color"], 1)      # B（明るい帯）
    handles["wall_mapping"].inputs["Location"].default_value = (w["scroll"], 0, 0)
    for light, rim in zip(handles["rims"], values["rims"]):
        light.energy = light_energy(rim["energy"], handles["unit"])
        light.color = rim["color"]
    b = values["beams"]
    for (c, em, gain), rotation, color in zip(handles["beams"], b["rotations"], b["colors"]):
        c.rotation_euler = rotation
        gain.inputs[1].default_value = b["gain"]
        em.inputs["Color"].default_value = (*color, 1)


def apply_render(bpy, settings):
    """描画エンジン・大きさ・色・合成を入れる。戻り: 報告に書くエンジンの中身。"""
    sc = bpy.context.scene
    engine = render_output.use_engine(bpy, sc, settings["engine"], settings["cycles"])
    sc.eevee.taa_render_samples = settings["samples"]
    sc.eevee.use_raytracing = settings["raytracing"]
    sc.eevee.ray_tracing_method = "SCREEN"
    sc.render.resolution_x, sc.render.resolution_y = settings["resolution"]
    sc.render.resolution_percentage = 100
    sc.render.use_motion_blur = False                   # キーフレームを使わず、描く前に値を入れるので、動きのぶれは使えない
    background = settings.get("background")
    sc.render.film_transparent = background is not None    # 色の背景も、透けで描いてから合成で敷く（空の色で人物を照らさない）
    render_output.set_png(sc, settings["output"]["png_depth"], "RGBA" if background == "transparent" else "RGB")
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    color = background.get("color") if isinstance(background, dict) else None
    if color is not None:
        sc.render.dither_intensity = 0.0                 # 背景の色を画素まで決まった値にする（緑抜きのキーの色）
    if settings["bloom"] or color is not None:
        tree, layers, finish = render_output.start_compositor(bpy, sc, "model3d_stage")
        out = layers.outputs["Image"]
        if settings["bloom"]:
            out = render_output.add_bloom(bpy, tree, out)
        if color is not None:
            out = render_output.add_backdrop(bpy, tree, out, srgb_to_linear(color))
        finish(out)
    else:
        render_output.stop_compositor(bpy, sc)
    if settings["output"]["exr"] is not None:
        engine["exr"] = render_output.prepare_exr(bpy, sc, settings["output"]["exr"])
    return engine


def srgb_to_linear(color):
    """0〜255 の sRGB の色を、合成の線形の値に（Standard の表示で同じ 0〜255 に戻る）。"""
    out = []
    for v in color:
        c = v / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def hip_path(bpy, arm, hips, frames, sigma):
    """動きのコマごとの、ならした腰の位置（世界）。骨だけを動かして測る（部品の変形は止めて速くする。後で戻す）"""
    sc = bpy.context.scene
    mods = [(m, m.show_viewport) for o in bpy.data.objects if o.type == "MESH" for m in o.modifiers]
    for m, _ in mods:
        m.show_viewport = False
    points = []
    for f in frames:
        set_frame(sc, f)
        points.append(np.array(arm.matrix_world @ hips.head))
    for m, shown in mods:
        m.show_viewport = shown
    return {f: p for f, p in zip(frames, gauss_smooth(points, sigma))}


def version_problem(version):
    """この描き方が動かない Blender の版なら、その理由。4.2 より前は EEVEE Next が無い。4.5.15 と 5.2.4 で描いて確かめた
    （エンジンの名前と合成の API の違いは render_output が吸収する。2 つの版の絵の差は docs/model3d/stage.md）。"""
    if tuple(version[:2]) < (4, 2):
        return (f"render.stage は EEVEE Next（Blender 4.2 以降）の描き方で、Blender {'.'.join(str(v) for v in version[:3])} では"
                "動きません（docs/model3d.md の「Blender 5.2 と VRM Add-on」）")
    return None


def main(argv=None):
    import bpy  # Blender の中でだけ使える
    from mathutils import Vector

    problem = version_problem(bpy.app.version)
    if problem:
        raise SystemExit(problem)
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = parse_args(argv)
    with open(a.settings, encoding="utf-8") as stream:
        settings = merged(json.load(stream))
    track = None
    if a.track:
        with open(a.track, encoding="utf-8") as stream:
            track = json.load(stream)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    sc = bpy.context.scene
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not armatures:
        raise SystemExit("アーマチュアがありません")
    arm = armatures[0] if not settings.get("armature") else next((o for o in armatures if o.name == settings["armature"]), None)
    if arm is None:
        raise SystemExit(f"アーマチュア {settings['armature']} がありません（ある物: {sorted(o.name for o in armatures)}）")
    hips_name = settings.get("hips_bone") or settings["bone_prefix"] + "Hips"
    if hips_name not in arm.pose.bones:
        raise SystemExit(f"腰の骨がありません（bone_prefix か hips_bone を確かめてください）: {hips_name}")
    hips = arm.pose.bones[hips_name]
    plan = frame_plan(track, sc.frame_start, sc.frame_end)
    fps = settings["fps"] or (track or {}).get("fps") or sc.render.fps / sc.render.fps_base
    if float(fps).is_integer():
        sc.render.fps, sc.render.fps_base = int(fps), 1.0
    else:
        sc.render.fps = int(math.ceil(fps))
        sc.render.fps_base = sc.render.fps / fps
    action_frames = [f for _, f, _ in plan]
    sc.frame_start, sc.frame_end = scene_range(action_frames)
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    stage, cam_s, line = settings["stage"], settings["camera"], settings["outline"]
    unit = float(sc.unit_settings.scale_length)          # 1 Blender 単位が何 m か（トラックと設定の長さは m）
    handles = build_stage(bpy, stage, unit) if stage["enabled"] else None
    engine = apply_render(bpy, settings)
    trace = sc.eevee.ray_tracing_options                 # 画面の反射の厚みは Blender 単位なので、m のまま同じに見えるよう直す
    trace.screen_trace_thickness = trace.screen_trace_thickness / unit
    tone = bpy.data.node_groups.get(TONE)
    tone_initial = ({"a": list(tone.nodes["a"].outputs[0].default_value)[:3], "b": list(tone.nodes["b"].outputs[0].default_value)[:3],
                     "gain": tone.nodes["gain"].outputs[0].default_value} if tone is not None else None)
    static = static_values((tone_initial["a"], tone_initial["b"]) if tone is not None else (VIOLET, PINK), stage["stripe_floor"])
    cam_d = bpy.data.cameras.new("model3d_cam")
    cam_d.sensor_fit, cam_d.sensor_height, cam_d.lens = "VERTICAL", cam_s["sensor_height"], cam_s["lens"]
    cam = bpy.data.objects.new("model3d_cam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_mode = "QUATERNION"
    cam_d.clip_start, cam_d.clip_end = cam_d.clip_start / unit, cam_d.clip_end / unit   # 写る範囲も m のまま
    needs_path = any("camera" not in spec for _, _, spec in plan)
    path = hip_path(bpy, arm, hips, sorted(set(action_frames)), cam_s["follow_sigma"]) if needs_path else {}
    hulls = []
    for o in bpy.data.objects:                           # 輪郭線の写し（look.toon）: 太らせる Displace と、中の単位の換算
        if o.type == "MESH" and o.get("model3d_outline"):
            mod = o.modifiers.get(o.get("model3d_outline_modifier", "out"))
            if mod is not None:
                hulls.append((o, mod, float(o.get("model3d_outline_m_per_local", 1.0)),
                              float(line["scale"].get(o["model3d_outline"], 1.0))))
    pushes, push_notes = make_pushes(bpy, settings["push"], unit) if settings["push"] else ([], [])
    push_frames = []
    only = set(settings["only"]) if settings["only"] else None
    os.makedirs(a.frames_dir, exist_ok=True)
    res_y = settings["resolution"][1]
    exr = settings["output"]["exr"]
    rendered, existing, distances, widths, from_track = [], [], [], [], 0
    began = time.time()
    for T, f, spec in plan:
        file = os.path.join(a.frames_dir, frame_name(T))
        if only is not None and T not in only:
            continue
        exr_file = render_output.exr_name(file) if exr is not None else None
        if os.path.exists(file) and (exr_file is None or os.path.exists(exr_file)):
            existing.append(T)
            continue
        t0 = time.time()
        set_frame(sc, f)
        if handles is not None:
            values = frame_values(spec, static, stage["stripe_floor"])
            set_stage(handles, values["stage"])
            set_lights(handles, values)
        if tone is not None:                             # 毎コマ入れ直す（前のコマの値を引き継がない）
            values_t = tone_values(spec, tone_initial)
            tone.nodes["a"].outputs[0].default_value = (*values_t["a"], 1)
            tone.nodes["b"].outputs[0].default_value = (*values_t["b"], 1)
            tone.nodes["gain"].outputs[0].default_value = values_t["gain"]
        if "camera" in spec:
            loc, target = Vector(spec["camera"]["location"]) / unit, Vector(spec["camera"]["target"]) / unit   # m → Blender 単位
            cam_d.lens = spec["camera"].get("lens", cam_s["lens"])
            from_track += 1
        else:
            hip = path[f]
            target = Vector((hip[0] * cam_s["follow"], hip[1] * cam_s["follow"], cam_s["aim"] / unit))   # 腰は Blender 単位
            loc = Vector(orbit(target, cam_s["az"], cam_s["dist"] / unit, cam_s["height"] / unit))
            cam_d.lens = cam_s["lens"]
        cam.location = loc
        cam.rotation_quaternion = (target - loc).to_track_quat("-Z", "Y")
        d = (loc - arm.matrix_world @ hips.head).length    # Blender 単位
        distances.append(d * unit)
        if hulls:
            wid = outline_width(d, cam_d.lens, cam_d.sensor_height, line["line_px"], line["reference_height"], res_y)
            widths.append(wid * unit)
            for _, mod, per, scale in hulls:
                mod.strength = hull_strength(wid, unit, per, scale)
        bpy.context.view_layer.update()
        if pushes:                                       # 描く直前に押し出す（輪郭線の太さを入れた後の形で測る）
            moved = apply_pushes(bpy, pushes)
            entry = {"T": T, "f": f, "objects": {k: list(v) for k, v in moved.items()}}
            drift = {k: list(v) for push in pushes for k, v in push.drift.items()}
            if drift:                                    # 法線の Displace のずれ（mm: 打ち消す前, 後）
                entry["drift_mm"] = drift
            again = {k: n for push in pushes for k, n in push.rechecked.items()}
            if again:                                    # 直した位置で調べ直して、ほかの当たりの分も足した頂点
                entry["rechecked"] = again
            flat = {k: n for push in pushes for k, n in push.unconverted.items()}
            if flat:                                     # 骨の動きが潰れて直せなかった頂点（直さずに描く）
                entry["unconverted"] = flat
                print(f"PUSH T {T} f {f}: 骨の動きが潰れて直せなかった頂点 {flat}", flush=True)
            push_frames.append(entry)
        sc.render.filepath = file
        render_output.write_frame(bpy, sc, file, exr)
        rendered.append(T)
        print(f"T {T} f {f} {time.time() - t0:.1f}s", flush=True)
    seconds = time.time() - began

    def span(values, k=1.0):
        return {"min": round(min(values) * k, 4), "max": round(max(values) * k, 4)} if values else None

    report = {"schema_version": "model3d-stage-render/0.1", "blender": bpy.app.version_string,
              "planned": [{"T": T, "f": f} for T, f, _ in plan], "rendered": rendered, "skipped_existing": existing,
              "fps": fps, "resolution": settings["resolution"], "scale_length": unit, "engine": sc.render.engine,
              "samples": settings["samples"], "engine_settings": engine,
              "color": {"view_transform": sc.view_settings.view_transform, "look": sc.view_settings.look,
                        "exposure": sc.view_settings.exposure, "gamma": sc.view_settings.gamma,
                        "display": sc.display_settings.display_device},
              "camera": {"from_track": from_track, "default": len(rendered) - from_track, "distance_to_hips_m": span(distances)},
              "outline": {"hulls": len(hulls), "width_mm": span(widths, 1000.0)},
              "push": ({"pushes": push_notes, "frames": push_frames,
                        "max_mm": {name: max(fr["objects"][name][1] for fr in push_frames)
                                   for name in (push_frames[0]["objects"] if push_frames else {})}} if pushes else None),
              "stage": bool(stage["enabled"]), "background": settings.get("background"), "seconds": round(seconds, 1),
              "seconds_per_frame": round(seconds / len(rendered), 2) if rendered else None, "settings": settings}
    with open(a.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
    print(json.dumps({"planned": len(plan), "rendered": len(rendered), "skipped_existing": len(existing)}))


if __name__ == "__main__":
    main()
