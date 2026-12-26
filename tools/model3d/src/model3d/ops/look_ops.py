"""見た目の準備: 骨へ移した動きのキャラに、描く前のセル調の塗りと輪郭線を付ける（Blender の中で）。"""
from pathlib import Path

from ..io import ToolError, atomic_json
from . import StepResult, execution, lighting_parameters, number, register, require
from .parameter_schema import parameters

LOOK_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "toon_look.py"
LOOK_PARAMETERS = {"blender", "meshes", "faces", "toon", "face", "outline", "timeout"}
TOON_KEYS = {"light", "threshold", "soft", "shade", "skin_shade", "tint", "lit", "rim_from", "rim_to", "rim_colors", "rim_gain",
             "face_attribute", "weak_rim", "inside_attribute", "inside_color",
             "bands", "face_shadow", "skin_meshes", "skin_highlight", "rim_scale", "real_light", "real_light_gain", "real_light_max"}
HIGHLIGHT_KEYS = {"at", "soft", "amount", "color"}
FACE_KEYS = {"lit", "emit"}
OUTLINE_KEYS = {"enabled", "meshes", "ratio", "dark", "saturation", "width_mm", "hand_attribute", "hand_line", "keep_vertices",
                "widths", "colors", "width_attribute"}


def _names(value, key, allow_none=True):
    if value is None and allow_none:
        return None
    if not isinstance(value, list) or not all(isinstance(n, str) and n for n in value) or len(set(value)) != len(value):
        raise ToolError(f"{key} はメッシュの名前（空でない・重ならない文字列）の配列にしてください: {value!r}")
    return value


def _vector(value, key, size=3, lower=None, upper=None, nonzero=False):
    if (not isinstance(value, list) or len(value) != size
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)):
        raise ToolError(f"{key} は {size} 個の数の配列にしてください: {value!r}")
    if (lower is not None and min(value) < lower) or (upper is not None and max(value) > upper):
        raise ToolError(f"{key} の数は {lower}〜{upper} にしてください: {value!r}")
    if nonzero and not any(value):
        raise ToolError(f"{key} は 0 でない向きにしてください: {value!r}")
    return [float(x) for x in value]


def _attribute(value, key):
    if value is not None and not (isinstance(value, str) and value):
        raise ToolError(f"{key} は頂点の属性の名前か null にしてください: {value!r}")
    return value


def _section(parameters, key, allowed):
    section = parameters.get(key, {})
    if not isinstance(section, dict):
        raise ToolError(f"{key} は辞書にしてください: {section!r}")
    unknown = set(section) - allowed
    if unknown:
        raise ToolError(f"{key} の知らない鍵: {sorted(unknown)}（使えるのは {sorted(allowed)}）")
    return section


def _unit(section, key, where):
    value = float(number(section, key, minimum=0))
    if value > 1:
        raise ToolError(f"{where} は 0〜1 にしてください: {value!r}")
    return value


def _shading(toon, meshes):
    """陰影を足す設定（段・顔の弱い影・肌の部品とハイライト・縁の光の強さ・実際の光）を確かめる。省いたものは書かない。"""
    t = {}
    if "bands" in toon and toon["bands"] is not None:
        bands = toon["bands"]
        if not isinstance(bands, list) or not 1 <= len(bands) <= 4 or not all(isinstance(b, dict) and set(b) == {"at", "soft", "weight"}
                                                                                for b in bands):
            raise ToolError(f"toon.bands は {{at: 光との内積の境, soft: ぼかし, weight: 重み}} の配列（1〜4）にしてください: {bands!r}")
        t["bands"] = []
        for b in bands:
            at, soft, weight = float(number(b, "at")), float(number(b, "soft", minimum=0, exclusive=True)), float(
                number(b, "weight", minimum=0, exclusive=True))
            if not -1 <= at <= 1:
                raise ToolError(f"toon.bands の at は -1〜1（光の向きと面の向きの内積）にしてください: {at!r}")
            t["bands"].append({"at": at, "soft": soft, "weight": weight})
        if abs(sum(b["weight"] for b in t["bands"]) - 1) > 1e-6:
            raise ToolError(f"toon.bands の weight の和は 1 にしてください（明るい側が 1、影の側が 0）: {bands!r}")
        if len({b["at"] for b in t["bands"]}) != len(t["bands"]):
            raise ToolError(f"toon.bands の at が重なっています: {bands!r}")
    if "face_shadow" in toon:
        t["face_shadow"] = _unit(toon, "face_shadow", "toon.face_shadow")
    if "skin_meshes" in toon and toon["skin_meshes"] is not None:
        t["skin_meshes"] = _names(toon["skin_meshes"], "toon.skin_meshes", allow_none=False)
        if not t["skin_meshes"]:
            raise ToolError("toon.skin_meshes は肌の部品の名前の並び（1 つ以上）にしてください")
        if meshes is not None and set(t["skin_meshes"]) - set(meshes):
            raise ToolError(f"toon.skin_meshes に meshes に無いメッシュがあります: {sorted(set(t['skin_meshes']) - set(meshes))}")
    if "skin_highlight" in toon and toon["skin_highlight"] is not None:
        h = toon["skin_highlight"]
        if not isinstance(h, dict) or set(h) != HIGHLIGHT_KEYS:
            raise ToolError(f"toon.skin_highlight は {{at, soft, amount, color}} にしてください: {h!r}")
        at = float(number(h, "at"))
        if not -1 <= at <= 1:
            raise ToolError(f"toon.skin_highlight.at は -1〜1 にしてください: {at!r}")
        t["skin_highlight"] = {"at": at, "soft": float(number(h, "soft", minimum=0, exclusive=True)),
                               "amount": _unit(h, "amount", "toon.skin_highlight.amount"),
                               "color": _vector(h["color"], "toon.skin_highlight.color", lower=0, upper=1)}
    if "rim_scale" in toon:
        t["rim_scale"] = float(number(toon, "rim_scale", minimum=0))
    if "real_light" in toon:
        t["real_light"] = _unit(toon, "real_light", "toon.real_light")
    for k in ("real_light_gain", "real_light_max"):
        if k in toon:
            t[k] = float(number(toon, k, minimum=0, exclusive=True))
    return t


def _line_shapes(outline):
    """線の太さと色を、メッシュや頂点ごとに変える設定。省いたものは書かない。"""
    o = {}
    for key in ("widths", "colors"):
        if key not in outline:
            continue
        value = outline[key]
        if not isinstance(value, dict) or not all(isinstance(k, str) and k for k in value):
            raise ToolError(f"outline.{key} は {{メッシュの名前: {'太さ（mm）' if key == 'widths' else '線の色 [R, G, B]'}}} にしてください: {value!r}")
        o[key] = {name: float(number(value, name, minimum=0, exclusive=True)) if key == "widths"
                  else _vector(value[name], f"outline.colors.{name}", lower=0) for name in value}
    if "width_attribute" in outline:
        o["width_attribute"] = _attribute(outline["width_attribute"], "outline.width_attribute")
    return o


def _toon_settings(parameters, meshes):
    toon = _section(parameters, "toon", TOON_KEYS)
    t = {}
    if "light" in toon:
        t["light"] = _vector(toon["light"], "toon.light", nonzero=True)
    for k in ("shade", "inside_color"):
        if k in toon:
            t[k] = _vector(toon[k], "toon." + k, lower=0, upper=1)
    if "skin_shade" in toon:
        t["skin_shade"] = None if toon["skin_shade"] is None else _vector(toon["skin_shade"], "toon.skin_shade", lower=0, upper=1)
    if "rim_colors" in toon:
        colors = toon["rim_colors"]
        if not isinstance(colors, list) or len(colors) != 2:
            raise ToolError(f"toon.rim_colors は左右 2 つの色の配列にしてください: {colors!r}")
        t["rim_colors"] = [_vector(c, "toon.rim_colors", lower=0) for c in colors]
    for k in ("threshold", "rim_from", "rim_to"):
        if k in toon:
            t[k] = float(number(toon, k))
    for k in ("soft", "lit", "rim_gain"):
        if k in toon:
            t[k] = float(number(toon, k, minimum=0))
    if "tint" in toon:
        t["tint"] = float(number(toon, "tint", minimum=0))
        if t["tint"] > 1:
            raise ToolError(f"toon.tint は 0〜1 にしてください: {t['tint']!r}")
    if t.get("rim_from", 0.60) >= t.get("rim_to", 0.72):
        raise ToolError("toon.rim_from は rim_to より小さくしてください")
    for k in ("face_attribute", "inside_attribute"):
        if k in toon:
            t[k] = _attribute(toon[k], "toon." + k)
    if "weak_rim" in toon:
        weak = toon["weak_rim"]
        if not isinstance(weak, list) or not all(isinstance(w, dict) and set(w) == {"attribute", "scale"} for w in weak):
            raise ToolError(f"toon.weak_rim は {{attribute: 属性, scale: 0〜1}} の配列にしてください: {weak!r}")
        t["weak_rim"] = []
        for w in weak:
            scale = float(number(w, "scale", minimum=0))
            if scale > 1 or not (isinstance(w["attribute"], str) and w["attribute"]):
                raise ToolError(f"toon.weak_rim の各項目は {{attribute: 属性, scale: 0〜1}} にしてください: {w!r}")
            t["weak_rim"].append({"attribute": w["attribute"], "scale": scale})
    t.update(_shading(toon, meshes))
    return t


def _outline_settings(parameters):
    outline = _section(parameters, "outline", OUTLINE_KEYS)
    o = {}
    if "enabled" in outline:
        if not isinstance(outline["enabled"], bool):
            raise ToolError(f"outline.enabled は true か false: {outline['enabled']!r}")
        o["enabled"] = outline["enabled"]
    if "meshes" in outline:
        o["meshes"] = _names(outline["meshes"], "outline.meshes")
    if "keep_vertices" in outline:
        o["keep_vertices"] = _names(outline["keep_vertices"], "outline.keep_vertices", allow_none=False)
    if "ratio" in outline:
        ratio = outline["ratio"]
        if not isinstance(ratio, dict) or not all(isinstance(k, str) and k and isinstance(v, (int, float))
                                                  and not isinstance(v, bool) and 0 < v <= 1 for k, v in ratio.items()):
            raise ToolError(f"outline.ratio は {{メッシュの名前: 残す面の割合（0 より大きく 1 以下）}} にしてください: {ratio!r}")
        o["ratio"] = {k: float(v) for k, v in ratio.items()}
    for k in ("dark", "saturation"):
        if k in outline:
            o[k] = float(number(outline, k, minimum=0))
    if "width_mm" in outline:
        o["width_mm"] = float(number(outline, "width_mm", minimum=0, exclusive=True))
    if "hand_attribute" in outline:
        o["hand_attribute"] = _attribute(outline["hand_attribute"], "outline.hand_attribute")
    if "hand_line" in outline:
        o["hand_line"] = float(number(outline, "hand_line", minimum=0))
        if o["hand_line"] > 1:
            raise ToolError(f"outline.hand_line は 0〜1 にしてください: {o['hand_line']!r}")
    o.update(_line_shapes(outline))
    return o


def _look_settings(parameters):
    meshes = _names(parameters.get("meshes"), "meshes")
    faces = _names(parameters.get("faces", []), "faces", allow_none=False)
    if meshes is not None and set(meshes) & set(faces):
        raise ToolError(f"同じメッシュを meshes と faces の両方に入れています: {sorted(set(meshes) & set(faces))}")
    face = _section(parameters, "face", FACE_KEYS)
    f = {k: float(number(face, k, minimum=0)) for k in FACE_KEYS if k in face}
    return {"meshes": meshes, "faces": faces, "toon": _toon_settings(parameters, meshes), "face": f, "outline": _outline_settings(parameters)}


@register("look.toon", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(lighting_parameters.TOON)},
          summary="骨へ移した動きのキャラ（blend）に、描く前のセル調の塗りと輪郭線を付ける（Blender の中で）。体は決まった向きの光で"
                  "影を 2 段に分け、影の色に舞台の色を混ぜ、縁の光を足して Emission で出す（既定では舞台の光を受けない。toon の "
                  "real_light で、光の当たり方を明るさだけ混ぜられる。光の色は混ぜない）。顔（faces）は"
                  "光を少し受けて絵の色を直接出す。輪郭線は、面を減らして裏返した写しを骨の変形の後に太らせる反転ハル。"
                  "舞台の色と縁の光の強さは共有のノードグループ model3d_stage_tone に置く（描く工程がコマごとに書き換える）。"
                  "Blender は外部の実行ファイルなので再利用しない（毎回実行）")
def toon_look(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from ..io import read_json
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "look.toon")
    unknown = set(parameters) - LOOK_PARAMETERS
    if unknown:
        raise ToolError(f"look.toon の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(LOOK_PARAMETERS)}）")
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"look.toon には outputs の {', '.join(missing)} が要ります")
    blender = _blender(parameters, context, "look.toon")
    settings_path = Path(context.step_dir) / "look_settings.json"
    atomic_json(settings_path, _look_settings(parameters))
    args = ["--blend", inputs["blend"], "--out-blend", outputs["blend"], "--report", outputs["report"],
            "--settings", str(settings_path)]
    record = launcher.run_blender(blender, LOOK_SCRIPT, None, args, log=Path(context.step_dir) / "blender.log",
                                  timeout=_timeout(parameters))
    report = read_json(outputs["report"])
    hulls = report.get("outline_hulls") or []
    observation = {"kind": "toon_look", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"], "meshes": len(report.get("meshes") or []),
                   "toon_materials": len(report.get("toon_materials") or []),
                   "face_materials": len(report.get("face_materials") or []), "outline_hulls": len(hulls),
                   "outline_triangles": sum(h.get("triangles", 0) for h in hulls)}
    return StepResult(observations=[observation])


LIT_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "lit_look.py"
LIT_PARAMETERS = {"blender", "meshes", "soft", "texture", "lit", "soft_lit", "extra", "floor", "ambient", "rim", "color_attribute",
                  "unlit", "painted", "matcap", "skin", "shadow_lights", "over", "timeout"}
LIT_SHADE_KEYS = {"band", "gain", "ambient"}
EXTRA_KEYS = {"from", "to"}
RIM_KEYS = {"left", "right", "edge", "gain", "amount", "materials", "side", "down", "blend"}
PAINTED_KEYS = {"shade", "band", "shadow_only"}
SKIN_KEYS = {"light", "depth", "red", "sheen", "edge"}
SHADOW_LIGHT_KEYS = {"from", "receivers", "blockers", "angle_deg", "resolution_m", "filter_px"}
OVER_KEYS = {"alpha", "distance_m", "attribute", "bone", "turn_deg"}


def _pair(value, key, increasing=True):
    """[下, 上] の 2 つの数（increasing なら下 < 上）。"""
    if (not isinstance(value, list) or len(value) != 2
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)):
        raise ToolError(f"{key} は [下, 上] の 2 つの数にしてください: {value!r}")
    if increasing and not value[0] < value[1]:
        raise ToolError(f"{key} は下を上より小さくしてください: {value!r}")
    return [float(x) for x in value]


def _material_numbers(value, key):
    """元の材質の名前 → 0 以上の数。"""
    if not isinstance(value, dict) or not all(isinstance(n, str) and n for n in value):
        raise ToolError(f"{key} は {{元の材質の名前: 数}} にしてください: {value!r}")
    out = {}
    for name, amount in value.items():
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount != amount or amount in (float("inf"), float("-inf")) \
                or amount < 0:
            raise ToolError(f"{key} の {name!r} は 0 以上の数にしてください: {amount!r}")
        out[name] = float(amount)
    return out


def _rim_settings(parameters):
    """縁の光（rim）の設定。left・right・edge は必ず書く。省いた鍵は書かない（Blender の側の既定 RIM_DEFAULTS で埋める）。"""
    rim = _section(parameters, "rim", RIM_KEYS)
    missing = sorted({"left", "right", "edge"} - set(rim))
    if missing:
        raise ToolError(f"rim には {', '.join(missing)} が要ります（left・right は縁の色 [R, G, B]、edge は面が横を向く度合いの段 [下, 上]）")
    out = {"left": [float(v) for v in _vector(rim["left"], "rim.left", lower=0)],
           "right": [float(v) for v in _vector(rim["right"], "rim.right", lower=0)],
           "edge": _pair(rim["edge"], "rim.edge")}
    for key in ("gain", "amount"):
        if key in rim:
            out[key] = float(number(rim, key, minimum=0))
    if "materials" in rim:
        out["materials"] = _material_numbers(rim["materials"], "rim.materials")
    for key in ("side", "down"):
        if key in rim:
            out[key] = _pair(rim[key], f"rim.{key}")
    if "blend" in rim:
        out["blend"] = _unit(rim, "blend", "rim.blend")
    return out


def _entries(parameters, key, allowed, required, shape):
    """名前 → 辞書の設定。(名前, その辞書, 文に書く場所の名前) を順に返す。"""
    value = parameters[key]
    if not isinstance(value, dict) or not value or not all(isinstance(n, str) and n for n in value):
        raise ToolError(f"{key} は {shape}（1 つ以上）にしてください: {value!r}")
    for name, spec in value.items():
        where = f"{key}.{name}"
        section = _section({where: spec}, where, allowed)
        missing = sorted(required - set(section))
        if missing:
            raise ToolError(f"{where} には {', '.join(missing)} が要ります")
        yield name, section, where


def _light_name(value, where):
    if not isinstance(value, str) or not value:
        raise ToolError(f"{where} は光の物体の名前にしてください: {value!r}")
    return value


def _painted_settings(parameters):
    """塗った絵をそのまま見せる塗り（painted・matcap・skin）と、その影のための光（shadow_lights）の設定。書いたものだけを返す。"""
    out: dict = {}
    if "painted" in parameters:
        out["painted"] = {}
        for name, spec, where in _entries(parameters, "painted", PAINTED_KEYS, {"shade"}, "{元の材質の名前: {shade, band, shadow_only}}"):
            entry = {"shade": _vector(spec["shade"], f"{where}.shade", lower=0, upper=1)}
            if "band" in spec:
                entry["band"] = _pair(spec["band"], f"{where}.band")
            if "shadow_only" in spec:
                entry["shadow_only"] = _light_name(spec["shadow_only"], f"{where}.shadow_only")
            out["painted"][name] = entry
    if "skin" in parameters:
        out["skin"] = {}
        for name, spec, where in _entries(parameters, "skin", SKIN_KEYS, {"light"}, "{元の材質の名前: {light, depth, red, sheen, edge}}"):
            out["skin"][name] = {"light": _light_name(spec["light"], f"{where}.light"),
                                 **{key: float(number(spec, key, minimum=0)) for key in spec if key != "light"}}
    if "matcap" in parameters:
        out["matcap"] = _names(parameters["matcap"], "matcap", allow_none=False)
        if not out["matcap"]:
            raise ToolError("matcap は元の材質の名前の並び（1 つ以上）にしてください")
    if "shadow_lights" in parameters:
        out["shadow_lights"] = {}
        for name, spec, where in _entries(parameters, "shadow_lights", SHADOW_LIGHT_KEYS, {"from", "receivers"},
                                          "{光の名前: {from, receivers, blockers, …}}"):
            entry = {"from": _vector(spec["from"], f"{where}.from", size=2)}
            if abs(entry["from"][1]) > 90:
                raise ToolError(f"{where}.from の 2 つ目（見上げる角度）は -90〜90 度にしてください: {spec['from']!r}")
            for key in ("receivers", "blockers"):
                if key in spec:
                    entry[key] = _names(spec[key], f"{where}.{key}", allow_none=False)
                    if not entry[key]:
                        raise ToolError(f"{where}.{key} はメッシュの名前の並び（1 つ以上）にしてください")
            for key in ("angle_deg", "resolution_m", "filter_px"):
                if key in spec:
                    entry[key] = float(number(spec, key, minimum=0, exclusive=key == "resolution_m"))
            out["shadow_lights"][name] = entry
    return out


def _over_settings(parameters):
    """髪の上へ透かす写し（over）の設定。書いたものだけを返す。"""
    out = {}
    for name, spec, where in _entries(parameters, "over", OVER_KEYS, {"alpha"}, "{メッシュの名前: {alpha, distance_m, attribute, bone, turn_deg}}"):
        entry = out[name] = {"alpha": _unit(spec, "alpha", f"{where}.alpha")}
        if "distance_m" in spec:
            entry["distance_m"] = float(number(spec, "distance_m", minimum=0, exclusive=True))
        for key, what in (("attribute", "頂点の属性"), ("bone", "骨")):
            if key in spec:
                if not isinstance(spec[key], str) or not spec[key]:
                    raise ToolError(f"{where}.{key} は{what}の名前にしてください: {spec[key]!r}")
                entry[key] = spec[key]
        if "turn_deg" in spec:
            entry["turn_deg"] = _pair(spec["turn_deg"], f"{where}.turn_deg")
            if entry["turn_deg"][0] < 0 or entry["turn_deg"][1] > 180:
                raise ToolError(f"{where}.turn_deg は 0〜180 度にしてください: {spec['turn_deg']!r}")
    return out


def _lit_shade_sections(parameters, out):
    for key in ("lit", "soft_lit"):
        section = _section(parameters, key, LIT_SHADE_KEYS)
        shade = {}
        if "band" in section:
            shade["band"] = _pair(section["band"], f"{key}.band")
        if "gain" in section:
            shade["gain"] = float(number(section, "gain", minimum=0))
        if "ambient" in section:
            shade["ambient"] = float(number(section, "ambient", minimum=0))
        if shade:
            out[key] = shade
    extra = _section(parameters, "extra", EXTRA_KEYS)
    if extra:
        out["extra"] = {}
        if "from" in extra:
            out["extra"]["from"] = _pair(extra["from"], "extra.from")
        if "to" in extra:
            out["extra"]["to"] = _pair(extra["to"], "extra.to", increasing=False)


def _validate_lit_material_modes(out):
    chosen = {}                                          # 塗り方は、材質ごとに 1 つ
    for key, names in (("soft", out.get("soft", [])), ("unlit", out.get("unlit", {})), ("rim.materials", out.get("rim", {}).get("materials", {})),
                       ("painted", out.get("painted", {})), ("matcap", out.get("matcap", [])), ("skin", out.get("skin", {}))):
        for name in names:
            if name in chosen and key in ("painted", "matcap", "skin"):
                raise ToolError(f"材質 {name} を {chosen[name]} と {key} の両方に入れています（塗り方が別なので、どちらか 1 つにしてください）")
            chosen[name] = key


def _lit_settings(parameters):
    """look.lit の設定を確かめる。省いたものは書かない（Blender の側の既定で埋める）。"""
    out: dict = {"meshes": _names(parameters.get("meshes"), "meshes")}
    if out["meshes"] is not None and not out["meshes"]:
        raise ToolError("meshes は塗りを替えるメッシュの名前（1 つ以上）にしてください")
    if "soft" in parameters:
        soft = parameters["soft"]
        if not isinstance(soft, list) or not all(isinstance(n, str) and n for n in soft) or len(set(soft)) != len(soft):
            raise ToolError(f"soft は材質の名前（空でない・重ならない文字列）の配列にしてください: {soft!r}")
        out["soft"] = soft
    if "texture" in parameters:
        if not isinstance(parameters["texture"], str) or not parameters["texture"]:
            raise ToolError(f"texture は絵の色の画像ノードの名前に含まれる文字にしてください: {parameters['texture']!r}")
        out["texture"] = parameters["texture"]
    _lit_shade_sections(parameters, out)
    if "floor" in parameters:
        out["floor"] = float(number(parameters, "floor", minimum=0, exclusive=True))
    if "ambient" in parameters:
        out["ambient"] = _vector(parameters["ambient"], "ambient", lower=0)
    if "rim" in parameters:
        out["rim"] = _rim_settings(parameters)
    if "color_attribute" in parameters:
        value = parameters["color_attribute"]
        if (not isinstance(value, dict) or not value
                or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in value.items())):
            raise ToolError(f"color_attribute は {{元の材質の名前: 色の属性の名前}}（空でない文字列）にしてください: {value!r}")
        out["color_attribute"] = dict(value)
    if "unlit" in parameters:
        if not parameters["unlit"]:
            raise ToolError("unlit は {元の材質の名前: 倍率} にしてください（1 つ以上）")
        out["unlit"] = _material_numbers(parameters["unlit"], "unlit")
        both = sorted(set(out["unlit"]) & set(out.get("soft", [])))
        if both:
            raise ToolError(f"unlit の材質は soft にできません（光を受けないので段が無い）: {both}")
        both = sorted(set(out["unlit"]) & set(out.get("rim", {}).get("materials", {})))
        if both:
            raise ToolError(f"unlit の材質には縁の光を足しません（rim.materials から外してください）: {both}")
    out.update(_painted_settings(parameters))
    _validate_lit_material_modes(out)
    if "over" in parameters:
        out["over"] = _over_settings(parameters)
    return out


@register("look.lit", inputs=("blend",), outputs=("blend", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(lighting_parameters.LIT)},
          summary="キャラ（blend。VRM の MToon の材質でもよい）の材質を、舞台の光の向きと色を受ける塗りに差し替える（Blender の中で）。"
                  "絵の色 ×（まわりの明るさ ＋ 光の当たり具合を 2 段に分けたもの × 光の色あい）を Emission で出す。光の当たり具合と"
                  "色あいは、白い Diffuse BSDF を Shader to RGB で読む（EEVEE でだけ働く）。元の材質は書き換えず、材質ごと新しく作って"
                  "枠に入れる。soft の材質（顔など）は段をやわらかく、まわりの明るさを多めに。まわりの明るさは、材質ごとの RGB ノード "
                  "model3d_lit_ambient に、描く工程（render.show）がコマごとに入れる。rim を書くと縁の光（面が横を向く所に、カメラから見て"
                  "左と右で色を分けた光。真下を向く縁は弱める。材質ごとの割合）を足す。縁の光の色と強さは、全部の材質が見る 1 つの"
                  "ノードグループ model3d_lit_rim にあり、コマごとに書き換えられる。color_attribute の材質は、絵の色を色の属性（頂点の色）"
                  "から読む。unlit の材質は、光を受けずに絵の色 × 倍率の決まった明るさで出す（縁の光も足さない）。painted の材質は、"
                  "陰影まで描いた絵をそのまま見せ、影の所だけを影の色で暗くする（光の色は乗らない。shadow_only なら落ちてくる影だけ）。"
                  "matcap の材質は、絵をカメラから見た面の向きで引く。skin の材質は、肌の柔らかい陰（ゆるく回り込む陰・境の赤み・照り）で"
                  "見せる。shadow_lights で、その影のための光を部品の組ごとに置く。over のメッシュ（眉など）は、前髪の上へ薄く透かした"
                  "写しも作る。"
                  "Blender は外部の実行ファイルなので再利用しない（毎回実行）")
def lit_look(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from ..io import read_json
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "look.lit")
    unknown = set(parameters) - LIT_PARAMETERS
    if unknown:
        raise ToolError(f"look.lit の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(LIT_PARAMETERS)}）")
    missing = [name for name in ("blend", "report") if name not in outputs]
    if missing:
        raise ToolError(f"look.lit には outputs の {', '.join(missing)} が要ります")
    settings = _lit_settings(parameters)
    blender = _blender(parameters, context, "look.lit")
    settings_path = Path(context.step_dir) / "lit_settings.json"
    atomic_json(settings_path, settings)
    args = ["--blend", inputs["blend"], "--out-blend", outputs["blend"], "--report", outputs["report"],
            "--settings", str(settings_path)]
    record = launcher.run_blender(blender, LIT_SCRIPT, None, args, log=Path(context.step_dir) / "blender.log",
                                  timeout=_timeout(parameters))
    report = read_json(outputs["report"])
    materials = report.get("materials") or []
    observation = {"kind": "lit_look", "exit_code": record["exit_code"], "seconds": record["seconds"],
                   "blender_version": record["blender_version"], "meshes": len(report.get("meshes") or []),
                   "materials": len(materials), "soft_materials": sum(1 for m in materials if m.get("soft")),
                   "object_slots": len(report.get("object_slots") or []),
                   "without_material": len(report.get("without_material") or [])}
    if report.get("rim") is not None:
        observation["rim_materials"] = report["rim"].get("materials")
    if any(m.get("unlit") is not None for m in materials):
        observation["unlit_materials"] = sum(1 for m in materials if m.get("unlit") is not None)
    if any(m.get("color") == "attribute" for m in materials):
        observation["attribute_materials"] = sum(1 for m in materials if m.get("color") == "attribute")
    if any("look" in m for m in materials):
        observation["looks"] = {kind: sum(1 for m in materials if m.get("look") == kind) for kind in ("painted", "matcap", "skin")}
        observation["other_lights"] = report.get("other_lights")
    if report.get("over"):
        observation["over"] = len(report["over"])
    return StepResult(observations=[observation])
