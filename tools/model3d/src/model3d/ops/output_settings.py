"""描く工程（render.stage・render.show）で共通の、描画エンジン（engine・cycles）と書き出し（output）の設定。省けば何も書かない
（Blender の側の既定は、従来どおり EEVEE と 8 bit の PNG）。"""
from pathlib import Path

from ..io import ToolError, sha256
from . import number
from .parameter_schema import COUNT, FLAG, INDEX, NAME, array, nullable, obj

KEYS = {"engine", "cycles", "output"}
ENGINES = ("eevee", "cycles")
CYCLES_KEYS = {"samples", "denoise", "seed", "max_bounces", "shader_to_rgb"}
OUTPUT_KEYS = {"png_depth", "exr"}
EXR_KEYS = {"depth", "codec", "passes", "aovs", "cryptomatte", "cryptomatte_levels"}
AOV_TYPES = ("color", "value")
# EXR の中の層の名前（ビューレイヤーの名前を除いた終わりの部分。版で違うものは両方）
LAYER_NAMES = {"z": ("Depth",), "normal": ("Normal",), "position": ("Position",), "vector": ("Vector",), "mist": ("Mist",),
               "emit": ("Emit", "Emission"), "environment": ("Env", "Environment"), "shadow": ("Shadow",),
               "ambient_occlusion": ("AO", "Ambient Occlusion"), "uv": ("UV",), "transparent": ("Transp", "Transparent"),
               "diffuse_direct": ("DiffDir", "Diffuse Direct"), "diffuse_color": ("DiffCol", "Diffuse Color"),
               "glossy_direct": ("GlossDir", "Glossy Direct"), "glossy_color": ("GlossCol", "Glossy Color"),
               "object": ("CryptoObject00",), "material": ("CryptoMaterial00",), "asset": ("CryptoAsset00",)}


def _names():
    from ..blender_adapter import render_output
    return render_output


def schemas():
    """engine・cycles・output の JSON Schema。"""
    r = _names()
    passes = sorted([*r.PASSES, *r.EEVEE_LAYER])
    exr = obj({"depth": {"enum": [16, 32]}, "codec": {"enum": list(r.CODECS)},
               "passes": array({"enum": passes}, uniqueItems=True),
               "aovs": array(obj({"name": NAME, "type": {"enum": list(AOV_TYPES)}}, ("name",)), uniqueItems=True),
               "cryptomatte": array({"enum": list(r.CRYPTOMATTE)}, uniqueItems=True),
               "cryptomatte_levels": {**COUNT, "maximum": 16, "multipleOf": 2}})
    return {
        "engine": {"enum": list(ENGINES), "description": "描画エンジン。省くと eevee。"},
        "cycles": nullable(obj({"samples": COUNT, "denoise": FLAG, "seed": INDEX, "max_bounces": INDEX,
                                "shader_to_rgb": {"enum": ["fail", "warn"]}})),
        "output": nullable(obj({"png_depth": {"enum": [8, 16]}, "exr": nullable(exr)})),
    }


def _table(value, key, allowed):
    if not isinstance(value, dict) or set(value) - allowed:
        unknown = sorted(set(value) - allowed) if isinstance(value, dict) else repr(value)
        raise ToolError(f"{key} は辞書にしてください（使える鍵は {sorted(allowed)}）: {unknown}")
    return value


def _choice(value, key, choices):
    if isinstance(value, bool) or value not in choices:
        raise ToolError(f"{key} は {list(choices)} のどれかにしてください: {value!r}")
    return value


def _choices(value, key, choices):
    if not isinstance(value, list) or len(set(map(str, value))) != len(value):
        raise ToolError(f"{key} は {sorted(choices)} から選んだ、重ならない並びにしてください: {value!r}")
    return [_choice(v, key, sorted(choices)) for v in value]


def read(parameters):
    """engine・cycles・output を確かめ、書いてあるものだけを返す。"""
    r, s = _names(), {}
    if "engine" in parameters:
        s["engine"] = _choice(parameters["engine"], "engine", ENGINES)
    if parameters.get("cycles") is not None:
        if s.get("engine") != "cycles":
            raise ToolError("cycles の設定は、engine を \"cycles\" にしたときだけ使います")
        cycles = _table(parameters["cycles"], "cycles", CYCLES_KEYS)
        c = {key: number(cycles, key, minimum=low, integer=True) for key, low in (("samples", 1), ("seed", 0), ("max_bounces", 0))
             if key in cycles}
        if "denoise" in cycles:
            if not isinstance(cycles["denoise"], bool):
                raise ToolError(f"cycles.denoise は true か false にしてください: {cycles['denoise']!r}")
            c["denoise"] = cycles["denoise"]
        if "shader_to_rgb" in cycles:
            c["shader_to_rgb"] = _choice(cycles["shader_to_rgb"], "cycles.shader_to_rgb", ("fail", "warn"))
        s["cycles"] = c
    if parameters.get("output") is None:
        return s
    output = _table(parameters["output"], "output", OUTPUT_KEYS)
    o = {}
    if "png_depth" in output:
        o["png_depth"] = _choice(output["png_depth"], "output.png_depth", (8, 16))
    if output.get("exr") is not None:
        exr = _table(output["exr"], "output.exr", EXR_KEYS)
        e = {}
        if "depth" in exr:
            e["depth"] = _choice(exr["depth"], "output.exr.depth", (16, 32))
        if "codec" in exr:
            e["codec"] = _choice(exr["codec"], "output.exr.codec", r.CODECS)
        if "passes" in exr:
            e["passes"] = _choices(exr["passes"], "output.exr.passes", {*r.PASSES, *r.EEVEE_LAYER})
        if "cryptomatte" in exr:
            e["cryptomatte"] = _choices(exr["cryptomatte"], "output.exr.cryptomatte", r.CRYPTOMATTE)
        if "cryptomatte_levels" in exr:
            levels = number(exr, "cryptomatte_levels", minimum=2, integer=True)
            if levels > 16 or levels % 2:
                raise ToolError(f"output.exr.cryptomatte_levels は 2〜16 の偶数にしてください: {levels!r}")
            e["cryptomatte_levels"] = levels
        if "aovs" in exr:
            aovs = exr["aovs"]
            if not isinstance(aovs, list) or not all(isinstance(a, dict) and set(a) <= {"name", "type"} and isinstance(a.get("name"), str)
                                                     and a["name"] and a.get("type", "color") in AOV_TYPES for a in aovs) \
                    or len({a["name"] for a in aovs}) != len(aovs):
                raise ToolError(f"output.exr.aovs は [{{\"name\", \"type\": color か value}}, …]（名前は重ならない）にしてください: {aovs!r}")
            e["aovs"] = [dict(a) for a in aovs]
        o["exr"] = e
    s["output"] = o
    return s


def exr_files(names):
    """PNG の名前の並び → 同じコマの EXR の名前の並び。"""
    return [_names().exr_name(name) for name in names]


def exr_manifest(frames, frames_dir, exr):
    """描いたコマの EXR の一覧（sha256・大きさ・層の名前・チャンネルの数）。頼んだパス・AOV・Cryptomatte の層が無いコマがあれば止める。
    exr は設定（既定を足す前でよい）。戻りは報告の exr に入れる辞書。"""
    r = _names()
    wanted = {**r.EXR_DEFAULTS, **exr}
    rows, missing, layers = [], [], None
    for frame in frames:
        path = Path(frames_dir) / r.exr_name(frame["file"])
        if not path.is_file():
            missing.append(frame["T"])
            continue
        head = r.exr_channels(path)
        ends = {name.rpartition(".")[2] for name in head["layers"]}
        absent = [name for name in [*wanted["passes"], *wanted["cryptomatte"]] if not ends & set(LAYER_NAMES[name])]
        absent += [a["name"] for a in wanted["aovs"] if a["name"] not in ends]
        if absent:
            raise ToolError(f"EXR に、頼んだ層がありません: {', '.join(absent)}（{path}。ある層: {head['layers']}）")
        if layers is None:
            layers = head["layers"]
        rows.append({"T": frame["T"], "file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
                     "channels": head["channels"], **({"layers": head["layers"]} if head["layers"] != layers else {})})
    return {"settings": wanted, "layers": layers, "frames": rows, "missing": missing}
