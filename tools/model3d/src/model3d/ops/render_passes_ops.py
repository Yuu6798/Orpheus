"""render.passes: キャラを要素（room・char・shade・disc・head・床反射・分身・効果）に分けて簡易描画する。"""
import itertools
import math
from pathlib import Path
from typing import Any

from ..io import ToolError, atomic_json, resolve_path, sha256
from . import StepResult, execution, number, register, render_parameters, require
from .parameter_schema import parameters
from .render_common import _flag, _name, _names, _pair, _render_settings, _section, _track

PASS_SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "pass_render.py"
PASS_PARAMETERS = {"blender", "addons", "blender_extensions", "resolution", "passes", "format", "quality", "antialiasing", "camera",
                   "dancer", "disc", "head", "room", "shade", "mirror", "phantoms", "fx", "pool", "bone_prefix", "armature", "fps",
                   "passes_dir", "only", "timeout", "expressions", "settle"}
EXPRESSION_KEYS = {"objects", "images", "times", "shape_keys", "values"}
PASS_CAMERA_KEYS = {"sensor_height", "lens", "clip"}
DANCER_KEYS = {"bones", "sigma"}
DISC_KEYS = {"radius", "vertices", "height"}
ROOM_KEYS = {"collection", "world"}
SHADE_KEYS = {"studio_light", "rotate_z"}
MIRROR_KEYS = {"passes", "height"}
PHANTOM_KEYS = {"items", "during", "mirror", "point", "sigma_s", "reach", "frame0", "fps"}
FX_KEYS = {"shapes", "levels", "clock", "rate", "during", "frame0", "fps", "sigmas", "reach", "occluders"}
FX_LEVELS = ("embers", "trails", "sparks", "ring", "flare")
POOL_KEYS = {"centre", "radii", "segments", "falloff", "floor", "floor_falloff", "height", "during"}
ANTIALIASING = ("OFF", "FXAA", "5", "8", "11", "16", "32")


def _expression_values(values):
    """expressions.values（{形状キー: [[秒, 値], …]}。秒は小さい順で重ならない）を確かめる。"""
    if not isinstance(values, dict):
        raise ToolError(f"expressions.values は {{形状キー: [[秒, 値], …]}} にしてください: {values!r}")
    checked = {}
    for key, points in values.items():
        if not isinstance(key, str) or not key:
            raise ToolError(f"expressions.values の形状キーの名前は空でない文字列にしてください: {key!r}")
        if (not isinstance(points, list) or not points
                or not all(isinstance(p, list) and len(p) == 2 and all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
                                                                       for v in p) for p in points)):
            raise ToolError(f"expressions.values.{key} は [[秒, 値], …]（有限の数）にしてください")
        seconds = [float(p[0]) for p in points]
        if any(b <= a for a, b in itertools.pairwise(seconds)):
            raise ToolError(f"expressions.values.{key} の秒は小さい順にし、重ねないでください")
        checked[key] = [[float(t), float(v)] for t, v in points]
    return checked


def _expression_settings(value, recipe_dir):
    """render.passes の expressions を確かめ、絵のパスを絶対パスにする（recipe からの相対パスも可）。"""
    if not isinstance(value, dict):
        raise ToolError(f"expressions は {{\"objects\": …, \"images\": …, \"times\": …}} にしてください: {value!r}")
    unknown = set(value) - EXPRESSION_KEYS
    if unknown:
        raise ToolError(f"expressions の知らない鍵: {sorted(unknown)}（使えるのは {sorted(EXPRESSION_KEYS)}）")
    objects = _names(value.get("objects"), "expressions.objects")
    values = _expression_values(value["values"]) if "values" in value else {}
    if values and "times" not in value:                 # 形状キーの値の時刻のキーだけ（名前の表は無い）
        if value.get("images") or value.get("shape_keys"):
            raise ToolError("expressions の images・shape_keys は、times（[[秒, 表情], …]）といっしょに使ってください")
        return {"objects": objects, "images": {}, "times": [], "shape_keys": {}, "values": values}
    images = value.get("images", {})
    if not isinstance(images, dict) or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in images.items()):
        raise ToolError(f"expressions.images は {{表情: 絵のパス}} にしてください: {images!r}")
    resolved = {}
    for name, path in images.items():
        full = resolve_path(recipe_dir, path) if recipe_dir is not None else Path(path)
        if not Path(full).is_file():
            raise ToolError(f"expressions.images の絵がありません（{name}）: {full}")
        resolved[name] = str(Path(full).resolve())
    times = value.get("times")
    if (not isinstance(times, list) or not times
            or not all(isinstance(e, list) and len(e) == 2 and isinstance(e[0], (int, float)) and not isinstance(e[0], bool)
                       and isinstance(e[1], str) and e[1] for e in times)):
        raise ToolError(f"expressions.times は [[秒, 表情], …] にしてください: {times!r}")
    starts = [float(e[0]) for e in times]
    if any(b < a for a, b in itertools.pairwise(starts)):
        raise ToolError(f"expressions.times は秒の小さい順にしてください: {starts}")
    shape_keys = value.get("shape_keys", {})
    if not isinstance(shape_keys, dict) or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in shape_keys.items()):
        raise ToolError(f"expressions.shape_keys は {{表情: 形状キーの名前}} にしてください: {shape_keys!r}")
    named = {e[1] for e in times}
    unused = sorted((set(resolved) | set(shape_keys)) - named)
    if unused:
        raise ToolError(f"expressions の images・shape_keys に、times に出てこない表情があります: {unused}")
    if not resolved and not shape_keys and not values:
        raise ToolError("expressions には images（表情の絵）か shape_keys（表情の形状キー）か values（形状キーの値の時刻のキー）が要ります")
    both = sorted(set(shape_keys.values()) & set(values))
    if both:
        raise ToolError(f"expressions の shape_keys と values に同じ形状キーがあります（どちらで決めるか曖昧になる）: {both}")
    return {"objects": objects, "images": resolved, "times": [[float(t), name] for t, name in times], "shape_keys": dict(shape_keys),
            "values": values}


def _pass_camera_settings(parameters):
    camera = _section(parameters, "camera", PASS_CAMERA_KEYS)
    c = {}
    for key in ("sensor_height", "lens"):
        if key in camera:
            c[key] = float(number(camera, key, minimum=0, exclusive=True))
    if "clip" in camera:
        clip = camera["clip"]
        if (not isinstance(clip, list) or len(clip) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in clip) or not 0 < clip[0] < clip[1]):
            raise ToolError(f"camera.clip は [近い所, 遠い所]（m。0 < 近い所 < 遠い所）にしてください: {clip!r}")
        c["clip"] = [float(v) for v in clip]
    return c


def _pass_room_settings(parameters, kinds):
    room = _section(parameters, "room", ROOM_KEYS)
    r = {}
    if "collection" in room:
        r["collection"] = _name(room["collection"], "room.collection")
    if "world" in room:
        world = room["world"]
        if (not isinstance(world, list) or len(world) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in world)):
            raise ToolError(f"room.world は部屋の背景の色 [R, G, B]（シーンの線形の値。0 以上）にしてください: {world!r}")
        r["world"] = [float(v) for v in world]
    if "room" in kinds and "collection" not in r:
        raise ToolError("passes に room（部屋）を入れるときは、room.collection に部屋の物体のコレクションの名前を書いてください")
    return r


def _pass_mirror_settings(parameters, pass_render):
    mirror = _section(parameters, "mirror", MIRROR_KEYS)
    m = {}
    if "passes" in mirror:
        flipped = mirror["passes"]
        if (not isinstance(flipped, list) or len(set(flipped)) != len(flipped)
                or not all(isinstance(k, str) and k in pass_render.MIRRORED for k in flipped)):
            raise ToolError(f"mirror.passes は、床で反転したカメラでも描く要素（{', '.join(pass_render.MIRRORED)}。重ならない）の並びにしてください: "
                            f"{flipped!r}")
        m["passes"] = flipped
    if "height" in mirror:
        m["height"] = float(number(mirror, "height"))
    return m


def _pass_settings(parameters, recipe_dir=None):
    """render.passes のパラメーターを確かめ、台本の settings にする（省いた値は台本の既定。長さは m）。"""
    from ..blender_adapter import pass_render
    from .motion_ops import _bone_prefix
    s: dict[str, Any] = {}
    if "resolution" in parameters:
        s["resolution"] = _render_settings({"resolution": parameters["resolution"]})["resolution"]
    if "passes" in parameters:
        kinds = parameters["passes"]
        if (not isinstance(kinds, list) or not kinds or len(set(kinds)) != len(kinds)
                or not all(isinstance(k, str) and k in pass_render.PASSES for k in kinds)):
            raise ToolError(f"passes は要素の名前（{', '.join(pass_render.PASSES)}。重ならない）の並びにしてください: {kinds!r}")
        s["passes"] = kinds
    kinds = s.get("passes", pass_render.DEFAULTS["passes"])
    if "format" in parameters:
        if parameters["format"] not in ("png", "jpeg"):
            raise ToolError(f"format は png か jpeg にしてください（char はいつも透けの PNG）: {parameters['format']!r}")
        s["format"] = parameters["format"]
    if "quality" in parameters:
        quality = number(parameters, "quality", minimum=1, integer=True)
        if quality > 100:
            raise ToolError(f"quality は 1〜100 にしてください: {quality}")
        s["quality"] = quality
    if "antialiasing" in parameters:
        if parameters["antialiasing"] not in ANTIALIASING:
            raise ToolError(f"antialiasing は {', '.join(ANTIALIASING)} のどれかにしてください: {parameters['antialiasing']!r}")
        s["antialiasing"] = parameters["antialiasing"]
    if "settle" in parameters:
        s["settle"] = int(number(parameters, "settle", minimum=2, integer=True))
    s["camera"] = _pass_camera_settings(parameters)
    dancer = _section(parameters, "dancer", DANCER_KEYS)
    prefix = _bone_prefix(parameters)
    dancer_cfg: dict[str, Any] = {"bones": [prefix + b for b in (_names(dancer["bones"], "dancer.bones") if "bones" in dancer else ["Hips"])]}
    if "sigma" in dancer:
        dancer_cfg["sigma"] = float(number(dancer, "sigma", minimum=0, exclusive=True))
    s["dancer"] = dancer_cfg
    disc = _section(parameters, "disc", DISC_KEYS)
    d = {}
    if "radius" in disc:
        d["radius"] = float(number(disc, "radius", minimum=0, exclusive=True))
    if "vertices" in disc:
        d["vertices"] = int(number(disc, "vertices", minimum=3, integer=True))
    if "height" in disc:
        d["height"] = float(number(disc, "height"))
    s["disc"] = d
    if "head" in parameters:
        s["head"] = _names(parameters["head"], "head")
    elif "head" in kinds:
        raise ToolError("passes に head（顔の範囲）を入れるときは、head に顔の物体の名前の並びを書いてください")
    s["room"] = _pass_room_settings(parameters, kinds)
    shade = _section(parameters, "shade", SHADE_KEYS)
    sh = {}
    if "studio_light" in shade:
        sh["studio_light"] = _name(shade["studio_light"], "shade.studio_light")
    if "rotate_z" in shade:
        sh["rotate_z"] = float(number(shade, "rotate_z"))
    s["shade"] = sh
    if parameters.get("armature") is not None:
        s["armature"] = _name(parameters["armature"], "armature")
    if parameters.get("fps") is not None:
        s["fps"] = float(number(parameters, "fps", minimum=0, exclusive=True))
    if parameters.get("only") is not None:
        s["only"] = _render_settings({"only": parameters["only"]})["only"]
    m = _pass_mirror_settings(parameters, pass_render)
    s["mirror"] = m
    s["phantoms"] = _phantom_settings(_section(parameters, "phantoms", PHANTOM_KEYS))
    s["fx"] = _fx_settings(_section(parameters, "fx", FX_KEYS))
    s["pool"] = _pool_settings(_section(parameters, "pool", POOL_KEYS))
    if parameters.get("expressions") is not None:
        s["expressions"] = _expression_settings(parameters["expressions"], recipe_dir)
    drawn = set(kinds) | set(m.get("passes", []))
    if "fx" in drawn and not s["fx"].get("shapes"):
        raise ToolError("passes か mirror.passes に fx（効果）を入れるときは、fx.shapes に描く形（embers・bursts・sparks・trails・ring）を書いてください")
    return s


def _during(value, where):
    """描く時間 [[頭, 終わり], …]（秒。頭 < 終わり）。"""
    if (not isinstance(value, list) or not value
            or not all(isinstance(w, list) and len(w) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in w)
                       and w[0] < w[1] for w in value)):
        raise ToolError(f"{where} は描く時間 [[頭, 終わり], …]（秒。頭 < 終わり）にしてください: {value!r}")
    return [[float(a), float(b)] for a, b in value]


def _keys_or_number(value, where, minimum=None):
    """数か時刻のキー [[時刻, 数], [時刻, 数, つなぎ方], …]（時刻の昇順。つなぎ方は linear・smooth・step）。"""
    def ok_number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and (minimum is None or v >= minimum)
    if ok_number(value):
        return float(value)
    if (isinstance(value, list) and value
            and all(isinstance(k, list) and len(k) in (2, 3) and isinstance(k[0], (int, float)) and not isinstance(k[0], bool)
                    and ok_number(k[1]) and (len(k) == 2 or k[2] in ("linear", "smooth", "step")) for k in value)
            and all(b[0] >= a[0] for a, b in itertools.pairwise(value))):
        return [[float(k[0]), float(k[1])] + list(k[2:]) for k in value]
    floor = "" if minimum is None else f"（{minimum:g} 以上）"
    raise ToolError(f"{where} は数{floor}か時刻のキー [[時刻, 値], [時刻, 値, つなぎ方], …]（時刻の昇順）にしてください: {value!r}")


def _fx_settings(fx):
    """効果（fx）の設定を確かめる。shapes は fx_shapes の設定（知らない形・欄は止める）、levels は形ごとの強さ。"""
    from ..blender_adapter import fx_shapes
    out = {}
    if "shapes" in fx:
        shapes = fx["shapes"]
        if not isinstance(shapes, dict):
            raise ToolError(f"fx.shapes は形の設定 {{形の名前: {{…}}}} にしてください: {shapes!r}")
        unknown = sorted(set(shapes) - set(fx_shapes.DEFAULTS))
        if unknown:
            raise ToolError(f"fx.shapes に知らない欄があります: {unknown}（形は {', '.join(fx_shapes.SHAPES)}）")
        for name in fx_shapes.SHAPES:
            if shapes.get(name) is None:
                continue
            if not isinstance(shapes[name], dict):
                raise ToolError(f"fx.shapes.{name} は設定の {{…}} にしてください（既定のままなら {{}}）: {shapes[name]!r}")
            extra = sorted(set(shapes[name]) - set(fx_shapes.DEFAULTS[name]))
            if extra:
                raise ToolError(f"fx.shapes.{name} に知らない欄があります: {extra}")
        out["shapes"] = shapes
    if "levels" in fx:
        levels = fx["levels"]
        if not isinstance(levels, dict) or set(levels) - set(FX_LEVELS):
            raise ToolError(f"fx.levels は形ごとの強さ（{', '.join(FX_LEVELS)}。数か時刻のキー）にしてください: {levels!r}")
        out["levels"] = {k: _keys_or_number(v, f"fx.levels.{k}", minimum=0) for k, v in levels.items()}
    if fx.get("clock") is not None:
        clock = _keys_or_number(fx["clock"], "fx.clock")
        if not isinstance(clock, list):
            raise ToolError("fx.clock は効果の時刻のキー [[コマの時刻, 効果の時刻], …] にしてください（コマの時刻のままなら省く）")
        out["clock"] = clock
    if "rate" in fx:
        out["rate"] = _keys_or_number(fx["rate"], "fx.rate", minimum=0)
    if fx.get("during") is not None:
        out["during"] = _during(fx["during"], "fx.during")
    if "frame0" in fx:
        out["frame0"] = float(number(fx, "frame0"))
    for key in ("fps", "reach"):
        if fx.get(key) is not None:
            out[key] = float(number(fx, key, minimum=0, exclusive=True))
    if "occluders" in fx:
        if fx["occluders"] not in ("mesh", "all"):
            raise ToolError(f"fx.occluders は mesh か all にしてください: {fx['occluders']!r}")
        out["occluders"] = fx["occluders"]
    if "sigmas" in fx:
        sigmas = fx["sigmas"]
        if (not isinstance(sigmas, dict) or not all(isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                                                     for k, v in sigmas.items())):
            raise ToolError(f"fx.sigmas は点ごとのならし {{点の名前: σ 秒（0 以上）}} にしてください: {sigmas!r}")
        out["sigmas"] = {k: float(v) for k, v in sigmas.items()}
    return out


def _pool_settings(pool):
    """床の光のたまり（pool）の設定を確かめる。radii は 0 以上で増えていく半径（m。2 つ以上）。"""
    out = {}
    if "centre" in pool:
        out["centre"] = _pair(pool["centre"], "pool.centre")
    if "radii" in pool:
        radii = pool["radii"]
        if (not isinstance(radii, list) or len(radii) < 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in radii)
                or any(b <= a for a, b in itertools.pairwise(radii))):
            raise ToolError(f"pool.radii は 0 以上で増えていく半径の並び（m。2 つ以上）にしてください: {radii!r}")
        out["radii"] = [float(v) for v in radii]
    if "segments" in pool:
        out["segments"] = int(number(pool, "segments", minimum=3, integer=True))
    for key in ("falloff", "floor_falloff"):
        if key in pool:
            out[key] = float(number(pool, key, minimum=0, exclusive=True))
    if "floor" in pool:
        out["floor"] = float(number(pool, "floor", minimum=0))
    if "height" in pool:
        out["height"] = float(number(pool, "height"))
    if pool.get("during") is not None:
        out["during"] = _during(pool["during"], "pool.during")
    return out


def _phantom_settings(ghosts):
    """分身（phantoms）の設定を確かめる。items は [{offset: [x, y(, z)] m, delay: 秒}]、during は [[頭, 終わり], …] 秒。"""
    out = {}
    if "items" in ghosts:
        items = ghosts["items"]
        if not isinstance(items, list):
            raise ToolError(f"phantoms.items は分身の並び [{{offset, delay}}] にしてください: {items!r}")
        out["items"] = []
        for n, item in enumerate(items):
            where = f"phantoms.items[{n}]"
            if not isinstance(item, dict) or set(item) - {"offset", "delay"} or "offset" not in item:
                raise ToolError(f"{where} は {{offset: [x, y]（m）, delay: 秒}} にしてください: {item!r}")
            offset = item["offset"]
            if (not isinstance(offset, list) or len(offset) not in (2, 3)
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in offset)):
                raise ToolError(f"{where}.offset は踊り手からのずらし [x, y] か [x, y, z]（m）にしてください: {offset!r}")
            delay = float(number(item, "delay", 0.0, minimum=0))
            out["items"].append({"offset": [float(v) for v in offset], "delay": delay})
    if ghosts.get("during") is not None:
        out["during"] = _during(ghosts["during"], "phantoms.during")
    if "mirror" in ghosts:
        out["mirror"] = _flag(ghosts, "mirror", "phantoms.mirror")
    if "point" in ghosts:
        out["point"] = _name(ghosts["point"], "phantoms.point")
    for key, minimum, exclusive in (("sigma_s", 0, False), ("reach", 0, True), ("fps", 0, True)):
        if ghosts.get(key) is not None:
            out[key] = float(number(ghosts, key, minimum=minimum, exclusive=exclusive))
    if "frame0" in ghosts:
        out["frame0"] = float(number(ghosts, "frame0"))
    return out


def _camera_record(path, resolution):
    """入力 cameras（model3d-cameras/0.1）を読み、T が重ならないことと、画面の縦横比が描く大きさと同じことを確かめる。"""
    from .. import contracts
    record = contracts.load("cameras", path)
    seen = set()
    for frame in record["frames"]:
        if frame["T"] in seen:
            raise ToolError(f"cameras の T が重なっています: {frame['T']}")
        seen.add(frame["T"])
    width, height = record["resolution"]
    if width * resolution[1] != height * resolution[0]:
        raise ToolError(f"cameras の画面（{width}×{height}）と描く大きさ（{resolution[0]}×{resolution[1]}）の縦横比が違います")
    return record


def phantom_order(report, settings, bones, record, cameras_out):
    """分身を描くコマの、踊り手と分身のカメラからの距離と near（分身のほうが近い）。{T: [{i, distance_m, near}]}。
    点は骨の通り道（bones）の phantoms.point を σ phantoms.sigma_s 秒でならしたもの（試作と同じ）。カメラの位置は、入力の
    記録があればその行列（入れた行列）、無ければ Blender が書いた控え。"""
    from ..blender_adapter import pass_render
    from ..blender_adapter.point_track import PathError, Samples
    ghosts = pass_render.merged(settings)["phantoms"]
    if not ghosts["items"]:
        return {}
    dance_fps = ghosts["fps"] or report["phantoms"]["dance_fps"]
    try:
        points = Samples(bones, {ghosts["point"]: ghosts["sigma_s"]}, ghosts["frame0"], dance_fps, ghosts["reach"])
    except PathError as error:
        raise ToolError(f"render.passes の分身: {error}") from error
    positions = {fr["T"]: [row[3] for row in fr["matrix"][:3]] for fr in cameras_out["frames"]}
    for fr in (record or {}).get("frames", []):
        positions[fr["T"]] = [row[3] for row in fr["matrix"][:3]]
    out = {}
    for item in report["planned"]:
        T = item["T"]
        if not pass_render.within((T - 1) / report["fps"], ghosts["during"]):
            continue
        dance_t = (float(item["f"]) - ghosts["frame0"]) / dance_fps
        out[T] = pass_render.phantom_distances(points, ghosts["point"], dance_t, ghosts["items"], positions[T])[1]
    return out


def passes_manifest(report, passes_dir, settings, order=None):
    """描く並び（報告の planned）のうち、要素ごとにファイルのあるコマの sha256 と大きさ。無いコマは missing。分身（ph<i>・rph<i>）・
    効果（fx・rfx）・床の光のたまり（pool）は、描く時間（during）の外のコマを outside に分ける。分身は、描いたコマに near（分身のほうが
    カメラに近い）と距離を書く（order。phantom_order）。"""
    from .. import contracts
    from ..blender_adapter import pass_render
    merged = pass_render.merged(settings)
    ghosts = set(pass_render.phantom_kinds(merged))
    passes = {}
    for kind in pass_render.all_kinds(merged):
        frames, missing, outside = [], [], []
        index = pass_render.phantom_index(kind)
        for item in report["planned"]:
            if not pass_render.drawn_at(kind, (item["T"] - 1) / report["fps"], merged):
                outside.append(item["T"])
                continue
            name = pass_render.pass_file(kind, item["T"], merged["format"])
            file = Path(passes_dir) / name
            if file.is_file():
                entry = {"T": item["T"], "f": item["f"], "file": name, "sha256": sha256(file), "bytes": file.stat().st_size}
                if kind in ghosts and order and item["T"] in order:
                    entry["near"] = order[item["T"]][index]["near"]
                    entry["distance_m"] = order[item["T"]][index]["distance_m"]
                frames.append(entry)
            else:
                missing.append(item["T"])
        passes[kind] = {"format": "png" if pass_render.extension(kind, merged["format"]) == "png" else "jpeg",
                        "alpha": pass_render.base_kind(kind) in pass_render.ALPHA, "frames": frames, "missing": missing}
        if outside:
            passes[kind]["outside"] = outside
    manifest = {"schema_version": "model3d-passes/0.1", "directory": str(Path(passes_dir).resolve()), "fps": report["fps"],
                "resolution": report["resolution"], "passes": passes}
    return contracts.validate("passes", manifest)


def _passes_key(inputs, settings, blender, addons, extensions, bones_used):
    """render.passes の入力のまとまり（コマのフォルダの入力の控え。render_inputs）。描く絵を変えない only・settle と、どの要素を描くかの
    passes・mirror.passes は除く（要素を足しても、もう描いた要素のコマはそのまま使える）。表情の絵はパスでなく中身（sha256）で控える。"""
    from .. import render_inputs
    from ..blender_adapter import launcher
    from ..io import sha256 as file_sha256
    kept = {k: v for k, v in settings.items() if k not in ("only", "settle", "passes")}
    if "mirror" in kept:
        kept["mirror"] = {k: v for k, v in kept["mirror"].items() if k != "passes"}
    if kept.get("expressions"):
        kept["expressions"] = {**kept["expressions"],
                               "images": {name: file_sha256(path) for name, path in kept["expressions"]["images"].items()}}
    return {"operation": "render.passes", "blend": render_inputs.file_sha(inputs["blend"]),
            "track": render_inputs.file_sha(inputs["track"]), "cameras": render_inputs.file_sha(inputs.get("cameras")),
            "bones": render_inputs.file_sha(inputs["bones"]) if bones_used else None, "settings": kept,
            "scripts": render_inputs.scripts(PASS_SCRIPT), "blender": launcher.blender_version(blender),
            "addons": [launcher.addon_record(name, extensions) for name in addons]}


@register("render.passes", inputs=("blend", "track", "cameras", "bones"), outputs=("passes", "cameras", "report"), cacheable=False,
          capability={**execution.BLENDER, **parameters(render_parameters.PASSES)},
          summary="キャラ（blend）を要素に分けて、Blender の簡易描画（Workbench）でコマごとに描く: room（部屋の物体）・char（人物の"
                  "色の絵のまま。透けの PNG）・shade（白い人物にスタジオの光）・disc（踊り手の点の真下の床の円）・head（顔の物体だけ白）。"
                  "mirror を書くと、char・shade をカメラを床の面で反転して描いた r<要素>（床への映り込み）も描く。"
                  "phantoms を書くと、骨組みをずらし踊りの時刻を遅らせた分身 ph<i>（と反転した rph<i>）も描き、骨の通り道（bones）の点で"
                  "分身と踊り手のカメラからの距離を比べて、一覧に near（分身が手前）を書く。"
                  "コマの並びとカメラはトラック（model3d-stage-track/0.1）、cameras（model3d-cameras/0.1）があればそのコマのカメラは"
                  "行列と焦点距離と主点から。出力の cameras は、並びの全部のコマのカメラと踊り手の点（重ねる側が使う）。描いたコマは"
                  "とばす（続きから描ける）。とばせるのは、フォルダの入力の控え（model3d_inputs.json）がいまの入力と同じコマだけで、"
                  "違うコマ・控えの無いコマ・別の入力で描くと控えたコマがあれば描く前に止める。render.stage と並ぶ 2 つ目の描き方で、重ね合わせは Blender の外。"
                  "Blender は外部の実行ファイルなので再利用しない（毎回実行）")
def render_passes(inputs, parameters, outputs, context):
    from .. import contracts, render_inputs
    from ..blender_adapter import launcher, stage_render
    from ..blender_adapter import pass_render as script
    from ..io import read_json
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend", "track"), "render.passes")
    unknown = set(parameters) - PASS_PARAMETERS
    if unknown:
        raise ToolError(f"render.passes の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(PASS_PARAMETERS)}）")
    missing = [name for name in ("passes", "cameras", "report") if name not in outputs]
    if missing:
        raise ToolError(f"render.passes には outputs の {', '.join(missing)} が要ります")
    settings = _pass_settings(parameters, getattr(context, "recipe_dir", None))
    merged = script.merged(settings)
    track = _track(inputs["track"])
    record = _camera_record(inputs["cameras"], merged["resolution"]) if inputs.get("cameras") is not None else None
    bones = contracts.load("bone-path", inputs["bones"]) if inputs.get("bones") is not None else None
    if merged["phantoms"]["items"] and bones is None:
        raise ToolError("render.passes の phantoms（分身）には、inputs の bones（骨の通り道。分身と踊り手の距離を測る点）が要ります")
    effects = "fx" in {script.base_kind(k) for k in script.all_kinds(merged)}
    needed = script.fx_points(merged) if effects else []
    if needed and bones is None:
        raise ToolError(f"render.passes の fx（効果）の点（{', '.join(needed)}）には、inputs の bones（骨の通り道）が要ります")
    if needed:
        assert bones is not None
        known = set((bones.get("points") or {}).keys()) | set((bones.get("bones") or {}).keys())
        absent = [name for name in needed if name not in known]
        if absent:
            raise ToolError(f"render.passes の fx: 骨の通り道に無い点 {absent}（motion.bone_path の points か bones に書いてください）")
    plan = stage_render.frame_plan(track, 0, 0)
    problem = script.cameras_problem(plan, script.record_cameras(record))
    if problem:
        raise ToolError(f"render.passes: {problem}")
    if merged["only"]:
        absent = sorted(set(merged["only"]) - {T for T, _, _ in plan})
        if absent:
            raise ToolError(f"only にトラックの並びに無い T があります: {absent}")
    blender = _blender(parameters, context, "render.passes")
    addons, extensions = blender_addons(parameters, context)
    if parameters.get("passes_dir"):
        passes_dir = resolve_path(context.recipe_dir, parameters["passes_dir"])
    else:
        passes_dir = Path(context.step_dir) / "passes"
    passes_dir.mkdir(parents=True, exist_ok=True)
    key = _passes_key(inputs, settings, blender, addons, extensions, bool(needed))
    chosen = set(merged["only"]) if merged["only"] else None
    files = [script.pass_file(kind, T, merged["format"]) for T, _, _ in plan if chosen is None or T in chosen
             for kind in script.all_kinds(merged)]
    # 確かめと同じ待ち合わせの中で、描く前に控える（途中で止まっても、描いたコマには控えがある）
    _, kept = render_inputs.check(passes_dir, key, files, "render.passes", claim=True)
    settings_path = Path(context.step_dir) / "pass_settings.json"
    atomic_json(settings_path, settings)
    args = ["--blend", inputs["blend"], "--settings", str(settings_path), "--track", inputs["track"],
            "--passes-dir", str(passes_dir), "--report", outputs["report"], "--cameras-out", outputs["cameras"]]
    if record is not None:
        args += ["--cameras", inputs["cameras"]]
    if needed:
        args += ["--bones", inputs["bones"]]
    run = launcher.run_blender(blender, PASS_SCRIPT, None, args, log=Path(context.step_dir) / "blender.log",
                               timeout=_timeout(parameters), addons=addons, extensions=extensions)
    report = read_json(outputs["report"])
    cameras_out = contracts.load("cameras", outputs["cameras"])
    order = phantom_order(report, merged, bones, record, cameras_out) if bones is not None else None
    manifest = passes_manifest(report, passes_dir, merged, order)
    atomic_json(outputs["passes"], manifest)
    observation = {"kind": "pass_render", "exit_code": run["exit_code"], "seconds": run["seconds"],
                   "blender_version": run["blender_version"], "addons": run.get("addons"), "planned": len(report["planned"]),
                   "passes": {k: {"rendered": len(report["rendered"].get(k, [])),
                                  "skipped_existing": len(report["skipped_existing"].get(k, [])),
                                  "frames": len(v["frames"]), "missing": len(v["missing"])} for k, v in manifest["passes"].items()},
                   "camera": report.get("camera"), "objects": {k: len(v) for k, v in (report.get("objects") or {}).items()},
                   "inputs": {"key": render_inputs.key_id(key), "kept": kept}}
    if merged.get("expressions"):                       # 表情の絵の素性（隠れた入力なので、sha256 を残す）
        observation["expressions"] = {"images": {name: {"path": path, "sha256": sha256(path)}
                                                 for name, path in merged["expressions"]["images"].items()},
                                      "counts": (report.get("expressions") or {}).get("counts"),
                                      "values": sorted(merged["expressions"].get("values") or {})}
    unresolved = []
    if report.get("settle"):
        observation["settle"] = report["settle"]
        unresolved += [f"render.passes の {kind} は {report['settle']['tries']} 回描いても 2 回続けて同じにならないコマがあります: T {Ts[:10]}"
                       for kind, Ts in report["settle"]["unsettled"].items()]
    if (report.get("occluders") or {}).get("not_solid"):
        unresolved.append(f"効果を隠す面にできない人物の物体があります（毛のカーブ・太さの無い線など）: {report['occluders']['not_solid']}")
    return StepResult(observations=[observation], unresolved=unresolved, review=bool(unresolved))
