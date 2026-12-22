"""fx-shot/0.7 設定の読み込み・検証・既定値補完（0.6・0.5・0.4・0.3・0.2・0.1 の spec も読む）。

load_spec(path) は検証済みで既定値を埋めた Spec を返す。以降のモジュールは spec.data の
正規化済み辞書だけを見る（生 JSON は見ない）。`x_` で始まる鍵はそのまま残るが描画には使われない。
0.6〜0.1 の spec はその版の schema で検証し、0.7 の正規形（新しい項目は既定値）にそろえる。既定値は元の版と同じ絵になる値。
素材パスは spec ファイルのあるディレクトリ基準で、io.safe_path により逸脱を拒否する
（存在確認は assets 読み込み時）。

座標（light.position・camera.center）は**元画像（基準画像）の正規化座標** 0..1、長さ（light.radius・
emitter.size）は元画像の幅が基準。出力と縦横比が違って cover で中央に合わせて切られても、被写体・マスクに
対する位置と大きさは変わらない（cover の切り出し後の画面ではなく元画像で解釈し、出力画素へ写す。
写し方は assets.to_screen / width_scale）。時間は**ショット時刻**（spec の時間軸。区間を切って描いても
同じ t は同じ絵になる）。

look（色調整・周辺減光・粒状感）は上の座標規約の外: 出力画面基準で、表示用の値（ガンマ符号化した 0..1）の上で掛ける。
時間は評価時刻 τ = 時刻 + look.grade.time_offset_s の軸（look.py）。
"""
import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from ..io import PipelineError, read_json_file, safe_path, sha256, spec_error, spec_version
from . import (
    SCHEMA_V01,
    SCHEMA_V02,
    SCHEMA_V03,
    SCHEMA_V04,
    SCHEMA_V05,
    SCHEMA_V06,
    SCHEMA_VERSION,
    grading,
    spec_extras,
    spec_layers,
)

_SCHEMAS = {SCHEMA_VERSION: Path(__file__).with_name("fx_shot.schema.json"),
            SCHEMA_V06: Path(__file__).with_name("fx_shot_0_6.schema.json"),
            SCHEMA_V05: Path(__file__).with_name("fx_shot_0_5.schema.json"),
            SCHEMA_V04: Path(__file__).with_name("fx_shot_0_4.schema.json"),
            SCHEMA_V03: Path(__file__).with_name("fx_shot_0_3.schema.json"),
            SCHEMA_V02: Path(__file__).with_name("fx_shot_0_2.schema.json"),
            SCHEMA_V01: Path(__file__).with_name("fx_shot_0_1.schema.json")}
BACKGROUND = "background"   # emitter.attach で背景の層を指す予約語（plane の id には使えない）
DEFAULT_PIVOT = 0.5         # 0.1 の深度視差の動かない深さ


def schema(version=SCHEMA_VERSION):
    return json.loads(_SCHEMAS[version].read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Spec:
    """data = 正規化済み辞書、base_dir = 素材の基準ディレクトリ、warnings = 設定上の注意。"""
    data: dict
    base_dir: Path
    path: Path | None
    sha256: str
    warnings: tuple

    def resolve(self, rel):
        """spec 内の相対パスを絶対パスにする（safe_path で逸脱を拒否）。"""
        return safe_path(self.base_dir, rel)


LOOK_WARNING_PREFIX = "look"   # look 由来の warnings は必ずこの語で始める（without_look が一緒に外す）


def without_look(sp):
    """look を外した有効 spec（`--no-look`）。正規化 spec が変わるのでキャッシュ key が分かれ、look 由来の warnings も外れる。
    path・sha256 は元のファイルのまま（run の spec.json は元ファイルの写しで、有効 spec との差は manifest の look に残る）。"""
    return replace(sp, data={**sp.data, "look": None},
                   warnings=tuple(w for w in sp.warnings if not w.startswith(LOOK_WARNING_PREFIX)))


def scaled_size(spec, scale=1.0):
    """出力寸法 × scale を偶数に丸めた (W, H)。scale=1.0 なら spec の output どおり。fx の render と dance の compose が使う
    （どちらの spec も data["output"] に width・height を持つ）。"""
    out = spec.data["output"]
    if not 0 < scale <= 4:
        raise PipelineError(f"scale は 0 より大きく 4 以下にしてください: {scale}")
    even = lambda v: max(16, 2 * int(round(v * scale / 2)))  # noqa: E731
    return even(out["width"]), even(out["height"])


def canonical_json(data):
    """キャッシュ key 用の正規形（鍵順固定・空白なし・非 ASCII そのまま）。"""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def asset_refs(data):
    """{役割: 相対パス}。役割は base / background / normal / depth / mask:<id> / plane:<id> / lut:<n> / features / audio。manifest の素材 sha256 の列挙に使う。"""
    refs = {"base": data["assets"]["base"]}
    if data["assets"].get("background"):
        refs["background"] = data["assets"]["background"]
    if data["assets"].get("normal"):
        refs["normal"] = data["assets"]["normal"]
    if data["assets"]["depth"]:
        refs["depth"] = spec_extras.source_of(data["assets"]["depth"])
    for mask_id, mask in data["assets"]["masks"].items():
        if "shape" not in mask:
            refs[f"mask:{mask_id}"] = spec_extras.source_of(mask)
    if data.get("layers"):
        for plane in data["layers"]["planes"]:
            if plane.get("image"):
                refs[f"plane:{plane['id']}"] = plane["image"]
    refs.update(grading.refs(data.get("look")))
    if data.get("features"):
        refs["features"] = data["features"]["path"]
    if data["audio"]:
        refs["audio"] = data["audio"]["path"]
    return refs


def load_spec(path):
    path = Path(path)
    raw = read_json_file(path, f"fx ショットの設定ファイルが見つかりません（{path}）。",
                         f"fx ショットの設定を JSON として読み込めません（{path.name}）")
    return parse_spec(raw, path.resolve().parent, path.resolve(), sha256(path))


def parse_spec(raw, base_dir, path=None, digest=""):
    """生の辞書から Spec を作る（テストやメモリ上の spec 用）。"""
    _validate_schema(raw, path=path)
    data = _normalize(raw)
    warnings = _validate_semantics(data)
    base_dir = Path(base_dir).resolve()
    grading.pin(data["look"], lambda rel: safe_path(base_dir, rel))
    for rel in list(asset_refs(data).values()) + [entry["source"] for entry in data["overlays"]]:
        safe_path(base_dir, rel)  # 逸脱は PipelineError
    return Spec(data=data, base_dir=base_dir, path=path, sha256=digest, warnings=tuple(warnings))


@lru_cache(maxsize=4)
def _validator(version):
    import jsonschema
    return jsonschema.Draft202012Validator(schema(version))


def _validate_schema(raw, path=None):
    version = spec_version(raw, _SCHEMAS, "fx ショット", path=path)
    errors = sorted(_validator(version).iter_errors(raw), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise spec_error("fx ショット", "fx spec", errors, path=path, message=_message)


def _message(error):
    if error.validator in ("oneOf", "anyOf") and error.context:
        # 「文字列」か「オブジェクト」の選択肢では、型違いの枝を除いた最も関連する指摘を出す
        deeper = [c for c in error.context if not (c.validator == "type" and not c.path)]
        if deeper:
            import jsonschema
            inner = jsonschema.exceptions.best_match(deeper)
            where = ".".join(str(p) for p in inner.path)
            return f"{where + ': ' if where else ''}{_message(inner)}"
    if error.validator == "additionalProperties" and isinstance(error.instance, dict):
        known = error.schema.get("properties", {})
        unknown = sorted(k for k in error.instance if k not in known and not k.startswith("x_"))
        return f"未知の鍵 {unknown}（綴りを確認してください。試行用の鍵は x_ で始めます）"
    return error.message[:200]


def _ext(raw):
    return {k: v for k, v in raw.items() if k.startswith("x_")}


def _f(value):
    return float(value)


def _i(value):
    """整数項目。JSON Schema の integer は 120.0 のような小数部 0 の数も通すので、ここで int にそろえる
    （そのまま使うと rng.random(120.0) などで落ちる。120 と 120.0 は同じ正規形・同じキャッシュ key になる）。"""
    return int(value)


def _vec(value):
    return [float(v) for v in value]


def _keys(raw_keys, fields):
    """キーフレーム列を float 化し ease を補う。"""
    out = []
    for key in raw_keys:
        item = {"t": _f(key["t"]), "ease": key.get("ease", "linear")}
        for name, default in fields.items():
            item[name] = _vec(key.get(name, default)) if isinstance(default, list) else _f(key.get(name, default))
        if key.get("rotate"):         # 回転は、書いてあるキーだけに残す（使わない camera の正規形は以前と同じ）
            item["rotate"] = _f(key["rotate"])
        out.append({**item, **_ext(key)})
    return out


def _normalize(raw):
    out = raw["output"]
    assets = raw["assets"]
    depth = assets.get("depth")
    if isinstance(depth, str):
        depth = {"path": depth}
    masks = {}
    for mask_id, mask in assets.get("masks", {}).items():
        mask = {"path": mask} if isinstance(mask, str) else mask
        masks[mask_id] = {**spec_extras.mask(mask, f"assets.masks.{mask_id}"), "feather_px": _f(mask.get("feather_px", 0)), **_ext(mask)}
    camera = raw.get("camera", {})
    keys = camera.get("keys") or [{"t": 0.0}]
    audio = raw.get("audio")
    layers = raw.get("layers")
    data = {
        "schema_version": SCHEMA_VERSION,
        "output": {"width": _i(out["width"]), "height": _i(out["height"]), "fps": _f(out.get("fps", 24)),
                   "crf": _i(out.get("crf", 18)), **_ext(out)},
        "duration_s": _f(raw["duration_s"]),
        "seed": _i(raw.get("seed", 0)),
        "audio": None if audio is None else {"path": audio["path"], "offset_s": _f(audio.get("offset_s", 0)), **_ext(audio)},
        "assets": {
            # 動画の下地（0.7）では base も動画のパス（素材の一覧と sha256 の役割の名前をそろえる）
            "base": assets["base"] if "base" in assets else spec_extras.video(assets["video"])["path"],
            **({"video": spec_extras.video(assets["video"])} if "video" in assets else {}),
            **({"icc": assets["icc"]} if assets.get("icc", "ignore") != "ignore" else {}),
            # 外部背景板・法線マップは指定があるときだけ正規形に残す（未指定の旧 spec と正規形を揃える）
            **({"background": assets["background"]} if assets.get("background") is not None else {}),
            **({"normal": assets["normal"]} if assets.get("normal") is not None else {}),
            "depth": None if depth is None else _normalize_depth(depth),
            "masks": masks,
            **_ext(assets),
        },
        "camera": {
            "keys": _keys(keys, {"zoom": 1.0, "center": [0.5, 0.5], "depth_shift": [0.0, 0.0], "dolly": 0.0}),
            "parallax_px": _f(camera.get("parallax_px", 0)),
            "parallax_dir": _vec(camera.get("parallax_dir", [1, 0])),
            "pivot": _normalize_pivot(camera.get("pivot", DEFAULT_PIVOT)),
            "frame": camera.get("frame", "cover"),
            "clamp": bool(camera.get("clamp", False)),
            "punch": _normalize_punch(camera.get("punch")),
            # 板の細かさは full のときだけ正規形に残す（既定の fit は書かない。plate の無い spec の正規形とキャッシュ key は以前と同じ）
            **({"plate": camera["plate"]} if camera.get("plate", "fit") != "fit" else {}),
            # つなぎ方も smooth のときだけ正規形に残す（既定の ease の spec の正規形とキャッシュ key は以前と同じ）
            **({"curve": camera["curve"]} if camera.get("curve", "ease") != "ease" else {}),
            **spec_extras.camera(camera),
            **_ext(camera),
        },
        "layers": None if layers is None else _normalize_layers(layers),
        "lights": [_normalize_light(light) for light in raw.get("lights", [])],
        "look": None if raw.get("look") is None else normalize_look(raw["look"]),
        "overlays": spec_layers.normalize(raw.get("overlays")),
        "faces": normalize_faces(raw.get("faces")),
        **spec_extras.top(raw),
    }
    data.update(_ext(raw))
    return data


def _normalize_punch(punch):
    return None if punch is None else {"amount": _f(punch["amount"]), "duration_s": _f(punch["duration_s"]), **_ext(punch)}


def normalize_faces(faces):
    """顔の枠（元画像の正規化座標）を正規化する（fx-timeline の動画のショットも使う公開関数）。"""
    return [{"box": _vec(face["box"]), "role": face.get("role", "main"), "estimated": bool(face.get("estimated", True)), **_ext(face)}
            for face in faces or []]


def _normalize_depth(depth):
    """assets.depth を正規化する。0.1 の {path, near} には 0.2 の既定値（0.1 と同じ下ごしらえ = 何もしない）を足す。"""
    return {**spec_extras.moving(depth, "assets.depth"), "near": depth.get("near", "white"),
            "normalize": depth.get("normalize", "percentile"), "resolution": depth.get("resolution", "depth"),
            "regions": [_normalize_region(region) for region in depth.get("regions", [])],
            "dilate_px": _i(depth.get("dilate_px", 0)), "blur_px": _f(depth.get("blur_px", 0)), **_ext(depth)}


def _normalize_region(region):
    shape = {"box": _vec(region["box"])} if "box" in region else {"quad": [_vec(point) for point in region["quad"]]}
    return {**shape, "mode": region.get("mode", "plane"),
            "value": None if region.get("value") is None else _f(region["value"]),
            "inner": _f(region.get("inner", 0.92)), "grow": _f(region.get("grow", 1.03)),
            "blur_px": _f(region.get("blur_px", 4.0)), **_ext(region)}


def _normalize_pivot(pivot):
    """数はそのまま、{"mask": id} と {"box": [...]} は辞書のまま（値は描画の準備で深度から決まる）。"""
    if not isinstance(pivot, dict):
        return _f(pivot)
    if "mask" in pivot:
        return {"mask": pivot["mask"], **_ext(pivot)}
    return {"box": _vec(pivot["box"]), **_ext(pivot)}


def depth_motion_keys(camera):
    """camera.keys に depth_shift か dolly の動きがあるか（正規化済みの camera）。"""
    return any(key["depth_shift"] != [0.0, 0.0] or key["dolly"] != 0.0 for key in camera["keys"])


def _check_box(box, label):
    if not (box[0] < box[2] and box[1] < box[3]):
        raise PipelineError(f"fx spec: {label} は [x0, y0, x1, y1] で x0 < x1、y0 < y1 にしてください: {box}")


def _quad_area(quad):
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    return 0.5 * abs(sum(xs[i] * ys[(i + 1) % 4] - xs[(i + 1) % 4] * ys[i] for i in range(4)))


def _validate_depth(data, warnings):
    """0.2 の深度視差の項目（camera.pivot・keys の depth_shift / dolly・assets.depth の下ごしらえ）の検証。"""
    camera, depth, masks = data["camera"], data["assets"]["depth"], data["assets"]["masks"]
    if camera["parallax_px"] > 0 and any(key["depth_shift"] != [0.0, 0.0] for key in camera["keys"]):
        raise PipelineError("fx spec: camera.parallax_px と camera.keys の depth_shift は一緒に使えません"
                            "（parallax_px は「0 から parallax_px × parallax_dir へ in_out で動く depth_shift」の省略形）。どちらか一方にしてください")
    pivot = camera["pivot"]
    if isinstance(pivot, dict) and "mask" in pivot and pivot["mask"] not in masks:
        raise PipelineError(f"fx spec: camera.pivot の mask {pivot['mask']!r} が assets.masks にありません")
    if isinstance(pivot, dict) and "box" in pivot:
        _check_box(pivot["box"], "camera.pivot.box")
    if depth:
        if depth["dilate_px"] % 2 == 0 and depth["dilate_px"] != 0:
            raise PipelineError(f"fx spec: assets.depth.dilate_px は奇数にしてください（0 で無効）: {depth['dilate_px']}")
        for index, region in enumerate(depth["regions"]):
            label = f"assets.depth.regions[{index}]"
            if "box" in region:
                _check_box(region["box"], f"{label}.box")
            elif _quad_area(region["quad"]) < 1e-9:
                raise PipelineError(f"fx spec: {label}.quad の四隅が面になっていません（面積 0）: {region['quad']}")
            if region["mode"] == "value" and region["value"] is None:
                raise PipelineError(f"fx spec: {label} は mode \"value\" なので value（0..1）を指定してください")
            if region["mode"] == "plane" and region["value"] is not None:
                warnings.append(f"{label}: value は mode \"value\" のときだけ使います（mode \"plane\" では無視します）")
    moving = camera["parallax_px"] > 0 or depth_motion_keys(camera)
    if depth_motion_keys(camera) and not depth:
        warnings.append("camera.keys の depth_shift・dolly を指定していますが assets.depth がないため深度視差は無効です")
    if pivot != DEFAULT_PIVOT and not depth:
        warnings.append("camera.pivot を指定していますが assets.depth がないため使いません")
    elif pivot != DEFAULT_PIVOT and not moving:
        warnings.append("camera.pivot を指定していますが、深度視差（parallax_px・keys の depth_shift / dolly）が無いので効きません")


def _normalize_layers(layers):
    background = layers.get("background", {})
    planes = []
    for p in layers.get("planes", []):
        entry = {
            "id": p["id"],
            "z": _f(p.get("z", 0)),
            "parallax": _f(p.get("parallax", 1.0)),
            "drift_px": _vec(p.get("drift_px", [0, 0])),
            **spec_extras.plane(p),
            **_ext(p),
        }
        if "image" in p:
            entry["image"] = p["image"]
        else:
            entry["mask"] = p["mask"]
        planes.append(entry)
    effects = []
    for e in layers.get("effects", []):
        if e["type"] == "fog":
            effects.append({"id": e["id"], "type": "fog", "z": _f(e.get("z", 0)),
                            "color": _vec(e.get("color", [170, 175, 200])), "opacity": _f(e.get("opacity", 0.3)),
                            "scale": _f(e.get("scale", 0.25)), "drift": _vec(e.get("drift", [0.01, 0])),
                            "parallax": _f(e.get("parallax", 0.6)), **_ext(e)})
        elif e["type"] == "emitter":
            effects.append(spec_extras.emitter(e))
        else:
            effects.append({"id": e["id"], "type": "particles", "z": _f(e.get("z", 0)), "count": _i(e.get("count", 100)),
                            "color": _vec(e.get("color", [255, 255, 255])), "size_px": _vec(e.get("size_px", [1.5, 4.0])),
                            "velocity": _vec(e.get("velocity", [0, -0.05])), "flicker": _f(e.get("flicker", 0)),
                            "parallax": _f(e.get("parallax", 1.0)), **_ext(e)})
    return {"background": {"parallax": _f(background.get("parallax", 0.4)),
                           "inpaint_px": _f(background.get("inpaint_px", 8)),
                           **({"inpaint_max_side": _i(background["inpaint_max_side"])} if background.get("inpaint_max_side", 480) != 480 else {}),
                           **_ext(background)},
            "planes": planes, "effects": effects, **_ext(layers)}


def _normalize_light(light):
    intensity = light.get("intensity", 1.0)
    intensity = [{"t": 0.0, "v": _f(intensity), "ease": "linear"}] if not isinstance(intensity, list) \
        else _keys(intensity, {"v": 0.0})
    flicker = light.get("flicker", {})
    emitter = light.get("emitter")
    out = {
        "id": light["id"], "type": "point", "position": _vec(light["position"]),
        "color": _vec(light.get("color", [255, 255, 255])), "radius": _f(light.get("radius", 0.45)),
        "intensity": intensity,
        "flicker": {"amount": _f(flicker.get("amount", 0)), "hz": _f(flicker.get("hz", 5.0)), **_ext(flicker)},
        "emitter": None if emitter is None else {"size": _f(emitter.get("size", 0.03)),
                                                 "glow": _f(emitter.get("glow", 0.5)),
                                                 "attach": emitter.get("attach"), **_ext(emitter)},
        "receivers": [{"mask": r["mask"], "gain": _f(r.get("gain", 1.0)), "rim": _f(r.get("rim", 0)),
                       "reflection": _f(r.get("reflection", 0)), **_ext(r)} for r in light.get("receivers", [])],
        "depth": None if light.get("depth") is None else _f(light["depth"]),
        "depth_falloff": _f(light.get("depth_falloff", 0.25)),
        # normal_strength / normal_z は非既定値のときだけ正規形に残す（旧 spec の正規形と揃える）
        **({"normal_strength": _f(light["normal_strength"])} if _f(light.get("normal_strength", 0.0)) > 0.0 else {}),
        **({"normal_z": _f(light["normal_z"])} if "normal_z" in light and _f(light["normal_z"]) != 0.35 else {}),
    }
    out.update(_ext(light))
    return out


def _grade_key(key):
    """配列形 [t, sat, [r, g, b], con] とオブジェクト形 {t, sat, gain, con} を、オブジェクト形に揃える。"""
    if isinstance(key, list):
        key = {"t": key[0], "sat": key[1], "gain": key[2], "con": key[3]}
    return {"t": _f(key["t"]), "sat": _f(key.get("sat", 1.0)), "gain": _vec(key.get("gain", [1.0, 1.0, 1.0])),
            "con": _f(key.get("con", 0.0)), **_ext(key)}


def shared_defs(names):
    """fx-shot の $defs のうち names と、そこから参照するもの（fx-timeline が同じ定義を使う）。"""
    defs = schema()["$defs"]
    return {name: defs[name] for name in _references({"any": [{"$ref": f"#/$defs/{name}"} for name in names]}, defs)}


def look_schema():
    """look の JSON Schema。{"look": プロパティの定義, "defs": その $defs}。dance も同じスキーマを使う。"""
    data = schema()
    return {"look": data["properties"]["look"], "defs": {name: data["$defs"][name] for name in _references(data["properties"]["look"], data["$defs"])}}


def _references(node, defs, found=None):
    """node から $ref でたどれる $defs の名前の集合（推移的に）。"""
    found = set() if found is None else found
    if isinstance(node, dict):
        target = node.get("$ref", "")
        if target.startswith("#/$defs/") and target[8:] not in found:
            found.add(target[8:])
            _references(defs[target[8:]], defs, found)
        for value in node.values():
            _references(value, defs, found)
    elif isinstance(node, list):
        for value in node:
            _references(value, defs, found)
    return found


def normalize_look(look):
    """look を正規化する（dance も使う公開関数）。既定値は実制作レンダラと同じ（周辺減光 0.38 / 0.55 / 1.6 / 0.55、粒状感 σ2.0・2px・6 枚・seed 7、ブレンド 1.2 秒）。"""
    grade, vignette, grain = look.get("grade"), look.get("vignette"), look.get("grain")
    return {
        **({"color": grading.normalize(look["color"])} if look.get("color") else {}),
        "grade": None if grade is None else {
            **({"luma": grade["luma"]} if grade.get("luma", "bt601") != "bt601" else {}),
            "keys": [_grade_key(k) for k in grade["keys"]], "blend_s": _f(grade.get("blend_s", 1.2)),
            "time_offset_s": _f(grade.get("time_offset_s", 0.0)), **_ext(grade)},
        "vignette": None if vignette is None else {
            "amount": _f(vignette.get("amount", 0.38)), "start": _f(vignette.get("start", 0.55)),
            "power": _f(vignette.get("power", 1.6)), "floor": _f(vignette.get("floor", 0.55)), **_ext(vignette)},
        "grain": None if grain is None else {
            "sigma": _f(grain.get("sigma", 2.0)), "size_px": _i(grain.get("size_px", 2)),
            "frames": _i(grain.get("frames", 6)), "seed": _i(grain.get("seed", 7)), **_ext(grain)},
        **_ext(look),
    }


def _increasing(keys, label):
    times = [k["t"] for k in keys]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise PipelineError(f"fx spec: {label} の t は厳密な昇順にしてください: {times}")


def look_warnings(look):
    """正規化済みの look の検証と warnings（dance も使う公開関数）。"""
    warnings = []
    if look is None:
        return warnings
    if look["grade"] is None and look["vignette"] is None and look["grain"] is None and not look.get("color"):
        warnings.append(f"{LOOK_WARNING_PREFIX}: grade / vignette / grain のどれも指定がないため、色・減光・粒の調整は何も変わりません"
                        f"（ただし look の経路を通るので、float の sRGB 符号化と切り捨てになり、look なしより最大 1 段階暗い画素があります）")
    if look["grade"] is not None:
        keys = look["grade"]["keys"]
        _increasing(keys, "look.grade.keys")
        blend = look["grade"]["blend_s"]
        short = [(a["t"], b["t"]) for a, b in zip(keys, keys[1:]) if b["t"] - a["t"] < blend]
        if short:
            warnings.append(f"{LOOK_WARNING_PREFIX}.grade: キーの間隔が blend_s（{blend:g} 秒）より短い区間 {short} があり、"
                            f"区間の頭で色が段差になります（blend_s を縮めるか、キーの間隔を空けてください）")
    return warnings


def _validate_semantics(data):
    masks = data["assets"]["masks"]
    _increasing(data["camera"]["keys"], "camera.keys")
    warnings = spec_extras.validate(data)
    layers = data["layers"]
    if layers:
        names = [p["id"] for p in layers["planes"]] + [e["id"] for e in layers["effects"]]
        if len(set(names)) != len(names):
            raise PipelineError(f"fx spec: layers の id（planes と effects 通し）が重複しています: {sorted(names)}")
        for plane in layers["planes"]:
            if plane.get("mask") is not None and plane["mask"] not in masks:
                raise PipelineError(f"fx spec: plane {plane['id']!r} の mask {plane['mask']!r} が assets.masks にありません")
            if plane["id"] == BACKGROUND:
                raise PipelineError(f"fx spec: plane の id に {BACKGROUND!r} は使えません（emitter.attach で背景を指す予約語）")
    ids = [light["id"] for light in data["lights"]]
    if len(set(ids)) != len(ids):
        raise PipelineError(f"fx spec: lights の id が重複しています: {sorted(ids)}")
    plane_ids = {p["id"] for p in layers["planes"]} if layers else set()
    for light in data["lights"]:
        _increasing(light["intensity"], f"lights[{light['id']}].intensity")
        attach = light["emitter"]["attach"] if light["emitter"] else None
        if attach is not None and attach != BACKGROUND and attach not in plane_ids:
            raise PipelineError(f"fx spec: light {light['id']!r} の emitter.attach {attach!r} が layers.planes にありません"
                                f"（plane の id か {BACKGROUND!r} を指定してください）")
        for receiver in light["receivers"]:
            if receiver["mask"] not in masks:
                raise PipelineError(f"fx spec: light {light['id']!r} の receiver mask {receiver['mask']!r} が assets.masks にありません")
        if light["depth"] is not None and not data["assets"]["depth"]:
            warnings.append(f"light {light['id']!r}: depth を指定していますが assets.depth がないため無視します")
        if light.get("normal_strength", 0.0) > 0.0 and not data["assets"].get("normal"):
            warnings.append(f"light {light['id']!r}: normal_strength を指定していますが assets.normal がないため無視します")
    if data["camera"]["frame"] == "source" and ((layers and (layers["planes"] or layers["effects"])) or data["lights"]):
        raise PipelineError("fx spec: camera.frame: source は layers（planes・effects）と lights とは一緒に使えません"
                            "（今は。視野を元画像の全体から取る描き方は、平らな描画と深度視差だけ）")
    if data["camera"].get("plate") == "full" and data["camera"]["frame"] != "source":
        raise PipelineError("fx spec: camera.plate: full は camera.frame: source のときだけ使えます（cover の板は出力の大きさです）")
    for index, face in enumerate(data["faces"]):
        _check_box(face["box"], f"faces[{index}].box")
    if data["camera"]["parallax_px"] > 0 and not data["assets"]["depth"]:
        warnings.append("camera.parallax_px > 0 ですが assets.depth がないため深度視差は無効です")
    if data["assets"].get("background") and not (layers and layers["planes"]):
        warnings.append("assets.background を指定していますが layers.planes がないため背景の穴埋めには使いません")
    if data["assets"].get("normal") and not any(lt.get("normal_strength", 0.0) > 0.0 for lt in data["lights"]):
        warnings.append("assets.normal を指定していますが normal_strength > 0 の light がないため使いません")
    _validate_depth(data, warnings)
    warnings += look_warnings(data["look"])
    return warnings
