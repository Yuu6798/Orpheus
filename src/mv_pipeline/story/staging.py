"""Depth, light, layer and look settings for story shots, written as fx-shot fragments.

The brief names registered assets where fx-shot names files. fx validates the fragments, so a
newer fx-shot version extends what can be written here without a second list of its features.
"""

from copy import deepcopy
from pathlib import Path

from PIL import Image

from ..fx import spec as fxspec
from ..fx.look import grade_params
from ..io import PipelineError, safe_path, sha256
from ..validate import require
from .common import fields, ident

OLDEST = "0.3"  # camera.frame: source, faces
TIMELINE = "fx-timeline/0.2"
PARTS = ("lights", "effects", "look", "punch", "transition")
STAGE = "assets layers lights camera look"
CAMERA = "parallax_px parallax_dir pivot depth_shift dolly punch curve"


def versions():
    """この版の fx が読める fx-shot の版（古い順。0.3 以降）。"""
    known = sorted((name.partition("/")[2] for name in fxspec._SCHEMAS), key=_number)
    return [name for name in known if _number(name) >= _number(OLDEST)]


def _number(version):
    return tuple(int(part) for part in version.split("."))


def _accepts(raw, version, folder):
    try:
        return fxspec.parse_spec({**raw, "schema_version": "fx-shot/" + version}, folder), None
    except PipelineError as exc:
        return None, exc


def settle(raw, wanted, folder, label):
    """版を決めて検査する。auto はこのショットを書ける最も古い版にする。"""
    known = versions()
    require(wanted == "auto" or wanted in known, f"--fx-version は auto / {' / '.join(known)} です")
    for version in known if wanted == "auto" else [wanted]:
        parsed, error = _accepts(raw, version, folder)
        if parsed is not None:
            return {**raw, "schema_version": "fx-shot/" + version}, list(parsed.warnings)
    if wanted != "auto":
        newer = next((v for v in known[known.index(wanted) + 1 :] if _accepts(raw, v, folder)[0] is not None), None)
        if newer:
            raise PipelineError(f"{label}: この演出には --fx-version {newer} 以上か auto が必要です（{error}）") from error
    raise PipelineError(f"{label}: fx のショットに変換できません: {error}") from error


def _asset(value, assets, label):
    row = {"asset": value} if isinstance(value, str) else value
    require(isinstance(row, dict) and "path" not in row, f"{label}: path ではなく台帳の素材 ID を asset に書いてください")
    key = ident(row.get("asset"), label)
    require(key in assets, f"{label}: 台帳にない素材です {key}")
    require(assets[key]["kind"] != "clip" and _is_image(assets[key]), f"{label}: 画像の素材を指定してください {key}")
    return key, {k: v for k, v in row.items() if k != "asset"}


def _is_image(asset):
    from .world import IMAGE_TYPES

    return Path(asset["path"]).suffix.lower() in IMAGE_TYPES


def _references(stage, assets, label):
    """[(素材 ID, 台帳 ID の代わりにパスを書く場所)]。"""
    found = []
    rows = stage.get("assets", {})
    fields(rows, "depth normal background masks", label + ".assets")
    for name in ("depth", "normal", "background"):
        if name in rows:
            found.append((*_asset(rows[name], assets, f"{label}.assets.{name}"), ("assets", name)))
    masks = rows.get("masks", {})
    require(isinstance(masks, dict), f"{label}.assets.masks は名前ごとに指定してください")
    for name, value in masks.items():
        found.append((*_asset(value, assets, f"{label}.assets.masks.{name}"), ("assets", "masks", name)))
    layers = stage.get("layers", {})
    require(isinstance(layers, dict), f"{label}.layers はオブジェクトにしてください")
    planes = layers.get("planes", [])
    require(isinstance(planes, list), f"{label}.layers.planes は配列にしてください")
    for index, plane in enumerate(planes):
        require(isinstance(plane, dict), f"{label}.layers.planes[{index}] はオブジェクトにしてください")
        if "image" in plane:
            key, extra = _asset(plane["image"], assets, f"{label}.layers.planes[{index}].image")
            require(not extra, f"{label}.layers.planes[{index}].image は素材 ID だけを書いてください")
            found.append((key, {}, ("layers", "planes", index, "image")))
    return found


def effective(brief, panel, key):
    """画像の設定に、場面の設定を鍵ごとに重ねる。場面が false なら使わない。"""
    override = panel.get("stage", {})
    if override is False:
        return {}
    return {**brief.get("stage", {}).get(key, {}), **override}


def drawn(brief, shot):
    """カットの見た目を決める設定。版や採用の比較に使う。欄が無いものと空の欄は同じ。"""
    panel = next((p for p in brief["panels"] if p["id"] == shot["panel"]), {})
    return {
        "stage": effective(brief, panel, shot["asset"]) or None,
        "effect": brief.get("effects", {}).get(shot["fx"]) or None,
        "look": brief.get("look") or None,
    }


def dependencies(brief, panel, key, assets):
    if not isinstance(key, str) or key not in assets:
        return []
    return [row[0] for row in _references(effective(brief, panel, key), assets, key)]


def _camera(camera, extra, label):
    """始めと終わりの深度のずらしを、カメラの最初と最後のキーに書く。"""
    fields(extra, CAMERA, label + ".camera")
    result = {**camera, **{k: v for k, v in extra.items() if k not in ("depth_shift", "dolly")}}
    keys = [dict(k) for k in camera["keys"]]
    for name in ("depth_shift", "dolly"):
        if name not in extra:
            continue
        pair = extra[name]
        require(isinstance(pair, list) and len(pair) == 2, f"{label}.camera.{name} は [始め, 終わり] です")
        if len(keys) == 1:
            require(camera["last"] > 0, f"{label}: 1 コマのカットでは深度のカメラを動かせません")
            keys.append({**keys[0], "t": camera["last"]})
        keys[0][name], keys[-1][name] = pair
    result["keys"] = keys
    return result


MOVES = ("parallax_px", "parallax_dir", "depth_shift", "dolly", "punch", "curve")  # カットのカメラのほかに、絵を動かすもの


def steady(stage):
    """カットのカメラのほかに絵を動かす指定（カメラ・層ごとの視差と流れ）を外した (設定, 外したものの名前)。"""
    stage, moves = deepcopy(stage), []
    camera = stage.get("camera", {})
    for name in MOVES:
        if name in camera and (name, camera[name]) != ("curve", "ease"):  # ease は既定の動き方
            del camera[name]
            moves.append("camera." + name)
    for index, plane in enumerate(stage.get("layers", {}).get("planes", [])):
        for name, rest in (("parallax", 1), ("drift_px", [0, 0])):  # rest は、絵と一緒に動く既定の値
            if plane.get(name, rest) != rest:
                del plane[name]
                moves.append(f"layers.planes.{plane.get('id', index)}.{name}")
    return stage, moves


def still_look(look):
    """時刻で変わる色をカットの始めの色に、粒を 1 枚の模様に固定する。"""
    look = deepcopy(look)
    grade, grain = look.get("grade"), look.get("grain")
    if grade is not None and len(grade["keys"]) > 1:
        rule = fxspec.normalize_look(look)["grade"]
        sat, gain, con = grade_params(rule, rule["time_offset_s"])
        grade["keys"] = [{"t": 0, "sat": sat, "gain": gain, "con": con}]
    if grain is not None:
        grain["frames"] = 1
    return look


def look_moves(look, start, end, fps):
    """start から end のコマの間に、時刻で変わる look の項目の名前。"""
    rule, found = fxspec.normalize_look(look), []
    if rule["grade"] is not None and len(rule["grade"]["keys"]) > 1:
        offset = rule["grade"]["time_offset_s"]
        if any(grade_params(rule["grade"], frame / fps + offset) != grade_params(rule["grade"], start / fps + offset) for frame in range(start + 1, end)):
            found.append("grade")
    if rule["grain"] is not None and rule["grain"]["sigma"] > 0 and rule["grain"]["frames"] > 1 and end - start > 1:
        found.append("grain")
    return found


def still(stage):
    """静止区間では、動く層・深度のカメラ・明滅・色の移り変わり・粒の動きを外す。一定の色と光は残す。"""
    stage = deepcopy(stage)
    layers = stage.get("layers", {})
    layers.pop("effects", None)
    for plane in layers.get("planes", []):
        plane.pop("drift_px", None)
    for name in ("parallax_px", "parallax_dir", "depth_shift", "dolly", "punch"):
        stage.get("camera", {}).pop(name, None)
    for light in stage.get("lights", []):
        light.pop("flicker", None)
        if isinstance(light.get("intensity"), list):
            light["intensity"] = light["intensity"][0]["v"]
    if stage.get("look"):
        stage["look"] = still_look(stage["look"])
    return stage


def add_effect(stage, effect):
    """名前付きの演出を画像の設定へ足す。transition は timeline 側で扱う。"""
    stage = deepcopy(stage)
    if effect.get("lights"):
        stage["lights"] = [*stage.get("lights", []), *effect["lights"]]
    if effect.get("effects"):
        layers = stage.setdefault("layers", {})
        layers["effects"] = [*layers.get("effects", []), *effect["effects"]]
    if "look" in effect:
        stage["look"] = effect["look"]
    if "punch" in effect:
        stage["camera"] = {**stage.get("camera", {}), "punch": effect["punch"]}
    return stage


def needs_cover(stage):
    return bool(stage.get("lights") or stage.get("layers"))


def fragment(raw, stage, assets, label, place):
    """fx-shot の raw に設定を足す。place(asset, options) は書くパスを返す。"""
    fields(stage, STAGE, label)
    stage = deepcopy(stage)
    raw = {**raw, "assets": dict(raw["assets"]), "camera": dict(raw["camera"])}
    last = raw["camera"].pop("last")
    for key, extra, where in _references(stage, assets, label):
        target = stage
        for part in where[:-1]:
            target = target[part]
        path = place(assets[key])
        target[where[-1]] = path if where[0] == "layers" else {**extra, "path": path}
        if where[-1] in ("normal", "background") and len(where) == 2:
            require(not extra, f"{label}.assets.{where[-1]} は素材 ID だけを書いてください")
            target[where[-1]] = path
    raw["assets"].update(stage.get("assets", {}))
    for name in ("layers", "lights", "look"):
        if name in stage:
            raw[name] = stage[name]
    if "camera" in stage:
        raw["camera"] = _camera({**raw["camera"], "last": last}, stage["camera"], label)
        raw["camera"].pop("last")
    return raw


def _probe(brief, stage, assets, label):
    """素材を開かずに、最新の fx-shot の規則で設定だけを検査する。"""
    size = brief.get("size", [1280, 720])
    frame = {} if needs_cover(stage) else {"frame": "source"}
    raw = {
        "output": {"width": size[0], "height": size[1], "fps": 30},
        "duration_s": 1,
        "assets": {"base": "base.png"},
        "camera": {**frame, "keys": [{"t": 0}, {"t": 1}], "last": 1},
    }
    raw = fragment(raw, stage, assets, label, lambda asset: asset["path"])
    settle(raw, versions()[-1], Path(), label)


def names(brief):
    return tuple(brief.get("effects", {}))


def _transition(value, label):
    require(
        isinstance(value, dict) and value.get("type") in ("flash", "black", "burn"),
        f"{label}.transition の type は flash / black / burn です",
    )
    from ..fx.sequence_spec import _timeline_validator

    require(value["type"] == "flash" or value.get("duration_s", 0) > 0, f"{label}.transition に duration_s が必要です")
    shots = [{"start": 0, "spec": "a.json"}, {"start": 1, "spec": "b.json", "transition_in": value}]
    raw = {"schema_version": TIMELINE, "output": {"width": 16, "height": 16}, "duration_s": 2, "shots": shots}
    for error in _timeline_validator(TIMELINE).iter_errors(raw):
        reason = min(error.context, key=lambda e: len(list(e.path))) if error.context else error
        raise PipelineError(f"{label}.transition を確認してください: {reason.message[:200]}")


def validate(brief, assets):
    """brief の stage・effects・look を検査する。"""
    images = brief.get("stage", {})
    require(isinstance(images, dict), "stage は画像 ID ごとに指定してください")
    for key, stage in images.items():
        require(key in assets and assets[key]["kind"] == "image", f"stage: 画像 ID を確認してください {key}")
        fields(stage, STAGE, "stage." + key)
        _probe(brief, stage, assets, "stage." + key)
    catalog = brief.get("effects", {})
    require(isinstance(catalog, dict), "effects は名前ごとに指定してください")
    for name, effect in catalog.items():
        ident(name, "effects")
        require(name != "none", "effects: none は演出なしを表す名前です")
        fields(effect, " ".join(PARTS), "effects." + name)
        require(effect, f"effects.{name}: 演出の中身を指定してください")
        _probe(brief, add_effect({}, effect), assets, "effects." + name)
        if "transition" in effect:
            _transition(effect["transition"], "effects." + name)
    if "look" in brief:
        _probe(brief, {"look": brief["look"]}, assets, "look")
    for panel in brief["panels"]:
        if "stage" not in panel:
            continue
        label = f"{panel['id']}.stage"
        if panel["stage"] is not False:
            fields(panel["stage"], STAGE.replace("assets ", ""), label)
        # Masks belong to one drawing. Check the panel settings with each drawing it can use.
        for key in panel.get("assets", []) or [None]:
            _probe(brief, effective(brief, panel, key), assets, label if key is None else f"{label}（{key}）")


class Files:
    """使う台帳の画像だけを stage/ へ写し、縦横比と向きを確かめる。"""

    def __init__(self, ledger, tmp, assets):
        self.ledger, self.tmp, self.assets, self.sizes = ledger, tmp, assets, {}

    def place(self, base_size, label):
        from .world import blob_path

        def write(asset):
            name = "stage/" + asset["path"].partition("/")[2]
            if name not in self.sizes:
                source = blob_path(self.ledger.root, asset)
                target = safe_path(self.tmp, name)
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(source.read_bytes())
                require(sha256(target) == asset["sha256"], "素材のコピーに失敗しました")
                with Image.open(target) as image:
                    require(
                        image.getexif().get(0x0112, 1) == 1,
                        f"{asset['id']}: 向きの情報を画素に反映した画像にしてください",
                    )
                    self.sizes[name] = image.size
            width, height = self.sizes[name]
            ratio = (width / height) / (base_size[0] / base_size[1])
            require(abs(ratio - 1) <= 0.01, f"{label}: {asset['id']} の縦横比が元の画像と違います")
            return name

        return write
