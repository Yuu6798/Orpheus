"""fx-shot/0.7 で足した項目の正規化と検証（spec.py が呼ぶ）。どれも、書いてあるときだけ正規形に残す（書かない spec の正規形は 0.6 と同じ）。"""
from ..io import PipelineError
from . import emitters

MOVING = ("video", "frames", "shape")       # 時刻で変わるマスク・深度の素材
MOTION_BLUR = {"shutter_deg": 180.0, "samples": 8}
BLOOM = {"threshold": 0.7, "radius_px": 40.0, "strength": 0.6, "color": [255.0, 255.0, 255.0]}
ECHO = {"count": 4, "step_s": 0.08, "decay": 0.6, "mode": "lighten"}
SHAKE = {"amp_px": 0.0, "rotate_deg": 0.0, "hz": 2.0, "seed": 0}
FOCUS = {"range": 0.05, "max_px": 14.0, "shape": "disc"}


def _ext(raw):
    return {k: v for k, v in raw.items() if k.startswith("x_")}


def _numbers(value):
    return [float(v) for v in value]


def fill(raw, defaults):
    """defaults の型に合わせて raw の値を取り出す（x_ の鍵も残す）。"""
    out = {}
    for name, default in defaults.items():
        value = raw.get(name, default)
        out[name] = _numbers(value) if isinstance(default, list) else type(default)(value)
    return {**out, **_ext(raw)}


def keyed(raw, label):
    keys = [{"t": float(k["t"]), "v": float(k["v"]), "ease": k.get("ease", "linear")} for k in raw]
    increasing(keys, label)
    return keys


def increasing(keys, label):
    times = [k["t"] for k in keys]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise PipelineError(f"fx spec: {label} の t は厳密な昇順にしてください: {times}")


def video(raw):
    raw = {"path": raw} if isinstance(raw, str) else raw
    return {"path": raw["path"], "fps": None if raw.get("fps") is None else float(raw["fps"]), "speed": float(raw.get("speed", 1.0)),
            "offset_s": float(raw.get("offset_s", 0.0)), "loop": bool(raw.get("loop", False)), "interpolate": raw.get("interpolate", "blend"),
            **_ext(raw)}


def _points(rows, kind, label):
    size = 2 if kind == "polygon" else 6
    if any(len(row) != size for row in rows):
        raise PipelineError(f"fx spec: {label} の points は、{kind} では 1 点が {size} 個の数です")
    return [_numbers(row) for row in rows]


def _shape(raw, label):
    kind, field = raw["type"], "box" if raw["type"] in ("rect", "ellipse") else "points"
    keys = raw.get("keys") or [{"t": 0.0, field: raw.get(field)}]
    out: list[dict] = []
    for key in keys:
        if key.get(field) is None:
            raise PipelineError(f"fx spec: {label} の {kind} には {field}（か keys の各キーの {field}）が必要です")
        value = _numbers(key["box"]) if field == "box" else _points(key["points"], kind, label)
        if field == "box" and not (value[0] < value[2] and value[1] < value[3]):
            raise PipelineError(f"fx spec: {label} の box は [x0, y0, x1, y1] で x0 < x1、y0 < y1 にしてください: {value}")
        out.append({"t": float(key["t"]), field: value, "ease": key.get("ease", "linear")})
    increasing(out, f"{label}.keys")
    if len({len(key[field]) for key in out}) != 1:
        raise PipelineError(f"fx spec: {label} の点の数は、どのキーも同じにしてください")
    return {"type": kind, "keys": out}


def moving(raw, label):
    """マスク・深度の素材の欄（path・video・frames・shape）と、その読み方。path だけなら 0.6 と同じ形。"""
    out = {}
    for kind in MOVING:
        if kind in raw:
            out[kind] = _shape(raw[kind], label) if kind == "shape" else raw[kind]
            if kind != "shape":
                out["fps"] = None if raw.get("fps") is None else float(raw["fps"])
                out["offset_s"] = float(raw.get("offset_s", 0.0))
    if "path" in raw:
        out["path"] = raw["path"]
        if "fps" in raw or raw.get("offset_s"):
            raise PipelineError(f"fx spec: {label} の fps・offset_s は、video か frames のときだけ使えます")
    return out


def mask(raw, label):
    out = moving(raw, label)
    if raw.get("channel", "auto") != "auto":
        out["channel"] = raw["channel"]
    if raw.get("invert"):
        out["invert"] = True
    return out


def camera(raw):
    out = {}
    if raw.get("shake") is not None:
        out["shake"] = fill(raw["shake"], SHAKE)
        if raw["shake"].get("level"):
            out["shake"]["level"] = keyed(raw["shake"]["level"], "camera.shake.level")
    if raw.get("edge", "stretch") != "stretch":
        out["edge"] = raw["edge"]
    if raw.get("focus") is not None:
        depth = raw["focus"]["depth"]
        out["focus"] = {**fill(raw["focus"], FOCUS),
                        "depth": keyed(depth if isinstance(depth, list) else [{"t": 0, "v": depth}], "camera.focus.depth")}
    return out


def plane(raw):
    out = {}
    if raw.get("blend", "normal") != "normal":
        out.update(blend=raw["blend"], blend_space=raw.get("blend_space", "display"))
    if raw.get("depth") is not None:
        out["depth"] = float(raw["depth"])
    if raw.get("matte") is not None:
        matte = raw["matte"]
        out["matte"] = {"mask": matte["mask"], "invert": bool(matte.get("invert", False)), "space": matte.get("space", "screen"), **_ext(matte)}
    return out


def top(raw):
    """spec の最上位に足した項目（features・motion_blur・post）。"""
    out = {}
    if raw.get("features") is not None:
        audio = raw.get("audio")
        out["features"] = {"path": raw["features"]["path"],
                           "offset_s": float(raw["features"].get("offset_s", audio.get("offset_s", 0.0) if audio else 0.0))}
    if raw.get("motion_blur") is not None:
        out["motion_blur"] = fill(raw["motion_blur"], MOTION_BLUR)
    post = effects(raw.get("post") or {})
    if post:
        out["post"] = post
    return out


def effects(raw):
    out = {}
    if raw.get("echo") is not None:
        out["echo"] = fill(raw["echo"], ECHO)
    if raw.get("bloom") is not None:
        out["bloom"] = fill(raw["bloom"], BLOOM)
    return {**out, **_ext(raw)} if out else {}


def is_moving(item):
    return item is not None and any(kind in item for kind in MOVING)


def source_of(item):
    """マスク・深度の素材の相対パス（shape は None）。"""
    return item.get("path") or item.get("video") or item.get("frames")


def validate(data):
    """0.7 の項目の、ほかの項目との組み合わせの検証。戻り値は注意。"""
    warnings, cam, assets = [], data["camera"], data["assets"]
    masks, depth = assets["masks"], assets["depth"]
    layers = data["layers"] or {"planes": [], "effects": []}
    if cam.get("focus") and not depth:
        raise PipelineError("fx spec: camera.focus（被写界深度）には assets.depth が必要です")
    if is_moving(depth) and (depth["regions"] or depth["dilate_px"] or depth["blur_px"] or depth["resolution"] != "depth"
                             or depth["normalize"] != "none"):
        raise PipelineError("fx spec: 動く assets.depth（video・frames）は normalize: \"none\" で、regions・dilate_px・blur_px・resolution は使えません"
                            "（コマごとに伸ばし方が変わると深度がちらつくため）")
    if "video" in assets and assets.get("background"):
        warnings.append("assets.background（1 枚の背景の板）を動画の下地と一緒に使うと、穴の中だけ動かない絵になります")
    base = assets.get("video")
    if base is not None and (base["speed"] != 1 or base["fps"] is not None or base["loop"]):
        loose = [name for name, item in [*((f"mask {n!r}", m) for n, m in masks.items()), ("depth", depth)]
                 if item is not None and "video" in item and item["fps"] is None]
        if loose:
            warnings.append(f"assets.video の speed・fps・loop は、動画の {loose} には効きません（それぞれの動画の fps のまま進みます）。"
                            "同じ動画から作ったものなら、その fps に「元の fps × speed」を書いてください（loop は、繰り返した長さの素材にします）")
    for item in layers["planes"]:
        matte = item.get("matte")
        if matte and matte["mask"] not in masks:
            raise PipelineError(f"fx spec: plane {item['id']!r} の matte の mask {matte['mask']!r} が assets.masks にありません")
        if item.get("depth") is not None and not cam.get("focus"):
            warnings.append(f"plane {item['id']!r} の depth は camera.focus があるときだけ使います")
    audio = [e["id"] for e in layers["effects"] if e["type"] == "emitter" and e["drive"] and e["drive"]["audio"]]
    if audio and "features" not in data:
        warnings.append(f"emitter {audio} の drive.audio には音の特徴（features）が必要です。このショットだけを描くときは音の強さ 1 として描きます"
                        "（fx-timeline の中では timeline の features を使います）")
    echo = data.get("post", {}).get("echo")
    if echo and "motion_blur" in data:
        warnings.append(f"echo と motion_blur を一緒に使うと、1 コマに {data['motion_blur']['samples'] * (echo['count'] + 1)} 枚を描くため遅くなります")
    return warnings


def emitter(raw):
    return {**emitters.normalize(raw), **_ext(raw)}
