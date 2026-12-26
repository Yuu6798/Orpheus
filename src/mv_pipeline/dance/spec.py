"""dance-shot/0.3 設定の読み込み・検証・既定値補完（dance-shot/0.2 と 0.1 も読める）。

load_spec(path) は検証済みで既定値を埋めた Spec を返す。以降のモジュールは spec.data の正規化済み辞書だけを見る。
素材パスは spec ファイルのあるディレクトリ基準で、io.safe_path により逸脱を拒否する（存在確認は読み込み時）。

座標はすべて**出力画面の正規化座標** 0..1（字の箱・UI 枠・人物の anchor・カメラの中心）。時間は**ショット時刻**（秒）。
時刻の欄は拍の参照でも書ける（beats.py）。読み込み時に秒へ解決するので、spec.data には秒だけが入る。

0.1 の spec は 0.1 のスキーマで検証し、新機能を全部切った 0.3 のデータに正規化する（`data["source_schema"]` に元の版が残る）。
0.2 の spec も 0.2 のスキーマで検証し、0.3 の新しい項目は既定値（frame_rounding floor・retime なし・replace_frames なし。0.2 と同じ絵）にする。
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..fx import grading
from ..fx import spec as fxspec
from ..fx.spec import canonical_json  # noqa: F401  キャッシュ key の正規形は fx と同じ
from ..io import PipelineError, read_json_file, safe_path, sha256, spec_error, spec_version
from . import SCHEMA_V01, SCHEMA_V02, SCHEMA_VERSION
from . import beats as dancebeats
from . import camera as dancecamera

_SCHEMAS = {SCHEMA_VERSION: Path(__file__).with_name("dance_shot.schema.json"),
            SCHEMA_V02: Path(__file__).with_name("dance_shot_0_2.schema.json"),
            SCHEMA_V01: Path(__file__).with_name("dance_shot_0_1.schema.json")}
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
SHAKE_HZ = [15.1, 12.7]

# 縦画面の上・右・下の操作部品のおおよその範囲（値は目安。spec の lyrics.ui_regions で上書きできる）
PORTRAIT_UI = [{"name": "top", "box": [0.0, 0.0, 1.0, 0.06]},
               {"name": "right", "box": [0.86, 0.45, 1.0, 0.88]},
               {"name": "bottom", "box": [0.0, 0.80, 1.0, 1.0]}]
_TEXT_DEFAULTS = {"font": None, "rows": {"align": "center", "gap_em": 0.05}, "reveal": "line", "enter": None, "exit": None, "glow": None,
                  "follow_camera": False, "exclusive": True, "sung": True, "wipe": False, "wrap": None}
LAYER_DEFAULTS = {
    "back": {"z": "behind", "box": [0.04, 0.18, 0.96, 0.44], "size_px": 180.0, "color": [255.0, 255.0, 255.0],
             "accent_color": [255.0, 90.0, 170.0], "opacity": 0.92, "stroke_px": 0.0, "stroke_color": [0.0, 0.0, 0.0],
             "fade_in_s": 0.04, "fade_out_s": 0.08, **_TEXT_DEFAULTS},
    "band": {"z": "front", "box": [0.04, 0.07, 0.96, 0.15], "size_px": 64.0, "color": [255.0, 255.0, 255.0],
             "accent_color": [255.0, 215.0, 90.0], "opacity": 1.0, "stroke_px": 6.0, "stroke_color": [12.0, 10.0, 24.0],
             "fade_in_s": 0.04, "fade_out_s": 0.08, **_TEXT_DEFAULTS},
}
AUDIO_FADE_IN_S = 0.02    # fx の書き出しと同じ既定値
AUDIO_FADE_OUT_S = 0.25


def schema(version=SCHEMA_VERSION):
    """JSON Schema。0.2 と 0.3 の look は fx と同じ定義を使う。"""
    data = json.loads(_SCHEMAS[version].read_text(encoding="utf-8"))
    if version != SCHEMA_V01:
        look = fxspec.look_schema()
        data["properties"]["look"] = look["look"]
        data["$defs"].update(look["defs"])
    return data


@dataclass(frozen=True)
class Spec:
    """data = 正規化済み辞書、base_dir = 素材の基準ディレクトリ、warnings = 設定上の注意。"""
    data: dict
    base_dir: Path
    path: Path | None
    sha256: str
    warnings: tuple

    def resolve(self, rel):
        return safe_path(self.base_dir, rel)


def asset_refs(data):
    """{役割: 相対パス}。役割は stage / clip:<n> / replace:<n> / audio / font / beats。manifest の素材 sha256 の列挙に使う。"""
    refs = {"stage": data["stage"]["path"]}
    for index, clip in enumerate(data["performer"]["clips"]):
        refs[f"clip:{index}"] = clip["path"]
    for index, run in enumerate(data["performer"]["replace_frames"]):
        if isinstance(run["with"], dict):
            refs[f"replace:{index}"] = run["with"]["image"]
    if data["audio"]:
        refs["audio"] = data["audio"]["path"]
    for name, font in data["lyrics"]["fonts"].items():
        refs[f"font:{name}"] = font["path"]
    if data["beats"] and data["beats"]["path"]:
        refs["beats"] = data["beats"]["path"]
    return refs


def load_spec(path):
    path = Path(path)
    raw = read_json_file(path, f"ダンスの設定ファイルが見つかりません（{path}）。",
                         f"ダンスの設定を JSON として読み込めません（{path.name}）")
    return parse_spec(raw, path.resolve().parent, path.resolve(), sha256(path))


def parse_spec(raw, base_dir, path=None, digest=""):
    """生の辞書から Spec を作る（テストやメモリ上の spec 用）。"""
    _validate_schema(raw, path=path)
    base_dir = Path(base_dir).resolve()
    notes = []
    data = _normalize(raw, base_dir, notes)
    warnings = notes + _validate_semantics(data)
    for rel in asset_refs(data).values():
        safe_path(base_dir, rel)  # 逸脱は PipelineError
    grading.pin(data["look"], lambda rel: safe_path(base_dir, rel))
    return Spec(data=data, base_dir=base_dir, path=path, sha256=digest, warnings=tuple(warnings))


@lru_cache(maxsize=4)
def _validator(version):
    import jsonschema
    return jsonschema.Draft202012Validator(schema(version))


def _validate_schema(raw, path=None):
    version = spec_version(raw, _SCHEMAS, "ダンス", path=path)
    errors = sorted(_validator(version).iter_errors(raw), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise spec_error("ダンス", "dance spec", errors, path=path)


def _ext(raw):
    return {k: v for k, v in raw.items() if k.startswith("x_")}


def _vec(value):
    return [float(v) for v in value]


def _normalize_retime(segment, time):
    return {"from": time(segment["from"], "retime の from"), "to": time(segment["to"], "retime の to"),
            "source": _vec(segment["source"]), "unit": segment.get("unit", "frame"), **_ext(segment)}


def _normalize_replace(run):
    with_ = run.get("with", "nearest")
    if isinstance(with_, dict):
        with_ = {"image": with_["image"]}
    elif not isinstance(with_, str):
        with_ = int(with_)      # 66.0 も integer として通るので、コマ番号は int にそろえる
    return {"path": run["path"], "frames": [int(run["frames"][0]), int(run["frames"][1])], "with": with_, **_ext(run)}


def _normalize_clip(clip, time, legacy):
    place = clip.get("placement", {})
    transition = clip.get("transition_in", {"type": "cut"})
    return {"path": clip["path"], "kind": "image" if not legacy and clip["path"].lower().endswith(IMAGE_SUFFIXES) else "video",
            "start": time(clip["start"], "clip の start"), "end": time(clip["end"], "clip の end"),
            "source_start": float(clip.get("source_start", 0)), "speed": float(clip.get("speed", 1.0)),
            "retime": [_normalize_retime(segment, time) for segment in clip.get("retime", [])],
            "shift": [{"t": time(s["t"], "shift の t"), "ease": time(s["ease"], "shift の ease"), "offset": _vec(s.get("offset", [0, 0])),
                       "scale": float(s.get("scale", 0.0)), **_ext(s)} for s in clip.get("shift", [])],
            "placement": {"offset": _vec(place.get("offset", [0, 0])), "scale": float(place.get("scale", 1.0)),
                          "flip_x": bool(place.get("flip_x", False)), **_ext(place)},
            "fit": clip.get("fit", True), "beat_exempt": bool(clip.get("beat_exempt", False)), "align": clip.get("align", "beat"),
            "transition_in": {"type": transition["type"], "frames": int(transition.get("frames", 0))}, **_ext(clip)}


def _normalize_stage(stage, legacy):
    return {"path": stage["path"], "kind": "video" if not legacy and not stage["path"].lower().endswith(IMAGE_SUFFIXES) else "image",
            "source_start": float(stage.get("source_start", 0)), "loop": bool(stage.get("loop", True)),
            "parallax": float(stage.get("parallax", 1.0)), **_ext(stage)}


def _accent_times(at, grid, time, duration, name="accents"):
    """accents（と flashes）の at を秒の配列にする（時刻の配列か、拍の格子の指定）。name はエラーの文言に使う欄の名前。"""
    if isinstance(at, list):
        return sorted(time(value, f"{name} の at") for value in at)
    if grid is None:
        raise PipelineError(f"dance spec: {name} の grid の指定には beats が必要です")
    source = grid.downbeats if at["grid"] == "downbeats" else grid.beats
    first, last = time(at.get("from", 0), f"{name} の from"), time(at.get("to", duration), f"{name} の to")
    picked = [t for t in source if first <= t <= last][::int(at.get("every", 1))]
    tolerance = float(at.get("except_tolerance_s", 0.05))
    skip = [time(value, f"{name} の except") for value in at.get("except", [])]
    return [t for t in picked if all(abs(t - other) > tolerance for other in skip)]


def _normalize_accent(accent, grid, time, duration):
    decay = float(accent.get("decay_s", 0.12))
    return {"times": _accent_times(accent["at"], grid, time, duration), "zoom": float(accent.get("zoom", 1.0)),
            "attack_s": float(accent.get("attack_s", 0)), "decay_s": decay, "shake_px": float(accent.get("shake_px", 0)),
            "shake_decay_s": float(accent.get("shake_decay_s", decay)), "shake_hz": _vec(accent.get("shake_hz", SHAKE_HZ)), **_ext(accent)}


def _normalize_flashes(flashes, grid, time, duration, fps, notes):
    """flashes を 1 回ずつのフラッシュに展開する（at は時刻ごとに 1 つ。entry は元の欄の番号で、同じ欄の重なりはコマごとに強い方）。
    snap: time は t をいちばん近い出力のコマの時刻にする。0.1・0.2 の spec は snap none・curve なし・欄ごとに 1 つ（同じ絵）。"""
    out = []
    for entry, f in enumerate(flashes):
        snap = f.get("snap", "none")
        times = [time(f["t"], "flashes の t")] if "t" in f else _accent_times(f["at"], grid, time, duration, "flashes")
        if not times:
            notes.append(f"flashes: {entry} 番目の at に時刻が 1 つもないので、光りません")
        curve = f.get("curve_frames")
        curve = None if curve is None else {"offset": int(curve.get("offset", 0)), "levels": [float(v) for v in curve["levels"]]}
        if curve is not None and snap != "none":
            raise PipelineError(f"dance spec: flashes の {entry} 番目の curve_frames は t にいちばん近いコマが基準なので、snap は使えません")
        for t in times:
            if snap == "time":
                t = dancebeats.nearest_frame(t, fps) / fps
            out.append({"t": t, "strength": float(f.get("strength", 0.6)), "decay_s": float(f.get("decay_s", 0.2)),
                        "color": _vec(f.get("color", [255, 255, 255])), "mode": f.get("mode", "lerp_linear"),
                        "beat_exempt": bool(f.get("beat_exempt", False)), "align": f.get("align", "beat"),
                        "snap": snap, "curve_frames": curve, "entry": entry, **_ext(f)})
    return out


def _normalize_seam(seam, time):
    span = float(seam.get("span_s", 0.4))
    shaped = "pre_s" in seam or "post_s" in seam or "rotate_post_deg" in seam
    blur = seam.get("blur")
    return {"t": time(seam["t"], "camera.seams の t"), "span_s": span, "zoom": float(seam.get("zoom", 1.25)),
            "rotate_deg": float(seam.get("rotate_deg", 6)), "pre_s": float(seam.get("pre_s", span)) if shaped else None,
            "post_s": float(seam.get("post_s", span)) if shaped else None,
            "rotate_post_deg": None if seam.get("rotate_post_deg") is None else float(seam["rotate_post_deg"]),
            "pivot": _vec(seam.get("pivot", [0.5, 0.5])),
            "blur": None if blur is None else {"samples": int(blur.get("samples", 8)), "shutter_frames": float(blur.get("shutter_frames", 1.0)),
                                               "peak_shutter_frames": float(blur.get("peak_shutter_frames", 1.6)), **_ext(blur)},
            **_ext(seam)}


def _normalize_rows(rows):
    return {"analysis_scale": float(rows.get("analysis_scale", 0.5)), "hold_frames": int(rows.get("hold_frames", 10)),
            "box_frames": int(rows.get("box_frames", 9)), **_ext(rows)}


def _normalize_fit(fit):
    return {"mode": fit.get("mode", "frame"), "body_height": float(fit.get("body_height", 0.62)), "x": fit.get("x", "none"),
            "x_smooth_s": float(fit.get("x_smooth_s", 0.5)), "ground": fit.get("ground", "none"),
            "ground_window_s": float(fit.get("ground_window_s", 0.7)), "ground_smooth_s": float(fit.get("ground_smooth_s", 0.3)),
            "analysis_scale": float(fit.get("analysis_scale", 0.5)), **_ext(fit)}


def _style_fields(raw):
    """層の設定のうち書かれた欄だけを正規化する（行の style の上書きにも使う）。"""
    out = {}
    for key in ("box", "color", "accent_color", "stroke_color"):
        if key in raw:
            out[key] = _vec(raw[key])
    for key in ("size_px", "opacity", "stroke_px", "fade_in_s", "fade_out_s"):
        if key in raw:
            out[key] = float(raw[key])
    for key in ("font", "reveal", "wrap"):
        if key in raw:
            out[key] = raw[key]
    for key in ("follow_camera", "exclusive", "sung", "wipe"):
        if key in raw:
            out[key] = bool(raw[key])
    if "rows" in raw:
        out["rows"] = {"align": raw["rows"].get("align", "center"), "gap_em": float(raw["rows"].get("gap_em", 0.05)), **_ext(raw["rows"])}
    if "enter" in raw:
        come = raw["enter"]
        out["enter"] = {"scale_from": float(come.get("scale_from", 1.3)), "rise_px": float(come.get("rise_px", 26)),
                        "dur_s": float(come.get("dur_s", 0.14)), **_ext(come)}
    if "exit" in raw:
        leave = raw["exit"]
        out["exit"] = {"scale_to": float(leave.get("scale_to", 1.16)), "dur_s": float(leave.get("dur_s", 0.30)), **_ext(leave)}
    if "glow" in raw:
        glow = raw["glow"]
        out["glow"] = {"color": _vec(glow.get("color", [255, 255, 255])), "radius_px": float(glow.get("radius_px", 16)),
                       "strength": float(glow.get("strength", 0.6)), **_ext(glow)}
    return {**out, **_ext(raw)}


def _normalize_layer(raw, name):
    """既定の層（back / band）以外は z が必須で、残りの既定値は band と同じ。"""
    raw = raw or {}
    if name not in LAYER_DEFAULTS and "z" not in raw:
        raise PipelineError(f"dance spec: lyrics の層 {name!r} には z（behind / front）が必要です")
    defaults = LAYER_DEFAULTS.get(name, LAYER_DEFAULTS["band"])
    return {"name": name, **defaults, "z": raw.get("z", defaults["z"]), **_style_fields(raw)}


def _normalize_layers(lyrics, legacy):
    """層の列。描く順は z ごとに書いた順なので、順序が残るように配列にする（既定の層を書かなければ先頭に置く）。"""
    written = {"back": lyrics.get("back"), "band": lyrics.get("band")} if legacy else lyrics.get("layers", {})
    names = [name for name in LAYER_DEFAULTS if name not in written] + list(written)
    return [_normalize_layer(written.get(name), name) for name in names]


def _normalize_fonts(lyrics):
    """(既定の書体名, {名前: {path, index}})。fonts が無ければ font はパスで、"default" の書体にする（0.1 の書き方）。"""
    if "fonts" in lyrics:
        return lyrics.get("font"), {name: {"path": f["path"], "index": int(f.get("index", 0))} for name, f in lyrics["fonts"].items()}
    if lyrics.get("font"):
        return "default", {"default": {"path": lyrics["font"], "index": int(lyrics.get("font_index", 0))}}
    return None, {}


def _normalize_line(line, time):
    words = [{"text": w["text"], "t": None if w.get("t") is None else time(w["t"], "語の t"), "accent": bool(w.get("accent", True)),
              "color": None if w.get("color") is None else _vec(w["color"]), "row": int(w.get("row", 0)),
              # 書いた語にだけ残す（書いていない spec の正規化した内容は変えない）
              **({"end": time(w["end"], "語の end")} if w.get("end") is not None else {}),
              **({"ruby": w["ruby"]} if w.get("ruby") else {})}
             for w in line.get("words", [])]
    return {"layer": line["layer"], "text": line["text"], "start": time(line["start"], "歌詞の start"),
            "end": time(line["end"], "歌詞の end"), "words": words, "style": _style_fields(line.get("style", {})),
            "sung": line.get("sung"), **_ext(line)}


def _normalize_audio(audio):
    return {"path": audio["path"], "offset_s": float(audio.get("offset_s", 0)), "fit": audio.get("fit", "strict"),
            "end_s": None if audio.get("end_s") is None else float(audio["end_s"]),
            "fade_in_s": float(audio.get("fade_in_s", AUDIO_FADE_IN_S)),
            "fade_out_s": float(audio.get("fade_out_s", AUDIO_FADE_OUT_S)), **_ext(audio)}


def _normalize(raw, base_dir, notes=None):
    out = raw["output"]
    audio = raw.get("audio")
    performer = raw["performer"]
    key = performer.get("key", {})
    place = performer.get("placement", {})
    camera = raw.get("camera", {})
    lyrics = raw.get("lyrics", {})
    portrait = out["height"] > out["width"]
    legacy = raw["schema_version"] == SCHEMA_V01
    font, fonts = _normalize_fonts(lyrics)
    grid = dancebeats.load_grid(raw.get("beats"), lambda rel: safe_path(base_dir, rel))
    fps = float(out.get("fps", 24))
    time = lambda value, where: dancebeats.resolve_time(value, grid, where, fps)  # noqa: E731
    data = {
        "schema_version": SCHEMA_VERSION,
        "source_schema": raw["schema_version"],
        "seed": int(raw.get("seed", 0)),
        "output": {"width": int(out["width"]), "height": int(out["height"]), "fps": float(out.get("fps", 24)),
                   "crf": int(out.get("crf", 18)), **_ext(out)},
        "duration_s": float(raw["duration_s"]),
        "beats": None if grid is None else {"path": grid.path, **grid.record()},
        "audio": None if audio is None else _normalize_audio(audio),
        "stage": _normalize_stage(raw["stage"], legacy),
        "performer": {
            "clips": [_normalize_clip(c, time, legacy) for c in performer["clips"]],
            "key": {"color": _vec(key.get("color", [0, 255, 0])), "tolerance": float(key.get("tolerance", 0.22)),
                    "softness": float(key.get("softness", 0.12)), "spill": float(key.get("spill", 1.0)),
                    "choke_px": float(key.get("choke_px", 1)), "feather_px": float(key.get("feather_px", 1)), **_ext(key)},
            "placement": {"anchor": _vec(place.get("anchor", [0.5, 0.92])), "pivot": _vec(place.get("pivot", [0.5, 1.0])),
                          "height": float(place.get("height", 0.72)), "flip_x": bool(place.get("flip_x", False)), **_ext(place)},
            "fit": None if "fit" not in performer else _normalize_fit(performer["fit"]),
            "rows": _normalize_rows(performer.get("rows", {})),
            "frame_rounding": performer.get("frame_rounding", "floor"),
            "replace_frames": [_normalize_replace(run) for run in performer.get("replace_frames", [])],
            **_ext(performer),
        },
        "camera": {
            "keys": [{"t": time(k["t"], "camera.keys の t"), "zoom": float(k.get("zoom", 1.0)), "center": _vec(k.get("center", [0.5, 0.5])),
                      "rotate_deg": float(k.get("rotate_deg", 0)), "ease": k.get("ease", "linear"), **_ext(k)}
                     for k in camera.get("keys") or [{"t": 0.0}]],
            "accents": [_normalize_accent(a, grid, time, float(raw["duration_s"])) for a in camera.get("accents", [])],
            "seams": [_normalize_seam(s, time) for s in camera.get("seams", [])],
            "cover_rotation": bool(camera.get("cover_rotation", not legacy)),
            **({"curve": "smooth"} if camera.get("curve") == "smooth" else {}),      # 既定は書かない（これまでの key と設定を保つ）
            **_ext(camera),
        },
        "look": None if raw.get("look") is None else fxspec.normalize_look(raw["look"]),
        "cues": {name: sorted(time(v, f"cues の {name}") for v in (value if isinstance(value, list) else [value]))
                 for name, value in raw.get("cues", {}).items()},
        "flashes": _normalize_flashes(raw.get("flashes", []), grid, time, float(raw["duration_s"]), fps, [] if notes is None else notes),
        "lyrics": {
            "font": font, "fonts": fonts,
            "ui_regions": [{"name": r["name"], "box": _vec(r["box"])} for r in lyrics["ui_regions"]] if "ui_regions" in lyrics
            else (PORTRAIT_UI if portrait else []),
            "layers": _normalize_layers(lyrics, legacy),
            "lines": [_normalize_line(line, time) for line in lyrics.get("lines", [])],
            **_ext(lyrics),
        },
    }
    data.update(_ext(raw))
    return data


def _box_ok(box):
    return box[0] < box[2] and box[1] < box[3]


def _validate_clips(clips, duration, warnings):
    for clip in clips:
        if clip["end"] <= clip["start"]:
            raise PipelineError(f"dance spec: clip {clip['path']!r} の end は start より後にしてください")
    ordered = sorted(clips, key=lambda c: c["start"])
    if ordered != clips:
        raise PipelineError("dance spec: performer.clips は start の昇順に並べてください")
    if clips[0]["transition_in"]["type"] in ("blend", "dissolve"):
        raise PipelineError(f"dance spec: 最初の clip {clips[0]['path']!r} は {clips[0]['transition_in']['type']} できません（前のクリップがありません）")
    for left, right in zip(clips, clips[1:]):
        if right["start"] < left["end"] - 1e-9:
            raise PipelineError(f"dance spec: clip {left['path']!r} と {right['path']!r} の区間が重なっています")
        if right["start"] > left["end"] + 1e-9:
            if right["transition_in"]["type"] in ("blend", "dissolve"):
                raise PipelineError(f"dance spec: {right['transition_in']['type']} する clip {right['path']!r} は前のクリップと隙間なく接してください")
            warnings.append(f"performer: {left['end']:g}〜{right['start']:g} 秒に人物がいません")
    if clips[0]["start"] > 0:
        warnings.append(f"performer: 0〜{clips[0]['start']:g} 秒に人物がいません")
    if clips[-1]["end"] < duration - 1e-9:
        warnings.append(f"performer: {clips[-1]['end']:g}〜{duration:g} 秒に人物がいません")


def _dissolve_half(clip, fps):
    transition = clip["transition_in"]
    return transition["frames"] / (2 * fps) if transition["type"] == "dissolve" else 0.0


def _validate_seam_shapes(clips, fps):
    """dissolve の窓（切れ目の前後 frames/2 コマ）が前後のクリップに収まり、隣の窓と重ならないこと。shift の ease は t と違う時刻。
    1 つのクリップの中に入る窓は、頭の dissolve の後半と、次のクリップの dissolve の前半なので、その和がクリップの長さ以下ならよい。
    頭が blend なら、その窓（start から frames コマ）も次の dissolve の前半と重ならないこと（重なると、mapping が次の dissolve を
    先に見るので、blend の途中の前のクリップが急に消える）。次が dissolve でなければ、blend の長さは今までどおり（0.2 と同じ）見ない。"""
    for index, clip in enumerate(clips):
        half_in = _dissolve_half(clip, fps)
        half_out = _dissolve_half(clips[index + 1], fps) if index + 1 < len(clips) else 0.0
        length = clip["end"] - clip["start"]
        if half_in + half_out > length + 1e-9:
            raise PipelineError(f"dance spec: clip {clip['path']!r}（{length:g} 秒）に dissolve の窓が収まりません"
                                f"（頭の後半 {half_in:g} 秒 + 次の前半 {half_out:g} 秒。frames を減らしてください）")
        if clip["transition_in"]["type"] == "blend" and half_out > 0:
            blend = clip["transition_in"]["frames"] / fps
            if blend + half_out > length + 1e-9:
                raise PipelineError(f"dance spec: clip {clip['path']!r}（{length:g} 秒）で、頭の blend の窓 {blend:g} 秒と次の dissolve の前半 "
                                    f"{half_out:g} 秒が重なります（前のクリップが blend の途中で消えるので、どちらかの frames を減らしてください）")
        for shift in clip["shift"]:
            if abs(shift["ease"] - shift["t"]) < 1e-9:
                raise PipelineError(f"dance spec: clip {clip['path']!r} の shift の ease は t と違う時刻にしてください（{shift['t']:g} 秒）")


def _validate_retime(clips, warnings):
    """retime の区間: from < to、同じ clip の中で重ならない。clip の区間と交わらない区間は効かないので知らせる。"""
    for clip in clips:
        segments = sorted(clip["retime"], key=lambda s: s["from"])
        for segment in segments:
            if segment["to"] <= segment["from"]:
                raise PipelineError(f"dance spec: clip {clip['path']!r} の retime の to は from より後にしてください"
                                    f"（{segment['from']:g} → {segment['to']:g} 秒）")
            if clip["kind"] == "image":
                raise PipelineError(f"dance spec: 静止画の clip {clip['path']!r} に retime は使えません")
            if segment["to"] <= clip["start"] or segment["from"] >= clip["end"]:
                warnings.append(f"performer: clip {clip['path']!r} の retime {segment['from']:g}〜{segment['to']:g} 秒は clip の区間の外なので効きません")
        for left, right in zip(segments, segments[1:]):
            if right["from"] < left["to"] - 1e-9:
                raise PipelineError(f"dance spec: clip {clip['path']!r} の retime の区間が重なっています"
                                    f"（{left['from']:g}〜{left['to']:g} と {right['from']:g}〜{right['to']:g} 秒）")


def _neighbours(run):
    """nearest・before・after が見せる区間の外のコマ（前 a − 1 と後 b のうち使うもの）。"""
    a, b = run["frames"]
    if not isinstance(run["with"], str):
        return []
    return {"nearest": [n for n in (a - 1, b) if n >= 0], "before": [a - 1], "after": [b]}[run["with"]]


def _validate_replace(runs, clips):
    """replace_frames: 動画の clip のパス、a < b、同じ動画の区間は重ならない、差し替え先のコマが別の区間の中に無い
    （接する 2 つの区間の前後のコマは、もう一方の壊れたコマになるので止める。1 つの区間にまとめる）。"""
    videos = {clip["path"] for clip in clips if clip["kind"] == "video"}
    images = {clip["path"] for clip in clips if clip["kind"] == "image"}
    by_path = {}
    for run in runs:
        a, b = run["frames"]
        if run["path"] not in videos:
            raise PipelineError(f"dance spec: replace_frames の {run['path']!r} は performer.clips の動画ではありません"
                                + ("（静止画の clip は差し替えられません）" if run["path"] in images else ""))
        if b <= a:
            raise PipelineError(f"dance spec: replace_frames の frames は [a, b)（a < b）にしてください: {run['frames']}")
        if run["with"] == "before" and a == 0:
            raise PipelineError(f"dance spec: replace_frames {run['frames']} は 0 コマ目からなので before は使えません")
        by_path.setdefault(run["path"], []).append(run)
    for path, items in by_path.items():
        items = sorted(items, key=lambda r: r["frames"][0])
        for left, right in zip(items, items[1:]):
            if right["frames"][0] < left["frames"][1]:
                raise PipelineError(f"dance spec: replace_frames の {path!r} の区間が重なっています: {left['frames']} と {right['frames']}")
        for run in items:
            target = run["with"]
            if isinstance(target, int):
                inside = [other["frames"] for other in items if other["frames"][0] <= target < other["frames"][1]]
                if inside:
                    raise PipelineError(f"dance spec: replace_frames の差し替え先 {target} は、差し替える区間 {inside[0]} の中です")
            for number in _neighbours(run):
                inside = [other["frames"] for other in items if other is not run and other["frames"][0] <= number < other["frames"][1]]
                if inside:
                    raise PipelineError(f"dance spec: replace_frames の {path!r} の区間 {run['frames']} と {inside[0]} が接しているので、"
                                        f"{run['with']} の前後のコマ {number} も差し替えるコマです。1 つの区間にまとめてください")


def _validate_audio(audio, warnings, duration):
    if audio is not None and audio["end_s"] is not None and audio["end_s"] > duration:
        warnings.append(f"audio: end_s {audio['end_s']:g} 秒がショットの長さ {duration:g} 秒より後です")


def _validate_seams(seams, fps, warnings):
    for seam in seams:
        post = seam["rotate_post_deg"]
        if post is None:
            continue
        rotate = seam["rotate_deg"]
        if rotate * post <= 0 or abs(post) < abs(rotate):
            raise PipelineError(f"dance spec: seams（{seam['t']:g} 秒）の rotate_post_deg は rotate_deg と同じ符号で、絶対値が rotate_deg 以上にしてください")
        if seam["post_s"] * fps < 3:
            raise PipelineError(f"dance spec: seams（{seam['t']:g} 秒）の rotate_post_deg には 3 コマ以上の post_s が要ります")
        curve, adjusted = dancecamera.rotate_curve(seam, fps)
        if adjusted:
            warnings.append(f"camera: seams（{seam['t']:g} 秒）の回転が切れ目で止まったり逆に回ったりしないよう、頂点を {curve.sign * curve.peak:.2f} 度にしました")


def _validate_lyrics(lyrics, duration, warnings):
    layers = {layer["name"]: layer for layer in lyrics["layers"]}
    if lyrics["font"] is not None and lyrics["font"] not in lyrics["fonts"]:
        raise PipelineError(f"dance spec: lyrics.font の書体 {lyrics['font']!r} が lyrics.fonts にありません")
    for layer in layers.values():
        if not _box_ok(layer["box"]):
            raise PipelineError(f"dance spec: lyrics.{layer['name']}.box は [x0, y0, x1, y1]（x0 < x1, y0 < y1）にしてください")
    for region in lyrics["ui_regions"]:
        if not _box_ok(region["box"]):
            raise PipelineError(f"dance spec: ui_regions の {region['name']!r} の box が不正です")
    for line in lyrics["lines"]:
        if line["layer"] not in layers:
            raise PipelineError(f"dance spec: 歌詞 {line['text']!r} の層 {line['layer']!r} が lyrics.layers にありません")
        style = {**layers[line["layer"]], **line["style"]}
        if "box" in line["style"] and not _box_ok(style["box"]):
            raise PipelineError(f"dance spec: 歌詞 {line['text']!r} の style.box は [x0, y0, x1, y1]（x0 < x1, y0 < y1）にしてください")
        name = style["font"] or lyrics["font"]
        if name is not None and name not in lyrics["fonts"]:
            raise PipelineError(f"dance spec: 歌詞 {line['text']!r} の書体 {name!r} が lyrics.fonts にありません")
        if name is None and not line["text"].isascii():
            raise PipelineError("dance spec: ASCII 以外の歌詞には lyrics.font が必要です（フォントファイルを spec の隣に置いてください）")
        if style["exit"] is not None and style["exit"]["dur_s"] > line["end"] - line["start"]:
            warnings.append(f"lyrics: {line['text']!r} の exit が行の長さより長いので、行の頭から動きます")
        if line["end"] <= line["start"]:
            raise PipelineError(f"dance spec: 歌詞 {line['text']!r} の end は start より後にしてください")
        if line["words"] and "".join(w["text"] for w in line["words"]) != line["text"]:
            raise PipelineError(f"dance spec: 歌詞 {line['text']!r} の words をつなげた文字列が text と一致しません")
        for word in line["words"]:
            if word.get("end") is not None and (word["t"] is None or word["end"] <= word["t"]):
                raise PipelineError(f"dance spec: 歌詞 {line['text']!r} の語 {word['text']!r} の end は t より後にしてください")
        if style["wrap"] and any(word["row"] for word in line["words"]):
            raise PipelineError(f"dance spec: 歌詞 {line['text']!r} は words の row と wrap のどちらか片方だけ使えます")
        if line["start"] >= duration:
            warnings.append(f"lyrics: {line['text']!r} はショットの長さの後に始まるので出ません")


def _validate_semantics(data):
    warnings = []
    out, duration = data["output"], data["duration_s"]
    if out["width"] % 2 or out["height"] % 2:
        raise PipelineError(f"dance spec: 出力寸法は偶数にしてください: {out['width']}x{out['height']}")
    keys = [k["t"] for k in data["camera"]["keys"]]
    if any(b <= a for a, b in zip(keys, keys[1:])):
        raise PipelineError(f"dance spec: camera.keys の t は厳密な昇順にしてください: {keys}")
    _validate_seams(data["camera"]["seams"], out["fps"], warnings)
    _validate_clips(data["performer"]["clips"], duration, warnings)
    if data["performer"]["rows"]["box_frames"] % 2 == 0:
        raise PipelineError(f"dance spec: performer.rows.box_frames は奇数にしてください（中心のコマの前後を同じ数だけ平均する）: "
                            f"{data['performer']['rows']['box_frames']}")
    _validate_seam_shapes(data["performer"]["clips"], out["fps"])
    _validate_retime(data["performer"]["clips"], warnings)
    _validate_replace(data["performer"]["replace_frames"], data["performer"]["clips"])
    _validate_audio(data["audio"], warnings, duration)
    warnings += fxspec.look_warnings(data["look"])
    _validate_lyrics(data["lyrics"], duration, warnings)
    return warnings
