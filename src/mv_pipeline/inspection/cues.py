"""演出の時刻（cues）: カメラのカット・カメラの速い動き・拍・照明の演出の時刻を読み、出来事が重なるかを記録する。

設定の `cues`（全体か clips[] ごと。時刻はそのクリップの頭が 0 秒。`offset_s` を書くと、cue の時刻からその秒を引く）:
- `cuts`: カットの秒の並び。`moves`: カメラが速く動く区間 [[始め, 終わり], …]。`lights`: 照明の演出の区間か秒。
- `beats`: 拍の格子 {"period", "k0_time"}（拍 k は k0_time + period × k 秒）か、拍の秒の並び。
- `track`: model3d の `render.stage` のトラック（model3d-stage-track/0.1。1 つか並び。並びはつないでから読むので、クリップの
  境目のカットも見る）。コマ T と T+1 の間でカメラが飛んだ所をカット、速く動くコマを動きの区間、光の強さ（壁・左右の輪郭光
  それぞれ・光の柱・塗りの縁）が相対で LIGHT_REL 以上跳ねた所と、色・模様が切り替わった所を照明の演出にする。camera を省いたコマ（描く側の
  既定のカメラ）を含む組は、カットと動きを見ない（照明は見る）。
  `light_keys`: model3d の光のキー（model3d-light-keys/0.1）の拍の格子。
- `tolerance_s`（既定 0.05 秒）: カット・区間との時刻の許し。`beat_tolerance`（既定 0.1 拍）: 拍との許し。

**重なっても出来事は消さない**: 演出と同じ時刻に本当の崩れが出ることもあるので、出来事は要確認のまま残し、重なった演出を
`cues` に書き添えるだけ（「演出との一致」と「異常の可能性」を分けて見られるように）。拍は 0.46 秒ごとのように細かく、どの時刻も
近くに拍があるので、拍と照明の演出は、明るさ・配色の信号（KIND_CHECKS）にだけ重ねる。
"""
import math
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
from jsonschema import Draft202012Validator

from ..io import PipelineError, read_json, sha256
from .targets import dance_uses
from .video import seconds

TOLERANCE_S = 0.05
BEAT_TOLERANCE = 0.1
# FFmpeg's text probe rounds fractional rates (24000/1001 -> 23.98); match probe.check_video.
PROBE_FPS_REL_TOL = 2e-3
CUT_M, CUT_DEG, CUT_LENS_MM = 0.5, 15.0, 2.0       # トラックのカット: コマ間のカメラの飛び（位置・向き・レンズ）
MOVE_M, MOVE_DEG = 0.05, 1.0                       # トラックの速い動き: コマあたりの移動・向きの変化
LIGHT_REL = 0.5                                    # トラックの照明の演出: 光の強さの、コマ間の相対の跳ね（|差| / 大きい方）
# render.stage（tools/model3d の blender_adapter/stage_render.py の static_values・frame_values）が、トラックで省いた値に
# コマごとに当てる既定のうち、.blend によらない定数（塗りの縁の値と色の既定は .blend で決まり、トラックからは分からない）
STAGE_DEFAULTS = {"stage": "led", "wall_strength": 1.0, "rim_energy": 1500.0, "beam_gain": 0.9}
# 演出の種類ごとに、説明しうる信号。カットや拍は瞬間の変化だけ（持続する止まり・揺れ・色ずれを免責しない）。
KIND_CHECKS = {
    "cut": {"jump", "glitch", "flicker", "silhouette_pop", "area_pop", "costume_pop", "motion_spike", "teleport"},
    "move": {"motion_spike", "teleport", "jitter", "area_pop", "silhouette_pop", "jump"},
    "beat": {"flicker", "costume_pop"},
    "light": {"flicker", "costume_pop", "costume_drift", "jump"},
    "still": {"freeze"},
}
KIND_TEXT = {"cut": "カット", "move": "カメラの動き", "beat": "拍", "light": "照明", "still": "明示した静止"}


class _Grid(TypedDict):
    period: float
    k0_time: float


class _Still(TypedDict):
    span: list[float]
    fps: float | None


class _Cues(TypedDict):
    cuts: list[float]
    moves: list[list[float]]
    lights: list[list[float]]
    stills: list[list[float]]
    still_timing: NotRequired[list[_Still]]
    beats: list[float]
    grid: _Grid | None
    sources: list[dict[str, object]]
    tolerance_s: float
    beat_tolerance: float


def _finite(value, where) -> float:
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise PipelineError(f"{where} は有限の数にしてください")


def _grid(value, where) -> _Grid:
    if not isinstance(value, dict):
        raise PipelineError(f"{where} に period と k0_time を指定してください")
    period = _finite(value.get("period"), f"{where}.period")
    if period <= 0:
        raise PipelineError(f"{where}.period は正の秒にしてください")
    return {"period": period, "k0_time": _finite(value.get("k0_time"), f"{where}.k0_time")}


def _track(data, rel):
    where = f"cues.track（{rel}）"
    if not isinstance(data, dict) or data.get("schema_version") != "model3d-stage-track/0.1":
        raise PipelineError(f"{where} は model3d-stage-track/0.1 にしてください")
    rate = _finite(data.get("fps"), f"{where}.fps")
    if rate <= 0:
        raise PipelineError(f"{where}.fps は正の数にしてください")
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames:
        raise PipelineError(f"{where}.frames には 1 コマ以上の記録が必要です")
    for index, frame in enumerate(frames):
        field = f"{where}.frames[{index}]"
        if not isinstance(frame, dict) or type(frame.get("T")) is not int or frame["T"] < 1:
            raise PipelineError(f"{field}.T は 1 以上の整数にしてください")
        camera = frame.get("camera")
        if camera is None:
            continue
        if not isinstance(camera, dict):
            raise PipelineError(f"{field}.camera は JSON オブジェクトにしてください")
        for key in ("location", "target"):
            xyz = camera.get(key)
            if not isinstance(xyz, list) or len(xyz) != 3:
                raise PipelineError(f"{field}.camera.{key} には 3 つの座標が必要です")
            for v in xyz:
                _finite(v, f"{field}.camera.{key}")
        if camera.get("lens") is not None:
            _finite(camera["lens"], f"{field}.camera.lens")
    return frames, rate


def _numbers(value, where) -> list[float]:
    if not isinstance(value, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise PipelineError(f"{where} は秒の並びにしてください: {value!r}")
    return [_finite(v, where) for v in value]


def _intervals(value, where) -> list[list[float]]:
    out = []
    for item in value if isinstance(value, list) else [None]:
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            out.append([_finite(item, where)] * 2)
        elif isinstance(item, list) and len(item) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in item) \
                and item[0] <= item[1]:
            out.append([_finite(item[0], where), _finite(item[1], where)])
        else:
            raise PipelineError(f"{where} は秒か [始め, 終わり]（始め ≤ 終わり）の並びにしてください: {value!r}")
    return out


def _light_levels(frame):
    """トラックの 1 コマの光の強さと、描く色と模様。描く側（render.stage の set_lights と塗りの縁）がコマごとに当てる値を、
    光ごとに全部並べる（コマごとに続けて動く値、壁の模様のずれと光の柱の向きは、切り替えではないので入れない）。
    - 強さ: 壁・輪郭光（左と右を別々に。体の反対の側を照らす別の光）・光の柱・塗りの縁。
    - 色と模様: 模様・壁の明るい帯と暗い帯・輪郭光（左右）・光の柱（8 本）・塗りの縁の a と b。
    省いた強さと模様は、描く側と同じく STAGE_DEFAULTS にする（前のコマの値でなく既定に戻る）。塗りの縁の強さの既定は .blend で
    決まるので None（片方のコマだけ書いた組は比べない）。省いた色は空（.blend の塗りの縁の色から作る既定の色）。"""
    wall, beams, tone = frame.get("wall") or {}, frame.get("beams") or {}, frame.get("tone") or {}
    rims = [*(frame.get("rims") or [])[:2], {}, {}][:2]               # 左・右（省いた側は既定）
    levels = (wall.get("strength", STAGE_DEFAULTS["wall_strength"]), *(r.get("energy", STAGE_DEFAULTS["rim_energy"]) for r in rims),
              beams.get("gain", STAGE_DEFAULTS["beam_gain"]), tone.get("gain"))
    look = (frame.get("stage", STAGE_DEFAULTS["stage"]), tuple(wall.get("color") or ()), tuple(wall.get("dark") or ()),
            tuple(tuple(r.get("color") or ()) for r in rims), tuple(tuple(c) for c in beams.get("colors") or ()),
            tuple(tone.get("a") or ()), tuple(tone.get("b") or ()))
    return levels, look


def _camera(frame):
    """トラックの 1 コマのカメラの位置・向き（単位ベクトル）・レンズ。camera を省いたコマ（描く側の、腰を追う既定のカメラ）は
    None。lens を省けば、レンズは None（描く側の既定のレンズ）。"""
    camera = frame.get("camera")
    if not camera:
        return None
    loc = np.asarray(camera["location"], float)
    look = np.asarray(camera["target"], float) - loc
    return loc, look / max(float(np.linalg.norm(look)), 1e-12), camera.get("lens")


def from_track(frames, fps):
    """model3d のトラックのコマ（T・camera・光）から、カットの秒・速い動きの区間・照明の演出の秒。→ (cuts, moves, lights)。
    コマ T と T + 1 の間の変化は、動画のコマ T（0 から）= T / fps 秒に見える（T は 1 から、動画のコマ T - 1 が (T - 1) / fps 秒）。
    camera はトラックで省ける。省いたコマ（描く側の既定のカメラで、位置はトラックから分からない）を含む組は、カットとカメラの
    動きを見ない（照明は見る）。レンズは両方のコマに書いてあるときだけ比べる（両方省けば同じ既定のレンズ）。"""
    frames = sorted(frames, key=lambda f: f["T"])
    T = np.array([f["T"] for f in frames])
    cameras = [_camera(f) for f in frames]
    cuts, moving, lights = [], [], []
    for k in range(len(frames) - 1):
        if T[k + 1] != T[k] + 1:                       # 並びにとびがあれば、その間は見ない
            continue
        (before, look_a), (after, look_b) = _light_levels(frames[k]), _light_levels(frames[k + 1])
        jumps = [abs(b - a) / max(abs(a), abs(b), 1e-6) for a, b in zip(before, after) if a is not None and b is not None]
        if look_a != look_b or (jumps and max(jumps) >= LIGHT_REL):
            lights.append(round(T[k] / fps, 4))
        a, b = cameras[k], cameras[k + 1]
        if a is None or b is None:                     # 既定のカメラのコマ: カットと動きは見ない
            continue
        step = float(np.linalg.norm(b[0] - a[0]))
        turn = float(np.degrees(np.arccos(np.clip(a[1] @ b[1], -1, 1))))
        zoom = abs(b[2] - a[2]) if a[2] is not None and b[2] is not None else 0.0
        if step > CUT_M or turn > CUT_DEG or zoom > CUT_LENS_MM:
            cuts.append(round(T[k] / fps, 4))
        elif step > MOVE_M or turn > MOVE_DEG:
            moving.append(int(T[k]))
    moves, start, last = [], None, None
    for value in moving + [None]:                      # 2 コマ以内のすき間はつなぐ
        if value is not None and last is not None and value - last <= 2:
            last = value
            continue
        if start is not None:
            moves.append([round((start - 1) / fps, 4), round(last / fps, 4)])
        start = last = value
    return cuts, moves, lights


def from_timeline(path, info=None):
    """fx run の描画記録から、動画の頭を 0 とするカット・フラッシュ・明示された静止を読む。

    fx-shot は静止画が元でも動く。ショットの種別やカット間隔から静止を推測しない。
    x_inspect_stills は制作側が明示するショット時刻の [start,end) だけを受ける。
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise PipelineError(f"cues.timeline が見つかりません: {path}")
    data = read_json(path)
    schema = read_json(Path(__file__).resolve().parents[1] / "dance" / "dance_timeline.schema.json")
    errors = list(Draft202012Validator(schema).iter_errors(data))
    if errors or data.get("schema_version") not in ("dance-timeline/0.1", "dance-timeline/0.2") or "interval" not in data:
        raise PipelineError("--timeline は fx run の描画記録 timeline.json（dance-timeline/0.1 または 0.2、interval 付き）にしてください")
    fps, interval = float(data["fps"]), data["interval"]
    start, duration = float(interval["start"]), int(interval["frames"]) / fps
    if not all(math.isfinite(v) for v in (fps, start, duration, data["duration_s"])) or fps <= 0 or duration <= 0:
        raise PipelineError("timeline の fps・interval は有限の正しい値にしてください")
    if info:
        if info["kind"] != "video":
            raise PipelineError("--timeline は動画のときだけ書けます")
        if not math.isclose(float(info["fps"]), fps, rel_tol=PROBE_FPS_REL_TOL):
            raise PipelineError("timeline の fps が動画と違います")
        if data.get("size") and list(data["size"]) != [info["width"], info["height"]]:
            raise PipelineError("timeline の大きさが動画と違います")
        if info.get("seconds") is not None and abs(duration - info["seconds"]) > max(2 / fps, 0.05):
            raise PipelineError("timeline の描画区間の尺が動画と違います")
    cuts = [float(s["t"]) - start for s in data.get("seam_info", []) if s["kind"] == "cut"]
    if any(not math.isfinite(t) for t in cuts):
        raise PipelineError("timeline のカット時刻は有限の秒にしてください")
    lights = []
    for flash in data.get("flash_info", []):
        t = float(flash["t"]) - start
        raw_window = flash.get("window_s", 0.0)
        if not isinstance(raw_window, (int, float)) or isinstance(raw_window, bool):
            raise PipelineError("timeline の flash_info.window_s は秒にしてください")
        window = float(raw_window)
        if not math.isfinite(t) or not math.isfinite(window) or window < 0:
            raise PipelineError("timeline の flash_info の t・window_s が不正です")
        lights.append([t, t + window])
    stills = _intervals(data.get("x_inspect_stills", []), "timeline.x_inspect_stills")
    if any(not math.isfinite(a) or not math.isfinite(b) or a < 0 or a >= b or b > data["duration_s"] for a, b in stills):
        raise PipelineError("timeline.x_inspect_stills は曲の範囲内の [start,end)（start < end）にしてください")

    def clipped(spans):
        return [[max(0.0, a), min(duration, b)] for a, b in spans if b >= 0 and a < duration]

    derived = {"cuts": sorted(set(t for t in cuts if 0 < t < duration)), "lights": clipped(lights),
               "stills": clipped([[a - start, b - start] for a, b in stills])}
    return derived, {"kind": "timeline", "path": str(path), "sha256": sha256(path), "fps": fps, "size": data.get("size"),
                     "interval": interval, "intentional_stills": len(derived["stills"])}


def validate_timeline_sources(cue_times, info, frames):
    """init を経由しない設定や、後から差し替えた描画記録も、検品する動画の構造と照合する。"""
    for source in (cue_times or {}).get("sources", []):
        if source["kind"] != "timeline":
            continue
        if not info.get("fps") or not math.isclose(source["fps"], info["fps"], rel_tol=PROBE_FPS_REL_TOL):
            raise PipelineError("cues.timeline の fps が動画と違います")
        if source.get("size") and source["size"] != [info["width"], info["height"]]:
            raise PipelineError("cues.timeline の大きさが動画と違います")
        if source["interval"]["frames"] != frames:
            raise PipelineError("cues.timeline の描画区間のコマ数が動画と違います")


def load(spec, base):
    """設定の cues を読む（パスは base 基準）。→ {"cuts", "moves", "lights", "beats"（秒の並び）か "grid", "tolerance_s",
    "beat_tolerance", "sources"}。無ければ None。"""
    if spec is None:
        return None
    offset = _finite(spec.get("offset_s", 0.0), "cues.offset_s")
    cues: _Cues = {
        "cuts": [], "moves": [], "lights": [], "stills": [], "beats": [], "grid": None, "sources": [],
        "tolerance_s": _finite(spec.get("tolerance_s", TOLERANCE_S), "cues.tolerance_s"),
        "beat_tolerance": _finite(spec.get("beat_tolerance", BEAT_TOLERANCE), "cues.beat_tolerance"),
    }
    if "cuts" in spec:
        cues["cuts"] += _numbers(spec["cuts"], "cues.cuts")
    if "moves" in spec:
        cues["moves"] += _intervals(spec["moves"], "cues.moves")
    if "lights" in spec:
        cues["lights"] += _intervals(spec["lights"], "cues.lights")
    if "stills" in spec:
        cues["stills"] += _intervals(spec["stills"], "cues.stills")
        if any(not math.isfinite(a) or not math.isfinite(b) or a >= b for a, b in cues["stills"]):
            raise PipelineError("cues.stills は有限の [start,end)（start < end）の並びにしてください")
    if spec.get("timeline"):
        derived, source = from_timeline(Path(base) / spec["timeline"])
        # Keep each still's timebase: hand-written seconds belong to the inspected video,
        # while render-record seconds use that record's exact (possibly fractional) rate.
        cues["still_timing"] = [{"span": span, "fps": None} for span in cues["stills"]] + [
            {"span": span, "fps": source["fps"]} for span in derived["stills"]]
        cues["cuts"].extend(derived["cuts"])
        cues["lights"].extend(derived["lights"])
        cues["stills"].extend(derived["stills"])
        cues["sources"].append({**source, "path": str(spec["timeline"])})
    beats = spec.get("beats")
    if isinstance(beats, dict):
        cues["grid"] = _grid(beats, "cues.beats")
    elif beats is not None:
        cues["beats"] = _numbers(beats, "cues.beats")
    tracks = spec.get("track")
    tracks = [tracks] if isinstance(tracks, str) else list(tracks or [])
    if tracks:                                         # 並びはつないでから読む（クリップの境目のカットも見るため）
        frames, rates, digests = [], set(), []
        for rel in tracks:
            path = (Path(base) / rel).resolve()
            if not path.is_file():
                raise PipelineError(f"cues.track が見つかりません: {rel}")
            extra, fps = _track(read_json(path), rel)
            frames.extend(extra)
            rates.add(fps)
            digests.append(sha256(path))               # 報告の run.inputs に入れる（その場で書き換えたトラックを見分ける）
        if len(rates) != 1:
            raise PipelineError(f"cues.track の fps がそろっていません: {sorted(rates)}")
        if len({f["T"] for f in frames}) != len(frames):
            raise PipelineError("cues.track の並びで、同じコマ T が重なっています")
        try:
            cuts, moves, light_times = from_track(frames, rates.pop())
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
            raise PipelineError(f"cues.track のカメラや照明の値を確認してください（{tracks}）: {error}") from error
        cues["cuts"] += cuts
        cues["moves"] += moves
        cues["lights"] += [[t, t] for t in light_times]
        cues["sources"].append({"kind": "track", "paths": [str(rel) for rel in tracks], "sha256": digests, "cuts": len(cuts), "moves": len(moves),
                                "lights": len(light_times),
                                "frames_without_camera": sum(1 for f in frames if not f.get("camera"))})   # カットと動きを見ていないコマ
    if spec.get("light_keys"):
        path = (Path(base) / spec["light_keys"]).resolve()
        if not path.is_file():
            raise PipelineError(f"cues.light_keys が見つかりません: {spec['light_keys']}")
        data = read_json(path)
        if not isinstance(data, dict) or data.get("schema_version") != "model3d-light-keys/0.1":
            raise PipelineError(f"cues.light_keys は model3d-light-keys/0.1 にしてください: {spec['light_keys']}")
        cues["grid"] = _grid(data.get("grid"), f"cues.light_keys（{spec['light_keys']}）.grid")
        cues["sources"].append({"kind": "light_keys", "path": str(spec["light_keys"]), "sha256": sha256(path)})
    if offset:                                         # cue の時刻 → クリップの時刻
        cues["cuts"] = [t - offset for t in cues["cuts"]]
        cues["moves"] = [[a - offset, b - offset] for a, b in cues["moves"]]
        cues["lights"] = [[a - offset, b - offset] for a, b in cues["lights"]]
        cues["stills"] = [[a - offset, b - offset] for a, b in cues["stills"]]
        for still in cues.get("still_timing", []):
            still["span"] = [t - offset for t in still["span"]]
        cues["beats"] = [t - offset for t in cues["beats"]]
        if cues["grid"]:
            cues["grid"]["k0_time"] -= offset
    cues["cuts"].sort()
    return cues


def _beat_near(t, cues):
    """t に近い拍（秒）と、拍の単位の差。無ければ None。"""
    grid = cues["grid"]
    if grid:
        k = round((t - grid["k0_time"]) / grid["period"])
        beat = grid["k0_time"] + k * grid["period"]
        return beat, abs(t - beat) / grid["period"]
    if cues["beats"]:
        beat = min(cues["beats"], key=lambda b: abs(b - t))
        return beat, None
    return None


def match(event, cues, fps, times=None):
    """出来事の信号に重なる演出 [{"kind", "t"（演出の秒か区間）, "offset_s"（山との差）, "checks"}]。重ならなければ空。
    times は時刻の不均一な動画の、コマごとの表示時刻（video.frame_times）。"""
    if not cues or not fps:
        return []
    tol = cues["tolerance_s"]
    found = {}

    def note(kind, when, peak_t, check):
        key = (kind, tuple(when) if isinstance(when, list) else when)
        anchor = when if not isinstance(when, list) else min(max(peak_t, when[0]), when[1])
        item = found.setdefault(key, {"kind": kind, "t": when, "offset_s": round(peak_t - anchor, 4), "checks": []})
        if check not in item["checks"]:
            item["checks"].append(check)

    for signal in event["signals"]:
        check = signal["check"]
        a, b = seconds(signal["frames"][0], fps, times), seconds(signal["frames"][1] - 1, fps, times)
        peak = seconds(signal["peak"], fps, times)
        instantaneous = signal["frames"][1] - signal["frames"][0] <= 2
        for kind in KIND_CHECKS:
            wanted = KIND_CHECKS[kind]
            if wanted is not None and check not in wanted:
                continue
            if kind == "cut":
                if not instantaneous:
                    continue
                for cut in cues["cuts"]:
                    if a - tol <= cut <= b + tol:
                        note("cut", cut, peak, check)
            elif kind == "still":
                timing = cues.get("still_timing", [{"span": span, "fps": None} for span in cues.get("stills", [])])
                for still in timing:
                    start, end = still["span"]
                    rate = still["fps"]
                    if rate is None:
                        covered = start <= a + 1e-9 and seconds(signal["frames"][1], fps, times) <= end + 1e-9
                        cue_peak = peak
                    else:
                        # Compare frame boundaries without using FFmpeg's rounded display fps.
                        epsilon = rate * 1e-9
                        covered = start * rate <= signal["frames"][0] + epsilon and signal["frames"][1] <= end * rate + epsilon
                        cue_peak = signal["peak"] / rate
                    if covered:
                        note(kind, [start, end], cue_peak, check)
            elif kind in ("move", "light"):
                key = {"move": "moves", "light": "lights"}[kind]
                for start, end in cues.get(key, []):
                    # 一部の重なりで長い信号を説明済みにしない。
                    covered = start - tol <= a and b <= end + tol and (start != end or instantaneous)
                    if covered:
                        note(kind, [start, end], peak, check)
            else:
                if not instantaneous:
                    continue
                near = _beat_near(peak, cues)
                if near is None:
                    continue
                beat, beats_off = near
                close = beats_off <= cues["beat_tolerance"] if beats_off is not None else abs(peak - beat) <= tol
                if close:
                    note("beat", round(beat, 4), peak, check)
    return sorted(found.values(), key=lambda m: (list(KIND_TEXT).index(m["kind"]), m["t"] if not isinstance(m["t"], list) else m["t"][0]))


def match_output(event, clip, cues):
    """dance の素材の出来事に、出力の時刻で重なる演出を書き添える（出力に出る所ごとに照らす。basis: output_time）。
    素材のコマの出来事が演出で説明できるとは限らないので、cue_context の説明済みには使わない。"""
    found = {}
    for signal in event["signals"]:
        last = clip["frames_total"] - 1
        peaks = {k for k, _, number, _ in clip["usage"] if min(number, last) == signal["peak"]}
        for use in dance_uses(clip["usage"], signal["frames"], last, clip["shot_fps"]):
            for a, b in use["shot_frames"]:
                shown = {**signal, "frames": [a, b], "peak": next((k for k in range(a, b) if k in peaks), a)}
                for item in match({"signals": [shown]}, cues, clip["shot_fps"]):
                    key = (use["pointer"], item["kind"], str(item["t"]))
                    kept = found.setdefault(key, {**item, "basis": "output_time", "pointer": use["pointer"]})
                    kept["checks"] = list(dict.fromkeys(kept["checks"] + item["checks"]))
    return list(found.values())


def context(event, cue_times, fps, times=None):
    """信号ごとの演出との整合。expected も正常・採用の判定ではなく、全出来事は review のまま。"""
    rows = []
    for index, signal in enumerate(event["signals"]):
        matches = match({"signals": [signal]}, cue_times, fps, times)
        rows.append({"index": index, "check": signal["check"], "frames": signal["frames"],
                     "status": "expected" if matches else "unexplained", "cues": matches})
    missing = [r["index"] for r in rows if r["status"] == "unexplained"]
    status = "expected" if rows and not missing else "partly_explained" if len(missing) < len(rows) else "unexplained"
    return {"status": status, "signals": rows, "unexplained_signals": missing}


def _instant(item):
    return not isinstance(item["t"], list) or item["t"][0] == item["t"][1]


def add_concerns(events, fps_of):
    """演出と重なる出来事に、重なっていても演出だけでは説明しきれない点を cue_context.concerns に書く（異常の判定ではない）。
    fps_of はクリップの id → fps。"""
    values = {}
    for event in events:
        for row in event["cue_context"]["signals"]:
            value = event["signals"][row["index"]].get("value")
            for kind in {c["kind"] for c in row["cues"]}:
                if isinstance(value, (int, float)):
                    values.setdefault((event["clip"], row["check"], kind), []).append(float(value))
    for event in events:
        if not event.get("cues"):
            continue
        fps, notes = fps_of[event["clip"]] or 0, []
        for row in event["cue_context"]["signals"]:
            signal = event["signals"][row["index"]]
            kinds = [c["kind"] for c in row["cues"]]
            name, length = signal["label"], signal["frames"][1] - signal["frames"][0]
            if "cut" in kinds and signal["kind"] == "pair":
                notes.append(f"{name}: カットの時刻と重なるが、{length} コマ後に元の絵へ戻る（カットなら戻らない）")
            offsets = [abs(c["offset_s"]) * fps for c in row["cues"] if _instant(c)]
            if offsets and len(offsets) == len(kinds) and min(offsets) >= 1.0:
                notes.append(f"{name}: 演出の時刻から {min(offsets):.1f} コマずれている")
            if kinds and set(kinds) == {"beat"}:
                notes.append(f"{name}: 重なるのは拍だけ（拍は細かく、どの時刻も近くに拍がある）")
            for kind in dict.fromkeys(kinds):
                peers = sorted(values[(event["clip"], row["check"], kind)]) if (event["clip"], row["check"], kind) in values else []
                usual = float(np.median(peers)) if len(peers) >= 4 else 0.0
                if usual > 0 and (signal.get("value") or 0) >= 2 * usual:
                    notes.append(f"{name}: 同じ{KIND_TEXT[kind]}と重なるほかの所の中央値の {signal['value'] / usual:.1f} 倍")
        missing = [event["signals"][i]["label"] for i in event["cue_context"]["unexplained_signals"]]
        if any(c.get("basis") == "output_time" for c in event["cues"]):
            notes.append("出力の時刻での重なり。素材のコマの出来事を演出の説明にはしていない")
        elif missing:
            notes.append("演出では説明できない信号もある: " + "・".join(dict.fromkeys(missing)))
        event["cue_context"]["concerns"] = list(dict.fromkeys(notes))


def describe(cues):
    """報告用の要約（配列は数だけ）。"""
    if not cues:
        return None
    return {"cuts": len(cues["cuts"]), "moves": len(cues["moves"]), "lights": len(cues["lights"]), "stills": len(cues.get("stills", [])),
            "beats": cues["grid"] or len(cues["beats"]), "tolerance_s": cues["tolerance_s"], "beat_tolerance": cues["beat_tolerance"],
            "sources": cues["sources"]}


def text(matches):
    """md に書く短い文。"""
    parts = []
    for m in matches:
        when = f"{m['t'][0]:g}〜{m['t'][1]:g} 秒" if isinstance(m["t"], list) else f"{m['t']:g} 秒"
        where = f"出力の {m['pointer']} で " if m.get("basis") == "output_time" else ""
        parts.append(f"{where}{KIND_TEXT[m['kind']]} {when}（{m['offset_s']:+.2f} 秒）")
    return "・".join(parts)
