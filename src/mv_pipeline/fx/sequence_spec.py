"""fx-timeline の版と既定の値、読み込みと確かめ（parse_timeline・_validate）、拍の脈（pulse_at・shot_pulse）と拍への寄せ（snap）。
mv_pipeline.fx.sequence から以前の名前で読める。cv2 は読まない。"""
import bisect
import copy
import json
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..io import PipelineError, read_json_file, safe_path, sha256, spec_error, spec_version
from . import grading, spec_extras
from . import spec as fxspec

if TYPE_CHECKING:
    from .sequence_audio import AudioFeatures

SCHEMA_VERSION = "fx-timeline/0.3"
SCHEMA_V02 = "fx-timeline/0.2"         # 0.3 の新しい項目（docs/fx.md の「fx-timeline/0.3 で足した項目」）を使わない timeline。そのまま読めて同じ絵になる


SCHEMA_V01 = "fx-timeline/0.1"         # 0.2 の新しい項目（つなぎの burn）を使わない timeline。そのまま読めて同じ絵になる


RECORD_SCHEMA = "dance-timeline/0.1"   # 0.2 は dance の描画の記録（frames・layers）が要る形


_SCHEMAS = {SCHEMA_VERSION: Path(__file__).with_name("fx_timeline.schema.json"),
            SCHEMA_V02: Path(__file__).with_name("fx_timeline_0_2.schema.json"),
            SCHEMA_V01: Path(__file__).with_name("fx_timeline_0_1.schema.json")}


FLASH = {"strength": 0.75, "color": [235.0, 210.0, 255.0], "window_s": 0.30, "rate": 13.0}


BURN = {"seed": 0, "scale": 0.08, "soft": 0.035, "char": 0.0, "from": [0.5, 0.5], "bias": 0.0}     # 縁（edge）は書いたときだけ


BURN_EDGE = {"color": [255.0, 125.0, 35.0], "width": 0.05, "gain": 0.9}     # 色は fx.fire の小さい炎の光と同じ橙


OVERLAPS = ("xfade", "burn")           # 前のショットを描き続けて重ねるつなぎ（窓は start から duration_s）


LOOP = {"crossfade_frames": 6.0, "start_s": 0.0, "mix": 0.0, "mix_speed": 0.77, "mix_offset_s": 0.41}


KEEP_SHOTS = 2          # 前処理済みのショットを持つ数（xfade・burn は前と今の 2 つ）。順に描くので、古いものから捨てる


PULSE_DECAY = 9.0       # 拍の脈の減り方（1/秒。実制作の 2 つのレンダラと同じ）


def ease(x):
    """つなぎの割合（0〜1 に切ってから 3x² − 2x³）。fire（accent）も同じものを読む。dance.cues.smoothstep とは別物（nan は nan のまま、
    整数の 0・1 は整数のまま返す）。"""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def schema(version=SCHEMA_VERSION):
    """JSON Schema（version は fx-timeline/0.3・0.2・0.1）。look は fx-shot と同じ定義を使う。"""
    data = json.loads(_SCHEMAS[version].read_text(encoding="utf-8"))
    look = fxspec.look_schema()
    data["properties"]["look"] = look["look"]
    data["$defs"].update(look["defs"])
    if version == SCHEMA_VERSION:
        from . import mixdown
        data["$defs"].update({**fxspec.shared_defs(("emitter", "bloom", "echo", "interpolate", "ease", "vec2", "keyed_value")),
                              "look": look["look"], **mixdown.schema()["$defs"]})
    return data


@dataclass(frozen=True)
class Timeline:
    data: dict
    base_dir: Path
    path: Path | None
    sha256: str
    warnings: tuple
    specs: tuple           # ショットごとの fx の Spec（data["shots"] と同じ順。動画のショットは None）
    source_schema: str = SCHEMA_VERSION    # ファイルに書いてあった版（data の schema_version は読んだ後の正規形の版）
    features: "AudioFeatures | None" = None

    def resolve(self, rel):
        return safe_path(self.base_dir, rel)


def load_timeline(path):
    path = Path(path)
    raw = read_json_file(path, f"fx タイムラインの設定ファイルが見つかりません（{path}）。",
                         f"fx タイムラインの設定を JSON として読み込めません（{path.name}）")
    return parse_timeline(raw, path.resolve().parent, path.resolve(), sha256(path))


def _check_kinds(raw):
    """spec と video の取り違えを、スキーマの oneOf より分かる文で止める。"""
    shots = raw.get("shots")
    for index, shot in enumerate(shots if isinstance(shots, list) else []):
        if not isinstance(shot, dict):
            continue
        if ("spec" in shot) == ("video" in shot):
            raise PipelineError(f"fx timeline: shots[{index}] は spec（fx のショット）か video（動画のショット）のどちらか一方を書いてください")
        wrong = [key for key in (("offset_s", "variant") if "video" in shot else ("camera", "faces")) if key in shot]
        if wrong:
            hint = "動画の中の秒は video.offset_s に書きます" if "video" in shot else "カメラと顔の枠は spec に書きます"
            raise PipelineError(f"fx timeline: shots[{index}] の {'・'.join(wrong)} は{'動画' if 'video' in shot else ' spec '}のショットには使えません（{hint}）")


def _check_version(raw):
    """audio と mix の両方や、版ごとのつなぎの取り違えを、スキーマの oneOf より分かる文で止める（0.1 の timeline に 0.2 の burn）。"""
    if raw.get("audio") is not None and raw.get("mix") is not None:
        raise PipelineError("fx timeline: audio と mix はどちらか一方にしてください（mix の tracks に audio の path を入れられます）")
    shots = raw.get("shots")
    for index, shot in enumerate(shots if isinstance(shots, list) else []):
        transition = shot.get("transition_in") if isinstance(shot, dict) else None
        if raw["schema_version"] == SCHEMA_V01 and isinstance(transition, dict) and transition.get("type") == "burn":
            raise PipelineError(f"fx timeline: shots[{index}] の burn（焼け抜け）は {SCHEMA_V02} からのつなぎです。{SCHEMA_V01} の timeline には"
                                f"書けません（schema_version を {SCHEMA_VERSION!r} にしてください。ほかの項目はそのまま読めます）")


@lru_cache(maxsize=4)
def _timeline_validator(version):
    import jsonschema
    return jsonschema.Draft202012Validator(schema(version))


def parse_timeline(raw, base_dir, path=None, digest=""):
    from ..dance import beats as dancebeats  # 拍の格子と時刻の参照は dance と同じ書き方

    version = spec_version(raw, _SCHEMAS, "fx タイムライン", path=path)
    _check_kinds(raw)
    _check_version(raw)
    errors = sorted(_timeline_validator(version).iter_errors(raw), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise spec_error("fx タイムライン", "fx timeline", errors, path=path)
    base_dir = Path(base_dir).resolve()
    out = raw["output"]
    fps = float(out.get("fps", 24))
    duration = float(raw["duration_s"])
    grid = dancebeats.load_grid(raw.get("beats"), lambda rel: safe_path(base_dir, rel))
    shots = []
    for index, shot in enumerate(raw["shots"]):
        start = dancebeats.resolve_time(shot["start"], grid, f"shots[{index}] の start", fps)
        snapped = bool(shot.get("snap", False))
        if snapped and grid is None:
            raise PipelineError(f"fx timeline: shots[{index}] の snap には beats が必要です")
        common = {"start": snap(start, grid.beats, duration) if snapped else start, "requested": start, "snap": snapped,
                  "transition_in": _transition(shot.get("transition_in", {"type": "cut"})),
                  "beat_exempt": bool(shot.get("beat_exempt", False)), "align": shot.get("align", "beat")}
        if "spec" in shot:
            shots.append({"kind": "spec", "spec": shot["spec"], "offset_s": float(shot.get("offset_s", 0.0)),
                          "variant": shot.get("variant", "both"), **common})
        else:
            video = _video(shot["video"], index)
            if not safe_path(base_dir, video["path"]).is_file():
                raise PipelineError(f"fx timeline: shots[{index}] の動画が見つかりません: {video['path']}")
            faces = fxspec.normalize_faces(shot.get("faces"))
            for number, face in enumerate(faces):
                if not (face["box"][0] < face["box"][2] and face["box"][1] < face["box"][3]):
                    raise PipelineError(f"fx timeline: shots[{index}].faces[{number}].box は [x0, y0, x1, y1] で x0 < x1、y0 < y1 にしてください")
            shots.append({"kind": "video", "video": video, "camera": _camera(shot.get("camera"), index), "faces": faces, "offset_s": 0.0,
                          **common})
            if shot.get("look") is not None:
                shots[-1]["look"] = fxspec.normalize_look(shot["look"])
                grading.pin(shots[-1]["look"], lambda rel: safe_path(base_dir, rel))
    for index, shot in enumerate(shots):
        shot["end"] = shots[index + 1]["start"] if index + 1 < len(shots) else duration
    specs = tuple(_without_audio(fxspec.load_spec(safe_path(base_dir, shot["spec"]))) if shot["kind"] == "spec" else None for shot in shots)
    look = None if raw.get("look") is None else fxspec.normalize_look(raw["look"])
    grading.pin(look, lambda rel: safe_path(base_dir, rel))
    data: dict = {"schema_version": SCHEMA_VERSION,
            "output": {"width": int(out["width"]), "height": int(out["height"]), "fps": fps, "crf": int(out.get("crf", 18)),
                       **{k: out[k] for k in ("format", "encoder", "color") if k in out}},
            "duration_s": duration, "beats": None if grid is None else {"path": grid.path, **grid.record()},
            "audio": None if "audio" not in raw else {"path": raw["audio"]["path"], "offset_s": float(raw["audio"].get("offset_s", 0.0))},
            "look": look, "pulse": _pulse(raw.get("pulse"), grid, fps), "shots": shots,
            **_additions(raw, shots, duration),
            **({"x_inspect_stills": copy.deepcopy(raw["x_inspect_stills"])} if "x_inspect_stills" in raw else {})}
    warnings = _validate(data, specs) + fxspec.look_warnings(look)
    for index, shot in enumerate(shots):
        warnings += [f"shots[{index}]: {w}" for w in fxspec.look_warnings(shot.get("look"))]
    warnings.extend(_xfade_warnings(data, base_dir))
    if raw.get("cues"):
        from . import sequence_cues
        data["cues"] = sequence_cues.normalize(raw["cues"], grid, data["output"], duration)
    if data["audio"]:
        safe_path(base_dir, data["audio"]["path"])
    features = None
    if "features" in raw:
        from . import sequence_audio
        features = sequence_audio.load(raw["features"], base_dir, data["audio"], duration)
        data["features"] = features.record
    elif any(e["drive"] and e["drive"]["audio"] for e in data.get("effects", {}).get("emitters", [])):
        raise PipelineError("fx timeline: effects.emitters の drive.audio には features が必要です")
    return Timeline(data=data, base_dir=base_dir, path=path, sha256=digest, warnings=tuple(warnings), specs=specs,
                    source_schema=version, features=features)


def _without_audio(sp):
    """ショットの spec の audio は使わない（音は timeline の audio）。外しておけば、素材の確かめ・記録・key にも入らない
    （ファイルが無くても止まらず、中身を変えても描き直さない）。path・sha256 は元のファイルのまま。"""
    return replace(sp, data={**sp.data, "audio": None}) if sp.data["audio"] else sp


def burn_edge(settings):
    """fx のつなぎと dance の世界切り替えで共通。gain が 0 なら描画範囲も縁なしと同じ。"""
    if settings is None:
        return None
    gain = float(settings.get("gain", BURN_EDGE["gain"]))
    if gain <= 0:
        return None
    return {"color": [float(v) for v in settings.get("color", BURN_EDGE["color"])],
            "width": float(settings.get("width", BURN_EDGE["width"])), "gain": gain}


def _transition(raw):
    kind = raw["type"]
    if kind == "flash":
        return {"type": "flash", "strength": float(raw.get("strength", FLASH["strength"])),
                "color": [float(v) for v in raw.get("color", FLASH["color"])],
                "window_s": float(raw.get("window_s", FLASH["window_s"])), "rate": float(raw.get("rate", FLASH["rate"]))}
    if kind in ("xfade", "black"):
        return {"type": kind, "duration_s": float(raw["duration_s"])}
    if kind == "burn":
        edge = burn_edge(raw.get("edge"))
        return {"type": "burn", "duration_s": float(raw["duration_s"]), "seed": int(raw.get("seed", BURN["seed"])),
                **{key: float(raw.get(key, BURN[key])) for key in ("scale", "soft")},
                "edge": edge,
                "char": float(raw.get("char", BURN["char"])), "from": [float(v) for v in raw.get("from", BURN["from"])],
                "bias": float(raw.get("bias", BURN["bias"]))}
    return {"type": "cut"}


def _additions(raw, shots, duration):
    """0.3 で足した項目（書いてあるときだけ正規形に残す）。"""
    from . import mixdown
    out = {}
    if raw.get("compositing", "display") != "display":
        out["compositing"] = raw["compositing"]
    if raw.get("precision", "8bit") != "8bit":
        out["precision"] = raw["precision"]
    if raw.get("effects"):
        effects = spec_extras.effects(raw["effects"])
        if raw["effects"].get("emitters"):
            effects["emitters"] = [spec_extras.emitter(e) for e in raw["effects"]["emitters"]]
            names = [e["id"] for e in effects["emitters"]]
            if len(set(names)) != len(names):
                raise PipelineError(f"fx timeline: effects.emitters の id が重複しています: {sorted(names)}")
        if effects:
            out["effects"] = effects
    if raw.get("mix"):
        out["mix"] = mixdown.normalize({**raw["mix"], "tracks": [_shot_track(t, shots) if "shot" in t else t for t in raw["mix"]["tracks"]]})
        late = [t["id"] for t in out["mix"]["tracks"] if t["start_s"] >= duration]
        if late:
            raise PipelineError(f"fx timeline: mix のトラック {late} の start_s が終わり {duration:g} 秒より後です")
    return out


def _shot_track(track, shots):
    """mix の {"shot": 番号} を、その動画のショットの音（path・start_s・offset_s・duration_s）に直す。"""
    index, name = track["shot"], track["id"]
    if index >= len(shots) or shots[index]["kind"] != "video":
        raise PipelineError(f"fx timeline: mix のトラック {name!r} の shot {index} は動画のショットではありません")
    shot, video = shots[index], shots[index]["video"]
    if video["speed"] != 1 or video["loop"] is not None or video["fps"] is not None:
        raise PipelineError(f"fx timeline: mix のトラック {name!r} の shot {index} は speed・loop・fps を変えているため、音を合わせられません"
                            "（path で別のトラックにしてください）")
    clash = sorted({"start_s", "offset_s", "duration_s", "loop"} & set(track))
    if clash:
        raise PipelineError(f"fx timeline: mix のトラック {name!r} の {clash} は shot から決まるので書けません")
    tail = _overlap_tail(shots, index)[0]                    # 次の xfade・burn の間も鳴らす
    return {**{k: v for k, v in track.items() if k != "shot"}, "path": video["path"], "start_s": shot["start"], "offset_s": video["offset_s"],
            "duration_s": shot["end"] - shot["start"] + tail}


def _video(raw, index):
    loop = raw.get("loop")
    if raw.get("timing") == "timestamps" and (loop is not None or "fps" in raw):
        raise PipelineError(f"fx timeline: shots[{index}].video の timing: timestamps は loop・fps とは使えません")
    if loop is not None:
        if "offset_s" in raw:
            raise PipelineError(f"fx timeline: shots[{index}].video の loop と offset_s は一緒に使えません（ループの中の位置は loop.start_s）")
        first, last = int(loop["frames"][0]), int(loop["frames"][1])
        crossfade = float(loop.get("crossfade_frames", LOOP["crossfade_frames"]))
        if last - first - crossfade <= 0:
            raise PipelineError(f"fx timeline: shots[{index}].video.loop の区間 {first}〜{last} コマが、"
                                f"つなぎ目の crossfade_frames {crossfade:g} コマより長くありません")
        if crossfade > last - first - crossfade:   # 周期（区間 − 重ね）より長い重ねは、終わる前に折り返して境目で絵が飛ぶ
            raise PipelineError(f"fx timeline: shots[{index}].video.loop の crossfade_frames {crossfade:g} コマが、区間 {first}〜{last}"
                                f"（{last - first} コマ）の半分より長いです。重ねが終わる前に折り返し、ループの境目で絵が飛びます"
                                f"（crossfade_frames は {(last - first) / 2:g} コマ以下にしてください）")
        loop = {"frames": [first, last], "crossfade_frames": crossfade,
                **{key: float(loop.get(key, LOOP[key])) for key in ("start_s", "mix", "mix_speed", "mix_offset_s")}}
    return {"path": raw["path"], "fps": None if raw.get("fps") is None else float(raw["fps"]), "speed": float(raw.get("speed", 1.0)),
            "offset_s": float(raw.get("offset_s", 0.0)), "loop": loop,
            **({"interpolate": raw["interpolate"]} if raw.get("interpolate", "blend") != "blend" else {}),
            **({"timing": raw["timing"]} if raw.get("timing", "frames") != "frames" else {})}


def _camera(raw, index):
    raw = raw or {}
    keys = fxspec._keys(raw.get("keys") or [{"t": 0.0}], {"zoom": 1.0, "center": [0.5, 0.5]})
    times = [key["t"] for key in keys]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise PipelineError(f"fx timeline: shots[{index}].camera.keys の t は厳密な昇順にしてください: {times}")
    punch = raw.get("punch")
    return {"keys": keys, "parallax_px": 0.0, "parallax_dir": [1.0, 0.0], "frame": raw.get("frame", "cover"), "clamp": bool(raw.get("clamp", False)),
            "punch": None if punch is None else {"amount": float(punch["amount"]), "duration_s": float(punch["duration_s"])},
            **({"curve": raw["curve"]} if raw.get("curve", "ease") != "ease" else {}), **spec_extras.camera(raw)}


def _pulse(raw, grid, fps):
    """pulse（拍の脈）を {amount, decay, sections}（sections は秒の [始め, 終わり) の並びか None = 全体）にする。"""
    from ..dance import beats as dancebeats
    if raw is None:
        return None
    if grid is None:
        raise PipelineError("fx timeline: pulse には beats が必要です")
    sections = None
    if "sections" in raw:
        sections = []
        for number, (a, b) in enumerate(raw["sections"]):
            start = dancebeats.resolve_time(a, grid, f"pulse.sections[{number}] の始め", fps)
            end = dancebeats.resolve_time(b, grid, f"pulse.sections[{number}] の終わり", fps)
            if end <= start:
                raise PipelineError(f"fx timeline: pulse.sections[{number}] は始め < 終わりにしてください（{start:g} → {end:g} 秒）")
            sections.append([start, end])
    return {"amount": float(raw["amount"]), "decay": float(raw.get("decay", PULSE_DECAY)), "sections": sections}


def pulse_at(pulse, beats, t):
    """timeline の時刻 t の拍の脈（zoom に足す割合）。実制作のレンダラの beat_pulse と同じ式:
    amount·exp(−(t − 直前の拍)·decay)。直前の拍は t より前の最後の拍（t がちょうど拍なら 1 つ前の拍）。区間の外と最初の拍の前は 0。"""
    if pulse["sections"] is not None and not any(a <= t < b for a, b in pulse["sections"]):
        return 0.0
    i = bisect.bisect_left(beats, t) - 1
    return 0.0 if i < 0 else pulse["amount"] * math.exp(-(t - beats[i]) * pulse["decay"])


def shot_pulse(data, index):
    """ショット index の camera に付ける拍の脈（ショットの中の時刻 → 割合）。timeline に pulse が無ければ None。"""
    if data["pulse"] is None:
        return None
    pulse, beats, shot = data["pulse"], data["beats"]["beats"], data["shots"][index]
    start, offset = shot["start"], shot["offset_s"]
    return lambda local: pulse_at(pulse, beats, start + (local - offset))


def snap(t, beats, duration):
    """いちばん近い拍（実制作の snap と同じ: 0 以下は 0、終わりの 0.01 秒以内は終わり。同じ距離なら前の拍）。"""
    if t <= 0:
        return 0.0
    if t >= duration - 0.01:
        return duration
    values = np.asarray(beats, dtype=np.float64)
    return float(values[np.argmin(np.abs(values - t))])


def shot_name(shot):
    """表や注意に出すショットの名前（spec のパスか video のパス）。"""
    return shot["spec"] if shot["kind"] == "spec" else shot["video"]["path"]


def _overlap_tail(shots, index):
    """次のショットが xfade か burn なら (その長さ, つなぎの種類)（その間もショット index を描き続ける）。それ以外は (0, None)。"""
    following = shots[index + 1]["transition_in"] if index + 1 < len(shots) else {"type": "cut"}
    return (following["duration_s"], following["type"]) if following["type"] in OVERLAPS else (0.0, None)


def _continuous(left, right, elapsed):
    """重ね始めの素材の時刻を照合。明示した fps が異なる場合は素材のコマ位置で比べる。"""
    if left["loop"] or right["loop"]:
        a, b = left["loop"], right["loop"]
        return (a is not None and b is not None and left["speed"] == right["speed"] and left["fps"] == right["fps"]
                and {**a, "start_s": b["start_s"]} == b
                and abs(a["start_s"] + elapsed - b["start_s"]) <= 1e-6)
    a = left["offset_s"] + elapsed * left["speed"]
    b = right["offset_s"]
    if left["fps"] is not None and right["fps"] is not None:
        a, b = a * left["fps"], b * right["fps"]
        return abs(a - b) <= 1e-6 * max(left["fps"], right["fps"])
    return abs(a - b) <= 1e-6


def _xfade_offsets(right, fps):
    """重ね始めからの秒。1 コマ未満の窓や端数のある窓でも両端を含める。"""
    start, duration = right["start"], right["transition_in"]["duration_s"]
    end = min(right["end"], start + duration)
    yield 0.0
    for k in range(1, math.ceil(duration * fps)):
        tau = k / fps
        if start + tau >= end:
            break
        yield tau
    yield duration


def _xfade_sample(data, left, right, elapsed, tau):
    from . import timeline

    # 拍の境界で左右の時刻の丸めが異ならないよう、脈は共通の本編時刻で引く。
    pulse = data["pulse"]
    amount = 0.0 if pulse is None else pulse_at(pulse, data["beats"]["beats"], right["start"] + tau)

    def state(camera, t):
        at = timeline.interp(camera["keys"], t, ["center", "zoom"])
        return (*at["center"], timeline.camera_zoom(at["zoom"], camera["punch"], lambda _: amount, t))

    before = state(left["camera"], elapsed + tau)
    after = state(right["camera"], tau)
    return max(abs(a - b) for a, b in zip(before, after)), tau, before, after


def _xfade_warnings(data, base):
    """同じ素材を連続再生しながら重ねる場合だけ、カメラ設定と軌道のずれを伝える。復号はしない。"""
    shots = data["shots"]
    for i, (left, right) in enumerate(zip(shots, shots[1:]), 1):
        if right["transition_in"]["type"] != "xfade" or left["kind"] != "video" or right["kind"] != "video":
            continue
        a, b = left["video"], right["video"]
        elapsed = right["start"] - left["start"]
        if safe_path(base, a["path"]) != safe_path(base, b["path"]) or not _continuous(a, b, elapsed):
            continue
        settings = "".join(f"camera.{key} {str(left['camera'][key]).lower()} → {str(right['camera'][key]).lower()}。"
                           for key in ("frame", "clamp") if left["camera"][key] != right["camera"][key])
        offsets = _xfade_offsets(right, data["output"]["fps"])
        samples = (_xfade_sample(data, left, right, elapsed, tau) for tau in offsets)
        # 開始時にずれていれば従来の表示を保つ。途中からずれるときは同じ最大差の最初の時刻。
        sample = next(samples)
        when = ""
        if sample[0] <= 1e-9:
            peak = max(samples, key=lambda s: s[0])
            if peak[0] > 1e-9:
                sample = peak
                when = f"最大差は {right['start'] + peak[1]:.9g} 秒。"
            elif not settings:
                continue
        _, _, (x, y, z), (u, v, w) = sample
        dx, dy = (u - x) * data["output"]["width"], (v - y) * data["output"]["height"]
        yield (f"xfade_camera_mismatch: shots[{i-1}] → shots[{i}] {right['start']:g} 秒から "
               f"{right['transition_in']['duration_s']:g} 秒、同一動画の連続再生で二重像の可能性。"
               f"{settings}{when}"
               f"center ({x:g}, {y:g}) → ({u:g}, {v:g})（出力寸法換算 Δ {dx:+.2f}, {dy:+.2f} px）、"
               f"zoom {z:g} → {w:g}。カメラを揃えるか cut を検討してください")


def _validate(data, specs):
    shots, fps = data["shots"], data["output"]["fps"]
    if shots[0]["start"] > 1e-9:
        raise PipelineError(f"fx timeline: 最初のショットは 0 秒から始めてください（{shots[0]['start']:g} 秒）")
    warnings = []
    for index, (shot, sp) in enumerate(zip(shots, specs)):
        where = f"shots[{index}]（{shot_name(shot)}）"
        if shot["end"] <= shot["start"] + 1e-9:
            moved = "（snap で寄せた後）" if shot["snap"] or (index + 1 < len(shots) and shots[index + 1]["snap"]) else ""
            raise PipelineError(f"fx timeline: {where} の長さが 0 以下です{moved}（start {shot['start']:g} 秒、終わり {shot['end']:g} 秒）。"
                                "start は昇順にし、最後のショットは duration_s より前から始めてください")
        transition, length = shot["transition_in"], shot["end"] - shot["start"]
        if index == 0 and transition["type"] in OVERLAPS:
            raise PipelineError(f"fx timeline: 最初のショットは {transition['type']} できません（前のショットがありません。黒から上げるなら black）")
        if transition["type"] in (*OVERLAPS, "black") and transition["duration_s"] > length + 1e-9:
            raise PipelineError(f"fx timeline: {where} の {transition['type']} の duration_s {transition['duration_s']:g} 秒が"
                                f"ショットの長さ {length:g} 秒より長いです")
        if shot["snap"] and abs(shot["start"] - shot["requested"]) > 0.25:
            warnings.append(f"shots[{index}]: snap で start が {shot['requested']:g} → {shot['start']:g} 秒に動きました")
        if sp is None:
            continue
        tail, kind = _overlap_tail(shots, index)    # 次の xfade・burn の間も、このショットを描き続ける
        local_end = shot["offset_s"] + length + tail
        if local_end > sp.data["duration_s"] + 1e-6:
            warnings.append(f"{where}: spec の長さ {sp.data['duration_s']:g} 秒を超えて {local_end:g} 秒まで描きます"
                            f"（{f'次のショットの {kind} の間も描くため。' if tail else ''}カメラのキーなどは spec の終わりの値のまま）")
        if abs(sp.data["output"]["fps"] - fps) > 1e-9:
            warnings.append(f"{where}: spec の fps {sp.data['output']['fps']:g} が timeline の fps {fps:g} と違います"
                            "（spec の look の粒状感のコマなど、spec の fps で数えるものがあります）")
    return warnings
