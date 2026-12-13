"""複数のショットの spec と始まりの秒から fx-timeline/0.2 を書く（`mv fx timeline new`）。描かない。cv2 は読まない。

    mv fx timeline new shots/01/shot.json shots/02/shot.json shots/03/shot.json --starts 0,3.2,6.5 --duration 9.6 \
        --out timeline.json [--size 1080x1920] [--fps 30] [--crf 10] [--first black:0.5] [--transition xfade:0.3] [--audio song.wav]

- 静止画ごとに `mv fx quick` で作ったショットの spec（shot.json）を、渡した順に、`--starts` の秒から次の始まりまで並べる
  （最後のショットは `--duration` まで）。
- spec と音のパスは、書く timeline.json のフォルダからの相対（`/` 区切り）にする。fx timeline はフォルダの外を読まないので、
  外の spec・音は止める（フォルダの中へ写してから渡す）。
- 大きさ・fps の既定は最初の spec の output。crf の既定は timeline と同じ 18（歌詞を後から重ねるなら低い値の中間、例えば 10）。
- つなぎは、最初のショットが `--first`（cut か black:秒）、2 つ目からが `--transition`（cut・xfade:秒・black:秒）。ショットごとに
  変えるときは、書いた timeline.json を直す。
- 書く前に `mv fx timeline render` と同じ読み方（parse_timeline。始まりが 0 秒・昇順・つなぎがショットより短い・spec がある）で確かめ、
  注意（ショットが spec の長さを超える・fps が違うなど）を返す。
- 手で直した timeline は守る: 同じ中身なら unchanged、違えば止まる（`--force` で上書き）。
"""
import json
import math
from pathlib import Path

from ..io import PipelineError, atomic_json, input_error, same_file
from . import spec as fxspec
from .sequence_spec import SCHEMA_VERSION, parse_timeline

TRANSITIONS = {"cut": None, "xfade": 0.3, "black": 0.5}     # 名前 → 秒の既定（cut は秒なし）


def _finite(value, option):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise PipelineError(f"{option} には有限の数を指定してください: {value!r}") from None
    if not math.isfinite(result):
        raise PipelineError(f"{option} には有限の数を指定してください: {value!r}")
    return result


def _seconds_list(text, what):
    values = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(_finite(float(part), what))
        except ValueError:
            raise PipelineError(f"{what} は秒をカンマで区切って書いてください: {text!r}") from None
    return values


def _transition(text, where, first):
    """'cut' / 'xfade' / 'xfade:0.4' / 'black:0.5' → transition_in（cut は None）。"""
    if text is None:
        return None
    name, _, value = str(text).partition(":")
    name = name.strip().lower()
    if name not in TRANSITIONS:
        raise PipelineError(f"{where} は cut・xfade:秒・black:秒 のどれかにしてください: {text!r}")
    if name == "cut":
        if value.strip():
            raise PipelineError(f"{where} の cut には秒を書きません: {text!r}")
        return None
    if first and name == "xfade":
        raise PipelineError("最初のショットは xfade できません（前のショットがありません。黒から上げるなら --first black:秒）")
    try:
        seconds = float(value) if value.strip() else TRANSITIONS[name]
    except ValueError:
        raise PipelineError(f"{where} の秒が数ではありません: {text!r}") from None
    if seconds is None or not math.isfinite(seconds):
        raise PipelineError(f"{where} は有限の秒数にしてください: {text!r}")
    if seconds <= 0:
        raise PipelineError(f"{where} の秒は 0 より大きくしてください: {text!r}")
    return {"type": name, "duration_s": seconds}


def _size(text):
    parts = str(text).lower().split("x")
    try:
        width, height = (int(p) for p in parts)
    except ValueError:
        raise PipelineError(f"--size は WxH（例 1080x1920）にしてください: {text!r}") from None
    if width < 16 or height < 16 or width % 2 or height % 2:
        raise PipelineError(f"--size は 16 以上の偶数の WxH にしてください: {text!r}")
    return width, height


def _inside(path, base, what):
    """base（timeline のフォルダ）からの相対パス（/ 区切り）。外なら止める。"""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise PipelineError(f"{what}が見つかりません: {path}")
    try:
        rel = resolved.relative_to(base)
    except ValueError:
        raise PipelineError(f"{what}は timeline.json を置くフォルダ（{base}）の中に置いてください（fx timeline はフォルダの外を読みません）:"
                            f" {path}") from None
    return rel.as_posix()


def _number(value):
    return int(value) if float(value).is_integer() else float(value)


def build(specs, out, starts, duration, *, size=None, fps=None, crf=None, first=None, transition=None, audio=None,
          audio_offset=None):
    """timeline の dict と、確かめた Timeline（parse_timeline の結果）を返す（書かない）。"""
    if not specs:
        raise PipelineError("ショットの spec を 1 つ以上渡してください")
    base = Path(out).resolve().parent
    times = _seconds_list(starts, "--starts")
    if len(times) != len(specs):
        raise PipelineError(f"--starts の秒の数（{len(times)}）を spec の数（{len(specs)}）とそろえてください")
    if times[0] != 0:
        raise PipelineError(f"最初のショットは 0 秒から始めてください（--starts の最初が {times[0]:g}）")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise PipelineError(f"--starts は小さい順にし、同じ秒を重ねないでください: {starts!r}")
    duration = _finite(duration, "--duration")
    if not duration > times[-1]:
        raise PipelineError(f"--duration（{duration:g} 秒）は最後のショットの始まり（{times[-1]:g} 秒）より後にしてください")
    rels = [_inside(path, base, "spec ") for path in specs]
    output = fxspec.load_spec(base / rels[0]).data["output"]
    width, height = _size(size) if size else (int(output["width"]), int(output["height"]))
    rate = _finite(fps if fps is not None else output["fps"], "--fps")
    if not rate > 0:
        raise PipelineError(f"--fps は 0 より大きくしてください: {fps!r}")
    shots = []
    for index, (rel, start) in enumerate(zip(rels, times)):
        shot = {"spec": rel, "start": _number(start)}
        joined = _transition(first, "--first", True) if index == 0 else _transition(transition, "--transition", False)
        if joined:
            shot["transition_in"] = joined
        shots.append(shot)
    raw = {"schema_version": SCHEMA_VERSION,
           "output": {"width": width, "height": height, "fps": _number(rate), "crf": int(18 if crf is None else crf)},
           "duration_s": _number(duration), "shots": shots}
    if audio is not None:
        raw["audio"] = {"path": _inside(audio, base, "音 ")}
        if audio_offset:
            raw["audio"]["offset_s"] = _finite(audio_offset, "--audio-offset")
    raw["x_new"] = "mv fx timeline new が書いた。ショットごとのつなぎ・look・pulse・hooks の秒は、この timeline を直して足す"
    timeline = parse_timeline(raw, base)             # render と同じ確かめ（spec を読み、長さ・つなぎ・fps を見る）
    return raw, timeline


def _protect_inputs(out, raw, timeline):
    target = same_file(out)

    def check(path):
        if target == same_file(path):
            raise input_error(f"入力を上書きできません。別の --out を指定してください: {path}",
                              id="output", kind="output", status="blocked", path=out, field="--out",
                              code="OUTPUT_CONFLICT", allow_resume=False)

    if "audio" in raw:
        check(timeline.base_dir / raw["audio"]["path"])
    for shot in raw["shots"]:
        source = timeline.base_dir / shot["spec"]
        check(source)
        # The timeline drops each shot's own soundtrack. Protect that input as well.
        spec = fxspec.load_spec(source)
        for rel in fxspec.asset_refs(spec.data).values():
            check(spec.resolve(rel))
        for entry in spec.data["overlays"]:
            overlay = spec.resolve(entry["source"])
            check(overlay)
            if overlay.is_dir() and out.suffix.lower() == ".png":
                check(overlay / out.name)


def create(specs, out, starts, duration, *, force=False, **options):
    """timeline.json を書き、要約を返す。"""
    out = Path(out)
    raw, timeline = build(specs, out, starts, duration, **options)
    status = "written"
    if out.exists():
        if force:
            _protect_inputs(out, raw, timeline)
        try:
            current = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            current = None
        if current == raw:
            status = "unchanged"
        elif not force:
            raise input_error(f"{out} はすでにあり、中身が違います（手で直した timeline を守るため止めました。上書きするなら --force）",
                              id="output", kind="output", status="blocked", path=out, field="--out",
                              code="OUTPUT_CONFLICT", allow_resume=False)
        else:
            status = "overwritten"
    if status != "unchanged":
        atomic_json(out, raw)
    shots = []
    for shot, sp in zip(timeline.data["shots"], timeline.specs):
        shots.append({"spec": shot["spec"], "start": round(shot["start"], 6), "end": round(shot["end"], 6),
                      "length": round(shot["end"] - shot["start"], 6), "spec_duration_s": sp.data["duration_s"],
                      "transition": shot["transition_in"]["type"]})
    path = out.as_posix()
    return {"status": status, "timeline": str(out.resolve()), "output": raw["output"], "duration_s": raw["duration_s"],
            "shots": shots, "warnings": list(timeline.warnings),
            "next": [f"uv run mv fx timeline plan {path}", f"uv run mv fx timeline render {path}"]}


def summary_text(summary):
    """数行の要約（stdout は cp932 でも書ける字だけ）。"""
    o, shots = summary["output"], summary["shots"]
    lengths = [s["length"] for s in shots]
    kinds = sorted({s["transition"] for s in shots[1:]}) or ["なし"]
    lines = [f"fx timeline new: {summary['status']} {summary['timeline']}",
             f"  {o['width']}x{o['height']} {o['fps']:g}fps crf {o['crf']} {summary['duration_s']:g} 秒・ショット {len(shots)}"
             f"（長さ {min(lengths):g}〜{max(lengths):g} 秒・頭 {shots[0]['transition']}・つなぎ {'/'.join(kinds)}）"]
    lines += [f"  注意: {w}" for w in summary["warnings"][:6]]
    if len(summary["warnings"]) > 6:
        lines.append(f"  注意はほかに {len(summary['warnings']) - 6} 件（--json で全部）")
    lines += [f"  次: {command}" for command in summary["next"]]
    return "\n".join(lines)
