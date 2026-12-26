"""`mv inspect repair`: 修正計画（fix_plan.json）を、部分だけ直した別の動画や dance の設定の写しにする。

- 既定は**見るだけ**: 区間ごとに、使う手当て・置き換えるコマ・理由・残るものを出す。書くのは --apply を付けたときだけ。
- **元を上書きしない**: 元の動画・設定・dance の spec は読むだけ。直した動画は新しい --out へ、設定と spec は元の隣の `*.repaired*.json` へ書く。
- 直すのは計画の区間のコマだけ。ほかのコマは元と同じ絵（1 回の再圧縮の差だけ。書き出した後に照合する）。
- 手当て: hold（近いきれいなコマを保つ）・blend（前後を混ぜる）・flow（前後の動きを推定して間を作る）・decimate（重複の周期を間引く）・
  trim（端の区間を捨てる）・file（自分で直したコマ）・program（外部の補間・生成のプログラム。--program で明示したものだけ）・none（何もしない）。
- 直ったかは判定しない。書いた後の設定で `mv inspect check` をやり直し、目でも見る。

コマを作る・動画を書く部品は repair_frames.py。
"""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .. import media
from ..io import PipelineError, atomic_json, read_json, sha256
from . import PLAN_SCHEMA, external, repair_frames, video

REPAIR_SCHEMA = "inspect-repair/0.1"
METHODS = ("hold", "blend", "flow", "decimate", "trim", "file", "program", "none")
IN_PLACE = ("hold", "blend", "flow")
NEAR_S = 0.2                # 自動で保つのは、きれいなコマがこの秒数以内にあるときだけ（それより遠いと、止まりや飛びに見える。目安）
CRF = 14
WHERE = "docs/inspect.md の「修正計画を実行する」"


# ---- 計画を読む ---------------------------------------------------------------------------

def load(path):
    """fix_plan.json（か、その報告のフォルダー）→ (計画, 報告, フォルダー, クリップ)。元の動画が検品した時と同じ中身かも確かめる。"""
    path = Path(path)
    path = path / "fix_plan.json" if path.is_dir() else path
    if not path.is_file():
        raise PipelineError(f"修正計画が見つかりません: {path}")
    plan = read_json(path)
    if not isinstance(plan, dict) or plan.get("schema_version") != PLAN_SCHEMA:
        raise PipelineError(f"{path.name} は {PLAN_SCHEMA} の修正計画ではありません")
    beside_report = path.with_name("inspect_report.json")
    if not beside_report.is_file():
        raise PipelineError(f"修正計画と同じフォルダーに inspect_report.json がありません（{path.parent}）。mv inspect check の出力のまま使ってください")
    report = read_json(beside_report)
    clips = {clip["id"]: dict(clip) for clip in report["clips"]}
    for item in report.get("run", {}).get("inputs", []):
        if item.get("role") == "clip" and item.get("id") in clips:
            clip, config = clips[item["id"]], Path(report["config"])
            base = (config.parent / clip["spec"]).parent if clip.get("spec") else config.parent      # パスは設定か spec からの相対
            clip["file"] = base / item["path"]
    known = {event["id"] for event in report["events"]}
    strange = sorted({name for segment in plan["segments"] for name in segment["events"]} - known)
    if strange:
        raise PipelineError(f"修正計画に、隣の報告に無い出来事があります: {', '.join(strange[:5])}。別の回の計画と報告が混ざっていないか確かめてください")
    used = sorted({segment["clip"] for segment in plan["segments"]})
    for name in used:
        clip = clips.get(name)
        if clip is None or not clip.get("file") or not clip["file"].is_file():
            raise PipelineError(f"クリップ {name} の元の動画が見つかりません")
        if clip["kind"] == "image":
            raise PipelineError(f"クリップ {name} は静止画なので、直すコマがありません")
        if clip.get("variable_rate"):
            raise PipelineError(f"クリップ {name} は時刻の不均一な動画です。mv fx clips の normalize_bt709 で一定 fps に揃えてから検品してください")
        if clip["sha256"] != sha256(clip["file"]):
            raise PipelineError(f"クリップ {name} の動画が、検品した時と違います。mv inspect check をやり直してください: {clip['file'].name}")
    return plan, report, path.parent, {name: clips[name] for name in used}


def _pairs(items, option):
    out = {}
    for item in items or ():
        name, sep, value = str(item).partition("=")
        if not sep or not name or not value:
            raise PipelineError(f"{option} は 区間=値 の形（例: R01=…）にしてください: {item}")
        if name in out:
            raise PipelineError(f"{option} に同じ区間が 2 回あります: {name}")
        out[name] = value
    return out


def _spans(segment, kinds):
    return sorted({tuple(a["frames"]) for a in segment["actions"] if a["kind"] in kinds and a.get("frames")})


def choose(segment, forced, given, program):
    """区間の手当て → {"method", "frames": [[a, b)…], "why", …}。forced は --set の値、given は --with のパス。"""
    kinds = [a["kind"] for a in segment["actions"]]
    method, why = forced, "--set の指定"
    if given:
        if forced not in (None, "file"):
            raise PipelineError(f"{segment['id']} に --with と --set {forced} の両方があります")
        method, why = "file", "--with の指定"
    elif method is None:
        if "decimate" in kinds:
            method, why = "decimate", "重複コマの周期"
        elif "replace_frames" in kinds:
            method, why = "hold", "前後の絵が続いている短い異常"
        elif program:
            method, why = "program", "前後のコマで置き換えられない区間（--program）"
        else:
            method, why = "none", "前後のコマで置き換えると止まりか二重写しになる区間。--program か --with で直したコマを渡すか、--set で手当てを選ぶ"
    if method not in METHODS:
        raise PipelineError(f"手当ては {', '.join(METHODS)} のどれかにしてください: {segment['id']}={method}")
    if method == "file" and not given:
        raise PipelineError(f"{segment['id']}=file には --with {segment['id']}=ファイル が要ります")
    if method == "program" and not program:
        raise PipelineError(f"{segment['id']}=program には --program の設定が要ります")
    if method == "decimate" and "decimate" not in kinds:
        raise PipelineError(f"{segment['id']} には重複コマの周期がないので、間引けません")
    if method == "trim" and "trim" not in kinds:
        raise PipelineError(f"{segment['id']} は端の区間ではないので、trim は使えません")
    if method in IN_PLACE:
        frames = _spans(segment, ("replace_frames",)) or _spans(segment, ("interpolate",)) or [tuple(segment["event_frames"])]
    else:
        frames = [tuple(segment["source_frames"])] if method in ("file", "program") else []
    out = {"segment": segment["id"], "clip": segment["clip"], "method": method, "frames": [list(f) for f in frames], "why": why, "events": segment["events"]}
    if method == "decimate":
        out["cycle"] = next(a["cycle"] for a in segment["actions"] if a["kind"] == "decimate")
    if method == "trim":
        out["keep"] = list(next(a["keep"] for a in segment["actions"] if a["kind"] == "trim"))
    rest = sorted({"color_match", "regenerate_with_reference"} & set(kinds))
    if rest and method not in ("file", "program", "none"):
        out["left"] = f"配色・衣装の手当て（{'・'.join(rest)}）はしない"
    return out


def _cadence(event):
    """重複コマの周期だけの出来事か（時刻の問題で、1 コマずつの絵はきれい）。"""
    return bool(event.get("signals")) and all(s["check"] == "duplicate_cadence" for s in event["signals"])


def untouched(step, report):
    """この手当てで直らずに残るコマのある出来事（まとめた区間のうち、手当ての候補の無い分や、一部のコマにだけ触れた分）。"""
    events = [event for event in report["events"] if event["id"] in step["events"]]
    if step["method"] == "decimate":
        return [event["id"] for event in events if not _cadence(event)]
    if step["method"] == "trim":
        start, end = step["keep"]
        return [event["id"] for event in events if start < event["frames"][1] and event["frames"][0] < end]
    done = {frame for a, b in step["frames"] for frame in range(a, b)}
    return [event["id"] for event in events if not done.issuperset(range(*event["frames"]))]


def unclean(report, name):
    """クリップの、きれいとは言えないコマ: 報告の全部の出来事（直さないもの・出力に出ないものも）のコマ。

    重複の周期だけの出来事は除く。混ぜたコマが周期的に出る出来事（ghost）は、混ぜたコマだけを数える。"""
    out = set()
    for event in [*report["events"], *report.get("unused", ())]:
        if event["clip"] != name or _cadence(event):
            continue
        signals = event.get("signals") or []
        if signals and all("blended" in s for s in signals):
            out.update(frame for s in signals for frame in s["blended"])
        else:
            out.update(range(*event["frames"]))
    return out


def neighbours(span, bad, inside):
    """区間の外の、いちばん近いきれいなコマ (前, 後)。bad（ほかの出来事・ほかの直す区間のコマ）と、inside（検品した範囲 [a, b)）の外は使わない。
    無ければ None。"""
    before, after = span[0] - 1, span[1]
    while before in bad:
        before -= 1
    while after in bad:
        after += 1
    return before if before >= inside[0] else None, after if after < inside[1] else None


def set_sides(step, bad, clip, forced):
    """hold・blend・flow の step に、元にする前後のコマを書く。使えるコマが無いか遠すぎれば、名指し（forced）なら止め、自動なら none にして理由を残す。"""
    inside = clip.get("inspected") or [0, clip["frames_total"]]
    step["sides"] = {f"{a}-{b}": neighbours((a, b), bad, inside) for a, b in step["frames"]}
    far, problem = 0, None
    for a, b in step["frames"]:
        sides = step["sides"][f"{a}-{b}"]
        if sides == (None, None):
            problem = f"コマ {a}〜{b - 1} の前にも後にも、ほかの出来事に入っていないきれいなコマがない"
            break
        far = max(far, *(abs(repair_frames.nearest(frame, sides) - frame) for frame in range(a, b)))
    if problem and forced:
        raise PipelineError(f"{step['segment']}: {problem}ので、{step['method']} は使えません。--with か --program で直したコマを渡してください")
    if not problem and not forced and far > max(b - a for a, b in step["frames"]) and far > NEAR_S * (clip["fps"] or 0):
        problem = f"いちばん近いきれいなコマが {far} コマ離れている（ほかの出来事に囲まれている）。保つと止まりか飛びに見える"
    if problem:
        step.update(method="none", frames=[], why=problem + "。--program か --with で直したコマを渡すか、--set で手当てを選ぶ")
        del step["sides"]
    else:
        step["distance"] = far
        if step["method"] != "hold" and any(None in sides for sides in step["sides"].values()):
            step["one_side"] = f"きれいなコマが片側にしか無い区間は、{step['method']} ではなく、その側のコマを保つ"


def set_drop(step, report, clip, forced):
    """decimate の step に、間引くコマを書く。周期がクリップ全体に続いていると確かめられなければ、名指しなら止め、自動なら none にして理由を残す。"""
    signals = [s for e in report["events"] if e["id"] in step["events"] for s in e.get("signals", ()) if s["check"] == "duplicate_cadence"]
    total, inspected = clip["frames_total"], clip.get("inspected")
    try:
        if not signals or signals[0].get("period") != step["cycle"] or not signals[0].get("duplicates"):
            raise PipelineError("検品の報告に、この周期の重複コマの記録がありません")
        if inspected and list(inspected) != [0, total]:
            raise PipelineError(f"検品したのは {total} コマのうち {inspected[0]}〜{inspected[1] - 1} だけで、ほかのコマに重複の周期があるか分かりません")
        step["drop"] = sorted(repair_frames.dropped(clip["file"], video.describe(clip["file"]), total, step["cycle"], signals[0]["duplicates"]))
    except PipelineError as error:
        why = f"{error}。間引きはクリップ全体の fps を下げるので、重複のある区間だけを切り出して検品し直すか、元の fps の素材を使う"
        if forced:
            raise PipelineError(f"{step['segment']} は間引けません: {why}") from error
        step.update(method="none", why=why)


# ---- 設定と spec の写し ------------------------------------------------------------------

def beside(path):
    """元の隣の、まだ無い名前（<元の名前>.repaired.json、.repaired2.json …）。"""
    path = Path(path)
    for number in range(1, 1000):
        target = path.with_name(f"{path.stem}.repaired{number if number > 1 else ''}{path.suffix}")
        if not target.exists():
            return target
    raise PipelineError(f"{path.name} の写しの名前が空いていません")


def write_new(path, data):
    """あるファイルを上書きせずに書く。"""
    with open(path, "x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return {"path": str(path), "sha256": sha256(path)}


def _relative(path, base):
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:                               # Windows の別のドライブ
        return str(path)


def spec_entries(clip, steps, made, out, base):
    """dance の performer.replace_frames に足す項目。近いコマを保つだけなら番号で、作ったコマは画像で差し替える。"""
    entries: list[dict[str, Any]] = []
    for step in steps:
        for a, b in step["frames"]:
            for frame in range(a, b):
                if step["method"] == "hold":
                    target = repair_frames.nearest(frame, step["sides"][f"{a}-{b}"])
                else:
                    target = {"image": _relative(out / made[(clip["id"], frame)], base)}
                last = entries[-1] if entries else None
                if last and last["frames"][1] == frame and last["with"] == target:
                    last["frames"][1] = frame + 1
                else:
                    entries.append({"path": clip["path"], "frames": [frame, frame + 1], "with": target})
    return entries


def _spec_copy(spec_path, clips, steps, made, out):
    """差し替えを足した spec →（書く場所, 中身）。書く前に spec として読めることを確かめる。"""
    from ..dance import SCHEMA_V02, SCHEMA_VERSION
    from ..dance import spec as dancespec

    raw = read_json(spec_path)
    if raw.get("schema_version") not in (SCHEMA_V02, SCHEMA_VERSION):
        raise PipelineError(f"dance の spec が {raw.get('schema_version')} なので、コマの差し替えを書けません（{SCHEMA_VERSION} が必要）")
    raw["schema_version"] = SCHEMA_VERSION            # 0.2 は 0.3 の既定値で読んで同じ絵になる
    entries = raw["performer"].setdefault("replace_frames", [])
    for clip in clips.values():
        entries += spec_entries(clip, [s for s in steps if s["clip"] == clip["id"]], made, out, spec_path.parent)
    dancespec.parse_spec(raw, spec_path.parent)
    return beside(spec_path), raw


def _programs(report):
    """検品し直すコマンドに足す引数と、使う人への断り。前の検品が使った外部プログラムの設定から決める。

    切り抜き（--segmenter）は、前景 "program" の設定では無いと検品が始まらないので足す。外へ送る許可（--allow-send）は毎回使う人が決めるので足さない。
    """
    used = {item["role"]: item for item in report.get("run", {}).get("inputs", []) if item.get("role") in ("segmenter", "vlm_adapter", "vlm_response")}
    extra, notes = "", []
    if "segmenter" in used:
        path, digest = Path(used["segmenter"]["path"]), used["segmenter"]["sha256"]
        extra = f' --segmenter "{path}"'
        if not path.is_file():
            notes.append(f"切り抜きの設定 {path.name} が、検品した時の場所にありません。--segmenter を今の場所に直す")
        else:
            if sha256(path) != digest:
                notes.append(f"切り抜きの設定 {path.name} が、検品した時から変わっています。中身を確かめてから実行する")
            try:
                setting = read_json(path)
            except (PipelineError, ValueError):
                setting = None
            if not isinstance(setting, dict) or setting.get("sends_data") is not False:
                notes.append(f"切り抜きの設定 {path.name} は、直した動画のコマを外へ送ります。送ってよいときだけ --allow-send を足す（前の許可は引き継がない）")
    if "vlm_adapter" in used or "vlm_response" in used:
        notes.append("前の検品は VLM も使いました。このコマンドは VLM を呼ばないので、VLM だけが見つけた出来事は、直っていなくても比較で消えて見える。"
                     "同じ条件で比べるなら --vlm か --vlm-packet を足す")
    return extra, notes


def _recheck(report, folder, out, spec_copy, outputs, clips):
    """検品し直す設定を、元の設定の隣に書く。コマの数が変わったものは、演出の時刻もずれるので書かない。"""
    config = Path(report["config"])
    if not config.is_file() or sha256(config) != report["config_sha256"]:
        return {"next": "検品の設定が変わっているので、直した動画の設定を作り直して mv inspect check を実行する"}
    if any(o["dropped"] or o["kept"] != [0, clips[n]["frames_total"]] for n, o in outputs.items()):
        return {"next": "コマの数が変わったので、直した動画で mv inspect init からやり直す"}
    raw = read_json(config)
    if spec_copy:
        raw["dance_spec"] = _relative(spec_copy[0], config.parent)
    else:
        for item in raw["clips"]:
            source = (config.parent / item["path"]).resolve()
            name = item.get("id") or next((n for n, c in clips.items() if c["file"].resolve() == source), None)
            if name in outputs:
                item.update(id=name, path=_relative(out / outputs[name]["path"], config.parent))
    written = write_new(beside(config), raw)
    extra, notes = _programs(report)
    command = f'mv inspect check "{written["path"]}" --out "{out / "check"}" --previous-report "{folder / "inspect_report.json"}"{extra}'
    return {"config": written, "next": command, **({"next_notes": notes} if notes else {})}


def windows(segments, done, fps, duration):
    """直したコマが出る、出力の秒の区間（前後 0.5 秒つき。重なりはまとめる）。"""
    spans = sorted([max(0.0, a - 0.5), min(duration, b + 0.5)] for s in segments if s["id"] in done for use in s.get("uses", []) for a, b in use["shot_t"])
    out = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a * fps) / fps, round(b * fps) / fps] for a, b in out]


def _render(spec_path, segments, steps, out, say):
    """直したコマの出る所だけを dance で描く（全体は使う人が描く）。"""
    from ..dance import runs
    from ..dance import spec as dancespec

    data = dancespec.load_spec(spec_path).data
    done = []
    for number, (a, b) in enumerate(windows(segments, {s["segment"] for s in steps}, data["output"]["fps"], data["duration_s"]), start=1):
        say(f"[inspect] 直した所を描きます: {a:.2f}〜{b:.2f} 秒")
        result = runs.render_run(spec_path, a, b - a, out / "render" / f"{number:02d}", quiet=True)
        done.append({"t": [a, b], **{k: result[k] for k in ("run_dir", "status", "technical_pass") if k in result}})
    return done


# ---- 全体 ---------------------------------------------------------------------------------

def _make(clip, info, steps, segments, files, adapter, staging, report, allow_send, say):
    """クリップの、作ったコマ {番号: 画}。"""
    images = {}
    sides = [n for s in steps if s["method"] in IN_PLACE for pair in s["sides"].values() for n in pair if n is not None]
    grabbed = video.grab(clip["file"], sides, info, total=clip["frames_total"]) if sides else {}
    for step in steps:
        segment = segments[step["segment"]]
        if step["method"] in IN_PLACE:
            for a, b in step["frames"]:
                images.update(repair_frames.fill(step["method"], (a, b), step["sides"][f"{a}-{b}"], grabbed))
        elif step["method"] in ("file", "program"):
            if step["method"] == "file":
                source = Path(files[step["segment"]]).resolve()
                step["source"] = str(source)
                got = repair_frames.read_given(source, clip, tuple(step["frames"][0]), segment)
            else:
                say(f"[inspect] {step['segment']}: 補修のプログラムを呼びます: {adapter['tool']} {adapter['version']}（外部へ送る: {adapter['sends_data']}）")
                got = repair_frames.run_program(adapter, staging / "program" / step["segment"], segment, clip, report, info, allow_send)
            pixels = hashlib.sha256()
            for frame in sorted(got):
                pixels.update(got[frame].tobytes())
            step["pixels_sha256"] = pixels.hexdigest()
            images.update(got)
    return images


def _check_overlaps(steps):
    seen = {}
    for step in steps:
        for a, b in step["frames"]:
            for frame in range(a, b):
                other = seen.setdefault((step["clip"], frame), step["segment"])
                if other != step["segment"]:
                    raise PipelineError(f"{other} と {step['segment']} が同じコマ {frame} を直します。--only で分けて実行してください")


def _prepare_steps(plan, report, clips, sets, files, only, adapter, spec_path):
    known = {segment["id"] for segment in plan["segments"]}
    unknown = sorted({*sets, *files, *(only or ())} - known)
    if unknown:
        raise PipelineError(f"計画に無い区間です: {', '.join(unknown)}（ある区間: {', '.join(sorted(known)) or 'なし'}）")
    segments = {s["id"]: s for s in plan["segments"] if not only or s["id"] in only}
    steps = [choose(s, sets.get(i), files.get(i), adapter) for i, s in segments.items()]
    for step in steps:
        clip = clips[step["clip"]]
        if spec_path and step["method"] in ("decimate", "trim"):
            step.update(method="none", why=f"dance の素材の {step['method']} は、spec の clips[]（speed・start・end・source_start）を手で直す")
        if step["method"] == "decimate":
            set_drop(step, report, clip, step["segment"] in sets)
        if step["method"] in IN_PLACE:
            bad = {f for s in steps if s["clip"] == step["clip"] for a, b in s["frames"] for f in range(a, b)} | unclean(report, step["clip"])
            set_sides(step, bad, clip, step["segment"] in sets)
        elif step["method"] == "program":           # 外部のプログラムに渡す始点・終点の絵が、ほかの出来事の中なら知らせる
            anchors = [anchor["frame"] for anchor in segments[step["segment"]]["anchors"].values() if anchor]
            if dirty := sorted(unclean(report, step["clip"]) & set(anchors)):
                step["unclean_anchors"] = dirty
    return segments, steps


def _apply_repairs(summary, active, clips, segments, files, adapter, spec_path, report, allow_send, out, crf, say):
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=out.parent, prefix=".inspect-repair-"))
    try:
        made, outputs = {}, {}
        for name in summary["changed"]:
            clip, mine = clips[name], [s for s in active if s["clip"] == name]
            info = video.describe(clip["file"])
            if not spec_path:
                media.constant_frame_rate(clip["file"])
                repair_frames.require_writable(clip["file"], info)
            images = _make(clip, info, mine, segments, files, adapter, staging, report, allow_send, say)
            for frame, image in images.items():
                made[(name, frame)] = repair_frames.png(staging / "frames" / name / f"{frame:06d}.png", image).relative_to(staging).as_posix()
            if not spec_path:
                drop = set().union(*(s["drop"] for s in mine if s["method"] == "decimate"))
                keeps = [s["keep"] for s in mine if s["method"] == "trim"]
                keep = max([k[0] for k in keeps], default=0), min([k[1] for k in keeps], default=clip["frames_total"])
                if drop and keeps:
                    raise PipelineError(f"クリップ {name}: decimate と trim は 1 回ずつ分けてください（間引いた後に検品し直す）")
                say(f"[inspect] {name}: 直した動画を書きます")
                outputs[name] = repair_frames.write_clip(staging / f"{name}.mp4", clip, info, images, keep, drop, crf)
        for name in summary["changed"]:             # 読んでいる間に元が変わっていないか
            if sha256(clips[name]["file"]) != clips[name]["sha256"]:
                raise PipelineError(f"直している間に元の動画が変わりました: {clips[name]['file'].name}")
        spec_copy = _spec_copy(spec_path, clips, active, made, out) if spec_path else None
        summary.update(status="applied", out=str(out), clips=outputs,
                       sources={n: {"path": str(clips[n]["file"]), "sha256": clips[n]["sha256"]} for n in summary["changed"]})
        atomic_json(staging / "repair.json", summary)
        if out.exists():
            out.rmdir()
        os.replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return outputs, spec_copy


def run(plan_path, out=None, *, sets=None, files=None, only=None, program=None, allow_send=False, apply=False, render=False, crf=CRF, progress=None):
    say = progress or (lambda message: None)
    if not 0 <= crf <= 51:
        raise PipelineError(f"--crf は 0〜51 にしてください: {crf}")
    plan, report, folder, clips = load(plan_path)
    sets, files = _pairs(sets, "--set"), _pairs(files, "--with")
    adapter = external.load(program, "補修のプログラム", WHERE, 3600) if program else None
    spec_path = next((Path(c["spec"]) for c in clips.values() if c.get("spec")), None)
    if spec_path:
        spec_path = (Path(report["config"]).parent / spec_path).resolve()          # 絶対パスならそのまま
    if render and not spec_path:
        raise PipelineError("--render は dance の spec の検品だけで使えます")
    segments, steps = _prepare_steps(plan, report, clips, sets, files, only, adapter, spec_path)
    active = [s for s in steps if s["method"] != "none"]
    if any(s["method"] == "program" for s in active):
        repair_frames.references(report)            # 検品した時と違う設定画を渡さない（見るだけの時にも止める）
    _check_overlaps(active)
    summary = {"schema_version": REPAIR_SCHEMA, "status": "preview", "plan": str(folder / "fix_plan.json"), "steps": steps,
               "changed": sorted({s["clip"] for s in active}), "not_done": [s["segment"] for s in steps if s["method"] == "none"],
               "note": "直ったかは判定しない。書いた後の設定でもう一度検品し、目でも見る"}
    if adapter:
        summary["program"] = external.record(adapter)
    for step in active:
        if rest := untouched(step, report):
            step["events_left"] = rest
    if not apply:
        summary["next"] = "内容でよければ、同じ引数に --apply を足す" if active else "自動で選べる手当てがありません（--set・--with・--program で選ぶ）"
        return summary
    if not active:
        raise PipelineError("実行する手当てがありません。--set・--with・--program で選んでください")
    if any(s["method"] == "program" for s in active):
        external.require_send(adapter, allow_send, "補修のプログラム", "元のコマと設定画")
    out = Path(out).resolve() if out else folder.resolve().parent / "inspect_repair"
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise PipelineError(f"--out は、無いか空のフォルダーにしてください（上書きしません）: {out}")
    if spec_path and any(s["method"] != "hold" for s in active) and not out.is_relative_to(spec_path.parent):
        raise PipelineError(f"dance の spec から使う画像は、spec のフォルダーの中に置く必要があります。--out を {spec_path.parent} の中にしてください")
    outputs, spec_copy = _apply_repairs(summary, active, clips, segments, files, adapter, spec_path, report, allow_send, out, crf, say)
    if spec_copy:
        summary["spec"] = write_new(*spec_copy)
    summary.update(_recheck(report, folder, out, spec_copy, outputs, clips))
    if render and spec_copy:
        summary["renders"] = _render(spec_copy[0], segments.values(), active, out, say)
    atomic_json(out / "repair.json", summary)
    return summary


def brief(summary):
    """数行の要約。"""
    lines = []
    for step in summary["steps"]:
        frames = "・".join(f"{a}〜{b - 1}" for a, b in step["frames"])
        lines.append(f"{step['segment']} {step['clip']}: {step['method']}" + (f" コマ {frames}" if frames else "") + f"（{step['why']}）"
                     + (f" 残る出来事: {'・'.join(step['events_left'])}" if step.get("events_left") else "")
                     + (f" 注意: {step['one_side']}" if step.get("one_side") else "")
                     + (f" 注意: 始点か終点のコマ {'・'.join(map(str, step['unclean_anchors']))} がほかの出来事の中" if step.get("unclean_anchors") else ""))
    failed = [r["run_dir"] for r in summary.get("renders", ()) if not r.get("technical_pass")]
    if failed:
        lines.append(f"描画の構造検査に通らなかった所: {'・'.join(map(str, failed))}")
    head = "計画だけ（何も書いていません）" if summary["status"] == "preview" else f"書きました: {summary['out']}"
    return "\n".join([head, *lines, f"次: {summary['next']}"])
