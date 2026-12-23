"""記録の並びを、対象に結び付ける（docs/workflow.md「何と何を結び付けて確かめるか」）。

記録どうしがつながっていても、対象とつながっているとは限らない。ここでは、対象・各記録の設定・入力素材・音・歌詞の
どれとどれを sha256 で比べたかを決める。比べられないものは一致と言わず、照合していない入力（unbound）として返す。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import format_id
from .io import PipelineError, read_json, sha256
from .validate import require

SOUND_TOLERANCE_S = 1e-3
DRAFT_FILES = ("cuts.json", "lyrics.json", "audio.wav")


class Unbound(PipelineError):
    """比べる材料が無い。食い違いではないので、未確認（pending）として残す。"""


@dataclass(frozen=True)
class Link:
    """1 つの記録と対象の関係。role は target（対象の設定で作った）・made（前の記録が書いた設定で作った）・
    other（別の設定）・none（設定を持たない記録）。"""
    role: str
    source: Path | None = None
    reason: str | None = None


def missing(key, check, needs) -> dict[str, str]:
    return {"key": key, "check": check, "needs": needs}


def _draft_folder(step) -> Path:
    """下書きの記録にある材料のフォルダー（cuts.json の隣に lyrics.json と audio.wav がある所）。"""
    found = [Path(name).parent for name in step.inputs if Path(name).name == DRAFT_FILES[0]
             and all(str(Path(name).with_name(other)) in step.inputs for other in DRAFT_FILES)]
    require(len(found) == 1, f"下書きの記録から、材料のフォルダーを決められません（{step.record}）")
    return found[0]


def setting(step) -> str | None:
    """その記録を作った設定の指紋。絵コンテは digest、下書きはカット表の sha256。"""
    if step.kind == "timeline":
        return step.data["timeline"]["sha256"]
    if step.kind in ("dance-passes", "dance-finish"):
        return step.data["spec"]["sha256"]
    if step.kind == "model3d-run":
        return step.data["recipe"]["sha256"]
    if step.kind == "terpsichore-run":
        return step.inputs.get("job")
    if step.kind == "story-compile":
        return step.data["board"]
    if step.kind == "fx-draft":
        return step.inputs[str(_draft_folder(step) / DRAFT_FILES[0])]
    return None


def setting_file(path) -> Path:
    """対象や --source に渡された場所から、設定のファイル。フォルダーなら絵コンテか下書きの材料。"""
    path = Path(path)
    if not path.is_dir():
        require(path.is_file(), f"設定のファイルが見つかりません（{path}）")
        return path
    found = [path / name for name in ("board.json", DRAFT_FILES[0]) if (path / name).is_file()]
    require(len(found) == 1, f"フォルダーの中に board.json か cuts.json がありません。設定のファイルを直接指定してください（{path}）")
    return found[0]


def identity(path) -> str:
    """設定の指紋。setting と同じ決め方。"""
    file = setting_file(path)
    if file.suffix.lower() == ".json":
        data = read_json(file)
        if isinstance(data, dict) and format_id.format_name(data) == "story-board/0.1":
            return str(data.get("digest"))
    return sha256(file)


def resolve(target, rows, base, steps, uses) -> list[Link]:
    """それぞれの記録の設定を探す。見つからなければ対象とみなし、この後の照合で食い違いとして止める。"""
    wanted, links = identity(target), []
    for index, (row, step) in enumerate(zip(rows, steps, strict=True)):
        digest = setting(step)
        made = next((path for i in sorted(uses[index]) for path, value in steps[i].outputs.values() if value == digest), None)
        if digest is None:
            links.append(Link("none"))
        elif digest == wanted:
            links.append(Link("target", setting_file(target)))
        elif made is not None:
            links.append(Link("made", made))
        elif row.get("source"):
            links.append(Link("other", setting_file((base / row["source"]).resolve()), row.get("reason")))
        else:
            links.append(Link("target", setting_file(target)))
    return links


def uses_lut(*looks) -> bool:
    return any(item["op"] == "lut" for look in looks for item in (look or {}).get("color") or [])


def referenced(recorded, engine, package, current) -> list[dict[str, str]]:
    """設定が参照する LUT などの中身が、描いたときと同じか。正規化した設定の指紋（参照先の sha256 を含む）で比べる。
    指紋の作り方は道具の版で変わりうる。違っていて版も違うとき、記録に指紋が無いときは、照合していない入力として返す。"""
    from .fx import runs as fxruns
    digest = recorded.get("normalized_sha256")
    if digest == fxruns.spec_record(current)["normalized_sha256"]:
        return []
    same_tool = isinstance(engine, dict) and engine.get("fingerprint") == package.fingerprint()
    require(digest is None or not same_tool, "描いたときから、設定が参照する LUT などのファイルが変わっています。今のファイルで描き直してください")
    return [missing("input:settings", "設定が参照する LUT などの中身", "同じ版の道具で描いた記録")]


def mixed(recorded, timeline) -> list[dict[str, str]]:
    """timeline の mix の素材が、描いたときと同じか。"""
    from .fx import mixdown
    rows = (recorded or {}).get("tracks")
    if not rows or not recorded.get("sha256"):
        return [missing("input:mix", "timeline の mix の素材と、描いた音", "mix の記録が残る描画")]
    require({row["id"]: row["sha256"] for row in rows} == mixdown.digests(timeline.data["mix"], timeline.resolve),
            "描いたときから mix の音源が変わっています。今の音源で描き直してください")
    return []


def measured(recorded, timeline) -> list[dict[str, str]]:
    """timeline の features（音の特徴量）のファイルが、描いたときと同じか。"""
    digest = (recorded or {}).get("sha256")
    if not digest:
        return [missing("input:features", "timeline の features（音の特徴量）の中身", "features の記録が残る描画")]
    require(digest == timeline.features.record["sha256"], "描いたときから features（音の特徴量）のファイルが変わっています。今のファイルで描き直してください")
    return []


def report_unbound(rows, media, found) -> None:
    """照合していない入力があるときだけ、素材の行と「見ていない検査」に名前を出す。"""
    if found:
        media.setdefault("unbound", []).extend(found)
        rows["assets"]["summary"] += "。照合していない入力: " + "、".join(item["check"] for item in found)
        rows["assets"]["unbound_inputs"] = rows["assets"].get("unbound_inputs", []) + found


# ---- 設定と素材 -----------------------------------------------------------------------------------

def _timeline(step, source, record_base):
    """timeline の記録が、今の timeline・素材・hooks・mix の音源と同じか。区間だけの描画でもよい。"""
    from . import fx
    from .fx import sequence_render, sequence_spec
    timeline = sequence_spec.load_timeline(source)
    require(step.data["timeline"]["sha256"] == timeline.sha256, f"描画の記録は、別の timeline のものです（{step.record}）")
    require(step.data["shots"] == sequence_render._shot_records(timeline), f"描いたときからショットの素材が変わっています（{step.record}）")
    found = measured(step.data.get("features"), timeline) if timeline.features is not None else []
    found += referenced(step.data["timeline"], step.data.get("engine"), fx, timeline)
    hooks = step.data.get("hooks")
    if hooks:
        path = Path(hooks["path"])
        path = path if path.is_absolute() else record_base / path
        require(path.is_file() and sha256(path) == hooks["sha256"], f"描いたときから hooks が変わっています（{path}）")
    interval = step.data["interval"]
    require(read_json(step.record.parent / "timeline.json") == sequence_render.timeline_record(
        timeline, step.size, interval["start"], interval["duration"], interval["frames"]),
        f"記録の timeline.json が、今の設定から作る内容と違います（{step.record.parent}）")
    return found + (mixed(step.data.get("mix"), timeline) if timeline.data.get("mix") else [])


def _dance(step, source, record_base):
    """設定・素材と、一覧にあるコマの画像。画像は一覧の sha256 と今のファイルを比べる。"""
    from . import dance
    from .dance import finish_frames, passes_scene, passes_spec
    require(step.data["spec"]["sha256"] == sha256(source), f"描画の記録は、別の設定のものです（{step.record}）")
    for role, item in step.data["assets"].items():
        path = (source.parent / item["path"]).resolve()
        require(path.is_file() and sha256(path) == item["sha256"], f"描いたときから素材 {role} が変わっています（{path}）")
    passes = step.kind == "dance-passes"
    spec = (passes_spec if passes else finish_frames).load_spec(source)
    found = referenced(step.data["spec"], step.data.get("engine"), dance, spec)
    if passes:
        passes_scene.load_passes(spec.resolve(spec.data["passes"]))
        for wipe in spec.data["wipes"] or []:
            passes_scene.load_passes(spec.resolve(wipe["passes"]), continuous=False)
    else:
        finish_frames.load_frames(spec.resolve(spec.data["frames"]))
    return found


def _overlay(step, record_base, upstream):
    from .workflow_fx import _overlay_inputs
    base = next((path for other in upstream for path, digest in other.outputs.values()
                 if digest == step.data["overlay"]["base"]["sha256"]), None)
    require(base is not None, "合成の土台が、前の工程の出力ではありません")
    _overlay_inputs(step.data, record_base, base, step.size)


def _join(step, record_base):
    audio = step.data.get("audio")
    for item in [*step.data["segments"], *([audio] if audio else [])]:
        path = (record_base / item["path"]).resolve()
        require(path.is_file() and sha256(path) == item["sha256"], f"つないだときから入力が変わっています（{path}）")


def _model3d_context(step, source, recipe):
    """preset と対応表（semantic_map）。入力と同じく、対象の工程表が今指すファイルを見る。"""
    found = []
    for name, title in (("preset", "preset"), ("semantic_map", "対応表")):
        recorded, named = step.data.get(name), recipe.get(name)
        path = (source.parent / named).resolve() if named else None
        if not recorded and path is None or recorded and path is not None and path.is_file() and sha256(path) == recorded["sha256"]:
            continue
        # 実行のときに --preset で差し替えたものは、工程表からたどれない
        written = (Path(step.data["recipe"]["path"]).parent / named).resolve() if named else None
        if not recorded or written is None or Path(recorded["path"]).resolve() != written:
            found.append(missing(f"input:{name}", f"実行に使った{title}", "工程表と実行の記録の両方にある、同じファイル"))
            continue
        require(False, f"実行したときから{title}が変わっています（{path}）")
    return found


def _model3d(step, source, record_base):
    """入力は、記録にある場所ではなく、対象の工程表が今指すファイルを見る（工程表は別のフォルダーへ写しても指紋が同じ）。"""
    require(step.data["recipe"]["sha256"] == sha256(source), f"実行の記録は、別の工程表のものです（{step.record}）")
    recipe = read_json(source)
    listed, found = recipe.get("inputs") or {}, _model3d_context(step, source, recipe)
    for name in sorted({*listed, *step.data["inputs"]}):
        if name not in listed or name not in step.data["inputs"]:
            found.append(missing(f"input:{name}", f"工程表の入力 {name}", "工程表と実行の記録の両方にある入力"))
            continue
        path = (source.parent / listed[name]["path"]).resolve()
        require(path.is_file() and sha256(path) == step.data["inputs"][name]["sha256"], f"実行したときから入力 {name} が変わっています（{path}）")
    return found


def _draft(step, source, record_base):
    """材料は、記録の場所ではなく、対象のフォルダーの中の同じ名前を見る。書体など外のものだけ、記録の場所を見る。"""
    recorded, folder = _draft_folder(step), source.parent
    for name, digest in step.inputs.items():
        path = Path(name)
        path = folder / path.relative_to(recorded) if path.is_relative_to(recorded) else path
        require(path.is_file() and sha256(path) == digest, f"下書きの記録は、今の材料のものではありません（{path}）")
    return []


def _terpsichore(step, source, record_base):
    """job に書いた入力を、今のファイルと記録で比べる。"""
    require(step.inputs.get("job") == sha256(source), f"実行の記録は、別の job のものです（{step.record}）")
    job = read_json(source)
    listed, found = job.get("inputs") or {}, []
    for name in sorted({*listed, *step.inputs} - {"job"}):
        path = (source.parent / listed[name]).resolve() if isinstance(listed.get(name), str) else None
        if name not in step.inputs or path is None:
            found.append(missing(f"input:{name}", f"job の入力 {name}", "job と実行の記録の両方にある入力"))
            continue
        require(path.is_file() and sha256(path) == step.inputs[name], f"実行したときから入力 {name} が変わっています（{path}）")
    if job.get("source_sha256"):
        found.append(missing("input:source_sha256", "job に sha256 だけが書かれた元の映像", "映像のファイル"))
    return found


def _board(step, source, record_base):
    """絵コンテ・その検査・書き出し・音源の指紋が同じ版か。"""
    from .story.common import intact
    board = read_json(source)
    require(format_id.format_name(board) == "story-board/0.1" and intact(board), f"絵コンテの形式か指紋が違います（{source}）")
    require(step.data["board"] == board["digest"], f"書き出しは、別の版の絵コンテのものです（{step.record}）")
    music, copied = board["music"]["audio_sha256"], step.outputs.get("material/audio.wav")
    require(step.data["audio_sha256"] == music and copied is not None and copied[1] == music,
            f"書き出しに入れた音源が、絵コンテが解析した音源と違います（{step.record}）")
    report = read_json(source.parent / "check.json")
    require(report.get("board") == board["digest"], "絵コンテの検査（check.json）が別の版のものです。mv story check をやり直してください。")
    require(not report["errors"], f"絵コンテの検査に error が {report['errors']} 件あります")
    return [missing("input:ledger", "台帳の原画（書き出しに写した絵と同じか）", "台帳の場所は絵コンテに無いので、人が確かめる")]


def board_notes(source) -> list[str]:
    report = read_json(source.parent / "check.json")
    waiting = sum(count for state, count in report["statuses"].items() if state != "accepted")
    return ([f"絵コンテの未確認 {report['unknown']} 件"] if report["unknown"] else []) + ([f"採用を決めていないカット {waiting} 件"] if waiting else [])


CHECKS = {"timeline": _timeline, "dance-passes": _dance, "dance-finish": _dance, "model3d-run": _model3d, "fx-draft": _draft,
          "terpsichore-run": _terpsichore, "story-compile": _board}


def materials(spec, chain, steps, links, uses, record_base) -> dict[str, Any]:
    """今の設定と素材が、それぞれの記録と同じか。対象に結び付く記録が 1 つも無ければ止める。"""
    notes: list[str] = []
    unbound: list[dict[str, str]] = []
    others: list[dict[str, str]] = []
    for index, (step, link) in enumerate(zip(steps, links, strict=True)):
        if step.kind == "overlay":
            _overlay(step, record_base, [steps[i] for i in sorted(uses[index])])
        elif step.kind == "deliver-join":
            _join(step, record_base)
        else:
            if link.role == "other":
                require(step.kind not in spec.own or bool(link.reason),
                        f"対象とは別の設定で作った記録です。混ぜる理由を --source 設定=理由 で書いてください（{step.record}、設定は {link.source}）")
                others.append({"record": str(step.record), "source": str(link.source), "reason": link.reason or "対象とは別の種類の設定"})
            unbound += CHECKS[step.kind](step, link.source, record_base)
            if step.kind == "story-compile":
                notes += board_notes(link.source)
    require(any(link.role == "target" and step.kind in spec.needs for step, link in zip(steps, links, strict=True)),
            f"対象に結び付く記録が 1 つもありません。{spec.target}から作った記録（{' か '.join(spec.needs)}）を渡してください")
    for item in chain.get("kept", []):
        name = Path(item["path"]).name
        unbound.append(missing(f"kept:{name}", f"使い回した動画 {name} の中身（理由: {item['reason']}）", "その動画を描いた記録"))
    return {"notes": notes, "other_settings": others, "unbound": unbound}


# ---- 音 -------------------------------------------------------------------------------------------

def timeline_of(purpose, target, steps, links):
    """対象の fx timeline。絵コンテなら、対象から書き出した timeline。無い用途は None。"""
    from .fx import sequence_spec
    if purpose == "fx-segments":
        return sequence_spec.load_timeline(target)
    if purpose == "story":
        made = next((step.outputs["timeline.json"][0] for step, link in zip(steps, links, strict=True)
                     if step.kind == "story-compile" and link.role == "target"), None)
        require(made is not None, "対象の絵コンテから書き出した記録がないので、必要な長さを決められません")
        return sequence_spec.load_timeline(made)
    return None


def _config_sound(step, source):
    """dance の設定と下書きの材料にある音。(sha256, 秒) か None。"""
    if step.kind == "fx-draft":
        return step.inputs[str(_draft_folder(step) / DRAFT_FILES[2])], 0.0
    item = step.data.get("assets", {}).get("audio") if step.kind in ("dance-passes", "dance-finish") else None
    if item is None:
        return None
    return item["sha256"], float(read_json(source)["audio"].get("offset_s", 0.0)) + step.start


def expected_sound(timeline, wanted, basis, steps, links):
    """対象が指定する音。{"sha256": 使ってよい指紋, "start": 秒} か None。"""
    if timeline is not None:
        if timeline.data["audio"]:
            path = timeline.resolve(timeline.data["audio"]["path"])
            require(path.is_file(), f"対象が指定する音源が見つかりません（{path}）")
            return {"sha256": {sha256(path)}, "start": timeline.data["audio"]["offset_s"] + wanted["start"]}
        if timeline.data.get("mix"):       # 描画が作った mix.wav。素材の照合は materials で済ませてある
            mixed = {step.data["mix"]["sha256"] for step, link in zip(steps, links, strict=True)
                     if step.kind == "timeline" and link.role != "other" and step.data.get("mix")}
            return {"sha256": mixed, "start": wanted["start"]}
        return None
    found = None if basis is None else _config_sound(steps[basis], links[basis].source)
    return None if found is None else {"sha256": {found[0]}, "start": found[1]}


def carried_sound(step, link):
    """最後の記録が動画に入れた音。(none・file・drawn・unknown, sha256, 秒)。"""
    if step.kind in ("deliver-join", "overlay"):
        audio = step.data.get("audio") if step.kind == "deliver-join" else step.data["overlay"].get("audio")
        return ("none", None, None) if not audio else ("file", audio["sha256"], audio.get("start_s", 0.0))
    if step.kind in ("dance-passes", "dance-finish", "fx-draft"):
        found = _config_sound(step, link.source)
        return ("none", None, None) if found is None else ("file", *found)
    if step.kind == "timeline":
        if step.data.get("mix"):
            return "file", step.data["mix"]["sha256"], step.start
        return "drawn" if read_json(link.source).get("audio") else "none", None, None
    return "unknown", None, None


def compare_sound(expected, step, link):
    """対象の音と最終動画の音を比べ、(要約, 照合していない入力) を返す。無音は Unbound、食い違いは PipelineError。"""
    state, digest, start = carried_sound(step, link)
    if expected is None:
        if state in ("none", "unknown"):
            return "対象に音の指定はありません", []
        return "対象に音の指定が無いので、最終動画の音が対象のものかは比べていません", [
            missing("audio", "最終動画の音と対象の対応", "対象の設定の audio")]
    if state == "none":
        raise Unbound("対象には音がありますが、最終動画は無音です。音を付けるか、意図した無音なら mv workflow omit PLAN audio --reason で理由を残してください")
    if state == "unknown" or state == "drawn" and link.role == "other":
        raise Unbound("最終動画の音の元が記録に無いので、対象の音と比べられません")
    if state == "drawn":
        return "音は対象の timeline から描画のときに入れたもの", [
            missing("audio", "描画のときに入れた音の中身", "音源の sha256 が残る記録（mv deliver join --audio）")]
    require(digest in expected["sha256"], "最終動画に付けた音が、対象の指定する音源と違います")
    require(math.isclose(start, expected["start"], abs_tol=SOUND_TOLERANCE_S),
            f"音の開始が、対象の指定と違います（動画は音源の {start:g} 秒から、対象は {expected['start']:g} 秒から）")
    return f"最終動画の音は、対象の指定する音源の {start:g} 秒からと一致", []


# ---- gate と歌詞 ----------------------------------------------------------------------------------

def gate_table(timeline, wanted, config, config_base, lyrics):
    """gate の timeline が、対象をこの区間で描いた記録と同じ内容か。返り値は (timeline, 照合していない入力)。"""
    from .workflow import _object
    from .workflow_fx import match_gate_timeline
    require(isinstance(config.get("timeline"), str), "gate の設定に timeline がありません")
    table = _object((config_base / config["timeline"]).resolve())
    require(lyrics or not table.get("lyrics"), "歌詞なしの計画ですが、gate の timeline に歌詞があります。計画か設定を直してください")
    if timeline is None:
        return table, [missing("gate-timeline", "gate の timeline と対象の対応", "fx timeline を対象にする用途")]
    from .fx import sequence_render
    match_gate_timeline(sequence_render.timeline_record(timeline, wanted["size"], wanted["start"], wanted["duration"], wanted["frames"]),
                        table, config, config_base)
    return table, []


def overlaid_lyrics(table, config, config_base, steps, spans, wanted, record_base):
    """gate の歌詞の時刻が、最終動画に重ねた連番そのものから測ったものか。比べる材料が無ければ Unbound。"""
    from .workflow_fx import _lyrics
    overlays = [index for index, step in enumerate(steps) if step.kind == "overlay"]
    if not overlays:
        raise Unbound("歌詞を重ねた記録（mv overlay）がありません。gate の時刻表だけでは、この動画に字が出ているかを確かめられません")
    if len(overlays) > 1:
        raise Unbound("重ねた記録が複数あるので、歌詞の時刻と 1 つに結び付けられません。全体に 1 回で重ねるか、人が確かめて理由を残してください")
    step = steps[overlays[0]]
    if wanted is None or spans[overlays[0]] != (wanted["start"], wanted["frames"]):
        raise Unbound("一部の区間にだけ重ねた歌詞は、時刻の照合に対応していません。全体に 1 回で重ねるか、人が確かめて理由を残してください")
    if (table.get("measured") or {}).get("tool") != "mv gate timeline":
        raise Unbound("gate の timeline が、重ねた連番から測ったものではありません。mv gate timeline --frames で測ってください")
    if not (config.get("confirmed") and config.get("measured_lines")):
        raise Unbound("gate の設定に、確認済みの時刻（confirmed）と歌の時刻（measured_lines）が要ります")
    _lyrics(table, step.data["overlay"]["layers"], record_base, config, config_base, overlay_fps=step.fps)


def draft_lyrics(step, link):
    """下書きに描いた行が、今の歌詞の全行か。"""
    lines = read_json(link.source.parent / DRAFT_FILES[1])["lines"]
    drawn = {row["id"]: row["drawn_frames"] for row in step.data.get("lyrics") or []}
    lost = [line["id"] for line in lines if not drawn.get(line["id"])]
    if not lines or lost:
        raise Unbound(f"描いていない歌詞の行があります（{lost}）" if lost else "材料に歌詞の行がありません")
    return f"今の歌詞の全 {len(lines)} 行を描いたことを確認。歌唱との同期は見ていません"
