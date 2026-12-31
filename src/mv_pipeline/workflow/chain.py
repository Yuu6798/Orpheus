"""歌詞付き MV の本制作（fx-timeline）以外の用途で、記録の並びから工程の完了を確かめる（docs/workflow.md「記録の並びで確かめる用途」）。

証跡は orpheus-workflow-chain/0.1（JSON Schema は workflow_chain.schema.json）。描画の記録を並べ、sha256 だけでつなぐ:
対象と今の素材 → 各記録の入力 → 各記録の出力 → 次の記録の入力 → 最終動画。区間の描画は、つないだ順にすき間なく並ぶかを見る。
用途ごとの違いは PURPOSES の表だけに、対象との結び付けは workflow_binding に置く。描画も採否もしない。
"""
from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..io import read_json, sha256, spec_error, spec_version
from ..validate import require
from . import binding as binding
from . import records as records

SCHEMA = "orpheus-workflow-chain/0.1"
SCHEMA_PATH = Path(__file__).with_name("workflow_chain.schema.json")
CHAIN_FILE = "workflow-chain.json"
UNPERFORMED_GATE = "書き出し前の検査（mv gate check）"


@dataclass(frozen=True)
class Purpose:
    title: str
    target: str                       # 対象に渡すもの
    needs: tuple[str, ...]            # どれか 1 つは要る記録
    accepts: tuple[str, ...]          # 加えて使える記録
    own: tuple[str, ...]              # 対象か、対象から書き出したものを設定にするはずの記録。別の設定なら理由が要る
    commands: tuple[str, ...]         # 作り方（{target} を置き換える）
    interval: bool = False            # 区間だけの完成を認めるか
    video: bool = True                # 最後が動画か
    notes: str = ""


_FINISH = ("overlay", "deliver-join")
PURPOSES = {
    "fx-segments": Purpose(
        "区間の描画・差し替えとつなぎ", "fx timeline の JSON", ("timeline",), _FINISH, ("timeline",),
        ("uv run mv fx timeline render {target} --start <SECONDS> --duration <SECONDS>",
         "uv run mv overlay --base <RUN>/timeline.mp4 --layers <LAYERS.json>",
         "uv run mv deliver join <SEGMENT.mp4> <SEGMENT.mp4> --audio <AUDIO> --out <MASTER.mp4>"), interval=True,
        notes="縦の抜き出し・長い朗読・部分の差し替え。区間は記録の interval に書く。使い回した前後の動画は kept に理由付きで書く"),
    "dance-frames": Purpose(
        "3D の書き出しコマの合成と仕上げ", "dance-passes / dance-finish の設定", ("dance-passes", "dance-finish"), ("model3d-run", *_FINISH),
        ("dance-passes", "dance-finish"),
        ("uv run mv dance passes {target}", "uv run mv dance finish {target}",
         "uv run mv deliver join <RUN>/dance.mp4 --audio <AUDIO> --out <MASTER.mp4>"),
        notes="コマの PNG は、一覧の sha256 と今のファイルを比べる"),
    "story": Purpose(
        "絵コンテから動画まで", "絵コンテのフォルダーか board.json", ("story-compile",), ("timeline", "fx-draft", *_FINISH),
        ("story-compile", "timeline", "fx-draft"),
        ("uv run mv story check {target}", "uv run mv story compile {target} --out <DIR>", "uv run mv fx timeline render <DIR>/timeline.json"),
        notes="絵コンテの検査（check.json）に error が無いことも見る。演出の良し悪しは見ない"),
    "model3d": Purpose(
        "3D の工程表の実行と仕上げ", "model3d の工程表（recipe.json）", ("model3d-run",), ("dance-passes", "dance-finish", *_FINISH), ("model3d-run",),
        ("uv run model3d run {target}",), video=False,
        notes="人の確認待ち（needs_review）は未完了のまま。形や動きの良し悪しは見ない"),
    "fx-draft": Purpose(
        "カット表と歌詞からの下書き", "下書きの材料のフォルダー", ("fx-draft",), ("deliver-join",), ("fx-draft",),
        ("uv run mv fx draft {target} <WORK> --review",),
        notes="歌詞は、描いた字と時刻の記録まで。歌唱との同期と見た目は人が確かめる"),
    "terpsichore": Purpose(
        "振付の処理", "terpsichore の job", ("terpsichore-run",), (), ("terpsichore-run",),
        ("terpsichore run {target}", "terpsichore verify <RUN>"), video=False,
        notes="本体とは別の環境で動く。入力と出力の照合だけをここで行い、動きの検算は terpsichore verify で行う"),
}
SPAN_KINDS = ("timeline", "overlay", "dance-passes", "dance-finish", "fx-draft")
_LENGTH = "描いたコマ数 {} が、必要な {} と違います。区間だけの制作なら interval を書いてください"


def guidance(purpose: str, target: str, lyrics: bool | None) -> list[dict[str, Any]]:
    """工程の行。必要な条件は用途の表から作り、計画のファイルに書いてある行は案内としてだけ使う。"""
    spec = PURPOSES[purpose]
    command = "; ".join(line.replace("{target}", target) for line in spec.commands)
    prepare = f"uv run mv workflow prepare {target} --purpose {purpose} --record <RECORD> --out <DIR>"
    rows: list[tuple[str, str, bool, str, str, str]] = [
        ("inputs", "対象と記録の並び", True, f"{spec.target}・各記録・歌詞の有無", prepare, CHAIN_FILE),
        ("assets", "素材の照合", True, "対象が参照する設定と素材", command, "今の素材と記録の sha256 が一致"),
        ("render", "描画と受け渡し", True, "成功した記録", command, "記録の出力が次の記録の入力になっている"),
        ("coverage", "区間と寸法", True, "描いた区間と、つないだ順", command, "すき間も重なりもない原寸の区間"),
        ("audio", "音の照合", spec.video, "対象が指定する音源と開始秒",
         "uv run mv deliver join <VIDEO> --audio <AUDIO> --audio-start <SECONDS> --out <MASTER>", "対象の音源と同じ sha256・開始秒の音"),
        ("beats", "拍の照合", False, "gate の設定の beats", "uv run mv gate check <GATE.json>", "拍の検査。渡さなければ未実施として残る"),
        ("lyrics", "歌詞時刻の照合", lyrics is not False, "確認済みの時刻と、表示の測定値", "uv run mv gate check <GATE.json>", "歌詞の時刻の検査"),
        ("verification", "最終動画の検証", True, "最終動画（と gate の設定）",
         "uv run mv workflow check <PLAN> --gate-config <GATE.json>", "復号し直したコマ数・寸法・音の有無"),
    ]
    return [dict(zip(("id", "title", "required", "inputs", "command", "outputs"), row, strict=True)) for row in rows]


@lru_cache(maxsize=1)
def schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_chain(path: Path) -> dict[str, Any]:
    import jsonschema
    data = read_json(path)
    spec_version(data, [SCHEMA], "工程の証跡", path=path)
    errors = sorted(jsonschema.Draft202012Validator(schema()).iter_errors(data), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise spec_error("工程の証跡", "workflow chain", errors, path=path)
    return data


def _wanted(purpose, timeline, chain, steps, links, uses):
    """この制作で必要な区間（秒・コマ・fps・寸法）と、元にした記録の番号。fx timeline のある用途は対象から、無い用途は対象から作った描画から。"""
    basis, found = None, {}
    if timeline is not None:
        from ..fx.timeline import frame_count
        output, length = timeline.data["output"], timeline.data["duration_s"]
        found = {"start": 0.0, "duration": length, "frames": frame_count(length, output["fps"]), "fps": output["fps"],
                 "size": [output["width"], output["height"]]}
    else:
        drawn = [index for index, step in enumerate(steps) if step.kind in SPAN_KINDS and step.kind != "overlay"]
        if not drawn:
            return None, None
        # 対象が工程表のときは、その出力から描いた最初の記録
        basis = next((index for index in drawn if links[index].role == "target" and steps[index].kind in PURPOSES[purpose].own),
                     next((index for index in drawn if uses[index]), None))
        require(basis is not None, "対象に結び付く描画の記録がないので、必要な区間を決められません")
        assert basis is not None
        step = steps[basis]
        found = {"start": step.start, "duration": step.frames / step.fps, "frames": step.frames, "fps": step.fps, "size": step.size}
    if "interval" in chain:
        require(PURPOSES[purpose].interval, f"{purpose} では interval を使えません。全尺の記録を渡してください")
        length = chain["interval"]["duration_s"]
        found.update(start=chain["interval"]["start_s"], duration=length, frames=round(length * found["fps"]))
    return found, basis


def _under(step, steps, near, spans, record_base, fps):
    """合成の土台を作った記録の番号。同じ中身の動画が別の区間にもあるときは、合成の記録に残る土台の場所で選ぶ。"""
    base = step.data["overlay"]["base"]
    made = [(index, path) for index in sorted(near) if index in spans
            for path, digest in steps[index].outputs.values() if digest == base.get("sha256")]
    require(bool(made), "合成の土台の区間が分かりません")
    if len({round(spans[index][0] * fps) for index, _ in made}) > 1:
        place = (record_base / base["path"]).resolve()
        made = [(index, path) for index, path in made if path.resolve() == place]
        require(bool(made), f"同じ中身の区間が複数あり、合成の土台がどの区間かを 1 つに決められません。区間の描画の出力に重ね直してください（{step.record}）")
    require(spans[made[0][0]][1] == step.frames, f"合成のコマ数 {step.frames} が、土台の {spans[made[0][0]][1]} と違います")
    return {index for index, _ in made}


def _joined(step, steps, spans, kept, wanted):
    """つないだ動画の順に、その位置から始まる区間の記録を当てる。返り値は (合計のコマ数, 当てた記録の番号)。
    同じ中身の区間はどちらを先に置いても同じ動画なので、位置ごとに記録か、使い回した理由（kept）があればよい。"""
    first, fps, placed = round(wanted["start"] * wanted["fps"]), wanted["fps"], set()
    cursor = first
    for part in step.data["segments"]:
        made = [index for index in spans if any(digest == part["sha256"] for _, digest in steps[index].outputs.values())]
        here = {index for index in made if round(spans[index][0] * fps) == cursor}
        if here or part["sha256"] not in kept:                        # 同じ中身の区間がほかの位置にだけあるなら、この位置は使い回し
            require(bool(made), f"つないだ動画 {part['path']} の描画の記録がありません。使い回した動画なら kept に理由を書いてください")
            begins = "・".join(str(item) for item in sorted({round(spans[index][0] * fps) for index in made}))
            require(bool(here), f"つないだ区間が続いていません（{part['path']} は {begins} コマ目から、必要なのは {cursor} コマ目から）")
            require(all(part["frames"] == spans[index][1] for index in here), f"つないだコマ数が描画の記録と違います（{part['path']}）")
            placed |= here
        cursor += part["frames"]
    return cursor - first, placed


def _spans(steps, uses, kept, wanted, record_base):
    """記録ごとの区間 (開始秒, コマ数)。合成とつなぎのコマは 0 から数え直すので、元の描画の区間を引き継ぐ。"""
    spans, placed, order = {}, set(), records.ordered(steps)
    for index in order:
        step = steps[index]
        if step.kind == "overlay":
            under = _under(step, steps, uses[index], spans, record_base, wanted["fps"])
            spans[index] = spans[min(under)]
            same = {i for i in uses[index] if any(digest == step.data["overlay"]["base"]["sha256"] for _, digest in steps[i].outputs.values())}
            placed |= under | (uses[index] - same)
        elif step.kind == "deliver-join":
            total, used = _joined(step, steps, spans, kept, wanted)
            require(total == wanted["frames"], _LENGTH.format(total, wanted["frames"]))
            spans[index] = (wanted["start"], total)
            placed |= used
        else:
            placed |= uses[index]
            if step.kind in SPAN_KINDS:
                spans[index] = (step.start, step.frames)
        if index in spans:
            require(step.kind == "deliver-join" or step.scale == 1.0 and step.size == wanted["size"],
                    f"縮小した試写か、寸法の違う描画が混ざっています（{step.record}）")
            require(math.isclose(step.fps, wanted["fps"], rel_tol=2e-3), f"fps が違う描画が混ざっています（{step.record}）")
    # 中身が同じだと sha256 の照合では使ったように見えるので、どの位置にも当てなかった記録をここで止める
    left = [str(steps[index].record) for index in order[:-1] if index in spans and index not in placed]
    require(not left, f"同じ中身の動画の記録のうち、この動画のどの位置にも使われていないものがあります（{left}）")
    return spans, order[-1]


def _cover(chain, chain_base, steps, uses, wanted, record_base):
    """描いた区間が、つないだ順にすき間なく並び、必要な区間と一致するか。返り値は (要約, 記録ごとの区間)。"""
    joins = [index for index, step in enumerate(steps) if step.kind == "deliver-join"]
    kept = {sha256(chain_base / item["path"]): item for item in chain.get("kept", [])}
    require(len(joins) <= 1, "つなぎ（deliver join）の記録は 1 つだけ渡してください")
    require(bool(joins) or not kept, "kept は、つなぎ（deliver join）の記録があるときだけ使えます")
    if wanted is None:
        made = {digest for step in steps for _, digest in step.outputs.values()}
        for part in steps[joins[0]].data["segments"] if joins else []:
            require(part["sha256"] in made or part["sha256"] in kept,
                    f"つないだ動画 {part['path']} の記録がありません。使い回した動画なら kept に理由を書いてください")
        return "区間を持つ描画の記録はありません（出力の照合だけ）", {}
    fps = wanted["fps"]
    spans, last = _spans(steps, uses, kept, wanted, record_base)
    last = last if last in spans else next(index for index in reversed(records.ordered(steps)) if index in spans)
    begin, total = round(spans[last][0] * fps), spans[last][1]
    require(begin == round(wanted["start"] * fps), f"描画の始まり（{begin} コマ目）が、必要な区間と違います")
    require(total == wanted["frames"], _LENGTH.format(total, wanted["frames"]))
    text = f"{total} コマ（{fps:g} fps、{wanted['size'][0]}×{wanted['size'][1]}）がすき間なく並ぶことを確認"
    return text + (f"。使い回した動画 {len(kept)} 本は理由の記録だけ" if kept else ""), spans


def _verify_video(final, last, wanted, sounding):
    """最終動画を復号し直し、コマ数・寸法・fps・色のタグを確かめる。"""
    from ..fx import probe
    frames = wanted["frames"] if wanted else last.frames
    size = wanted["size"] if wanted else last.size or (None, None)
    check = probe.check_video(final, width=size[0], height=size[1], fps=wanted["fps"] if wanted else last.fps, frames=frames,
                              audio=True if sounding else None, bt709=True)
    require(check["pass"], f"最終動画の検査に通りません（{check['failures']}）")
    return check


def _gate(config_path, final, out):
    from ..gate import checks
    config = read_json(config_path)
    video = (config_path.parent / config["video"]).resolve() if config.get("video") else None
    require(video is not None and video.is_file() and sha256(video) == sha256(final), "gate の設定の video に、最終動画を指定してください")
    if out is None:
        with tempfile.TemporaryDirectory(prefix="orpheus-workflow-chain-") as temporary:
            return checks.run(config_path, Path(temporary))[0]
    return checks.run(config_path, Path(out) / "gate_report")[0]


def _inspect_chain_inputs(target, plan, rows, chain_path, purpose, spec, _set):
    base = chain_path.parent
    chain = load_chain(chain_path)
    if plan.get("lyrics") is None:
        _set(rows, "inputs", "pending", "歌詞の有無を --lyrics / --no-lyrics で明示してください", [chain_path])
        return None
    record_base = (base / chain["record_base"]).resolve() if chain.get("record_base") else Path.cwd()
    steps = [records.read_step(base / row["record"], record_base) for row in chain["steps"]]
    allowed = {*spec.needs, *spec.accepts}
    for step in steps:
        require(step.kind in allowed, f"{purpose} では {step.kind} の記録を扱いません（使えるのは {', '.join(sorted(allowed))}）。"
                                      "別の用途を選ぶか、工程を分けてください")
    require(any(step.kind in spec.needs for step in steps), f"{purpose} には {' か '.join(spec.needs)} の記録が要ります")
    uses = records.links(steps)
    links = binding.resolve(target, chain["steps"], base, steps, uses)
    _set(rows, "inputs", "pass", f"対象と {len(steps)} 件の記録を確認: {', '.join(step.kind for step in steps)}", [target, chain_path])
    return chain, record_base, steps, uses, links


def _inspect_chain_render(steps, uses, spec, rows, media, _set):
    failed = [str(step.record) for step in steps if step.state not in ("succeeded", "review")]
    require(not failed, f"成功していない記録があります（{failed}）")
    for step in steps:
        records.verify_outputs(step)
    order = records.ordered(steps)
    last = order[-1]
    unused = [str(steps[index].record) for index in order[:-1] if not any(index in used for used in uses)]
    require(not unused, f"どの工程にも使われていない記録があります。別の版の記録が混ざっていないか確かめてください（{unused}）")
    waiting = [str(step.record) for step in steps if step.state == "review"]
    final = steps[last].video
    require(not spec.video or final is not None, "最後の記録に動画がありません")
    if final is not None:
        media["final_video"] = final[0]
    _set(rows, "render", "pending" if waiting else "pass", f"人の確認待ち（needs_review）の記録があります: {waiting}" if waiting
         else f"{len(steps)} 件の記録の出力と受け渡しを sha256 で照合", [step.record for step in steps])
    rows["render"]["notes"] = [f"{step.kind}: {note}" for step in steps for note in step.notes]
    return last


def _inspect_chain_gate(config_path, final, out, timeline, wanted, plan, steps, spans, record_base, drafts, rows, unbound, attempt, _set):
    """gate を最終動画で流し直す。時刻表が対象のものと分かった検査だけを、拍と歌詞の工程に移す。"""
    settings = read_json(config_path)
    table, found = binding.gate_table(timeline, wanted, settings, config_path.parent, plan["lyrics"])
    unbound.extend(found)
    report = _gate(config_path, final, out)
    lookup = {item["check"]: item for item in report["checks"]}
    if found:
        _set(rows, "beats", "pending", "gate の timeline が対象のものかを確かめられない用途なので、拍の検査を使っていません", [config_path])
    else:
        beat = lookup["拍"]
        _set(rows, "beats", beat["status"] if beat["status"] in ("pass", "fail") else "pending", beat["summary"], [config_path])
        rows["beats"]["gate_status"] = beat["status"]

    def times():               # 基準は fx-timeline と同じ。確認済みの全行と、連番から測り直した時刻を比べる
        binding.overlaid_lyrics(table, settings, config_path.parent, steps, spans, wanted, record_base)
        sung = lookup["歌詞の時刻"]
        _set(rows, "lyrics", "fail" if sung["status"] == "fail" else "pass",
             f"確認済みの全行を、重ねた連番の実表示時刻と照合。歌の時刻との比べは、{sung['summary']}", [config_path])
        rows["lyrics"]["gate_status"] = sung["status"]

    if plan["lyrics"] and not drafts:
        attempt("lyrics", times)
    return report


def _inspect_chain_assets(spec, chain, steps, links, uses, record_base, target, rows, media, unbound, _set):
    found = binding.materials(spec, chain, steps, links, uses, record_base)
    media["assets"] = {digest for step in steps for digest in step.inputs.values()}
    media["spec_sha256"] = sha256(target) if target.is_file() else None
    unbound.extend(found["unbound"])
    parts = ["照合した設定と素材は、それぞれの記録と一致", *found["notes"]]
    if found["other_settings"]:
        parts.append("対象とは別の設定で作った記録: "
                     + "、".join(f"{Path(item['source']).name}（{item['reason']}）" for item in found["other_settings"]))
    if found["unbound"]:
        parts.append("照合していない入力: " + "、".join(item["check"] for item in found["unbound"]))
    _set(rows, "assets", "pass", "。".join(parts), [target])
    rows["assets"].update(other_settings=found["other_settings"], unbound_inputs=found["unbound"])


def _inspect_chain_verified(final, config_path, steps, last, links, wanted, out, timeline, plan, spans,
                            record_base, drafts, rows, unbound, attempt, _set):
    parts, report = [], None
    if final is not None:
        sounding = binding.carried_sound(steps[last], links[last])[0] in ("file", "drawn")
        check = _verify_video(final, steps[last], wanted, sounding)
        parts.append(f"最終動画を復号し {check['frames']} コマを確認")
    else:
        parts.append("動画を持たない用途。出力の sha256 だけを確認")
    if config_path is not None:
        require(final is not None, "動画の無い用途では gate の設定を使えません")
        report = _inspect_chain_gate(config_path, final, out, timeline, wanted, plan, steps, spans, record_base, drafts, rows, unbound, attempt, _set)
        parts.append(f"gate を再実行: {report['overall']}")
    elif final is not None:
        unbound.append({"key": "gate", "check": UNPERFORMED_GATE, "needs": "--gate-config"})
    _set(rows, "verification", "fail" if report is not None and report["overall"] == "fail" else "pass", "。".join(parts),
         [path for path in (final, config_path) if path is not None])
    if report is not None:
        rows["verification"]["gate_status"] = report["overall"]
    return report


def inspect(target, plan, rows, chain_path, gate_config, out, media):
    """用途の表に従って記録の並びを確かめ、rows を埋める。gate を実行したらその報告を返す。"""
    from . import _attempt, _set
    purpose = plan["purpose"]
    spec = PURPOSES[purpose]
    if plan.get("lyrics") is False:
        _set(rows, "lyrics", "not_applicable", "歌詞なしを明示")
    if not target.exists():
        _set(rows, "inputs", "pending", f"対象が見つかりません。{spec.target}を指定してください（{target}）")
        return None
    if not chain_path.is_file():
        _set(rows, "inputs", "pending", f"記録の並びがありません。mv workflow prepare で作ってください（{chain_path}）")
        return None
    base = chain_path.parent
    unbound: list[dict[str, str]] = []
    media["unbound"] = unbound
    loaded = _attempt(rows, "inputs", lambda: _inspect_chain_inputs(target, plan, rows, chain_path, purpose, spec, _set))
    if loaded is None:
        return None
    chain, record_base, steps, uses, links = loaded

    def attempt(stage, action):
        """比べる材料が無いだけなら pending、食い違いなら fail。"""
        def run():
            try:
                action()
            except binding.Unbound as error:
                _set(rows, stage, "pending", str(error), [chain_path])
        _attempt(rows, stage, run)

    last = _attempt(rows, "render", lambda: _inspect_chain_render(steps, uses, spec, rows, media, _set))
    _attempt(rows, "assets", lambda: _inspect_chain_assets(spec, chain, steps, links, uses, record_base, target, rows, media, unbound, _set))
    if last is None:
        return None

    def covered():
        timeline = binding.timeline_of(purpose, target, steps, links)
        wanted, basis = _wanted(purpose, timeline, chain, steps, links, uses)
        text, spans = _cover(chain, base, steps, uses, wanted, record_base)
        _set(rows, "coverage", "pass", text, [step.record for step in steps])
        return timeline, wanted, basis, spans

    scope = _attempt(rows, "coverage", covered)
    if scope is None:
        return None
    timeline, wanted, basis, spans = scope
    final = media.get("final_video")

    def heard():
        if final is None:
            _set(rows, "audio", "not_applicable", "動画の無い用途")
            return
        rows["audio"]["required"] = True
        text, found = binding.compare_sound(binding.expected_sound(timeline, wanted, basis, steps, links), steps[last], links[last])
        unbound.extend(found)
        _set(rows, "audio", "pass", text, [steps[last].record])

    attempt("audio", heard)
    drafts = [index for index, step in enumerate(steps) if step.kind == "fx-draft"]
    if plan["lyrics"] and drafts:
        draft, link = steps[drafts[0]], links[drafts[0]]
        attempt("lyrics", lambda: _set(rows, "lyrics", "pass", binding.draft_lyrics(draft, link), [draft.record]))
    config = gate_config if gate_config is not None else chain.get("gate_config")
    config_path = None if config is None else Path(config).resolve() if gate_config is not None else (base / config).resolve()
    return _attempt(rows, "verification", lambda: _inspect_chain_verified(
        final, config_path, steps, last, links, wanted, out, timeline, plan, spans, record_base, drafts, rows, unbound, attempt, _set))


# ---- 準備 -----------------------------------------------------------------------------------------

def _reasoned(item):
    """--source の「設定」か「設定=理由」。"""
    if Path(item).exists():
        return Path(item), None
    path, _, reason = str(item).partition("=")
    return Path(path), reason.strip() or None


def prepare(target, purpose, out, found, *, sources=(), kept=(), interval=None, record_base=None, gate_config=None, lyrics=None,
            inspection=None):
    """渡された記録を並べ替え、証跡と計画を新しいフォルダーに書く。描画はせず、足りないものを返す。"""
    from ..io import atomic_json
    from . import check, create_plan
    from .prepare import _relative
    out, target = Path(out).resolve(), Path(target).resolve()
    require(purpose in PURPOSES, f"--purpose は {', '.join(PURPOSES)} から選んでください")
    require(bool(found), "--record に、描画などの記録を 1 つ以上渡してください")
    names = (out / "workflow.json", out / CHAIN_FILE)
    require(not any(path.exists() for path in names), f"保存先に別の計画があります。新しい --out を指定してください（{out}）")
    base = Path(record_base).resolve() if record_base else Path.cwd()
    steps = [records.read_step(path, base) for path in found]
    given = {binding.identity(path): (path.resolve(), reason) for path, reason in map(_reasoned, sources)}
    known = {binding.setting(step) for step in steps}
    stray = [str(path) for digest, (path, _) in given.items() if digest not in known]
    require(not stray, f"--source に渡した設定が、どの記録の設定とも一致しません（{stray}）")
    chain: dict[str, Any] = {"schema_version": SCHEMA, "record_base": _relative(base, out), "steps": []}
    for index in records.ordered(steps):
        step, row = steps[index], {"record": _relative(steps[index].record, out)}
        source, reason = given.get(binding.setting(step), (None, None))
        if source is not None:
            row.update(source=_relative(source, out), **({"reason": reason} if reason else {}))
        chain["steps"].append(row)
    if interval is not None:
        chain["interval"] = {"start_s": float(interval[0]), "duration_s": float(interval[1])}
    if kept:
        rows = [item.partition("=") for item in kept]
        require(all(reason.strip() for _, _, reason in rows), "--kept は 動画=使い回す理由 の形にしてください")
        chain["kept"] = [{"path": _relative(Path(path).resolve(), out), "reason": reason.strip()} for path, _, reason in rows]
    if gate_config is not None:
        chain["gate_config"] = _relative(Path(gate_config).resolve(), out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(names[1], chain)
    load_chain(names[1])
    create_plan(target, purpose, names[0], lyrics, inspection)
    report = check(names[0])
    return {"status": "prepared" if report["requirements_met"] else "partial", "requirements_met": report["requirements_met"],
            "plan": str(names[0]), "chain": str(names[1]), "missing": report["missing"], "failed": report["failed"],
            "unperformed_checks": report["unperformed_checks"], "recovery": report["recovery"]}
