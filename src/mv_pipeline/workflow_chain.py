"""歌詞付き MV の本制作（fx-timeline）以外の用途で、記録の並びから工程の完了を確かめる（docs/workflow.md「記録の並びで確かめる用途」）。

証跡は orpheus-workflow-chain/0.1（JSON Schema は workflow_chain.schema.json）。描画の記録を並べ、sha256 だけでつなぐ:
今の設定と素材 → 各記録の入力 → 各記録の出力 → 次の記録の入力 → 最終動画。区間の描画は、つないだ順にすき間なく並ぶかを見る。
用途ごとの違いは PURPOSES の表だけに置く。描画も採否もしない。
"""
from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import format_id
from . import workflow_records as records
from .io import read_json, sha256, spec_error, spec_version
from .validate import require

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
    commands: tuple[str, ...]         # 作り方（{target} を置き換える）
    interval: bool = False            # 区間だけの完成を認めるか
    video: bool = True                # 最後が動画か
    notes: str = ""


_FINISH = ("overlay", "deliver-join")
PURPOSES = {
    "fx-segments": Purpose(
        "区間の描画・差し替えとつなぎ", "fx timeline の JSON", ("timeline",), _FINISH,
        ("uv run mv fx timeline render {target} --start <SECONDS> --duration <SECONDS>",
         "uv run mv overlay --base <RUN>/timeline.mp4 --layers <LAYERS.json>",
         "uv run mv deliver join <SEGMENT.mp4> <SEGMENT.mp4> --audio <AUDIO> --out <MASTER.mp4>"), interval=True,
        notes="縦の抜き出し・長い朗読・部分の差し替え。区間は記録の interval に書く。使い回した前後の動画は kept に理由付きで書く"),
    "dance-frames": Purpose(
        "3D の書き出しコマの合成と仕上げ", "dance-passes / dance-finish の設定", ("dance-passes", "dance-finish"), ("model3d-run", *_FINISH),
        ("uv run mv dance passes {target}", "uv run mv dance finish {target}",
         "uv run mv deliver join <RUN>/dance.mp4 --audio <AUDIO> --out <MASTER.mp4>"),
        notes="素材は一覧の JSON まで照合する。コマの PNG は、描画のときに一覧と照合済み"),
    "story": Purpose(
        "絵コンテから動画まで", "絵コンテのフォルダーか board.json", ("story-compile",), ("timeline", "fx-draft", *_FINISH),
        ("uv run mv story check {target}", "uv run mv story compile {target} --out <DIR>", "uv run mv fx timeline render <DIR>/timeline.json"),
        notes="絵コンテの検査（check.json）に error が無いことも見る。演出の良し悪しは見ない"),
    "model3d": Purpose(
        "3D の工程表の実行と仕上げ", "model3d の工程表（recipe.json）", ("model3d-run",), ("dance-passes", "dance-finish", *_FINISH),
        ("uv run model3d run {target}",), video=False,
        notes="人の確認待ち（needs_review）は未完了のまま。形や動きの良し悪しは見ない"),
    "fx-draft": Purpose(
        "カット表と歌詞からの下書き", "下書きの材料のフォルダー", ("fx-draft",), ("deliver-join",),
        ("uv run mv fx draft {target} <WORK> --review",),
        notes="歌詞は、描いた字と時刻の記録まで。歌唱との同期と見た目は人が確かめる"),
    "terpsichore": Purpose(
        "振付の処理", "terpsichore の job", ("terpsichore-run",), (),
        ("terpsichore run {target}", "terpsichore verify <RUN>"), video=False,
        notes="本体とは別の環境で動く。出力の照合だけをここで行い、動きの検算は terpsichore verify で行う"),
}
SPAN_KINDS = ("timeline", "overlay", "dance-passes", "dance-finish", "dance-render")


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
        ("beats", "拍の照合", False, "gate の設定の beats", "uv run mv gate check <GATE.json>", "拍の検査。渡さなければ未実施として残る"),
        ("lyrics", "歌詞時刻の照合", lyrics is not False, "確認済みの時刻と、表示の測定値", "uv run mv gate check <GATE.json>", "歌詞の時刻の検査"),
        ("verification", "最終動画の検証", True, "最終動画（と gate の設定）",
         "uv run mv workflow check <PLAN> --gate-config <GATE.json>", "復号し直したコマ数・寸法・音の有無"),
    ]
    return [dict(zip(("id", "title", "required", "inputs", "command", "outputs"), row)) for row in rows]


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


def _timeline_current(step, source, record_base):
    """timeline の記録が、今の timeline・素材・hooks と同じか。区間だけの描画でもよい。"""
    from .fx import sequence_render, sequence_spec
    timeline = sequence_spec.load_timeline(source)
    require(step.data["timeline"]["sha256"] == timeline.sha256, f"描画の記録は、別の timeline のものです（{step.record}）")
    require(step.data["shots"] == sequence_render._shot_records(timeline), f"描いたときからショットの素材が変わっています（{step.record}）")
    hooks = step.data.get("hooks")
    if hooks:
        path = Path(hooks["path"])
        path = path if path.is_absolute() else record_base / path
        require(path.is_file() and sha256(path) == hooks["sha256"], f"描いたときから hooks が変わっています（{path}）")
    interval = step.data["interval"]
    require(read_json(step.record.parent / "timeline.json") == sequence_render.timeline_record(
        timeline, step.size, interval["start"], interval["duration"], interval["frames"]),
        f"記録の timeline.json が、今の設定から作る内容と違います（{step.record.parent}）")
    return timeline


def _dance_current(step, source):
    require(step.data["spec"]["sha256"] == sha256(source), f"描画の記録は、別の設定のものです（{step.record}）")
    for role, item in step.data["assets"].items():
        path = (source.parent / item["path"]).resolve()
        require(path.is_file() and sha256(path) == item["sha256"], f"描いたときから素材 {role} が変わっています（{path}）")


def _files_current(items, label):
    for name, item in items:
        path = Path(item["path"])
        require(path.is_file() and sha256(path) == item["sha256"], f"実行したときから {label} {name} が変わっています（{path}）")


def _board(source, step):
    """絵コンテ・その検査・書き出しが同じ版か。"""
    from .story.common import intact
    board = read_json(source)
    require(format_id.format_name(board) == "story-board/0.1" and intact(board), f"絵コンテの形式か指紋が違います（{source}）")
    require(step.data["board"] == board["digest"], f"書き出しは、別の版の絵コンテのものです（{step.record}）")
    report = read_json(source.parent / "check.json")
    require(report.get("board") == board["digest"], "絵コンテの検査（check.json）が別の版のものです。mv story check をやり直してください。")
    require(not report["errors"], f"絵コンテの検査に error が {report['errors']} 件あります")
    waiting = sum(count for state, count in report["statuses"].items() if state != "accepted")
    return ([f"絵コンテの未確認 {report['unknown']} 件"] if report["unknown"] else []) + ([f"採用を決めていないカット {waiting} 件"] if waiting else [])


def _source(row, step, target, chain_base, upstream):
    """記録の元の設定。書いてあればそれ、無ければ上流の出力（story の timeline.json）か対象。"""
    if row.get("source"):
        return (chain_base / row["source"]).resolve()
    wanted = {step.data["timeline"]["sha256"]} if step.kind == "timeline" else {step.data["spec"]["sha256"]} if "spec" in step.data else set()
    for other in upstream:
        for path, digest in other.outputs.values():
            if digest in wanted:
                return path
    return target


def _current(row, step, target, chain_base, record_base, upstream):
    """1 つの記録の入力が、今の設定・素材と同じか。確かめられた点の注記を返す。"""
    source = _source(row, step, target, chain_base, upstream)
    if step.kind == "timeline":
        _timeline_current(step, source, record_base)
    elif step.kind in ("dance-passes", "dance-finish"):
        _dance_current(step, source)
    elif step.kind == "overlay":
        from .workflow_fx import _overlay_inputs
        base = next((path for other in upstream for path, digest in other.outputs.values()
                     if digest == step.data["overlay"]["base"]["sha256"]), None)
        require(base is not None, "合成の土台が、前の工程の出力ではありません")
        _overlay_inputs(step.data, record_base, base, step.size)
    elif step.kind == "deliver-join":
        audio = step.data.get("audio")
        for item in [*step.data["segments"], *([audio] if audio else [])]:
            path = (record_base / item["path"]).resolve()
            require(path.is_file() and sha256(path) == item["sha256"], f"つないだときから入力が変わっています（{path}）")
    elif step.kind == "model3d-run":
        require(step.data["recipe"]["sha256"] == sha256(source), f"実行の記録は、別の工程表のものです（{step.record}）")
        _files_current(step.data["inputs"].items(), "入力")
    elif step.kind == "fx-draft":
        _files_current([(Path(name).name, {"path": name, "sha256": digest}) for name, digest in step.inputs.items()], "材料")
    elif step.kind == "terpsichore-run":
        require(step.inputs.get("job") == sha256(source), f"実行の記録は、別の job のものです（{step.record}）")
    elif step.kind == "story-compile":
        return _board(source / "board.json" if source.is_dir() else source, step)
    return []


def _wanted(purpose, target, chain, steps):
    """この制作で必要な区間（秒・コマ・fps・寸法）。timeline が無い用途では、最初の描画の区間。"""
    first = next((step for step in steps if step.kind in SPAN_KINDS), None)
    if first is None:
        return None
    start, frames = first.start, first.frames
    if first.kind == "timeline":
        source = read_json(first.record.parent / "fx_timeline.json")
        start, frames = 0.0, round(source["duration_s"] * first.fps)
    if "interval" in chain:
        require(PURPOSES[purpose].interval, f"{purpose} では interval を使えません。全尺の記録を渡してください")
        start = chain["interval"]["start_s"]
        frames = round(chain["interval"]["duration_s"] * first.fps)
    return {"start": start, "frames": frames, "fps": first.fps, "size": first.size}


def _spans(steps, uses):
    """合成のコマは 0 から数え直すので、土台の描画の区間を引き継ぐ。"""
    result = {}
    for index in records.ordered(steps):
        step = steps[index]
        if step.kind == "overlay":
            base = next((result[i] for i in uses[index] if i in result), None)
            require(base is not None, "合成の土台の区間が分かりません")
            assert base is not None
            require(base[1] == step.frames, f"合成のコマ数 {step.frames} が、土台の {base[1]} と違います")
            result[index] = base
        elif step.kind in SPAN_KINDS:
            result[index] = (step.start, step.frames)
    return result


def _cover(purpose, target, chain, chain_base, steps, uses):
    """描いた区間が、つないだ順にすき間なく並び、必要な区間と一致するか。"""
    wanted = _wanted(purpose, target, chain, steps)
    if wanted is None:
        return "区間を持つ描画の記録はありません（出力の照合だけ）", None
    fps, spans = wanted["fps"], _spans(steps, uses)
    for index in spans:
        step = steps[index]
        require(step.scale == 1.0 and step.size == wanted["size"], f"縮小した試写か、寸法の違う描画が混ざっています（{step.record}）")
        require(math.isclose(step.fps, fps, rel_tol=2e-3), f"fps が違う描画が混ざっています（{step.record}）")
    joins = [index for index, step in enumerate(steps) if step.kind == "deliver-join"]
    kept = {sha256(chain_base / item["path"]): item for item in chain.get("kept", [])}
    if joins:
        require(len(joins) == 1, "つなぎ（deliver join）の記録は 1 つだけ渡してください")
        made = {digest: index for index in spans for _, digest in steps[index].outputs.values()}
        cursor = round(wanted["start"] * fps)
        for part in steps[joins[0]].data["segments"]:
            index = made.get(part["sha256"])
            if index is None:
                require(part["sha256"] in kept, f"つないだ動画 {part['path']} の描画の記録がありません。使い回した動画なら kept に理由を書いてください")
            else:
                begin = round(spans[index][0] * fps)
                require(begin == cursor, f"つないだ区間が続いていません（{part['path']} は {begin} コマ目から、必要なのは {cursor} コマ目から）")
                require(part["frames"] == spans[index][1], f"つないだコマ数が描画の記録と違います（{part['path']}）")
            cursor += part["frames"]
        total = cursor - round(wanted["start"] * fps)
    else:
        require(not kept, "kept は、つなぎ（deliver join）の記録があるときだけ使えます")
        last = next(index for index in reversed(records.ordered(steps)) if index in spans)
        begin, total = round(spans[last][0] * fps), spans[last][1]
        require(begin == round(wanted["start"] * fps), f"描画の始まり（{begin} コマ目）が、必要な区間と違います")
    require(total == wanted["frames"], f"描いたコマ数 {total} が、必要な {wanted['frames']} と違います。区間だけの制作なら interval を書いてください")
    text = f"{total} コマ（{fps:g} fps、{wanted['size'][0]}×{wanted['size'][1]}）がすき間なく並ぶことを確認"
    return text + (f"。使い回した動画 {len(kept)} 本は理由の記録だけ" if kept else ""), wanted


def _verify_video(final, last, wanted):
    """最終動画を復号し直し、コマ数・寸法・fps・色のタグを確かめる。"""
    from .fx import probe
    frames = wanted["frames"] if wanted else last.frames
    size = wanted["size"] if wanted else last.size or (None, None)
    check = probe.check_video(final, width=size[0], height=size[1], fps=wanted["fps"] if wanted else last.fps, frames=frames,
                              audio=True if last.data.get("audio") else None, bt709=True)
    require(check["pass"], f"最終動画の検査に通りません（{check['failures']}）")
    return check


def _gate(config_path, final, out):
    from .gate import checks
    config = read_json(config_path)
    video = (config_path.parent / config["video"]).resolve() if config.get("video") else None
    require(video is not None and video.is_file() and sha256(video) == sha256(final), "gate の設定の video に、最終動画を指定してください")
    if out is None:
        with tempfile.TemporaryDirectory(prefix="orpheus-workflow-chain-") as temporary:
            return checks.run(config_path, Path(temporary))[0]
    return checks.run(config_path, Path(out) / "gate_report")[0]


def _gate_rows(report, rows, config_path, _set):
    lookup = {item["check"]: item for item in report["checks"]}
    for stage, label in (("beats", "拍"), ("lyrics", "歌詞の時刻")):
        if rows[stage]["observed_status"] != "pending":
            continue
        item = lookup[label]
        _set(rows, stage, item["status"] if item["status"] in ("pass", "fail") else "pending", item["summary"], [config_path])
        rows[stage]["gate_status"] = item["status"]


def inspect(target, plan, rows, chain_path, gate_config, out, media):
    """用途の表に従って記録の並びを確かめ、rows を埋める。gate を実行したらその報告を返す。"""
    from .workflow import _attempt, _set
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

    def inputs():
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
        _set(rows, "inputs", "pass", f"対象と {len(steps)} 件の記録を確認: {', '.join(step.kind for step in steps)}", [target, chain_path])
        return chain, record_base, steps
    loaded = _attempt(rows, "inputs", inputs)
    if loaded is None:
        return None
    chain, record_base, steps = loaded
    uses = records.links(steps)

    def rendered():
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
    last = _attempt(rows, "render", rendered)

    def assets():
        notes = []
        for index, (row, step) in enumerate(zip(chain["steps"], steps)):
            notes += _current(row, step, target, base, record_base, [steps[i] for i in sorted(uses[index])])
        media["assets"] = {digest for step in steps for digest in step.inputs.values()}
        media["spec_sha256"] = sha256(target) if target.is_file() else None
        _set(rows, "assets", "pass", "今の設定と素材が、それぞれの記録と一致" + (f"。{'・'.join(notes)}" if notes else ""), [target])
    _attempt(rows, "assets", assets)
    if last is None:
        return None
    covered = _attempt(rows, "coverage", lambda: _cover(purpose, target, chain, base, steps, uses))
    if covered is None:
        return None
    _set(rows, "coverage", "pass", covered[0], [step.record for step in steps])
    if purpose == "fx-draft" and plan["lyrics"]:
        lines = steps[0].data.get("lyrics") if steps[0].kind == "fx-draft" else None
        _set(rows, "lyrics", "pass" if lines else "pending", f"描いた歌詞 {len(lines)} 行の時刻と字を記録。歌唱との同期は見ていません"
             if lines else "下書きの記録に歌詞の行がありません", [steps[0].record])
    final = media.get("final_video")
    config = gate_config if gate_config is not None else chain.get("gate_config")
    config_path = None if config is None else Path(config).resolve() if gate_config is not None else (base / config).resolve()

    def verified():
        parts, report = [], None
        if final is not None:
            check = _verify_video(final, steps[last], covered[1])
            parts.append(f"最終動画を復号し {check['frames']} コマを確認")
        else:
            parts.append("動画を持たない用途。出力の sha256 だけを確認")
        if config_path is not None:
            require(final is not None, "動画の無い用途では gate の設定を使えません")
            report = _gate(config_path, final, out)
            _gate_rows(report, rows, config_path, _set)
            parts.append(f"gate を再実行: {report['overall']}")
        elif final is not None:
            media["unperformed"] = [{"key": "gate", "check": UNPERFORMED_GATE, "needs": "--gate-config"}]
        _set(rows, "verification", "fail" if report is not None and report["overall"] == "fail" else "pass", "。".join(parts),
             [path for path in (final, config_path) if path is not None])
        return report
    return _attempt(rows, "verification", verified)


# ---- 準備 -----------------------------------------------------------------------------------------

def prepare(target, purpose, out, found, *, sources=(), kept=(), interval=None, record_base=None, gate_config=None, lyrics=None,
            inspection=None):
    """渡された記録を並べ替え、証跡と計画を新しいフォルダーに書く。描画はせず、足りないものを返す。"""
    from .io import atomic_json
    from .workflow import check, create_plan
    from .workflow_prepare import _relative
    out, target = Path(out).resolve(), Path(target).resolve()
    require(purpose in PURPOSES, f"--purpose は {', '.join(PURPOSES)} から選んでください")
    require(bool(found), "--record に、描画などの記録を 1 つ以上渡してください")
    names = (out / "workflow.json", out / CHAIN_FILE)
    require(not any(path.exists() for path in names), f"保存先に別の計画があります。新しい --out を指定してください（{out}）")
    base = Path(record_base).resolve() if record_base else Path.cwd()
    steps = [records.read_step(path, base) for path in found]
    given = {sha256(path): Path(path).resolve() for path in sources}
    chain: dict[str, Any] = {"schema_version": SCHEMA, "record_base": _relative(base, out), "steps": []}
    for index in records.ordered(steps):
        step, row = steps[index], {"record": _relative(steps[index].record, out)}
        source = next((given[digest] for digest in step.inputs.values() if digest in given), None)
        if source is not None:
            row["source"] = _relative(source, out)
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
