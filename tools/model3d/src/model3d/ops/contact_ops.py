"""動きの中の、面どうしの突き抜けを調べる工程（docs/model3d/motion.md の「面どうしの突き抜けを調べる」）。

check.animation は体の形を簡単な太さで近似して広く見る。こちらは、名指しした 2 つの側（キャラどうし・体と袖・手と道具）の、変形した後の
面そのものを比べる。測るのは Blender の中（blender_adapter/contact_sample.py と surface_pairs.py）、出来事にまとめるのはここ。
"""
from pathlib import Path

from ..io import ToolError, atomic_json, read_json
from . import StepResult, execution, number, register, require
from .parameter_schema import (
    COUNT,
    EXTENSIONS,
    FLAG,
    INTEGER,
    NAME,
    NAMES,
    NONNEGATIVE,
    POSITIVE,
    array,
    nullable,
    obj,
    parameters,
)

SCRIPT = Path(__file__).resolve().parents[1] / "blender_adapter" / "contact_sample.py"
SCHEMA = "model3d-contacts/0.1"
FRAMES = array(INTEGER, 2)
SIDE = obj({"armature": NAME, "objects": NAMES, "bones": NAMES, "exclude_bones": NAMES},
           oneOf=[{"required": ["armature"]}, {"required": ["objects"]}])
KINDS = ("cross", "contained")
INTENDED = obj({"name": NAME, "frames": FRAMES, "max_depth_m": NONNEGATIVE,
                "kinds": array({"enum": list(KINDS)}, minItems=1, default=["cross"])}, ("name",))
PAIR = obj({"name": NAME, "a": SIDE, "b": SIDE, "near_m": POSITIVE, "baseline_frame": INTEGER, "intended": array(INTENDED, minItems=1)},
           ("name", "a", "b"))
PARAMETERS = obj({**EXTENSIONS, "pairs": array(PAIR, minItems=1), "scene": nullable(NAME), "frames": nullable(FRAMES), "step": COUNT,
                  "tolerance_m": NONNEGATIVE, "merge_gap_frames": {**INTEGER, "minimum": 0}, "report_only": FLAG}, ("pairs",))


def _frames(value, where):
    if (not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in value)
            or value[0] > value[1]):
        raise ToolError(f"{where} は [最初のコマ, 最後のコマ]（整数、最初 ≤ 最後）にしてください: {value!r}")
    return value


def _pairs(value):
    if not isinstance(value, list) or not value:
        raise ToolError("check.contacts には pairs（比べる組の並び）が要ります")
    names = lambda v: isinstance(v, list) and v and all(isinstance(x, str) and x for x in v)     # noqa: E731
    out = []
    for k, pair in enumerate(value):
        where = f"pairs[{k}]"
        if not isinstance(pair, dict) or set(pair) - {"name", "a", "b", "near_m", "baseline_frame", "intended"} or not isinstance(pair.get("name"), str):
            raise ToolError(f"check.contacts の {where} は name・a・b・near_m・baseline_frame・intended の表にしてください: {pair!r}")
        for key in ("a", "b"):
            side = pair.get(key)
            if (not isinstance(side, dict) or set(side) - {"armature", "objects", "bones", "exclude_bones"} or ("armature" in side) == ("objects" in side)
                    or not all(names(side[x]) for x in ("objects", "bones", "exclude_bones") if x in side)):
                raise ToolError(f"check.contacts の {where}.{key} は armature か objects のどちらか 1 つと、bones・exclude_bones（任意）にしてください: {side!r}")
        if "near_m" in pair:
            number(pair, "near_m", minimum=0, exclusive=True)
        if "baseline_frame" in pair and (isinstance(pair["baseline_frame"], bool) or not isinstance(pair["baseline_frame"], int)):
            raise ToolError(f"check.contacts の {where}.baseline_frame はコマの番号にしてください: {pair['baseline_frame']!r}")
        for n, rule in enumerate(pair.get("intended", [])):
            if not isinstance(rule, dict) or set(rule) - {"name", "frames", "max_depth_m", "kinds"} or not isinstance(rule.get("name"), str):
                raise ToolError(f"check.contacts の {where}.intended[{n}] は name・frames・max_depth_m・kinds の表にしてください: {rule!r}")
            if "kinds" in rule and (not names(rule["kinds"]) or set(rule["kinds"]) - set(KINDS)):
                raise ToolError(f"check.contacts の {where}.intended[{n}].kinds は cross・contained から選んでください: {rule['kinds']!r}")
            if "frames" in rule:
                _frames(rule["frames"], f"{where}.intended[{n}].frames")
            if "max_depth_m" in rule:
                number(rule, "max_depth_m", minimum=0)
        out.append(pair)
    if len({pair["name"] for pair in out}) != len(out):
        raise ToolError("check.contacts の pairs の name が重なっています")
    return out


def _declared(rule, frame, row):
    span = rule.get("frames")
    if (span is not None and not span[0] <= frame <= span[1]) or row["state"] not in ("touch", *rule.get("kinds", ["cross"])):
        return False
    # 面がぴったり重なった物は深さが測れない。深さの上限を付けた宣言では受けない
    return row["state"] == "touch" or "max_depth_m" not in rule or (row["depth"] is not None and row["depth"] <= rule["max_depth_m"])


def _event(name, run, measured):
    """続いたコマの同じ種類の結果 run（[(コマ, 結果), …]）を 1 件にまとめる。"""
    step, fps, first = measured["step"], measured["fps"], measured["frames"][0]
    frame, row = max(run, key=lambda item: item[1]["depth"] or 0.0)
    event = {"pair": name, "state": row["state"], "frames": [run[0][0], run[-1][0]],
             "seconds": [round((run[0][0] - first) / fps, 2), round((run[-1][0] - first) / fps, 2)], "peak_frame": frame,
             "hit_frames": len({f for f, _ in run}), "momentary": run[-1][0] - run[0][0] < 2 * step, "evidence": "measured", "status": "review",
             "peak_depth_m": None if row["depth"] is None else round(row["depth"], 6), "a": row["a"], "b": row["b"],
             "location": [round(v, 4) for v in row["at"]]}
    if row["state"] == "cross":
        event.update({"triangle_pairs": row["pairs"], "depth_known": all(r["depth_known"] for _, r in run)})
    else:
        event["inner"] = row["inner"]
    return event


def summarize(pairs, measured, merge_gap):
    """組ごとの行を、出来事（突き抜け・まるごと中を別々に）・触れているコマ・宣言した接触・調べられなかったコマに分ける。"""
    step, events, summary = measured["step"], [], []
    for pair, found in zip(pairs, measured["pairs"], strict=True):
        rules = pair.get("intended", [])
        declared = [{**rule, "frames_found": 0, "max_depth_m": 0.0, "limit_m": rule.get("max_depth_m")} for rule in rules]
        touch, runs = 0, {"cross": [], "contained": []}
        for frame, rows in sorted((int(k), v) for k, v in found["rows"].items()):
            used = set()
            for row in rows:
                index = next((n for n, rule in enumerate(rules) if _declared(rule, frame, row)), None)
                if index is not None:
                    used.add(index)
                    declared[index]["max_depth_m"] = max(declared[index]["max_depth_m"], round(row.get("depth") or 0.0, 6))
                    if declared[index]["limit_m"] is not None and not row.get("depth_known", True):
                        declared[index]["depth_not_measured"] = True
                elif row["state"] == "touch":
                    touch += 1
                else:
                    run = runs[row["state"]]
                    if run and frame - run[-1][0] > (merge_gap + 1) * step:
                        events.append(_event(pair["name"], run, measured))
                        run.clear()
                    run.append((frame, row))
            for index in used:
                declared[index]["frames_found"] += 1
        events += [_event(pair["name"], run, measured) for run in runs.values() if run]
        doubt = found.get("not_checked", {})
        summary.append({"name": pair["name"], "objects": found["objects"], "triangles": found["triangles"], "baseline": found["baseline"],
                        "touch_frames": touch, "intended": declared, "containment": "not_checked" if doubt else "checked",
                        **({"not_checked": {"frames": sorted(map(int, doubt)), "examples": next(iter(doubt.values()))[:5]}} if doubt else {})})
    events.sort(key=lambda e: (e["frames"][0], e["pair"], e["state"]))
    return [{"id": k + 1, **event} for k, event in enumerate(events)], summary


def _unsure(summary):
    """合格と言えない理由（中かどうかを調べられなかった組・深さの上限を確かめられなかった宣言）。"""
    notes = []
    for row in summary:
        if row["containment"] == "not_checked":
            notes.append(f"{row['name']}: 開いた面に囲まれた部分が {len(row['not_checked']['frames'])} コマにあり、中に入っているかを調べられません")
        if "lost_frame" in (row["baseline"] or {}):
            notes.append(f"{row['name']}: コマ {row['baseline']['lost_frame']} で面のつなぎが変わったので、そこからは baseline_frame で外した面も調べています")
        for rule in row["intended"]:
            if rule.get("depth_not_measured"):
                notes.append(f"{row['name']}: 両側とも開いた面なので、宣言「{rule['name']}」の深さの上限は、面 2 枚を離す移動でしか確かめていません")
    return notes


@register("check.contacts", inputs=("blend",), outputs=("report",), cacheable=False,
          capability={**execution.BLENDER, **parameters(PARAMETERS)},
          summary="動きのある .blend で、名指しした 2 つの側（キャラどうし・体と袖・手と道具など）の、変形した後の面が突き抜けるコマを"
                  "全コマ調べて、出来事（組・最初と最後のコマ・いちばん深いコマ・場所・骨）にまとめる。側は armature か objects（名前の型）で選び、"
                  "bones・exclude_bones で面を絞る。まるごと中に入った物は、突き抜けがあっても別に挙げる。near_m を付けると触れているコマも数える。baseline_frame は、"
                  "そのコマですでに突き抜けている面を見ない。intended は意図した接触の宣言（種類・コマの範囲・深さの上限）で、出来事と分けて数える。"
                  "直さない・採点しない（出来事があれば needs_review、report_only なら測るだけ）。Blender が要り、再利用しない（毎回実行）")
def check_contacts(inputs, parameters, outputs, context):
    from ..blender_adapter import launcher
    from .blender_ops import blender_addons
    from .motion_ops import _blender, _timeout
    require(inputs, ("blend",), "check.contacts")
    unknown = set(parameters) - set(PARAMETERS["properties"])
    if unknown:
        raise ToolError(f"check.contacts の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(PARAMETERS['properties'])}）")
    if "report" not in outputs:
        raise ToolError("check.contacts には outputs の report が要ります")
    pairs = _pairs(parameters.get("pairs"))
    span = parameters.get("frames")
    if span is not None:
        _frames(span, "check.contacts の frames")
    step = number(parameters, "step", 1, minimum=1, integer=True)
    merge_gap = number(parameters, "merge_gap_frames", 2, minimum=0, integer=True)
    tolerance = number(parameters, "tolerance_m", 1e-4, minimum=0)
    if not isinstance(parameters.get("report_only", False), bool):
        raise ToolError(f"report_only は true か false にしてください: {parameters['report_only']!r}")
    blender = _blender(parameters, context, "check.contacts")
    addons, extensions = blender_addons(parameters, context, default=())
    step_dir = Path(context.step_dir)
    settings_path, rows_path = step_dir / "contact_settings.json", step_dir / "contact_rows.json"
    atomic_json(settings_path, {"scene": parameters.get("scene"), "frames": span, "step": step, "tolerance_m": tolerance,
                                "pairs": [{k: v for k, v in pair.items() if k != "intended"} for pair in pairs]})
    record = launcher.run_blender(blender, SCRIPT, None, ["--blend", inputs["blend"], "--settings", str(settings_path), "--report", str(rows_path)],
                                  log=step_dir / "blender.log", timeout=_timeout(parameters), addons=addons, extensions=extensions)
    measured = read_json(rows_path)
    events, summary = summarize(pairs, measured, merge_gap)
    atomic_json(outputs["report"], {"schema_version": SCHEMA, "blend": str(inputs["blend"]), "blender_version": record["blender_version"],
                                    "scene": measured["scene"], "fps": measured["fps"], "frames": measured["frames"], "step": step,
                                    "tolerance_m": tolerance, "changed_for_evaluation": measured.get("changed_for_evaluation"), "pairs": summary, "events": events})
    result = StepResult(observations=[{"frames": measured["frames"], "step": step, "events": len(events),
                                       "pairs": [{"name": row["name"], "touch_frames": row["touch_frames"],
                                                  "containment": row["containment"],
                                                  "events": sum(e["pair"] == row["name"] for e in events)} for row in summary]}])
    if events and not parameters.get("report_only"):
        result.unresolved.append(f"面どうしの突き抜け: 出来事 {len(events)} 件（数と場所だけ。絵で見て、直すかを決める）")
        result.review = True
    notes = _unsure(summary)
    if notes and not parameters.get("report_only"):
        result.unresolved += notes
        result.review = True
    return result
