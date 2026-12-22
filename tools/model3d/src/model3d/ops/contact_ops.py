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
INTENDED = obj({"name": NAME, "frames": FRAMES, "max_depth_m": NONNEGATIVE}, ("name",))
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
            if not isinstance(rule, dict) or set(rule) - {"name", "frames", "max_depth_m"} or not isinstance(rule.get("name"), str):
                raise ToolError(f"check.contacts の {where}.intended[{n}] は name・frames・max_depth_m の表にしてください: {rule!r}")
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
    if span is not None and not span[0] <= frame <= span[1]:
        return False
    if row["state"] == "touch":
        return True
    # まるごと中にある物は深さが測れない。深さの上限を付けた宣言では受けない
    return "max_depth_m" not in rule or (row["state"] == "cross" and row["depth"] <= rule["max_depth_m"])


def summarize(pairs, measured, merge_gap):
    """組ごとの行を、出来事（突き抜け・まるごと中）・触れているコマ・宣言した接触に分ける。"""
    step, fps, first = measured["step"], measured["fps"], measured["frames"][0]
    events, summary = [], []
    for pair, found in zip(pairs, measured["pairs"]):
        rules = pair.get("intended", [])
        declared = [{**rule, "frames_found": 0, "max_depth_m": 0.0, "limit_m": rule.get("max_depth_m")} for rule in rules]
        touch, run = 0, []

        def close():
            if not run:
                return
            peak = max(run, key=lambda item: (item[1].get("depth", 0.0)))
            row = peak[1]
            event = {"pair": pair["name"], "state": row["state"], "frames": [run[0][0], run[-1][0]],
                     "seconds": [round((run[0][0] - first) / fps, 2), round((run[-1][0] - first) / fps, 2)], "peak_frame": peak[0],
                     "hit_frames": len(run), "momentary": run[-1][0] - run[0][0] < 2 * step, "evidence": "measured", "status": "review"}
            if row["state"] == "cross":
                event.update({"peak_depth_m": round(row["depth"], 6), "triangle_pairs": row["pairs"], "a": row["a"], "b": row["b"],
                              "location": [round(v, 4) for v in row["at"]]})
            else:
                event["inner"] = row["inner"]
            events.append(event)
            run.clear()
        for frame, row in sorted((int(k), v) for k, v in found["rows"].items()):
            index = next((n for n, rule in enumerate(rules) if _declared(rule, frame, row)), None)
            if index is not None:
                declared[index]["frames_found"] += 1
                declared[index]["max_depth_m"] = max(declared[index]["max_depth_m"], round(row.get("depth", 0.0), 6))
            elif row["state"] == "touch":
                touch += 1
            else:
                if run and frame - run[-1][0] > (merge_gap + 1) * step:
                    close()
                run.append((frame, row))
        close()
        summary.append({"name": pair["name"], "objects": found["objects"], "triangles": found["triangles"], "baseline": found["baseline"],
                        "touch_frames": touch, "intended": declared})
    events.sort(key=lambda e: (e["frames"][0], e["pair"]))
    return [{"id": k + 1, **event} for k, event in enumerate(events)], summary


@register("check.contacts", inputs=("blend",), outputs=("report",), cacheable=False,
          capability={**execution.BLENDER, **parameters(PARAMETERS)},
          summary="動きのある .blend で、名指しした 2 つの側（キャラどうし・体と袖・手と道具など）の、変形した後の面が突き抜けるコマを"
                  "全コマ調べて、出来事（組・最初と最後のコマ・いちばん深いコマ・場所・骨）にまとめる。側は armature か objects（名前の型）で選び、"
                  "bones・exclude_bones で面を絞る。まるごと中に入った物も挙げる。near_m を付けると触れているコマも数える。baseline_frame は、"
                  "そのコマですでに突き抜けている面を見ない。intended は意図した接触の宣言（コマの範囲・深さの上限）で、出来事と分けて数える。"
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
                                    "tolerance_m": tolerance, "pairs": summary, "events": events})
    result = StepResult(observations=[{"frames": measured["frames"], "step": step, "events": len(events),
                                       "pairs": [{"name": row["name"], "touch_frames": row["touch_frames"],
                                                  "events": sum(e["pair"] == row["name"] for e in events)} for row in summary]}])
    if events and not parameters.get("report_only"):
        result.unresolved.append(f"面どうしの突き抜け: 出来事 {len(events)} 件（数と場所だけ。絵で見て、直すかを決める）")
        result.review = True
    return result
