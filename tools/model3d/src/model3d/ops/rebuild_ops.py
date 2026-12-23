"""作り直した物が前と同じかを照らす工程（docs/model3d/passes.md の「作り直した物が前と同じかを照らす」）。"""
from ..io import ToolError, atomic_json, now, read_json, resolve_path
from . import StepResult, execution, register
from .parameter_schema import FLAG, NAME, array, nullable, obj, parameters

PATTERNS = array(NAME, minItems=1, uniqueItems=True)
FREEZE = ("groups", "skip", "size_only")
PARAMETERS = obj({"folder": {**NAME, "description": "控えるフォルダー、または作り直した物のフォルダー。"},
                  "groups": {"type": "object", "minProperties": 1, "propertyNames": NAME, "additionalProperties": PATTERNS,
                             "description": "まとまりの名前: folder から見たファイルの書き方（glob）の並び。控えを作るときだけ。"},
                  "skip": PATTERNS, "size_only": PATTERNS,
                  "original": {**nullable(NAME), "description": "控えたときのファイルが残っているフォルダー。渡すと、違う配列がどれだけ違うかも出す。"},
                  "strict": FLAG, "report_only": FLAG}, ("folder",))


def _folder(parameters, key, context):
    folder = resolve_path(context.recipe_dir, parameters.get(key))
    if not folder.is_dir():
        raise ToolError(f"check.rebuild の {key} のフォルダーがありません: {folder}")
    return folder


@register("check.rebuild", inputs=("ledger",), outputs=("ledger", "report"), cacheable=False,
          capability={"aliases": ["作り直しても同じ物になるか確かめる", "基準の版を固定する", "再現できるか照らす", "rebuild reproducibility"],
                      **execution.LOCAL, **parameters(PARAMETERS)},
          summary="フォルダーのファイルを控えて台帳にし、作り直した物が同じかを照らす。入力 ledger が無ければ groups（まとまりごとの glob）の"
                  "ファイルを控えて出力 ledger に書き、あれば folder を台帳と比べる。npz は配列ごと、PNG は画素で比べるので、圧縮の違いでは変わらず、"
                  "違えば配列の名前が出る。original（控えたときのファイルのフォルダー）があれば、違う値の数と差の最大も。size_only のファイルは大きさ"
                  "だけ控える（作るたびに変わる .blend など）。違い・不足があれば要確認、増えたファイルは並べるだけ。見た目の良し悪しは判定しない。"
                  "フォルダーは隠れた入力なので再利用しない")
def rebuild(inputs, parameters, outputs, context):
    from .. import ledger
    from .check_ops import _finish
    unknown = set(parameters) - set(PARAMETERS["properties"])
    if unknown:
        raise ToolError(f"check.rebuild の知らないパラメーター: {sorted(unknown)}（使えるのは {sorted(PARAMETERS['properties'])}）")
    folder = _folder(parameters, "folder", context)
    given = [key for key in FREEZE if parameters.get(key) is not None]
    if "ledger" not in inputs:
        if "ledger" not in outputs:
            raise ToolError("check.rebuild で控えを作るには、出力 ledger（台帳の書き先）が要ります")
        groups = parameters.get("groups")
        if not isinstance(groups, dict) or not groups:
            raise ToolError("check.rebuild で控えを作るには、groups（まとまりの名前: ファイルの書き方の並び）が要ります")
        if parameters.get("original") is not None:
            raise ToolError("original は、入力 ledger と照らすときだけ使えます")
        for group, patterns in groups.items():
            ledger.check_patterns(patterns, f"groups.{group}")
        extra = {key: ledger.check_patterns(parameters[key], key) for key in ("skip", "size_only") if parameters.get(key) is not None}
        files = ledger.collect(folder, groups, **extra)
        empty = [group for group, rows in files.items() if not rows]
        if empty:
            raise ToolError(f"当たるファイルが 1 つも無いまとまりがあります: {empty}（folder {folder}）")
        atomic_json(outputs["ledger"], {"schema_version": ledger.LEDGER, "created_at": now(), "groups": groups, **extra, "files": files})
        report = {"schema_version": "model3d-rebuild/0.1", "check": "rebuild", "folder": str(folder), "pass": None,
                  "reason": "控えを作った（まだ何とも照らしていない）",
                  "groups": {group: {"files": len(rows), "arrays": sum(len(row.get("arrays") or ()) for row in rows.values())} for group, rows in files.items()}}
        if "report" in outputs:
            atomic_json(outputs["report"], report)
        return StepResult(observations=[report])
    if given:
        raise ToolError(f"入力 ledger と照らすときは、控えるファイルは台帳に書いてある物を使います（{'・'.join(given)} は渡せません）")
    old = ledger.check_ledger(read_json(inputs["ledger"]))
    original = _folder(parameters, "original", context) if parameters.get("original") is not None else None
    groups = ledger.compare(old, folder, original)
    if "ledger" in outputs:
        extra = {key: old[key] for key in ("skip", "size_only") if old.get(key)}
        atomic_json(outputs["ledger"], {"schema_version": ledger.LEDGER, "created_at": now(), "groups": old["groups"], **extra,
                                        "files": ledger.collect(folder, old["groups"], **extra)})
    failures = ledger.failures(groups)
    report = {"schema_version": "model3d-rebuild/0.1", "check": "rebuild", "folder": str(folder), "ledger_created_at": old.get("created_at"),
              "files": sum(row["files"] for row in groups.values()), "same": sum(row["same"] for row in groups.values()),
              "arrays": sum(row["arrays"] for row in groups.values()), "groups": groups, "pass": not failures, "failures": failures}
    return _finish(report, outputs, parameters, "作り直しの照合")
