"""mv workflow（用途別の工程案内と完了確認。docs/workflow.md）の組み立てと処理。"""
import argparse
from pathlib import Path


def _workflow_parser(commands):
    """用途別の工程案内と完了確認。既存の解析・描画を自動実行しない。"""
    from ..workflow_chain import PURPOSES as CHAINED
    purposes = ["lyric-mv", "dance-edit", "fx-timeline", *CHAINED]
    workflow = commands.add_parser("workflow", help="purpose-based production plans and completion checks")
    sub = workflow.add_subparsers(dest="workflow_command", required=True)
    plan = sub.add_parser("plan", help="save the required inputs, commands and handoffs for a production")
    plan.add_argument("target", type=Path, help="MV project directory, dance spec, fx timeline JSON, or the target of the chosen purpose")
    plan.add_argument("--brief", action="store_true", help="save the full plan and print only the path and stage names")
    plan.add_argument("--purpose", choices=purposes, required=True)
    plan.add_argument("--out", type=Path, help="workflow JSON path (default: beside the target)")
    plan.add_argument("--lyrics", action=argparse.BooleanOptionalAction, default=None,
                      help="declare sung lyrics for a dance edit (otherwise inferred from an existing spec)")
    plan.add_argument("--inspection", choices=["optional", "required"],
                      help="add the mv inspect stage (required: the plan is incomplete without a matching inspect report)")
    prepare = sub.add_parser("prepare", help="prepare workflow settings from explicitly selected FX runs; never render or confirm lyrics")
    prepare.add_argument("target", type=Path, nargs="?", help="original FX timeline; optional with --from-plan or a saved preparation")
    prepare.add_argument("--out", type=Path, required=True, help="directory for generated settings and preparation journal")
    for option, help_text in (
        ("from-plan", "reuse an existing fx-timeline workflow and its selected evidence"),
        ("run", "successful full-size timeline run directory"),
        ("overlay-run", "successful full-size overlay run directory"),
        ("deliver", "deliver join JSON record; can supply the exact audio and origin"),
        ("fx-evidence", "existing evidence JSON; paths are relative to this file"),
        ("gate-config", "reuse gate settings; paths are relative to this file"),
        ("faces", "projected face boxes from mv gate faces (missing boxes leave face checks unverified)"),
        ("overlay-layers", "same --layers JSON used for overlay; compare actual alpha against face boxes"),
        ("audio", "original audio selected by deliver"),
        ("lyrics-project", "optional original lyric project; confirmation is verified if supplied"),
        ("lyric-timeline", "alpha-measured lyric timeline"),
        ("measured-lines", "actual lyric timing evidence; estimates remain estimates"),
        ("confirmed", "existing confirmation rows; never created automatically"),
        ("props", "existing remotion-props JSON for unambiguous PNG measurement"),
        ("hints", "existing frame measurement region hints"),
        ("record-base", "original producer working directory for old relative record paths"),
    ):
        prepare.add_argument("--" + option, type=Path, help=help_text)
    prepare.add_argument("--purpose", choices=list(CHAINED), help="prepare the record chain of another purpose from --record files")
    prepare.add_argument("--record", type=Path, action="append", default=[], metavar="RECORD",
                         help="record JSON or its folder (render run, deliver join, model3d run, draft, compile); repeatable, any order")
    prepare.add_argument("--source", action="append", default=[], metavar="FILE=REASON",
                         help="settings file of a record when it is not the target, with the reason for mixing it; matched by SHA-256")
    prepare.add_argument("--kept", action="append", default=[], metavar="VIDEO=REASON",
                         help="joined video reused without a render record, with the reason")
    prepare.add_argument("--interval", type=float, nargs=2, metavar=("START_S", "DURATION_S"),
                         help="the part of the timeline that this production completes (fx-segments)")
    prepare.add_argument("--audio-start", type=float, help="audio origin in seconds; reused from deliver when available")
    prepare.add_argument("--lyrics", action=argparse.BooleanOptionalAction, default=None, help="explicit lyric presence")
    prepare.add_argument("--inspection", choices=["optional", "required"], help="preserve or set the inspection requirement")
    check = sub.add_parser("check", help="check current evidence; exit 1 for missing or failed requirements")
    check.add_argument("plan", type=Path)
    check.add_argument("--brief", action="store_true", help="print stage status, gate warnings and next step; --out still saves the full report")
    check.add_argument("--run", type=Path, help="render run directory (required for dance edits)")
    check.add_argument("--gate-config", type=Path, help="gate config for this dance run; checks are rerun")
    check.add_argument("--fx-evidence", type=Path, help="fx-timeline evidence JSON (default: plan's fx_evidence, beside the plan)")
    check.add_argument("--chain", type=Path, help="record chain JSON (default: plan's chain, beside the plan)")
    check.add_argument("--strict", action="store_true",
                       help="treat checks that were not performed as incomplete (exit 1), even if every required stage passed")
    check.add_argument("--out", type=Path, help="write the completion report JSON and Markdown here")
    check.add_argument("--inspect-report", type=Path, action="append", default=[],
                       help="mv inspect report (inspect_report.json) to record; repeatable. Matched to the final video, spec or assets by SHA-256")
    omit = sub.add_parser("omit", help="record an intentional omission; never turns a failed check into a pass")
    omit.add_argument("plan", type=Path)
    omit.add_argument("stage", choices=["beats", "lyrics", "audio"])
    omit.add_argument("--reason", required=True)
    restore = sub.add_parser("restore", help="remove an omission and require the stage again")
    restore.add_argument("plan", type=Path)
    restore.add_argument("stage", choices=["beats", "lyrics", "audio"])


def _compact(value):
    """Keep a single line of diagnostic text. The report retains every character."""
    text = " ".join(str(value).split())
    return text if len(text) <= 120 else text[:119] + "…"


def _plan_brief(plan):
    lines = [f"{plan['purpose']}  計画を保存しました（工程は未実行）", f"計画  {plan['plan']}"]
    for required, title in ((True, "必須"), (False, "任意")):
        group = [row["id"] for row in plan["stages"] if row["required"] == required]
        if group:
            lines.append(f"{title}  {', '.join(group)}")
    lines.append("各工程の入力・コマンド・成果物は保存した計画の stages を参照してください。")
    return "\n".join(lines)


def _check_brief(report):
    """Summarize the complete check, including omissions and gate warnings on successful runs."""
    met = str(report["requirements_met"]).lower()
    accepted = str(report["accepted"]).lower()
    lines = [f"{report['purpose']}  {report['overall']}  requirements_met={met}  accepted={accepted}",
             f"計画  {report['plan']}"]
    if report.get("unperformed_checks"):
        names = "・".join(item["check"] for item in report["unperformed_checks"])
        lines.append(f"見ていない検査 {len(report['unperformed_checks'])} 件  {_compact(names)}"
                     + ("（--strict のため未完了）" if report.get("strict") and not report["requirements_met"] else ""))
    passed = [row["id"] for row in report["stages"] if row["status"] == "pass"]
    if passed:
        lines.append("pass  " + ", ".join(passed))
    for row in report["stages"]:
        if row["status"] == "pass":
            continue
        requirement = "必須" if row["required"] else "任意"
        detail = row["omission_reason"] if row["status"] == "omitted" else row["summary"]
        lines.append(f"{row['status']}  {row['id']}（{requirement}）  {_compact(detail)}")
    for check in report.get("review_checks", ()):
        lines.append(f"gate {check['status']}  {_compact(check['check'])}  {_compact(check['summary'])}")
    actions = report["recovery"]["next_actions"]
    if actions:
        lines.append("次の対応  " + _compact(actions[0]["description"]))
    if "report" in report:
        lines.append(f"詳細  {report['report']}")
    else:
        lines.append("詳細は --brief を外して確認できます。--out DIR で全文を保存できます。")
    return "\n".join(lines)


def _prepare_chain(args):
    """fx-timeline 以外の用途。記録を並べた証跡と計画を作る。"""
    from .. import validate, workflow_chain
    from ..workflow_prepare import OPTIONS
    shared = {"target", "record_base", "gate_config", "lyrics", "inspection"}
    extra = [key for key in OPTIONS if key not in shared and getattr(args, key, None) is not None]
    validate.require(not extra, f"--purpose {args.purpose} では使えない指定です: {', '.join('--' + key.replace('_', '-') for key in extra)}")
    validate.require(args.target is not None, "--purpose には対象を渡してください。")
    result = workflow_chain.prepare(
        args.target, args.purpose, args.out, args.record, sources=args.source, kept=args.kept, interval=args.interval,
        record_base=args.record_base, gate_config=args.gate_config, lyrics=args.lyrics, inspection=args.inspection)
    args.failed = 0 if result["requirements_met"] else 1
    return result


def workflow_command(args):
    """workflow サブコマンド。check で必須工程が未実施・未確認なら args.failed=1。"""
    from .. import validate, workflow

    if args.workflow_command == "prepare" and args.purpose is not None:
        return _prepare_chain(args)
    if args.workflow_command == "prepare":
        validate.require(not (args.record or args.source or args.kept or args.interval),
                         "--record・--source・--kept・--interval は --purpose と一緒に指定してください。")
        from ..workflow_prepare import OPTIONS, prepare
        options = {key: getattr(args, key, None) for key in OPTIONS if key != "target"}
        result = prepare(args.target, out=args.out, **options)
        args.failed = 0 if result["requirements_met"] else 1
        return result
    if args.workflow_command == "plan":
        plan = workflow.create_plan(args.target, args.purpose, args.out, args.lyrics, args.inspection)
        return _plan_brief(plan) if args.brief else plan
    if args.workflow_command == "omit":
        return workflow.omit(args.plan, args.stage, args.reason)
    if args.workflow_command == "restore":
        return workflow.restore(args.plan, args.stage)
    report = workflow.check(args.plan, args.run, args.gate_config, args.out, args.inspect_report,
                            fx_evidence=args.fx_evidence, chain=args.chain, strict=args.strict)
    args.failed = 0 if report["requirements_met"] else 1
    return _check_brief(report) if args.brief else report
