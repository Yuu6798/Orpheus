"""mv workflow（用途別の工程案内と完了確認。docs/workflow.md）の組み立てと処理。"""
import argparse
from pathlib import Path


def _workflow_parser(commands):
    """用途別の工程案内と完了確認。既存の解析・描画を自動実行しない。"""
    workflow = commands.add_parser("workflow", help="purpose-based production plans and completion checks")
    sub = workflow.add_subparsers(dest="workflow_command", required=True)
    plan = sub.add_parser("plan", help="save the required inputs, commands and handoffs for a production")
    plan.add_argument("target", type=Path, help="MV project directory, dance spec, or fx timeline JSON")
    plan.add_argument("--purpose", choices=["lyric-mv", "dance-edit", "fx-timeline"], required=True)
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
    prepare.add_argument("--audio-start", type=float, help="audio origin in seconds; reused from deliver when available")
    prepare.add_argument("--lyrics", action=argparse.BooleanOptionalAction, default=None, help="explicit lyric presence")
    prepare.add_argument("--inspection", choices=["optional", "required"], help="preserve or set the inspection requirement")
    check = sub.add_parser("check", help="check current evidence; exit 1 for missing or failed requirements")
    check.add_argument("plan", type=Path)
    check.add_argument("--run", type=Path, help="render run directory (required for dance edits)")
    check.add_argument("--gate-config", type=Path, help="gate config for this dance run; checks are rerun")
    check.add_argument("--fx-evidence", type=Path, help="fx-timeline evidence JSON (default: plan's fx_evidence, beside the plan)")
    check.add_argument("--out", type=Path, help="write the completion report JSON and Markdown here")
    check.add_argument("--inspect-report", type=Path, action="append", default=[],
                       help="mv inspect report (inspect_report.json) to record; repeatable. Matched to the final video, spec or assets by SHA-256")
    omit = sub.add_parser("omit", help="record an intentional omission; never turns a failed check into a pass")
    omit.add_argument("plan", type=Path)
    omit.add_argument("stage", choices=["beats", "lyrics"])
    omit.add_argument("--reason", required=True)
    restore = sub.add_parser("restore", help="remove an omission and require the stage again")
    restore.add_argument("plan", type=Path)
    restore.add_argument("stage", choices=["beats", "lyrics"])


def workflow_command(args):
    """workflow サブコマンド。check で必須工程が未実施・未確認なら args.failed=1。"""
    from .. import workflow

    if args.workflow_command == "prepare":
        from ..workflow_prepare import OPTIONS, prepare
        options = {key: getattr(args, key, None) for key in OPTIONS if key != "target"}
        result = prepare(args.target, out=args.out, **options)
        args.failed = 0 if result["requirements_met"] else 1
        return result
    if args.workflow_command == "plan":
        return workflow.create_plan(args.target, args.purpose, args.out, args.lyrics, args.inspection)
    if args.workflow_command == "omit":
        return workflow.omit(args.plan, args.stage, args.reason)
    if args.workflow_command == "restore":
        return workflow.restore(args.plan, args.stage)
    report = workflow.check(args.plan, args.run, args.gate_config, args.out, args.inspect_report,
                            fx_evidence=args.fx_evidence)
    args.failed = 0 if report["requirements_met"] else 1
    return report
