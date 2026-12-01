"""mv retention（視聴維持率を区間に重ねる。docs/retention.md）の組み立てと処理。"""
import json
from pathlib import Path


def _retention_parser(commands):
    """公開後の視聴維持率を、曲の区間・歌詞の行・任意の区間に重ねる。`project` 引数を持たず、何も送らない。良し悪しは判定しない。"""
    retention = commands.add_parser(
        "retention", help="overlay YouTube audience retention (Analytics API table) on song sections, lyric lines or any "
                          "sections: retention in/out and drop per section (no judgement of the work; nothing is sent)")
    retention.add_argument("curve", type=Path, help="Analytics API response JSON (columnHeaders/rows) or CSV with elapsedVideoTimeRatio, "
                                                    "audienceWatchRatio[, relativeRetentionPerformance]")
    source = retention.add_mutually_exclusive_group(required=True)
    source.add_argument("--sections", type=Path, help="JSON list (or {sections: [...]}) or CSV of label, start, end in seconds")
    source.add_argument("--analysis", type=Path, help="the project's analysis.json (sections or lyric lines, see --by)")
    retention.add_argument("--by", choices=["sections", "lyrics"], default="sections", help="with --analysis: song sections or lyric lines")
    retention.add_argument("--duration", type=float, help="video length in seconds (default: analysis audio length, else the last section end)")
    retention.add_argument("--out", type=Path, help="also write the full JSON result here")
    view = retention.add_mutually_exclusive_group()
    view.add_argument("--table", action="store_true", help="print a Markdown table instead of JSON")
    view.add_argument("--brief", action="store_true", help="print one line instead of JSON")


def retention_command(args):
    from .. import retention
    result = retention.run(args.curve, args.sections, args.analysis, args.by, args.duration)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.table:
        return retention.table(result)
    return retention.brief(result) if args.brief else result
