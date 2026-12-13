"""Pack, inspect and restore local lyric video histories."""
from pathlib import Path

from ..validate import require
from . import _progress


def _song_history_parser(commands):
    parser = commands.add_parser("song-history", help="試写の履歴をまとめて保管・検査・復元する",
                                 description="mv song の出力を版ごとに保管します。同じ内容は一度だけ格納し、元の版を残します。")
    parser.add_argument("action", choices=("pack", "list", "verify", "restore"),
                        help="保管、一覧、全体の検査、1 版の復元")
    parser.add_argument("archive", type=Path, help="履歴ファイルのパス（pack では新しいファイル）")
    parser.add_argument("projects", type=Path, nargs="*", help="pack する mv song の出力フォルダーを順に指定")
    parser.add_argument("--revision", type=int, help="restore で復元する版の番号（1 から）")
    parser.add_argument("--out", type=Path, help="restore の新しい出力フォルダー")
    parser.add_argument("--json", action="store_true", help="結果を JSON で表示")
    parser.add_argument("--quiet", action="store_true", help="進捗を省略")


def song_history_command(args):
    from .. import song_history

    show = (lambda _: None) if args.quiet else _progress
    require(args.action == "pack" or not args.projects, "試写フォルダーは pack で指定してください")
    if args.action == "restore":
        require(args.out is not None and args.revision is not None, "復元には --revision と --out が必要です")
        result = song_history.restore(args.archive, args.revision, args.out, show)
        return result if args.json else f"復元先  {result['project']}\n再生と歌詞編集  {result['review_page']}"
    require(args.out is None and args.revision is None, "--revision と --out は restore で指定してください")
    if args.action == "pack":
        require(args.projects, "pack には mv song の出力フォルダーを指定してください")
        result = song_history.pack(args.archive, args.projects, show)
    else:
        result = song_history.inspect(args.archive, verify=args.action == "verify", progress=show)
    if args.json:
        return result
    lines = [f"{v['revision']}  {v['name']}  {v['files']:,} ファイル  {v['bytes']:,} バイト"
             for v in result["revisions"]]
    lines.append(f"合計 {result['total_bytes']:,} バイト  保管 {result['archive_bytes']:,} バイト")
    lines.append("全ファイルを照合しました" if result["verified"] else "一覧のみ。全ファイルの検査は verify を使ってください")
    return "\n".join(lines)
