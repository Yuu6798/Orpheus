"""JSON の形式を調べ、古い版の写しを今の版で作る（docs/formats.md）。"""
from pathlib import Path


def _formats_parser(commands):
    parser = commands.add_parser("formats", help="JSON の形式の版を調べ、今の版の写しを作る",
                                 description="JSON が名乗る形式と版を調べる。古い版の写しを今の版で作る。元のファイルは変えない。")
    sub = parser.add_subparsers(dest="formats_command", required=True)
    identify = sub.add_parser("identify", help="ファイルが名乗る形式と、移せるかを表示する")
    identify.add_argument("files", type=Path, nargs="+", help="調べる JSON")
    migrate = sub.add_parser("migrate", help="今の版の写しを新しいファイルへ書く",
                             description="今の版の写しを新しいファイルへ書く。読んだ後の値が変わる場合と、記録の類いは理由を出して止める。")
    migrate.add_argument("source", type=Path, help="移す JSON（変更しない）")
    migrate.add_argument("--out", type=Path, required=True, help="書くファイル（既にあれば止める）")


def formats_command(args):
    from .. import format_migrate
    if args.formats_command == "identify":
        return {"files": [format_migrate.identify_file(path) for path in args.files]}
    return format_migrate.migrate(args.source, args.out)
