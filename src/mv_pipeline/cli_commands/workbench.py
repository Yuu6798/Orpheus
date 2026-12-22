"""mv workbench（手元用のワークベンチ）と mv features（使えるものの一覧）の組み立てと処理。"""

import sys
import webbrowser
from pathlib import Path


def _workbench_parser(commands):
    parser = commands.add_parser("workbench", help="編集・試写・ほかの命令をまとめた画面を開く",
                                 description="この PC の中だけで動くページを開く。編集は元のファイルを変えず、番号つきの版として自動で残す。")
    parser.add_argument("folder", type=Path, nargs="*", help="使うフォルダー。ここにあるものだけを読み書きする（省略時は projects）")
    parser.add_argument("--edits", type=Path, help="編集の版と短い試写の置き場（既定は最初のフォルダーの orpheus-edits）")
    parser.add_argument("--port", type=int, default=0, help="待ち受ける番号（既定は空いている番号）")
    parser.add_argument("--no-open", action="store_true", help="ブラウザーを開かず、開く場所だけを表示する")


def _features_parser(commands):
    parser = commands.add_parser("features", help="いまの入れ方で使えるもの・足りないものを一覧にする",
                                 description="機能ごとに、使えるか、Python の配布物に入るか、足りないときの足し方を示す。")
    parser.add_argument("--json", action="store_true", help="結果を JSON で表示")


def workbench_command(args):
    from .. import i18n
    from ..workbench.server import serve

    folders = args.folder
    if not folders:
        folders = [Path("projects")]
        folders[0].mkdir(exist_ok=True)

    def ready(server):
        print(i18n.t("ワークベンチを開きました。終わるときは画面の「終了」か、ここで Ctrl+C を押します。"), file=sys.stderr)
        print(server.url, file=sys.stderr, flush=True)
        if not args.no_open:
            webbrowser.open(server.url)

    return serve(folders, edits=args.edits, port=args.port, ready=ready)


def features_command(args):
    from .. import features

    data = features.report()
    return data if args.json else features.table(data)
