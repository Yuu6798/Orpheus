"""mv song-clip（直した時刻で一部だけを試写する）の組み立てと処理。"""

from pathlib import Path

from . import _progress, _require_fx


def _song_clip_parser(commands):
    parser = commands.add_parser("song-clip", help="直した歌詞時刻で、曲の一部だけを短く試写する",
                                 description="`mv song` の出力フォルダーの背景をそのまま使い、直した時刻表の歌詞を指定した秒の区間だけ重ねて MP4 にする。")
    parser.add_argument("project", type=Path, help="`mv song` の出力フォルダー")
    parser.add_argument("--lyrics", type=Path, required=True, help="編集画面で保存した時刻表（例 timings.edited.json）")
    parser.add_argument("--range", nargs=2, type=float, required=True, metavar=("START", "END"), help="試写する区間（秒。60 秒まで）")
    parser.add_argument("--font", type=Path, help="前回 --font を指定した場合は、同じ書体")
    parser.add_argument("--out", type=Path, required=True, help="新しい試写フォルダー")
    parser.add_argument("--quiet", action="store_true", help="進捗を省略")


def song_clip_command(args):
    _require_fx()
    from .. import song_clip

    return song_clip.run(args.project, args.lyrics, args.range, args.out, font=args.font,
                         progress=(lambda _: None) if args.quiet else _progress)
