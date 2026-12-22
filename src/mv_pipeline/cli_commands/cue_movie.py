"""Create an unreviewed movie directly from a cue editor download."""

from pathlib import Path

from . import _progress


def _cue_movie_parser(commands):
    parser = commands.add_parser("cue-movie", help="発音と文字の台本から試写動画を書き出す",
                                 description="発音と文字の編集で保存した JSON を、背景と重ねて MP4 にする。元の動画の音声は使わない。")
    parser.add_argument("timing", type=Path, help="mora または glyphs を含む台本（例 cues.edited.json）")
    parser.add_argument("--base", type=Path, required=True, help="口や文字を描く前の静止画、または固定 fps の動画")
    sound = parser.add_mutually_exclusive_group(required=True)
    sound.add_argument("--audio", type=Path, help="台本全体の音源（16・24・32 bit PCM WAV、または MP3・FLAC など）")
    sound.add_argument("--silent", action="store_true", help="音声なしで試写する")
    parser.add_argument("--fps", type=float, help="台本の 1 秒あたりのコマ数（画像では既定 24、動画では元の fps）")
    parser.add_argument("--frames", type=int, help="コマ数を指定。動画や音源がある場合は長さを照合")
    parser.add_argument("--range", nargs=2, type=float, metavar=("START", "END"),
                        help="この秒の区間だけを書き出す（既定は全編。台本・音源の検査は全編に行い、コマは全編の同じ番号と一致する）")
    parser.add_argument("--prepare-base", action="store_true",
                        help="静止画の向き・奇数の寸法・8192 ピクセル超を、出力先に置く複製の側で整える（既定はエラーで止まる）")
    pose = parser.add_mutually_exclusive_group()
    pose.add_argument("--mouth", nargs=3, type=int, metavar=("X", "Y", "WIDTH"), help="口角の中点と口の幅をピクセルで指定")
    pose.add_argument("--mouth-track", type=Path, help="動く口の位置・幅・傾きの JSON")
    parser.add_argument("--sprites", type=Path, metavar="DIR", help="描いた口の絵を使う（A・I・U・E・O・M・rest の PNG。詳しくは mv lipsync）")
    parser.add_argument("--sprite-hold", type=int, default=2, help="口の絵を続けて出す最小のコマ数（既定 2）")
    parser.add_argument("--strength", type=float, default=1., help="発音の強さ（0〜1、既定 1）")
    parser.add_argument("--font", type=Path, help="文字を収録したローカルのフォント")
    parser.add_argument("--out", type=Path, required=True, help="新しい試写フォルダー")
    parser.add_argument("--quiet", action="store_true", help="進捗を省略")


def cue_movie_command(args, *, progress=None):
    from ..cue_movie import run

    if progress is None:
        progress = (lambda _: None) if args.quiet else _progress
    return run(args, progress)
