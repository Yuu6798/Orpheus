"""One-command fx lyric videos, with unreviewed inputs kept as previews."""

import argparse
from pathlib import Path

from ..io import PipelineError
from . import _progress, _require_fx


def _song_parser(commands):
    parser = commands.add_parser("song", help="手元の音源・歌詞・画像から MV を作る",
                                 description="音源と LRC・時刻表・テキストの歌詞、静止画から歌詞付き MV を作る。画面は orpheus-start、素材なしなら --demo で試す。")
    parser.add_argument("project", type=Path, help="新しい出力先か空のフォルダー")
    parser.add_argument("--demo", action="store_true", help="合成音と風景のデモを生成（歌声なし）")
    parser.add_argument("--from", dest="from_project", type=Path, metavar="PROJECT",
                        help="前の mv song の素材と設定を使い、新しい出力先に書き出す")
    parser.add_argument("--audio", type=Path, help="音源ファイル（WAV・MP3 など）")
    parser.add_argument("--lyrics", type=Path, help="UTF-8 の .lrc・.json、または試写用の .txt")
    parser.add_argument("--image", action="append", type=Path, help="静止画。複数枚は --image を繰り返す")
    parser.add_argument("--size", metavar="WxH", help="例 1280x720、720x1280。省略時は最初の画像の向きから選ぶ")
    parser.add_argument("--fps", type=int, help="1 秒あたりのコマ数（既定 24）")
    parser.add_argument("--font", type=Path, help="歌詞を収録したローカルのフォント")
    parser.add_argument("--motion", choices=("float", "impact", "echo", "still"), help="文字の出方（既定 float）")
    parser.add_argument("--anchor", choices=("upper", "center", "lower"), help="歌詞の位置（既定 lower）")
    parser.add_argument("--wrap", choices=("phrase", "char", "off"),
                        help="禁則を守って 3 段（縦画面は 5 段）まで折り返す。phrase は文節寄り、char は長さだけ。省略時は 2 段まで")
    parser.add_argument("--vertical", choices=("right", "center", "left", "off"), help="歌詞を縦書きにして、画面の右・中央・左に置く")
    parser.add_argument("--ruby", type=Path, metavar="JSON", help='ルビの表 [["永遠", "とわ"], ["空", "くう", 3], …]（3 番目は行の番号）')
    parser.add_argument("--karaoke", action=argparse.BooleanOptionalAction,
                        help="語の時刻（拡張 LRC・--words-output の JSON など）に合わせて色を左から流す")
    parser.add_argument("--harmony-lyrics", type=Path, metavar="FILE",
                        help="同時に歌う別のパートの .lrc か .json。主旋律の反対側に小さく置く")
    parser.add_argument("--bpm", type=float, help="0 秒を拍頭とする既知のテンポ。省略時は拍を照合しない")
    parser.add_argument("--reviewed", action="store_true", help="音源と歌詞時刻を確認した後に使う。省略時は試写版")
    parser.add_argument("--json", action="store_true", help="結果を JSON で表示")
    parser.add_argument("--quiet", action="store_true", help="進捗を省略")


def render_song(args, progress):
    if args.from_project and (args.demo or args.audio):
        raise PipelineError("--from は --demo、--audio と併用できません。別の音源なら新しく試写してください")
    if args.demo and (args.audio or args.lyrics or args.image or args.reviewed or args.bpm is not None):
        raise PipelineError("--demo は --audio、--lyrics、--image、--bpm、--reviewed と併用できません")
    if not args.demo and not args.from_project and not (args.audio and args.lyrics and args.image):
        raise PipelineError("音源 --audio、歌詞 --lyrics、静止画 --image を指定してください。素材なしで試すには --demo を使います")
    _require_fx()
    from .. import song, song_revision

    if args.from_project:
        args.from_project = song_revision.inherit(args)
    args.fps = 24 if args.fps is None else args.fps
    args.motion = args.motion or "float"
    args.anchor = args.anchor or "lower"
    if args.motion not in ("float", "impact", "echo", "still") or args.anchor not in ("upper", "center", "lower"):
        raise PipelineError("前の演出設定を読み取れません。--motion と --anchor を指定してください")
    for key in ("wrap", "vertical"):
        if getattr(args, key, None) == "off":
            setattr(args, key, None)
    if getattr(args, "wrap", None) not in (None, "phrase", "char") or getattr(args, "vertical", None) not in (None, "right", "center", "left"):
        raise PipelineError("前の字組みの設定を読み取れません。--wrap と --vertical を指定してください")
    if type(args.fps) is not int or not 1 <= args.fps <= 60:
        raise PipelineError("--fps は 1〜60 の整数にしてください")
    if args.bpm is not None and not (type(args.bpm) in (int, float) and 0 < args.bpm <= 600):
        raise PipelineError("--bpm は 0 より大きく 600 以下の数値にしてください")

    return song.run(args, progress)


def song_command(args):
    from ..song_performance import summary

    result = render_song(args, (lambda _: None) if args.quiet else _progress)
    if args.json:
        return result
    state = {"unreviewed": "試写版", "user_confirmed": "確認済み時刻の動画", "synthetic_fixture": "デモ（合成音・歌声なし）"}
    lines = [f"{state[result['review']]}  {result['video']}", f"試聴と時刻編集  {result['review_page']}",
             f"一覧画像  {result['sheet']}", f"歌詞時刻  {result['timings']}"]
    if args.from_project:
        background = "再利用" if result["reuse"]["background"] else "再描画"
        lines.append(f"背景は{background}、歌詞は {result['reuse']['lyric_frames']}/{result['frames']} コマを再利用しました。")
        lines.append(f"静止画 {result['reused_stills']} 枚は再圧縮を省いてコピーしました。")
    lines.append(summary(result["performance"]) + "（内訳は result.json）")
    lines += [f"注意  {note}" for part in (result["timing"], result.get("harmony", {})) for note in part.get("notes", [])]
    if result["omitted"]:
        lines.append("BPM が未指定のため拍の照合を省略しました。")
    if result.get("next"):
        lines.append(result["next"])
    return "\n".join(lines)
