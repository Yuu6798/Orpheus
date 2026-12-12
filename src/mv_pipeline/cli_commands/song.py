"""One-command fx lyric videos, with unreviewed inputs kept as previews."""

import math
from pathlib import Path

from . import _progress, _require_fx
from ..io import PipelineError


def _song_parser(commands):
    parser = commands.add_parser("song", help="手元の音源・歌詞・画像から MV を作る",
                                 description="音源と LRC・時刻表・テキストの歌詞、静止画から歌詞付き MV を作る。まずは --demo で試す。")
    parser.add_argument("project", type=Path, help="新しい出力先か空のフォルダー")
    parser.add_argument("--demo", action="store_true", help="合成音と風景のデモを生成（歌声なし）")
    parser.add_argument("--audio", type=Path, help="音源ファイル（WAV・MP3 など）")
    parser.add_argument("--lyrics", type=Path, help="UTF-8 の .lrc・.json、または試写用の .txt")
    parser.add_argument("--image", action="append", type=Path, help="静止画。複数枚は --image を繰り返す")
    parser.add_argument("--size", metavar="WxH", help="例 1280x720、720x1280。省略時は最初の画像の向きから選ぶ")
    parser.add_argument("--fps", type=int, default=24, help="1 秒あたりのコマ数（既定 24）")
    parser.add_argument("--font", type=Path, help="歌詞を収録したローカルのフォント")
    parser.add_argument("--motion", choices=("float", "impact", "echo", "still"), default="float", help="文字の出方")
    parser.add_argument("--anchor", choices=("upper", "center", "lower"), default="lower", help="歌詞の位置")
    parser.add_argument("--bpm", type=float, help="0 秒を拍頭とする既知のテンポ。省略時は拍を照合しない")
    parser.add_argument("--reviewed", action="store_true", help="音源と歌詞時刻を確認した後に使う。省略時は試写版")
    parser.add_argument("--json", action="store_true", help="結果を JSON で表示")
    parser.add_argument("--quiet", action="store_true", help="進捗を省略")


def song_command(args):
    if args.demo and (args.audio or args.lyrics or args.image or args.reviewed or args.bpm is not None):
        raise PipelineError("--demo は --audio、--lyrics、--image、--bpm、--reviewed と併用できません")
    if not args.demo and not (args.audio and args.lyrics and args.image):
        raise PipelineError("音源 --audio、歌詞 --lyrics、静止画 --image を指定してください。素材なしで試すには --demo を使います")
    if not 1 <= args.fps <= 60:
        raise PipelineError("--fps は 1〜60 の整数にしてください")
    if args.bpm is not None and not (math.isfinite(args.bpm) and 0 < args.bpm <= 600):
        raise PipelineError("--bpm は 0 より大きく 600 以下の数値にしてください")
    _require_fx()
    from .. import song

    result = song.run(args, (lambda _: None) if args.quiet else _progress)
    if args.json:
        return result
    state = {"unreviewed": "試写版", "user_confirmed": "確認済み時刻の動画", "synthetic_fixture": "デモ（合成音・歌声なし）"}
    lines = [f"{state[result['review']]}  {result['video']}", f"試聴と時刻編集  {result['review_page']}",
             f"一覧画像  {result['sheet']}", f"歌詞時刻  {result['timings']}"]
    if result["omitted"]:
        lines.append("BPM が未指定のため拍の照合を省略しました。")
    if result.get("next"):
        lines.append(result["next"])
    return "\n".join(lines)
