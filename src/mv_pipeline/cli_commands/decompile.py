"""Command-line entry points for sparse video directions."""

from pathlib import Path

from . import _require_fx


def _decompile_parser(commands):
    p = commands.add_parser(
        "decompile",
        help="自作・許諾動画のカット、キメと背景を演出台帳にする",
        description="自作・許諾動画から再演用のカットとキメ、背景の演出台帳を作る",
    )
    p.add_argument("source", type=Path, help="一定 fps の動画")
    p.add_argument(
        "--category",
        required=True,
        choices=["self_rendered", "self_ai_storyboard", "licensed_reference"],
        help="自作、自作の生成絵コンテ、利用許諾済みの資料のいずれか",
    )
    p.add_argument("--creator-signature", required=True, help="作成者の署名。権利を確認した入力だけを使う")
    p.add_argument(
        "--starts", type=int, nargs="+", metavar="FRAME", help="0 から始まるショット始点の列。省略時は自動検出"
    )
    p.add_argument("--beats", type=Path, help="拍の秒数の配列 JSON。省略時は音声の強い立ち上がりを使う")
    p.add_argument("--marks", type=Path, help="確認済みのキメの関節と手足の面積を指定する JSON")
    p.add_argument("--out", type=Path, required=True, help="台帳を保存する新しいフォルダー")

    r = commands.add_parser("decompile-recast", help="演出台帳を別体格・別衣装で再演する")
    r.add_argument("ledger", type=Path, help="確認済みのキメとカメラを含む演出台帳のフォルダー")
    r.add_argument("take", type=Path, help="差し替え用の鎖を保存した Daedalus モデル")
    r.add_argument("profile", type=Path, help="体格、衣装、接写と前景の設定 JSON")
    r.add_argument("--out", type=Path, required=True, help="映像、深度と検査記録を保存する新しいフォルダー")
    r.add_argument("--backend", choices=["numpy", "numba"], default="numpy", help="描画に使う実装")
    for name, description in (
        ("terpsichore", "terpsichore のコマンド名または実行ファイルの絶対パス"),
        ("daedalus", "daedalus のコマンド名または実行ファイルの絶対パス"),
        ("aether", "aether のコマンド名または実行ファイルの絶対パス"),
    ):
        r.add_argument("--" + name, default=name, help=description)


def recast_command(args):
    _require_fx()
    from ..decompile.recast import recast
    from ..io import PipelineError

    try:
        return recast(
            args.ledger,
            args.take,
            args.profile,
            args.out,
            backend=args.backend,
            terpsichore=args.terpsichore,
            daedalus=args.daedalus,
            aether=args.aether,
        )
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise PipelineError(f"再演用の入力または出力が不正です。{exc}") from exc


def decompile_command(args):
    _require_fx()
    from ..decompile.ledger import extract

    return extract(
        args.source,
        args.out,
        category=args.category,
        signature=args.creator_signature,
        starts=args.starts,
        beats=args.beats,
        landmarks=args.marks,
    )
