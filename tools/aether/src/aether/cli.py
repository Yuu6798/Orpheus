"""One machine-readable result. 0 success, 1 replay mismatch, 2 invalid input."""

import argparse
import sys
from functools import partial
from pathlib import Path
from zipfile import BadZipFile


def parser():
    cli = argparse.ArgumentParser(prog="aether", description="CPU でガウシアンの背景と動く人物を描く")
    if __package__:
        from . import __version__

        cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="command", required=True)

    def add(name, args, help_text):
        cmd = commands.add_parser(name, help=help_text)
        for arg in args.split():
            cmd.add_argument(arg, type=Path, metavar="DIR" if arg == "target" else arg.upper())
        return cmd

    add("demo", "target", "合成素材を作り、描画・検証・再生成を試す")
    add("bake", "spec target", "人物の塗膜と変形情報を粒子に移す")
    add("stage", "spec target", "背景と遮蔽深度、照明のキーを書き出す")
    render = add("render", "spec target", "背景・人物・効果を同じ空間で描く")
    render.add_argument("--jobs", type=int, default=1, help="4 コマの組を処理する並列数（既定 1）")
    render.add_argument("--backend", choices=["numpy", "numba"], default="numpy", help="計算に使う実装")
    render.add_argument("--reuse", type=Path, metavar="PREVIOUS", help="同じ入力のコマを前回の描画から写す")
    flow = add("keyflow", "spec target", "描画設定から表面投影で試写する。既存の原画と深度の中割りにも対応")
    flow.add_argument("--jobs", type=int, default=1, help="試写の原画描画または既存原画の中割りの並列数（既定 1）")
    flow.add_argument(
        "--reuse", type=Path, metavar="PREVIOUS", help="両端の色・深度と投影点が同じ区間を検証して引き継ぐ"
    )
    shot = commands.add_parser("shot", help="画角と余白の指定からカメラの連番を作る")
    shot.add_argument("spec", type=Path, metavar="SHOT")
    shot.add_argument("target", type=Path, metavar="CAMERAS")
    laplace = add("laplace", "spec target", "動く人物を、光を前後のコマから予測して検算しながら描く")
    laplace.add_argument("--against", type=Path, metavar="REF", help="前回の出力と同じになるか、全コマを比べる")
    laplace.add_argument("--proof", type=int, default=0, help="このコマ数だけ、全部を計算した絵との差を測る")
    laplace.add_argument("--frames", type=int, nargs="+", metavar="T", help="このコマだけを描く（下見用）")
    preview = add("preview", "spec target", "代表コマの背景・塗膜・合成結果を比較する")
    selection = preview.add_mutually_exclusive_group()
    selection.add_argument("--frames", type=int, help="等間隔に選ぶコマ数（既定 4）")
    selection.add_argument("--t", type=int, nargs="+", dest="select_t", help="カメラの T を表示順に指定")
    preview.add_argument("--overlay", type=Path, action="append", dest="overlays", help="差分 JSON を順番に重ねる")
    preview.add_argument("--scale", type=float, default=1.0, help="画像の倍率（0 より大きく 1 以下）")
    preview.add_argument("--layers", choices=("scene", "materials", "film"), nargs="+", help="出力する列と順序")
    add("verify", "ref", "出力または凍結先を照合する").add_argument(
        "--spec", type=Path, help="元の入力とも照合する"
    )
    add("replay", "spec ref target", "別の場所に再生成し、全ファイルを比較する")
    add("freeze", "spec ref target", "再生成が一致した入力・出力・実装・依存ロックを保存する")
    return cli


def produce(command, design, folder, *, previous=None, backend="numpy", jobs=1):
    if command == "preview":
        from .preview import produce_preview

        return produce_preview(design, folder)
    if command == "render":
        from .render import render

        return render(design, folder, previous=previous, backend=backend, jobs=jobs)
    if command == "bake":
        from .bake import bake

        return bake(design, folder)
    if command == "stage":
        from .stage import stage

        return stage(design, folder)
    raise ValueError(f"unknown operation: {command}")


def dispatch(command, **options):
    from . import contract

    if command == "demo":
        from .demo import demo

        return demo(produce=produce, **options)
    if command == "shot":
        from .shot import compile_shot

        return compile_shot(**options)
    if command == "keyflow":
        contract.backend_info("numba")
        from .keyframes import interpolate

        return interpolate(**options)
    if command == "laplace":
        from .contract import backend_info

        backend_info("numba")
        from .laplace.run import run

        return run(**options)
    if command == "preview":
        from .preview import preview

        return preview(produce=produce, **options)
    if command in contract.COMMANDS:
        make = produce
        if command == "render":
            from .reuse import Previous

            ref = options.pop("reuse", None)
            previous = None if ref is None else Previous(ref, options["target"])
            make = partial(produce, previous=previous, jobs=options.pop("jobs", 1))
        return contract.build(command, produce=make, **options)
    if command == "verify":
        return contract.verify(**options)
    if command == "replay":
        return contract.replay(produce=produce, **options)
    if command == "freeze":
        return contract.freeze(produce=produce, **options)
    raise ValueError(f"unknown operation: {command}")


def main(argv=None):
    opts = vars(parser().parse_args(argv))
    if opts["command"] in ("keyflow", "render", "verify", "freeze", "replay"):
        from .workers import single_thread

        with single_thread():
            return _execute(opts)
    return _execute(opts)


def _execute(opts):
    from .contract import canonical

    command = opts.pop("command")
    try:
        result = dispatch(command, **opts)
        ok = result.get("technical_pass", True)
        print(canonical(dict(command=command, ok=ok, **result)))
        return 0 if ok else 1
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        ArithmeticError,
        RuntimeError,
        BadZipFile,
        EOFError,
    ) as exc:
        print(canonical(dict(command=command, ok=False, accepted=False, error=str(exc))), file=sys.stderr)
        return 2
