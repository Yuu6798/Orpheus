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
    render.add_argument("--backend", choices=["numpy", "numba"], default="numpy", help="計算に使う実装")
    render.add_argument("--reuse", type=Path, metavar="PREVIOUS", help="同じ入力のコマを前回の描画から写す")
    add("verify", "ref", "出力または凍結先を照合する").add_argument(
        "--spec", type=Path, help="元の入力とも照合する"
    )
    add("replay", "spec ref target", "別の場所に再生成し、全ファイルを比較する")
    add("freeze", "spec ref target", "再生成が一致した入力・出力・実装・依存ロックを保存する")
    return cli


def produce(command, design, folder, *, previous=None, backend="numpy"):
    if command == "render":
        from .render import render

        return render(design, folder, previous=previous, backend=backend)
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
    if command in contract.COMMANDS:
        make = produce
        if command == "render" and (ref := options.pop("reuse", None)) is not None:
            from .reuse import Previous

            make = partial(produce, previous=Previous(ref, options["target"]))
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
