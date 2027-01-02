"""One machine-readable result. 0 success, 1 replay mismatch, 2 invalid input."""

import argparse
import difflib
import json
import os
import re
import sys
from pathlib import Path
from zipfile import BadZipFile


def parser(parser_class=argparse.ArgumentParser):
    cli = parser_class(prog="aether", description="CPU でガウシアンの背景と動く人物を描く")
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
    flow.add_argument(
        "--inspect-tiles",
        action="store_true",
        help="中割りコマの16x16検査タイル上位5%%座標を tiles.json に記録する（画像非改変）",
    )
    shot = commands.add_parser("shot", help="画角と余白の指定からカメラの連番を作る")
    shot.add_argument("spec", type=Path, metavar="SHOT")
    shot.add_argument("target", type=Path, metavar="CAMERAS")
    laplace = add("laplace", "spec target", "動く人物を、光を前後のコマから予測して検算しながら描く")
    laplace.add_argument("--against", type=Path, metavar="REF", help="前回の出力と同じになるか、全コマを比べる")
    laplace.add_argument("--proof", type=int, default=0, help="このコマ数だけ、全部を計算した絵との差を測る")
    laplace.add_argument("--frames", type=int, nargs="+", metavar="T", help="このコマだけを描く（下見用）")
    storm = add("storm", "spec target", "1 枚のきっかけ表から 3 層ハイブリッド嵐舞台・光・物理効果音を描く")
    storm.add_argument("--frames", type=int, nargs="+", metavar="T", help="このコマだけを描く（下見・区間分割用）")
    storm.add_argument(
        "--backend",
        choices=["auto", "cpu", "opengl"],
        default="auto",
        help="描画に使う実装（既定 auto: GPU が無ければ決定論 CPU へ自動切替）",
    )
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
    from .api import produce as _produce

    return _produce(command, design, folder, previous=previous, backend=backend, jobs=jobs)


def dispatch(command, **options):
    from .api import dispatch as _dispatch

    return _dispatch(command, produce_fn=produce, **options)


class _AgentParser(argparse.ArgumentParser):
    """Subparsers inherit the class, including argument conversion and required-field errors."""

    def error(self, message):
        raise _AgentArgError(message)

    def _print_message(self, message, file=None):
        # argparse's explicit --help and --version requests bypass the command handler.
        if message:
            print(json.dumps({"ok": True, "command": self.prog, "result": {"text": message.strip()}}))


class _AgentArgError(Exception):
    pass


def _agent_arg_details(root, argv, message):
    active = root
    for token in argv:
        for action in active._actions:
            if isinstance(action, argparse._SubParsersAction) and token in action.choices:
                active = action.choices[token]
                break
    options = [opt for a in active._actions for opt in a.option_strings if opt not in ("--help", "-h")]
    bad = []
    if match := re.search(r"unrecognized arguments:\s*(.+)$", message):
        bad = [t.split("=", 1)[0] for t in match.group(1).split() if t.startswith("-")]
    candidates = list(
        dict.fromkeys(c for t in bad for c in difflib.get_close_matches(t, options, n=3, cutoff=0.45))
    )
    details: dict[str, object] = {"invalid_tokens": bad} if bad else {}
    if candidates:
        details["candidates"] = candidates
        details["fix_hint"] = f"有効な候補: {', '.join(candidates)}"
    return details


def main(argv=None):
    agent = os.environ.get("ORPHEUS_AGENT", "").strip().lower() in {"1", "true", "yes", "on"}
    raw = list(sys.argv[1:] if argv is None else argv)
    cli = parser(_AgentParser) if agent else parser()
    try:
        opts = vars(cli.parse_args(raw))
    except _AgentArgError as err:
        payload = {
            "ok": False,
            "error": {
                "code": "ARGUMENT_ERROR",
                "message": str(err),
                "details": _agent_arg_details(cli, raw, str(err)),
                "retryable": True,
            },
        }
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 2
    return _execute(opts, agent=agent)


def _execute(opts, *, agent=False):
    from .api import execute
    from .contract import canonical

    command = opts.pop("command")
    try:
        result = execute(command, produce_fn=produce, **opts)
        ok = result.get("technical_pass", True)
        payload = (
            dict(ok=ok, command=f"aether {command}", result=result)
            if agent
            else dict(ok=ok, command=command, **result)
        )
        print(canonical(payload))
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
        if agent:
            error = dict(
                code="TOOL_ERROR", message=str(exc), details={"command": f"aether {command}"}, retryable=False
            )
            print(canonical(dict(ok=False, error=error)), file=sys.stderr)
        else:
            print(canonical(dict(ok=False, command=command, error=str(exc), accepted=False)), file=sys.stderr)
        return 2
