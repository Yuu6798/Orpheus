"""One command, one line of JSON. Exit code 0 when everything passes, 1 when a gate fails, 2 when it cannot be done."""

import argparse
import difflib
import json
import os
import re
import sys
from pathlib import Path

# Kept readable without package context, so that orpheus_catalog can look at this file alone.
HOME = dict(demo="demo", build="api", verify="gates", replay="api", freeze="api", preview="preview")


def parser(parser_class=argparse.ArgumentParser):
    cli = parser_class(prog="athena", description="疾走・着地・刀・槍・被弾の動きを、譜面から決定論的に計算する")
    if __package__:  # The Orpheus catalog also inspects this file in isolation.
        from . import __version__

        cli.add_argument("--version", action="version", version=__version__)
    cmds = cli.add_subparsers(dest="command", required=True)

    def command(name, args, help_text):
        sub = cmds.add_parser(name, help=help_text)
        for arg in args.split():
            sub.add_argument(arg, type=Path, metavar="DIR" if arg == "target" else arg.upper())
        return sub

    command("demo", "target", "内蔵の譜面（6 秒の刀の動き）を計算する")
    b = command("build", "score target", "信頼できる譜面（.py は実行される。.json も可）から動きを計算して書き出す")
    b.add_argument(
        "--bind", action="append", metavar="[ACTOR=]PATH",
        help="キャラクターの骨格（daedalus の take、skeleton.json、bind.npz）。名前を省くと最初の演者。繰り返し可",
    )  # fmt: skip
    b.add_argument("--fit-weapons", action="store_true", help="武器の長さを、演者の腕の長さに合わせる")
    v = command("verify", "take", "書き出したファイルを照合し、実際の動きから全部の検査を測り直す")
    v.add_argument("--strict", action="store_true", help="測れなかった検査があれば不合格にする")
    command("replay", "take target", "凍結した譜面からもう一度計算し、全ファイルをバイト単位で照合する")
    command("freeze", "take target", "再計算が一致した動きを、エンジンと lock ごと保存する")
    p = command("preview", "take target", "動きを並べた絵（PNG）か、全コマの連番を描く")
    p.add_argument("--frames", type=int, nargs="+", metavar="N", help="描くコマ（0 始まり）。省略時は見せ場")
    p.add_argument(
        "--view", choices=["quarter", "front", "side", "back", "top"], default="quarter", help="見る向き"
    )
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), help="1 枚の大きさ（画素）")
    p.add_argument("--sequence", action="store_true", help="カメラが静かに追う全コマの PNG をフォルダーに書く")
    return cli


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
    return _invoke(opts, agent=agent)


def _invoke(opts, *, agent=False):
    from .api import execute
    from .contract import canonical, plain

    command = opts.pop("command")
    try:
        result = plain(execute(command, **opts))
        ok = result.get("technical_pass", True)
        payload = (
            dict(ok=ok, command=f"athena {command}", result=result)
            if agent
            else dict(ok=ok, command=command, **result)
        )
        print(canonical(payload))
        return 0 if ok else 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError, OverflowError) as exc:
        if agent:
            error = dict(
                code="TOOL_ERROR", message=str(exc), details={"command": f"athena {command}"}, retryable=False
            )
            print(canonical(dict(ok=False, error=error)), file=sys.stderr)
        else:
            print(canonical(dict(ok=False, command=command, error=str(exc), accepted=False)), file=sys.stderr)
        return 2
