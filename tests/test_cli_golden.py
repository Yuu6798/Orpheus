"""mv の CLI の金型（リファクタリングの安全網）: 全部のサブコマンドの help と引数の表を、tests/data/cli_golden_mv.txt と比べる。

help は COLUMNS を広く固定して、折り返さずに比べる（折り返しの位置は Python の版で違う）。引数の表には、help に出ない型・既定値・
const も並べる。並びは登録の順（help の並びと同じ）。CLI を意図して変えたときは、環境変数 ORPHEUS_UPDATE_GOLDEN=1 で走らせて
金型を書き直し、差分を確かめてからコミットする。"""
import argparse
import difflib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mv_pipeline import cli

GOLDEN = Path(__file__).parent / "data" / "cli_golden_mv.txt"


def _parsers(parser, path):
    """(コマンドの道, parser) を、登録の順に深さ優先で。"""
    yield path, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                yield from _parsers(sub, f"{path} {name}")


def _row(action):
    """引数 1 つの表の行（JSON 1 行）。サブコマンドの choices は名前だけ。nargs が * の位置引数の required は出さない
    （Python 3.12 までは True、3.13 からは False。どちらも空の並びを受け付けるので、振る舞いは同じ）。"""
    choices = list(action.choices) if isinstance(action, argparse._SubParsersAction) else action.choices
    starred = not action.option_strings and action.nargs == argparse.ZERO_OR_MORE
    return json.dumps({"options": action.option_strings, "dest": action.dest, "action": type(action).__name__,
                       "nargs": action.nargs, "const": action.const, "default": action.default,
                       "type": getattr(action.type, "__name__", action.type), "choices": choices,
                       "required": None if starred else action.required, "metavar": action.metavar}, ensure_ascii=False, default=str)


def golden_text(parser, name):
    return "".join(f"==== {path}\n{sub.format_help()}---- arguments\n" + "".join(f"{_row(a)}\n" for a in sub._actions)
                   for path, sub in _parsers(parser, name))


def test_overview_lists_each_real_command_once_and_starts_with_a_demo():
    import unicodedata

    from mv_pipeline.cli_help import OVERVIEW

    parser = cli.parser()
    assert cli.parser(response_json=True).format_help() == parser.format_help()
    commands, = (action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    lines = OVERVIEW.splitlines()
    entries = [line.split()[0] for line in lines if line.startswith("  ") and line[2].islower()]
    assert sorted(entries) == sorted(commands.choices)
    assert entries[:2] == ["song", "song-history"]
    assert "--demo" in "\n".join(lines[:5])
    for line in lines:
        assert sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in line) <= 80


def test_every_mv_command_matches_the_golden(monkeypatch):
    monkeypatch.setenv("COLUMNS", "1000")
    text = golden_text(cli.parser(), "mv")
    if os.environ.get("ORPHEUS_UPDATE_GOLDEN") == "1":
        GOLDEN.write_text(text, encoding="utf-8", newline="\n")
        pytest.skip(f"金型を書き直した: {GOLDEN}")
    expected = GOLDEN.read_text(encoding="utf-8")
    if text != expected:
        diff = "".join(difflib.unified_diff(expected.splitlines(True), text.splitlines(True), "金型", "いまの CLI", n=1))
        pytest.fail(f"mv の CLI が金型と違います（意図した変更なら ORPHEUS_UPDATE_GOLDEN=1 で書き直す）:\n{diff[:20000]}")
    assert text.count("\n==== ") + 1 >= 70         # サブコマンドを全部たどっている（いまは mv を含めて 76）


def test_the_module_entry_point_uses_the_same_parser(monkeypatch):
    """`python -m mv_pipeline.cli`（mv.exe の代わりの入口）も同じ parser を使い、同じ help を出す。"""
    env = {**os.environ, "COLUMNS": "1000", "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run([sys.executable, "-m", "mv_pipeline.cli", "--help"], capture_output=True, text=True, encoding="utf-8",
                               env=env, check=True)
    monkeypatch.setenv("COLUMNS", "1000")
    assert completed.stdout == cli.parser().format_help()
