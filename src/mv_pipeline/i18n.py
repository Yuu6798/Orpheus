"""画面とコマンドの案内の言葉。既定は日本語で、ORPHEUS_LANG=en のときだけ、訳のある文を英語にする。

訳は i18n_en.json に「日本語の原文 → 英語」で置く。訳の無い文は日本語のまま出し、消したり推測したりしない。
JSON の応答・記録・終了コードは言葉によらず同じ。
"""

import json
import os
import re
from functools import cache
from pathlib import Path

LANG_ENV = "ORPHEUS_LANG"


def language():
    value = os.environ.get(LANG_ENV, "").strip().lower()
    return "en" if re.fullmatch(r"en([-_.].*)?", value) else "ja"


@cache
def _catalog():
    return json.loads(Path(__file__).with_name("i18n_en.json").read_text(encoding="utf-8"))


def t(text, **values):
    """決まった文。values は {名前} に入る。"""
    found = _catalog()["text"].get(text, text) if language() == "en" else text
    return found.format(**values) if values else found


@cache
def _patterns():
    """{名前} を含む原文を、組み立て済みの文に当てる形にする。長い原文から先に試す。"""
    rows = []
    for source, target in sorted(_catalog()["text"].items(), key=lambda row: -len(row[0])):
        parts = re.split(r"(\{\w+\})", source)
        seen, pattern = set(), ""
        for part in parts:
            name = part[1:-1] if re.fullmatch(r"\{\w+\}", part) else None
            pattern += re.escape(part) if name is None else f"(?P={name})" if name in seen else f"(?P<{name}>.+?)"
            seen.add(name)
        rows.append((re.compile(pattern, re.S), target))
    return rows


def message(text):
    """もう組み立てた文（エラーなど）。訳のある原文と全体が合うときだけ置き換える。"""
    if language() == "ja" or not text:
        return text
    for pattern, target in _patterns():
        if found := pattern.fullmatch(text):
            return re.sub(r"\{(\w+)\}", lambda name: message(found[name[1]]), target)
    # 行ごとに組んだ文は、行ごとに見る
    return "\n".join(message(line) for line in text.split("\n")) if "\n" in text else text


def translate_parser(parser):
    """命令の案内（--help）。訳の無い項目は日本語か、もとからの英語のまま。引数の名前と動きは変えない。"""
    if language() == "ja":
        return parser
    if parser.description:
        parser.description = message(parser.description)
    for action in parser._actions:
        if isinstance(action.help, str):
            action.help = message(action.help)
        for shown in getattr(action, "_choices_actions", ()):
            shown.help = message(shown.help)
        if isinstance(action.choices, dict):
            for child in action.choices.values():
                translate_parser(child)
    return parser


def page(name, text):
    """画面の HTML かスクリプトの、決まった文を置き換える。長い原文から順に当てる。"""
    pages = _catalog()["pages"]
    table = {**pages["common"], **pages.get(name, {})}
    pattern = re.compile("|".join(re.escape(source) for source in sorted(table, key=len, reverse=True)) or r"(?!)")
    return pattern.sub(lambda found: table[found[0]], text)
