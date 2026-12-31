"""既存の命令を画面の入力欄にする。欄は CLI の引数の定義から作り、別の定義を持たない。"""

import argparse
import os
import re
import shlex
from pathlib import Path

from .. import cli
from ..io import RecoveryError
from ..validate import require

# 画面の見出しごとの命令。前方一致で、下の EXCLUDED を除く。
GROUPS = (("動画を作る", ("song", "song-clip", "fx draft", "fx draft-copy", "fx quick", "cue-movie", "overlay", "layer")),
          ("時刻と発音", ("lyrics", "mora-draft", "cue-editor", "lipsync", "mouth-track", "lyric-motion", "gate")),
          ("fx のカットとタイムライン", ("fx",)), ("ダンス", ("dance",)), ("絵コンテ", ("story", "decompile", "decompile-score", "decompile-recast")),
          ("点検と工程", ("inspect", "workflow", "handoff check", "handoff unpack", "sheet")),
          ("音源", ("audio",)), ("書き出しと整理", ("deliver", "export", "song-history", "archive plan", "archive list", "archive verify")))
# 外へ送る・ほかのプログラムやコードを指定して動かすものは、画面に出さない。CLI で明示したときだけ使う
EXCLUDED = {"fx legacy", "gate detect", "archive upload", "archive fetch", "archive send", "archive check-drive", "archive release",
            "archive bind", "archive seal", "archive unseal", "handoff run", "handoff request", "run-adapter"}
HIDDEN = {"--hooks", "--vlm", "--allow-send", "--vlm-packet", "--vlm-response", "--vlm-legacy-response", "--renderer", "--python",
          "--python-flags", "--adapter", "--crypt", "--json", "--quiet", "--brief", "--terpsichore", "--daedalus", "--aether"}


def _leaves(parser, path=()):
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not subs:
        yield " ".join(path), parser
    for action in subs:
        for name, child in action.choices.items():
            yield from _leaves(child, (*path, name))


def _summary(parser, path):
    """--help の一覧に出る 1 行。"""
    node, text = parser, ""
    for name in path.split():
        action = next(a for a in node._actions if isinstance(a, argparse._SubParsersAction))
        text = next((c.help or "" for c in action._choices_actions if c.dest == name), "")
        node = action.choices[name]
    return text


def _field(action):
    option = next((o for o in action.option_strings if o.startswith("--")), None)
    if isinstance(action, argparse.BooleanOptionalAction):
        kind = "switch"
    elif action.nargs == 0:
        kind = "flag"
    elif action.choices is not None:
        kind = "choice"
    elif action.type is Path:
        kind = "path"
    else:
        kind = "number" if action.type in (int, float) else "text"
    repeated = isinstance(action, argparse._AppendAction)
    several = action.nargs in ("*", "+") or type(action.nargs) is int
    default = action.default if isinstance(action.default, (str, int, float)) and not isinstance(action.default, bool) else None
    names = action.metavar if isinstance(action.metavar, tuple) else None
    return {"name": action.dest, "option": option, "kind": kind, "required": bool(action.required), "several": several, "repeated": repeated,
            "count": action.nargs if type(action.nargs) is int else None, "names": list(names) if names else None,
            "help": (action.help or "").replace("%%", "%") if action.help != argparse.SUPPRESS else "",
            "choices": [str(c) for c in action.choices] if action.choices is not None else None,
            "default": default if default != argparse.SUPPRESS else None}


def catalog():
    """見出しごとの命令と入力欄。"""
    parser = cli.parser()
    leaves = {path: child for path, child in _leaves(parser) if path not in EXCLUDED}
    result, used = [], set()
    for title, prefixes in GROUPS:
        rows = []
        for path in (path for prefix in prefixes for path in leaves if path == prefix or path.startswith(prefix + " ")):
            child = leaves[path]
            if path in used:
                continue
            used.add(path)
            actions = [a for a in child._actions if a.dest != "help" and not HIDDEN & set(a.option_strings)]
            rows.append({"command": path, "help": _summary(parser, path), "fields": [_field(a) for a in actions]})
        result.append({"title": title, "commands": rows})
    return result


def _words(line):
    """空白で区切る。引用符は効かせ、\\ は Windows の場所の区切りとしてそのまま残す。"""
    words = shlex.shlex(line, posix=True, punctuation_chars=False)
    words.whitespace_split, words.commenters, words.escape = True, "", ""
    return list(words)


def _split(field, text):
    """1 行が 1 つの値。1 つの指定に値が並ぶ欄は空白で区切る（場所の並びだけは 1 行に 1 つ）。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not field["several"]:
        return [[line] for line in lines] if field["repeated"] else [[text.strip()]]
    if field["kind"] == "path" and not field["repeated"]:
        return [lines]
    try:
        groups = [_words(line) for line in lines]
    except ValueError as exc:
        raise ValueError(f"{field['option'] or field['name']}: 引用符を閉じてください") from exc
    return groups if field["repeated"] else [[part for group in groups for part in group]]


def _inside(text, folders):
    """文字の値でも、場所として読まれうる部分（名前=場所、場所@見方、場所:行、コンマ区切り）は外へ出さない。"""
    pieces = [text, text.partition("=")[2], *re.split(r"[=,@]", text)]
    for piece in {part.strip() for whole in pieces for part in (whole, whole[:max(whole.rfind(":"), 0)])}:
        path = Path(piece)
        if os.name == "nt" and ":" in str(path).removeprefix(path.drive if re.match(r"[A-Za-z]:", piece) else ""):
            continue                               # 0:30 や xfade:0.5。Windows の場所の名前には使えない
        folders.hold(piece)


def _error(message):
    raise RecoveryError(f"この入力では動かせません: {message}", code="INVALID_INPUT")


def _parsers(parser):
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _parsers(child)


def _values(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _values(item)
    elif isinstance(value, (str, Path)):
        yield value


def verify(argv, folders):
    """実行の直前の最後の関門。CLI と同じ解析で読み直し、画面に出さない命令と引数、外の場所が無いことを確かめて返す。"""
    parser = cli.parser()
    for item in _parsers(parser):
        item.error = _error
    leaf, used = parser, []
    for word in argv:
        subs = next((a for a in leaf._actions if isinstance(a, argparse._SubParsersAction)), None)
        if subs is None:
            break
        if word not in subs.choices:
            _error(word)
        leaf = subs.choices[word]
        used.append(word)
    offered = {row["command"] for group in catalog() for row in group["commands"]}
    if " ".join(used) not in offered:
        raise RecoveryError("画面から動かせない命令です。", code="INVALID_INPUT")
    # 検査用のパーサーだけで既定値を省く。既定の名前と同じ値を明示した場合も見落とさない。
    hidden = [a for a in leaf._actions if HIDDEN & set(a.option_strings)]
    for action in hidden:
        action.default = argparse.SUPPRESS
    try:
        given = vars(parser.parse_args(argv))
    except SystemExit:                             # --help など。命令としては何もしない
        _error(" ".join(argv))
    for action in leaf._actions:
        if action in hidden and action.dest in given:
            raise RecoveryError(f"画面からは使えない指定です: {action.option_strings[-1]}", code="PERMISSION_DENIED")
        value = given.get(action.dest, action.default)
        if value is action.default or value == action.default:
            continue                               # 命令が決めた値で、画面からの値ではない
        for part in _values(value):
            if isinstance(part, Path):
                folders.hold(part)
            elif action.choices is None:
                _inside(part, folders)
    return argv


def arguments(command, values, folders):
    """入力欄の値から CLI の引数を作る。場所は許したフォルダーの中だけ。値の範囲の検査は CLI に任せる。"""
    entry = next((row for group in catalog() for row in group["commands"] if row["command"] == command), None)
    if entry is None:
        raise RecoveryError("画面から動かせない命令です。", code="INVALID_INPUT")
    require(isinstance(values, dict), "入力の形が違います")
    fields = {field["name"]: field for field in entry["fields"]}
    require(set(values) <= set(fields), "この命令に無い入力があります")

    def value(field, text, alone):
        if field["kind"] == "path":
            return str(folders.find(text, missing=True))
        if field["kind"] == "number":
            try:
                float(text)
            except ValueError as exc:
                raise ValueError(f"{field['option'] or field['name']}: 数で入れてください: {text}") from exc
            return text
        # 値が並ぶ欄では、- で始まる値を CLI が別の引数と読む
        require(alone or not text.startswith("-"), f"{field['option'] or field['name']}: - で始まる値は使えません: {text}")
        if field["kind"] == "text":
            _inside(text, folders)
        return text

    options, places = [], []
    for name, field in fields.items():
        given = values.get(name)
        if given is None or given == "" or given is False:
            continue
        option = field["option"]
        if field["kind"] == "flag":
            options.append(option)
        elif field["kind"] == "switch":
            options.append(option if given in (True, "on") else "--no-" + option.removeprefix("--"))
        else:
            for group in _split(field, str(given)):
                converted = [value(field, part, len(group) == 1) for part in group]
                if option is None:
                    places.extend(converted)
                elif len(converted) == 1:
                    options.append(f"{option}={converted[0]}")     # 負の数や - で始まる値を、別の引数と取り違えない
                else:
                    options.extend((option, *converted))
    return [*command.split(), *options, *(("--", *places) if places else ())]
