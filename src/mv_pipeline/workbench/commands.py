"""既存の命令を画面の入力欄にする。欄は CLI の引数の定義から作り、別の定義を持たない。"""

import argparse
import shlex
from pathlib import Path

from .. import cli
from ..io import RecoveryError
from ..validate import require

# 画面の見出しごとの命令。前方一致で、下の EXCLUDED を除く。
GROUPS = (("動画を作る", ("song", "song-clip", "fx draft", "fx draft-copy", "fx quick", "cue-movie", "overlay", "layer")),
          ("時刻と発音", ("lyrics", "mora-draft", "cue-editor", "lipsync", "mouth-track", "lyric-motion", "gate")),
          ("fx のカットとタイムライン", ("fx",)), ("ダンス", ("dance",)), ("絵コンテ", ("story",)),
          ("点検と工程", ("inspect", "workflow", "handoff check", "handoff unpack", "sheet")),
          ("音源", ("audio",)), ("書き出しと整理", ("deliver", "export", "song-history", "archive plan", "archive list", "archive verify")))
# 外へ送る・ほかのプログラムやコードを指定して動かすものは、画面に出さない。CLI で明示したときだけ使う
EXCLUDED = {"fx legacy", "gate detect", "archive upload", "archive fetch", "archive send", "archive check-drive", "archive release",
            "archive bind", "archive seal", "archive unseal", "handoff run", "handoff request", "run-adapter"}
HIDDEN = {"--hooks", "--vlm", "--allow-send", "--vlm-packet", "--vlm-response", "--vlm-legacy-response", "--renderer", "--python",
          "--python-flags", "--adapter", "--crypt", "--json", "--quiet", "--brief"}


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


def _split(field, text):
    """1 行が 1 つの値。1 つの指定に値が並ぶ欄は空白で区切る（場所の並びだけは 1 行に 1 つ）。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not field["several"]:
        return [[line] for line in lines] if field["repeated"] else [[text.strip()]]
    if field["kind"] == "path" and not field["repeated"]:
        return [lines]
    try:
        groups = [shlex.split(line, posix=False) if field["kind"] == "path" else shlex.split(line) for line in lines]
    except ValueError as exc:
        raise ValueError(f"{field['option'] or field['name']}: 引用符を閉じてください") from exc
    return groups if field["repeated"] else [[part for group in groups for part in group]]


def arguments(command, values, folders):
    """入力欄の値から CLI の引数を作る。場所は許したフォルダーの中だけ。値の検査は CLI に任せる。"""
    entry = next((row for group in catalog() for row in group["commands"] if row["command"] == command), None)
    if entry is None:
        raise RecoveryError("画面から動かせない命令です。", code="INVALID_INPUT")
    require(isinstance(values, dict), "入力の形が違います")
    fields = {field["name"]: field for field in entry["fields"]}
    require(set(values) <= set(fields), "この命令に無い入力があります")

    def value(field, text):
        if field["kind"] == "path":
            return str(folders.find(text, missing=True))
        # 文字の欄に書いた絶対パスや .. でも、外へは出さない
        if field["kind"] == "text":
            for part in (text, text.partition("=")[2]):      # 名前=場所 の形も見る
                if part and (Path(part).is_absolute() or ".." in Path(part).parts):
                    folders.find(part, missing=True)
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
                converted = [value(field, part) for part in group]
                if option is None:
                    places.extend(converted)
                elif len(converted) == 1:
                    options.append(f"{option}={converted[0]}")     # 負の数や - で始まる値を、別の引数と取り違えない
                else:
                    options.extend((option, *converted))
    return [*command.split(), *options, *(("--", *places) if places else ())]
