"""手元で開く HTML を 1 つのファイルに組み立てる。スクリプトの部品もここでまとめ、外の場所は参照しない。"""

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent / "ui"
_IMPORT = re.compile(r'^import \{[^}]*\} from "\./([\w-]+)\.mjs";\n', re.M)


def script(name, seen=None):
    """name.mjs と、そこから読む ./部品.mjs を、読む順に 1 つの文にする。"""
    seen = set() if seen is None else seen
    seen.add(name)
    text = (HERE / f"{name}.mjs").read_text(encoding="utf-8")
    parts = [script(found, seen) for found in _IMPORT.findall(text) if found not in seen]
    return "".join([*parts, _IMPORT.sub("", text)])


def fingerprint(value):
    """入力の指紋。ブラウザに残した編集を、同じ入力の画面だけに戻すために使う。"""
    text = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def build(name, data):
    """name.html に部品とデータを入れる。歌詞などの利用者の文字は JSON にだけ入り、実行する文や HTML には入らない。"""
    from . import i18n

    template = (HERE / f"{name}.html").read_text(encoding="utf-8")
    code = script(name)
    if i18n.language() != "ja":
        template, code = i18n.page(name, template), i18n.page(name, code)
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/* ORPHEUS_SCRIPT */", code, 1).replace("__ORPHEUS_DATA__", payload, 1)
