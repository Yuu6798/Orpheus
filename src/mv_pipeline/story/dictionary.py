"""User word lists for lyric spelling suggestions. The content stays out of reports; only its fingerprint is recorded."""

import csv
import hashlib
import re
from collections import defaultdict
from importlib import metadata
from pathlib import Path

from ..io import PipelineError
from ..validate import require

SPAN, LONGEST = 12, 60
_KANA = re.compile("[ぁ-ゖー]+")
_KANJI = re.compile("[一-龯々]")
_HIRAGANA = str.maketrans({i: i - 96 for i in range(0x30A1, 0x30F7)})
_LIMIT = 500_000
_IDS = 1316  # IPADIC 2.7.0 context IDs, as bundled with Janome
# Short part-of-speech names used by input-method exports, as IPADIC categories.
_POS = {
    "名詞": "名詞,一般,*,*",
    "普通名詞": "名詞,一般,*,*",
    "サ変名詞": "名詞,サ変接続,*,*",
    "名詞サ変": "名詞,サ変接続,*,*",
    "形動名詞": "名詞,形容動詞語幹,*,*",
    "固有名詞": "名詞,固有名詞,一般,*",
    "人名": "名詞,固有名詞,人名,一般",
    "姓": "名詞,固有名詞,人名,姓",
    "名": "名詞,固有名詞,人名,名",
    "地名": "名詞,固有名詞,地域,一般",
    "組織": "名詞,固有名詞,組織,*",
    "副詞": "副詞,一般,*,*",
}


def _decode(path):
    raw = Path(path).read_bytes()
    try:
        body = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeError as err:
        raise PipelineError(f"{Path(path).name}: 辞書は UTF-8 か BOM 付き UTF-16 で保存してください") from err
    require("\0" not in body, f"{Path(path).name}: 辞書はテキストの CSV か TSV です")
    return body, hashlib.sha256(raw).hexdigest()


def _number(value, label, low, high):
    if value.strip() in ("", "-1") and low == 0:
        return None
    try:
        number = int(value)
    except ValueError as err:
        raise PipelineError(f"{label}は整数です: {value[:20]}") from err
    require(low <= number <= high, f"{label}は {low}〜{high} です（IPADIC の番号）: {number}")
    return number


def _row(cells, kind, where):
    """(表記, 左 ID, 右 ID, コスト, 品詞, 原形, 活用形, よみ)。ID の None は品詞から決める。"""
    left = right = None
    if kind == "ipadic":
        word = cells[0]
        left = _number(cells[1], where + "左文脈 ID", 0, _IDS - 1)
        right = _number(cells[2], where + "右文脈 ID", 0, _IDS - 1)
        cost = _number(cells[3], where + "コスト", -32768, 32767)
        pos, form, base, kana = ",".join(cells[4:8]), cells[9], cells[10], cells[11]
    else:
        word, name, kana = cells if kind == "simple" else (cells[1], cells[2] if len(cells) > 2 else "", cells[0])
        # An unknown name is kept as a noun instead of guessing an inflection.
        cost, pos, form, base = 3000, _POS.get(name.strip(), "名詞,一般,*,*"), "*", word
    require(word and word == word.strip() and not re.search(r"[\x00-\x1f]", word), where + "表記が空か、余分な空白があります")
    require(len(word) <= LONGEST and len(kana) <= LONGEST, where + f"表記とよみは {LONGEST} 文字までです")
    reading = kana.strip().translate(_HIRAGANA)
    require(_KANA.fullmatch(reading), where + f"よみはひらがなかカタカナです: {kana[:20]}")
    return word, left, right, cost, pos, base, form, reading


def read(path):
    """(行の一覧, 記録)。IPADIC 形式の 13 列 CSV、表記・品詞・よみの 3 列 CSV、よみ<TAB>表記[<TAB>品詞] の TSV。"""
    path = Path(path)
    body, digest = _decode(path)
    numbered = [(n, s) for n, s in enumerate(body.splitlines(), 1) if s.strip()]
    lines = [(n, s) for n, s in numbered if not s.startswith("#") and not (s.startswith("!") and "," not in s)]
    require(lines, f"{path.name}: 語がありません")
    require(len(lines) <= _LIMIT, f"{path.name}: 語は {_LIMIT:,} 件までです")
    tabs = "\t" in lines[0][1]
    kind, rows, nouns = None, [], set()
    for number, line in lines:
        where = f"{path.name} {number} 行目: "
        try:
            cells = line.split("\t") if tabs else next(csv.reader([line], strict=True))
        except csv.Error as err:
            raise PipelineError(where + f"CSV を読めません ({err})") from err
        found = "tsv" if tabs and len(cells) >= 2 else {13: "ipadic", 3: "simple"}.get(len(cells)) if not tabs else None
        require(
            found,
            where + f"列の数が合いません（{len(cells)} 列）。IPADIC 形式の 13 列か、表記,品詞,よみ の 3 列か、よみ<TAB>表記 です",
        )
        require(kind in (None, found), where + "1 つの辞書に別の形式の行が混ざっています")
        kind = found
        rows.append(_row(cells, kind, where))
        name = "" if kind == "ipadic" else (cells[1] if kind == "simple" else cells[2] if len(cells) > 2 else "").strip()
        if name and name not in _POS:
            nouns.add(name)
    record = {
        "file": path.name,
        "sha256": digest,
        "format": kind,
        "entries": len(rows),
        "suggestible": sum(bool(_KANJI.search(r[0]) and "ー" not in r[7]) for r in rows),
        "longest_reading": max(len(r[7]) for r in rows),
        # Said out loud: comment lines, and categories read as a plain noun (verbs keep no inflection here).
        "comment_lines": len(numbered) - len(lines),
        "read_as_noun": sorted(nouns),
    }
    return rows, record


class Words:
    """Rows of every user file, in the order given."""

    def __init__(self, paths=()):
        self.rows, self.records = [], []
        for path in paths:
            rows, record = read(path)
            require(all(record["sha256"] != r["sha256"] for r in self.records), f"{record['file']}: 同じ辞書が重複しています")
            self.rows += rows
            self.records.append(record)
        self.names = {r[0] for r in self.rows}
        self.longest = max((r["longest_reading"] for r in self.records), default=0)

    def table(self, texts):
        """よみ → 表記。歌詞に出るよみか表記だけ。"""
        found = defaultdict(list)
        for word, *_, reading in self.rows:
            if _KANJI.search(word) and "ー" not in reading and any(reading in t or word in t for t in texts):
                if word not in found[reading]:
                    found[reading].append(word)
        return dict(found)


def span(value, words):
    """探す範囲の文字数。指定が無ければ 12。利用者の辞書によみの長い語があれば、そこまで。"""
    if value is None:
        return max(SPAN, words.longest)
    require(type(value) is int and SPAN <= value <= LONGEST, f"--max-span は {SPAN}〜{LONGEST} です")
    return value


def versions(words, limit, extended):
    """提案に使った辞書の版。本文は入れない。"""
    engine = {}
    if extended:
        for name in ("janome", "wordfreq"):
            engine[name] = metadata.version(name)
        engine["system"] = "IPADIC 2.7.0 (20070801), bundled with Janome"
    return {"user": words.records, "max_span": limit, **engine}
