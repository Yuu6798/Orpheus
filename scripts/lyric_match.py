"""歌詞の行と、同期器が返した語の並びを、字の単位であいまいに照合する。

外部モデルの Python からも使うので標準ライブラリだけで動く。合った行の秒だけを残し、合わない行は不明のままにする。
行の頭か終わりの字が食い違うときは、その位置の語の秒を「推定」として返す（実測と混ぜない）。
"""
import unicodedata
from array import array
from typing import Any

THRESHOLD = 0.6
MAX_CELLS = 60_000_000  # 7,700 字どうしに当たる。純 Python で待てる上限
_SUB = _GAP = 4


def clusters(text):
    """濁点などの結合文字を前の字に付けた、字のまとまり。"""
    out = []
    for char in text:
        if out and (unicodedata.combining(char) or char in "ﾞﾟ\u200d\ufe0e\ufe0f"):
            out[-1] += char
        else:
            out.append(char)
    return out


def _key(cluster):
    return "".join(c for c in unicodedata.normalize("NFKC", cluster).casefold() if c.isalnum())


def normalized(text):
    """字の比較用。全角半角・大文字小文字・空白・記号の違いを無視する。"""
    return "".join(map(_key, clusters(text)))


def _flatten(texts):
    """(比較用の字の列, 各字の持ち主の番号, 各字の元のまとまりの番号)。"""
    chars, owner, position = [], [], []
    for index, text in enumerate(texts):
        for place, cluster in enumerate(clusters(text)):
            for char in _key(cluster):
                chars.append(char)
                owner.append(index)
                position.append(place)
    return chars, owner, position


def _table(expected, actual, jumps):
    """編集距離の表。jumps[i] は、i で終わる行の先頭（行をまるごと飛ばす移動の相手）。

    まるごと飛ばす移動は 1 だけ安くし、行の途中をつぎはぎに合わせる経路より優先する。"""
    width = len(actual) + 1
    rows = [array("l", range(0, _GAP * width, _GAP))]
    for i, char in enumerate(expected, 1):
        above = rows[-1]
        row = array("l", [above[0] + _GAP]) * width
        skip = jumps.get(i)
        base = rows[skip] if skip is not None else None
        cost = 0 if base is None else _GAP * (i - skip) - 1
        if base is not None:
            row[0] = min(row[0], base[0] + cost)
        left = row[0]
        for j in range(1, width):
            value = above[j - 1] + (0 if actual[j - 1] == char else _SUB)
            if above[j] + _GAP < value:
                value = above[j] + _GAP
            if left + _GAP < value:
                value = left + _GAP
            if base is not None and base[j] + cost < value:
                value = base[j] + cost
            row[j] = left = value
        rows.append(row)
    return rows


def _trace(rows, expected, actual, jumps, skip_first):
    """最短経路の端の一本。skip_first なら歌詞側を先に飛ばし、違えば相手側を先に飛ばす。"""
    links = [None] * len(expected)
    i, j = len(expected), len(actual)
    while i or j:
        here = rows[i][j]
        moves = []
        skip = jumps.get(i)
        if skip is not None and rows[skip][j] + _GAP * (i - skip) - 1 == here:
            moves.append((skip, j))
        if i and rows[i - 1][j] + _GAP == here:
            moves.append((i - 1, j))
        diagonal = i and j and rows[i - 1][j - 1] + (0 if expected[i - 1] == actual[j - 1] else _SUB) == here
        if diagonal:
            moves.append((i - 1, j - 1))
        if j and rows[i][j - 1] + _GAP == here:
            moves.append((i, j - 1))
        after = moves[0 if skip_first else -1]
        if after == (i - 1, j - 1):
            links[i - 1] = j - 1
        i, j = after
    return links


def _row(links, span, expected, actual, owner, threshold) -> dict[str, Any]:
    begin, end = span
    mapped = [(i, links[i]) for i in range(begin, end) if links[i] is not None]
    equal = [(i, j) for i, j in mapped if expected[i] == actual[j]]
    if not equal:
        return {"ratio": 0.0, "source": "unknown", "reason": "合う字がない"}
    first, last = mapped[0][1], mapped[-1][1]
    ratio = round(len(equal) / max(end - begin, last - first + 1), 4)
    if ratio < threshold:
        return {"ratio": ratio, "source": "unknown", "reason": f"合う字が少ない（一致 {ratio:.0%}）"}
    clean = (mapped[0] == equal[0] and mapped[-1] == equal[-1] and mapped[0][0] == begin and mapped[-1][0] == end - 1
             and (first == 0 or owner[first - 1] != owner[first])
             and (last == len(actual) - 1 or owner[last + 1] != owner[last]))
    out = {"ratio": ratio, "source": "model" if clean else "interpolated", "first": owner[first], "last": owner[last]}
    if not clean:
        out["reason"] = "行の頭か終わりの字が食い違い、その位置の語から推した秒"
    elif ratio < 1:
        out["reason"] = f"行の中の字に違いがある（一致 {ratio:.0%}）"
    return out


def match_rows(texts, units, threshold=THRESHOLD):
    """各行を、続いた語 units[first..last] に当てる。

    戻り値は行ごとの辞書。source は model（頭と終わりの字が語の境目で一致）・interpolated（近い位置の語から推定）・unknown。
    links は、行の元の字のまとまりごとの語番号（語の時刻に分けるとき用。対応なしは None）。同じ点数で別の位置にも
    当てられる行（省かれた繰り返しなど）と、1 つの語を隣の行と分け合う行は unknown にする。
    """
    expected, line_of, place = _flatten(texts)
    actual, owner, _ = _flatten(units)
    spans: list[list[Any]] = [[None, None] for _ in texts]
    for i, line in enumerate(line_of):
        spans[line][0] = i if spans[line][0] is None else spans[line][0]
        spans[line][1] = i + 1
    empty: dict[str, Any] = {"ratio": 0.0, "source": "unknown", "reason": "照合できる字がない"}
    if not expected or not actual:
        return [{**empty, "links": [None] * len(clusters(t))} for t in texts]
    if expected == actual:
        paths = [list(range(len(expected)))]
    elif len(expected) * len(actual) > MAX_CELLS:
        raise ValueError(f"照合する字が多すぎます（{len(expected)} × {len(actual)}）。区間に分けてください")
    else:
        jumps = {end: begin for begin, end in spans if begin is not None}
        table = _table(expected, actual, jumps)
        paths = [_trace(table, expected, actual, jumps, first) for first in (True, False)]
    out: list[dict[str, Any]] = []
    for text, span in zip(texts, spans, strict=True):
        if span[0] is None:
            out.append({**empty, "links": [None] * len(clusters(text))})
            continue
        found = [_row(path, span, expected, actual, owner, threshold) for path in paths]
        row = found[0]
        if len(found) > 1:
            keys = [tuple(f.get(k) for k in ("source", "first", "last")) for f in found]
            if keys[0] != keys[1]:
                row = {"ratio": min(f["ratio"] for f in found), "source": "unknown",
                       "reason": "同じ字の並びが複数あり、どれに当たるか決められない"}
        links = [None] * len(clusters(text))
        if row["source"] != "unknown":
            for i in range(*span):
                if paths[0][i] is not None and expected[i] == actual[paths[0][i]] and links[place[i]] is None:
                    links[place[i]] = owner[paths[0][i]]
        out.append({**row, "links": links})
    known = [row for row in out if row["source"] != "unknown"]
    for left, right in zip(known[:-1], known[1:], strict=True):
        if right["first"] <= left["last"]:
            for row in (left, right):
                row.update(shared=True)
    for row in out:
        if row.pop("shared", False):
            row.update(source="unknown", reason="1 つの語が行の境目をまたいでいる（行の境目の秒が分からない）",
                       links=[None] * len(row["links"]))
            del row["first"], row["last"]
    return out


def loose_words(parts, units, match):
    """split_words の語のうち、当たった語と字が違うものの番号。合わない字を吸収した語と、余分な字を含む語の区間に当てた語で、
    その語の秒は推定になる。すべての字が合った行では空。"""
    if match["source"] == "model" and match["ratio"] == 1:
        return []
    return [i for i, (part, unit) in enumerate(parts) if unit is None or normalized(part) != normalized(units[unit])]


def split_words(text, links):
    """行の本文を、当たった語の変わり目で分ける。[(本文の一部, 語番号)]。つなぐと必ず text に戻る。"""
    parts = []
    for cluster, unit in zip(clusters(text), links, strict=True):
        if parts and (unit is None or parts[-1][1] in (None, unit)):
            parts[-1] = (parts[-1][0] + cluster, parts[-1][1] if unit is None else unit)
        else:
            parts.append((cluster, unit))
    return parts
