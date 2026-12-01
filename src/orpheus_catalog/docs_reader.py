"""能力カタログの資料（docs/ の Markdown）から、道具に触れる節だけを読む。

資料は書き換えず、実行・送信もしない。見出しは ``` か ~~~ の囲みの外の ATX 見出し（# から ######）だけを数える。
字数は Python の len(str)（改行も 1 字）。照合では、バッククォートを除き、NFKC と大文字小文字の同一視をして、
空白の連なりを 1 つにし、全角の字に接する空白を除く（「縦の Shorts を作る」と「縦のShortsを作る」を同じに見る）。
英数字で始まる・終わる語は、前後が英数字・_・- のときは当たりにしない（check.vrm が check.vrm_roll に当たらない）。
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .capability_catalog import CatalogError

EXCERPT_SCHEMA = "orpheus-docs-excerpt/0.1"
TOC_SCHEMA = "orpheus-docs-toc/0.1"
DEFAULT_MAX_CHARS = 8000
MIN_PHRASE_WORDS = 3            # 末尾の語を落としても、句はこの語数より短くしない（"mv fx" のような広すぎる句を作らない）
ROOT_ENV = "ORPHEUS_DOCS_ROOT"
MAX_CANDIDATES = 30

_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")
_TABLE_ROW = re.compile(r"^[ \t]*\|")
_TABLE_RULE = re.compile(r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$")
_PLACEHOLDER = re.compile(r"^[A-Z][A-Z0-9_]*$")      # argv の RECIPE など。句には入れない
_SPACE_NEAR_WIDE = re.compile(r" (?=[^\x00-\x7f])|(?<=[^\x00-\x7f]) ")
_WORD = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")


@dataclass(frozen=True)
class Section:
    index: int                  # 見出しの番号（ファイル全体の根は -1）
    level: int                  # 根は 0
    line: int                   # 見出しの行（1 から）
    end: int                    # 節の終わり（この行の手前まで。1 から数えた行番号）
    heading: str                # バッククォートと前後の空白を除いた見出し
    path: tuple[str, ...]       # 外側からの見出しの道筋


@dataclass(frozen=True)
class Document:
    file: str                           # リポジトリの根からの相対パス（docs/...）
    text: str
    lines: tuple[str, ...]
    fence_of: tuple[int | None, ...]    # 囲みの中の行（囲みの行を含む）なら、開きの行の番号（0 から）
    fence_end: dict[int, int]           # 開きの行 → 閉じの行（閉じが無ければ最後の行）
    sections: tuple[Section, ...]
    root: Section
    owner: tuple[int, ...]              # 行（0 から）を囲むいちばん深い節の番号（根は -1）
    normalized: tuple[str, ...]         # 照合用に正規化した行
    normalized_headings: tuple[str, ...]

    @property
    def chars(self) -> int:
        return len(self.text)

    def section(self, index: int) -> Section:
        return self.root if index < 0 else self.sections[index]


@dataclass(frozen=True)
class _Piece:
    section: Section
    rows: tuple[int, ...]       # 出す行（0 から。表の抜粋では飛び飛び）
    line: int                   # 抜粋の位置（1 から。表の行なら当たった行）
    whole_section: bool         # 節を丸ごと出すか（False なら、節の中の塊）


def normalize(text: str) -> str:
    """照合用の正規化（バッククォート・NFKC・大文字小文字・空白）。位置の対応は取らない。"""
    text = unicodedata.normalize("NFKC", text.replace("`", "")).casefold()
    return _SPACE_NEAR_WIDE.sub("", " ".join(text.split()))


def _contains(haystack: str, needle: str) -> bool:
    """英数字で始まる・終わる語は、語の途中（前後が英数字・_・-、後ろが「.英数字」）で当たりにしない。"""
    if not needle:
        return False
    left, right = needle[0] in _WORD, needle[-1] in _WORD
    start = 0
    while (found := haystack.find(needle, start)) >= 0:
        after = found + len(needle)
        ok_left = not left or found == 0 or haystack[found - 1] not in _WORD
        ok_right = (not right or after == len(haystack)
                    or not (haystack[after] in _WORD
                            or (haystack[after] == "." and after + 1 < len(haystack) and haystack[after + 1] in _WORD)))
        if ok_left and ok_right:
            return True
        start = found + 1
    return False


def _heading_text(raw: str) -> str:
    return _CLOSING_HASHES.sub("", raw).replace("`", "").strip()


def parse_document(file: str, text: str) -> Document:
    lines = text.split("\n")
    fence_of: list[int | None] = [None] * len(lines)
    fence_end: dict[int, int] = {}
    found: list[tuple[int, int, str]] = []             # (level, 行（0 から）, 見出し)
    opening: tuple[str, int, int] | None = None        # (字, 長さ, 開きの行)
    for row, line in enumerate(lines):
        if opening is not None:
            fence_of[row] = opening[2]
            match = _FENCE.match(line)
            if match and match.group(1)[0] == opening[0] and len(match.group(1)) >= opening[1] and not match.group(2).strip():
                fence_end[opening[2]] = row
                opening = None
            continue
        match = _FENCE.match(line)
        if match and not (match.group(1)[0] == "`" and "`" in match.group(2)):
            opening = (match.group(1)[0], len(match.group(1)), row)
            fence_of[row] = row
            continue
        match = _HEADING.match(line)
        if match:
            found.append((len(match.group(1)), row, _heading_text(match.group(2) or "")))
    if opening is not None:
        fence_end[opening[2]] = len(lines) - 1

    ends = [len(lines) + 1] * len(found)
    parents: list[int | None] = [None] * len(found)
    stack: list[int] = []
    for index, (level, row, _) in enumerate(found):
        while stack and found[stack[-1]][0] >= level:
            ends[stack.pop()] = row + 1
        parents[index] = stack[-1] if stack else None
        stack.append(index)
    sections: list[Section] = []
    for index, (level, row, heading) in enumerate(found):
        parent = parents[index]
        path = (*sections[parent].path, heading) if parent is not None else (heading,)
        sections.append(Section(index, level, row + 1, ends[index], heading, path))

    owner: list[int] = []
    current = -1
    starts = {section.line - 1: section.index for section in sections}
    for row in range(len(lines)):
        current = starts.get(row, current)
        owner.append(current)
    root = Section(-1, 0, 1, len(lines) + 1, "", ())
    return Document(file, text, tuple(lines), tuple(fence_of), fence_end, tuple(sections), root, tuple(owner),
                    tuple(normalize(line) for line in lines), tuple(normalize(section.heading) for section in sections))


# ---------------------------------------------------------------- 資料の場所

def docs_root(root: str | os.PathLike[str] | None = None) -> Path:
    """資料の根（docs/ を持つ所）。既定はリポジトリの根、環境変数 ORPHEUS_DOCS_ROOT で上書きする。"""
    if root is None:
        override = os.environ.get(ROOT_ENV)
        base = Path(override).expanduser() if override else Path(__file__).resolve().parents[2]
    else:
        base = Path(root)
    if not (base / "docs").is_dir():
        raise CatalogError("DOCS_NOT_FOUND",
                           f"資料（docs/）が見つかりません。リポジトリから実行するか、{ROOT_ENV} にリポジトリの根を渡してください",
                           root=str(base))
    return base


def looks_like_path(target: str) -> bool:
    return "/" in target or "\\" in target or target.lower().endswith(".md")


def resolve_docs_path(path: str, root: str | os.PathLike[str] | None = None) -> tuple[str, Path]:
    """リポジトリの根からの相対で docs/ の下の .md だけを受け付ける（.. や絶対パスは BAD_DOCS_PATH）。"""
    raw = str(path).replace("\\", "/")
    pure = PurePosixPath(raw)
    if (not raw.strip() or pure.is_absolute() or re.match(r"^[A-Za-z]:", raw) or ".." in pure.parts
            or len(pure.parts) < 2 or pure.parts[0] != "docs" or pure.suffix != ".md"):
        raise CatalogError("BAD_DOCS_PATH", "資料のパスは、リポジトリの根からの相対で docs/ の下の .md を渡してください", path=path)
    base = docs_root(root)
    full = (base / pure).resolve()
    if not full.is_relative_to((base / "docs").resolve()):
        raise CatalogError("BAD_DOCS_PATH", "資料のパスが docs/ の外を指しています", path=path)
    if not full.is_file():
        raise CatalogError("NOT_FOUND", f"資料が見つかりません: {pure}", path=str(pure))
    return str(pure), full


@lru_cache(maxsize=32)
def _parsed(full: str, mtime_ns: int, size: int, file: str) -> Document:
    try:
        text = Path(full).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise CatalogError("UNREADABLE_DOCS", f"資料を読めません: {file}", path=file, reason=str(error)) from error
    return parse_document(file, text)


def load_document(path: str, root: str | os.PathLike[str] | None = None) -> Document:
    file, full = resolve_docs_path(path, root)
    stat = full.stat()
    return _parsed(str(full), stat.st_mtime_ns, stat.st_size, file)


# ---------------------------------------------------------------- 検索語

def item_docs(item: dict[str, Any]) -> str | None:
    """workflow は docs、ほかは entrypoint.docs（search --brief の docs と同じ）。"""
    return item.get("docs") if item.get("kind") == "workflow" else (item.get("entrypoint") or {}).get("docs")


def term_groups(item: dict[str, Any]) -> list[list[str]]:
    """試す順の検索語の組。組の中の語はどれか 1 つが当たればよい。"""
    entrypoint = item.get("entrypoint") or {}
    if item.get("kind") == "workflow":
        tail = str(item["id"]).rsplit(".", 1)[-1]
        return [list(dict.fromkeys([tail, *item.get("aliases", [])]))]
    if entrypoint.get("recipe_operation"):
        return [[entrypoint["recipe_operation"]]]
    words = [word for word in entrypoint.get("argv") or [] if not _PLACEHOLDER.fullmatch(word)]
    if not words:
        return [[str(item["id"]).split(".", 1)[-1]]]
    shortest = min(len(words), MIN_PHRASE_WORDS)
    return [[" ".join(words[:count])] for count in range(len(words), shortest - 1, -1)]


# ---------------------------------------------------------------- 照合

def _text(doc: Document, rows: Iterable[int]) -> str:
    return "\n".join(doc.lines[row] for row in rows)


def _section_rows(doc: Document, section: Section) -> tuple[int, ...]:
    first, end = section.line - 1, min(section.end - 1, len(doc.lines))
    while end > first and not doc.lines[end - 1].strip():
        end -= 1
    return tuple(range(first, end))


def _chars(doc: Document, rows: tuple[int, ...]) -> int:
    return sum(len(doc.lines[row]) for row in rows) + max(len(rows) - 1, 0)


def _inside(inner: Section, outer: Section) -> bool:
    return outer.line <= inner.line and inner.end <= outer.end and inner is not outer


def _heading_matches(doc: Document, terms: list[str]) -> list[Section]:
    hits = [section for section, heading in zip(doc.sections, doc.normalized_headings)
            if any(_contains(heading, term) for term in terms)]
    return [section for section in hits if not any(_inside(section, other) for other in hits)]


def _blank(doc: Document, row: int) -> bool:
    return doc.fence_of[row] is None and not doc.lines[row].strip()


def _table_row(doc: Document, row: int) -> bool:
    return doc.fence_of[row] is None and bool(_TABLE_ROW.match(doc.lines[row]))


def _block_pieces(doc: Document, section: Section, rows: list[int]) -> list[_Piece]:
    """節の中で語を含む塊（空行で区切った連続行。囲みの中の空行では区切らない）。表の行は見出し行と区切り行を付ける。"""
    pieces: list[_Piece] = []
    used: set[int] = set()
    for row in rows:
        if row in used:
            continue
        if _table_row(doc, row):
            first = row
            while first - 1 >= 0 and doc.owner[first - 1] == doc.owner[row] and _table_row(doc, first - 1) and first - 1 not in used:
                first -= 1
            end = row + 1
            while end < len(doc.lines) and doc.owner[end] == doc.owner[row] and _table_row(doc, end) and end not in used:
                end += 1
            hits = [hit for hit in rows if first <= hit < end]
            head = [first] + ([first + 1] if first + 1 < end and _TABLE_RULE.match(doc.lines[first + 1]) else [])
            shown = tuple(sorted({*head, *hits}))
            used.update(range(first, end))
            pieces.append(_Piece(section, shown, hits[0] + 1, False))
            continue
        first = row
        while first - 1 >= 0 and doc.owner[first - 1] == doc.owner[row] and not _blank(doc, first - 1) and first - 1 not in used:
            first -= 1
        end = row + 1
        while end < len(doc.lines) and doc.owner[end] == doc.owner[row] and not _blank(doc, end) and end not in used:
            end += 1
        used.update(range(first, end))
        pieces.append(_Piece(section, tuple(range(first, end)), first + 1, False))
    return sorted(pieces, key=lambda piece: piece.rows[0])


def _hit_rows(doc: Document, terms: list[str]) -> set[int]:
    return {row for row, line in enumerate(doc.normalized) if any(_contains(line, term) for term in terms)}


def _body_pieces(doc: Document, hits: set[int], max_chars: int) -> list[_Piece]:
    """語を含む行を囲むいちばん深い節。max_chars を超える節は、その節の塊だけにする。"""
    by_owner: dict[int, list[int]] = {}
    for row in sorted(hits):
        by_owner.setdefault(doc.owner[row], []).append(row)
    pieces: list[_Piece] = []
    covered: list[Section] = []
    for index in sorted(by_owner, key=lambda key: doc.section(key).line):
        section = doc.section(index)
        if any(_inside(section, outer) for outer in covered):
            continue
        rows = _section_rows(doc, section)
        if _chars(doc, rows) <= max_chars:
            pieces.append(_Piece(section, rows, section.line, True))
            covered.append(section)
        else:
            pieces.extend(_block_pieces(doc, section, by_owner[index]))
    return sorted(pieces, key=lambda piece: piece.rows[0])


def _match(doc: Document, terms: list[str], max_chars: int) -> tuple[str, list[_Piece]]:
    """(1) 見出しに語を含む節 → (2) 本文の行に含むなら、その行を囲むいちばん深い節 → (3) none。"""
    sections = _heading_matches(doc, terms)
    if sections:
        return "heading", [_Piece(section, _section_rows(doc, section), section.line, True) for section in sections]
    pieces = _body_pieces(doc, _hit_rows(doc, terms), max_chars)
    return ("body" if pieces else "none"), pieces


# ---------------------------------------------------------------- 字数の上限

def _more(section: Section, line: int, chars: int) -> dict[str, Any]:
    return {"heading": section.heading, "line": line, "chars": chars}


def _cut(doc: Document, piece: _Piece, budget: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """上限より長い最初の抜粋の頭だけを出し、残りを more に回す（行の切れ目で切る。囲みの途中では切らない）。"""
    taken: list[int] = []
    size = 0
    for row in piece.rows:
        add = len(doc.lines[row]) + (1 if taken else 0)
        if size + add > budget:
            break
        taken.append(row)
        size += add
    if taken:
        opener = doc.fence_of[taken[-1]]
        if opener is not None and taken[-1] < doc.fence_end.get(opener, taken[-1]):
            taken = [row for row in taken if row < opener] or taken
    unshown = piece.rows[len(taken):]
    while len(taken) > 1 and not doc.lines[taken[-1]].strip():
        taken.pop()
    text = _text(doc, taken) if taken else doc.lines[piece.rows[0]][:budget]
    shown = _entry(piece, text, line=piece.line)
    if not piece.whole_section or not taken:
        return shown, [_more(piece.section, piece.line, _chars(doc, piece.rows))]
    first_unshown = next((row for row in unshown if doc.lines[row].strip()), None)
    if first_unshown is None:
        return shown, []
    # 残り = 切れ目から次の見出しまでの本文（あれば）と、そのあとの節を重ならない順に（どれも --section で読める単位）
    more: list[dict[str, Any]] = []
    next_heading = next((section.line - 1 for section in doc.sections if section.line - 1 >= first_unshown), len(doc.lines))
    lead = [row for row in unshown if first_unshown <= row < next_heading]
    while lead and not doc.lines[lead[-1]].strip():
        lead.pop()
    if lead:
        more.append(_more(doc.section(doc.owner[first_unshown]), first_unshown + 1, _chars(doc, tuple(lead))))
    boundary = next_heading + 1
    for section in doc.sections:
        if boundary <= section.line < piece.section.end:
            more.append(_more(section, section.line, _chars(doc, _section_rows(doc, section))))
            boundary = section.end
    return shown, more


def _entry(piece: _Piece, text: str, *, line: int) -> dict[str, Any]:
    return {"heading": piece.section.heading, "heading_path": list(piece.section.path), "level": piece.section.level,
            "line": line, "chars": len(text), "text": text}


def _fit(doc: Document, pieces: list[_Piece], max_chars: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """文書の順に、上限に収まる抜粋を出す。収まらない抜粋は more へ（最初の抜粋が 1 つで上限を超えるときだけ、その頭を出す）。"""
    shown: list[dict[str, Any]] = []
    more: list[dict[str, Any]] = []
    total = 0
    for piece in pieces:
        size = _chars(doc, piece.rows)
        if total + size <= max_chars:
            shown.append(_entry(piece, _text(doc, piece.rows), line=piece.line))
            total += size
        elif not shown:
            head, rest = _cut(doc, piece, max_chars)
            shown.append(head)
            total += head["chars"]
            more.extend(rest)
        else:
            more.append(_more(piece.section, piece.line, size))
    return shown, more


def _result(base: dict[str, Any], doc: Document, terms: list[str], matched_by: str, pieces: list[_Piece],
            max_chars: int) -> dict[str, Any]:
    sections, more = _fit(doc, pieces, max_chars)
    result = {**base, "file": doc.file, "file_chars": doc.chars, "terms": terms, "matched_by": matched_by,
              "sections": sections, "chars_total": sum(section["chars"] for section in sections),
              "truncated": bool(more), "more": more}
    if matched_by == "none":
        result["toc"] = toc(doc)
    return result


def _check_max_chars(max_chars: int) -> None:
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 1:
        raise CatalogError("BAD_MAX_CHARS", "--max-chars は 1 以上の整数にしてください", max_chars=max_chars)


# ---------------------------------------------------------------- 公開の入口

def toc(doc: Document) -> list[dict[str, Any]]:
    """見出しの一覧。chars は下位の節を含む節の字数。"""
    return [{"heading": section.heading, "level": section.level, "line": section.line,
             "chars": _chars(doc, _section_rows(doc, section))} for section in doc.sections]


def excerpt_for_item(item: dict[str, Any], *, max_chars: int = DEFAULT_MAX_CHARS,
                     root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """カタログの項目の資料から、その道具に触れる節だけを出す。"""
    _check_max_chars(max_chars)
    file = item_docs(item)
    if not file:
        raise CatalogError("NO_DOCS", f"この項目には資料がありません: {item.get('id')}", id=item.get("id"))
    doc = load_document(file, root)
    base = {"schema_version": EXCERPT_SCHEMA, "id": item["id"]}
    if item.get("kind") == "workflow" and doc.chars <= max_chars:
        return _result(base, doc, [], "whole_file", [_Piece(doc.root, _section_rows(doc, doc.root), 1, True)], max_chars)
    terms: list[str] = []
    for group in term_groups(item):
        terms.extend(group)
        matched_by, pieces = _match(doc, [normalize(term) for term in group], max_chars)
        if pieces:
            return _result(base, doc, terms, matched_by, pieces, max_chars)
    return _result(base, doc, terms, "none", [], max_chars)


def section_excerpt(path: str, heading: str, *, max_chars: int = DEFAULT_MAX_CHARS,
                    root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """見出しを名指して、その節を出す（バッククォートと前後の空白を除いて完全一致、無ければ部分一致が 1 つだけ）。"""
    _check_max_chars(max_chars)
    query = str(heading).replace("`", "").strip()
    if not query:
        raise CatalogError("ARGUMENT_ERROR", "--section の見出しを空にできません")
    doc = load_document(path, root)
    exact = [section for section in doc.sections if section.heading == query]
    loose = normalize(query)
    candidates = exact or [section for section, normalized in zip(doc.sections, doc.normalized_headings)
                           if loose in normalized]
    if not candidates:
        raise CatalogError("NOT_FOUND", f"見出しが見つかりません: {query}", path=doc.file, section=query)
    if len(candidates) > 1:
        raise CatalogError("AMBIGUOUS_SECTION", f"見出しが {len(candidates)} 個に当たります。候補から 1 つを選んでください",
                           path=doc.file, section=query, count=len(candidates),
                           candidates=[{"heading": section.heading, "level": section.level, "line": section.line}
                                       for section in candidates[:MAX_CANDIDATES]])
    section = candidates[0]
    base = {"schema_version": EXCERPT_SCHEMA, "section": query}
    return _result(base, doc, [query], "exact" if exact else "partial",
                   [_Piece(section, _section_rows(doc, section), section.line, True)], max_chars)


def toc_result(doc: Document, *, identifier: str | None = None) -> dict[str, Any]:
    base = {"schema_version": TOC_SCHEMA}
    if identifier is not None:
        base["id"] = identifier
    return {**base, "file": doc.file, "file_chars": doc.chars, "toc": toc(doc)}


def toc_for_item(item: dict[str, Any], *, root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    file = item_docs(item)
    if not file:
        raise CatalogError("NO_DOCS", f"この項目には資料がありません: {item.get('id')}", id=item.get("id"))
    return toc_result(load_document(file, root), identifier=item["id"])


def toc_for_path(path: str, *, root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    return toc_result(load_document(path, root))


def _comment(text: str) -> str:
    return text.replace("-->", "-- >")


def render_text(result: dict[str, Any]) -> str:
    """--text の形: 節ごとに <!-- FILE:LINE HEADING_PATH --> の 1 行と本文。残りと見出しの一覧も注釈の行で出す。"""
    file = result["file"]
    out: list[str] = []
    if "sections" not in result:                     # --toc
        for row in result["toc"]:
            out.append(f"{'#' * row['level']} {row['heading']}  <!-- {_comment(file)}:{row['line']} {row['chars']} chars -->")
        return "\n".join(out) + "\n"
    for section in result["sections"]:
        path = " > ".join(section["heading_path"])
        out.append(_comment(f"<!-- {file}:{section['line']} {path}".rstrip()) + " -->")
        out.append(section["text"])
        out.append("")
    for row in result.get("more", []):
        out.append(_comment(f"<!-- more {file}:{row['line']} {row['heading']} ({row['chars']} chars)") + " -->")
    if result.get("matched_by") == "none":
        out.append(_comment(f"<!-- {file}: no match for {' | '.join(result.get('terms', []))}. headings") + " -->")
        for row in result.get("toc", []):
            out.append(f"{'#' * row['level']} {row['heading']}  <!-- {_comment(file)}:{row['line']} {row['chars']} chars -->")
    return "\n".join(out).rstrip("\n") + "\n"
