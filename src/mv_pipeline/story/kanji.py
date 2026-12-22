"""Offline lyric review. Rendering and planning never apply spelling proposals."""

import hashlib
import json
import math
import re
from pathlib import Path

from PIL import ImageFont

from ..caption_layout import glyph_audit
from ..format_id import format_name
from ..io import PipelineError, sha256
from ..validate import require
from . import dictionary as word_lists
from . import lyric_evidence, quote_sync, spelling
from .common import fields, indexed, intact, load, new_directory, seal, text, write_new
from .viewer import with_tools

SCHEMA = "story-kanji/1"
_TIMED = {
    "mora",
    "moras",
    "syllables",
    "phones",
    "words",
    "chars",
    "characters",
    "glyphs",
    "tokens",
    "segments",
    "spans",
}


def _input(path):
    path = Path(path)
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    try:
        body = raw.decode("utf-8-sig")
    except UnicodeError as err:
        raise PipelineError(f"{path.name}: UTF-8 を指定してください") from err
    require("\0" not in body, "歌詞は UTF-8 のテキストか JSON で指定してください")
    source = None
    if path.suffix.lower() == ".json":
        data = load(path)
        require(checksum == sha256(path), "読込中に歌詞が変更されました")
        require(
            "digest" not in data and ("lines" in data) != ("lyrics" in data),
            "歌詞原稿の lines か演出表の lyrics を指定してください。確定記録は編集できません",
        )
        key = "lyrics" if "lyrics" in data else "lines"
        rows = data[key]
        require(isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows), "歌詞行が必要です")
        source = (data, key)
    else:
        rows = [{"text": line.rstrip("\r\n")} for line in body.splitlines(keepends=True)]
    lines = []
    for i, row in enumerate(rows):
        key = text(row.get("id", f"L{i + 1:03d}"), "line.id")
        value = row.get("text")
        require(isinstance(value, str), f"{key}: 歌詞 text が必要です")
        assert isinstance(value, str)
        if not value.strip():
            continue
        info = {"id": key, "row": i, "text": value}
        for k in ("start_s", "end_s"):
            if k in row:
                v = row[k]
                require(type(v) in (int, float) and math.isfinite(v) and v >= 0, f"{key}: {k} を確認してください")
                info[k] = v
        if "end_s" in row and "start_s" in row:
            require(row["start_s"] < row["end_s"], f"{key}: 開始と終了の順序を確認してください")
        if _TIMED.intersection(row) or (source and _TIMED.intersection(source[0])):
            info["blocked"] = "文字・語単位の時刻や区切りを含むため、元の編集ツールで確認"
        lines.append(info)
    require(lines and len({r["id"] for r in lines}) == len(lines), "空でない歌詞と重複しない行 ID が必要です")
    return lines, source, checksum, raw


def _fonts(paths, lines, candidates):
    reports = []
    for path in paths:
        path = Path(path)
        try:
            font = ImageFont.truetype(str(path), 96)
            evidence = glyph_audit(font, [(r["id"], r["text"]) for r in lines])
            choices = {word for r in candidates for word in r["options"]}
            missing = glyph_audit(font, [(w, w) for w in sorted(choices)])["missing"]
        except (OSError, ValueError) as err:
            raise PipelineError(f"{path.name}: 書体を確認してください ({err})") from err
        reports.append(
            {
                "name": " ".join(s for s in font.getname() if s),
                "file": path.name,
                "sha256": sha256(path),
                "unsupported": sorted({r["line"] for r in missing}),
                **evidence,
            }
        )
    return reports


def _quotes(source, lines):
    if not source or source[1] != "lyrics":
        return []
    refs = []
    for p in source[0].get("panels", []):
        if not isinstance(p, dict) or not isinstance(p.get("intent"), str):
            continue
        for match in lyric_evidence.QUOTED.finditer(p["intent"]):
            needle = lyric_evidence.normalize(match[0])
            if not needle:
                continue
            ids = [r["id"] for r in lines if needle in lyric_evidence.normalize(r["text"])]
            refs.append({"panel": p.get("id"), "quote": match[0][1:-1], "lines": ids})
    return refs


def review(path, out, *, dictionary=None, reference=None, fonts=(), extended=False, protect=(), user=(), max_span=None, record_versions=False):
    """user・max_span・record_versions のどれかを使ったときだけ、記録に辞書の版（dictionaries）を足す。"""
    lines, source, checksum, _ = _input(path)
    rules = load(dictionary) if dictionary else {}
    spelling.glossary(rules)
    rules["protect"] = list(dict.fromkeys([*rules.get("protect", []), *protect]))
    other = None
    ref_hash = None
    if reference:
        refs, ref_kind, ref_hash, _ = _input(reference)
        if not ref_kind or not source:
            require(len(refs) == len(lines), "テキスト照合には同じ数の空行以外の歌詞が必要です")
            other = {line["id"]: r["text"] for line, r in zip(lines, refs, strict=True)}
        else:
            other = {r["id"]: r["text"] for r in refs}
            require(other.keys() == {r["id"] for r in lines}, "照合原稿の行 ID が一致しません")
    words = word_lists.Words(user) if user else None
    require(max_span is None or extended or reference, "--max-span は --extended か --reference と一緒に使います")
    limit = word_lists.span(max_span, words or word_lists.Words())
    candidates = spelling.suggest(lines, rules, reference=other, extended=extended, words=words, limit=limit)
    versions = {}
    if user or max_span is not None or record_versions:
        versions["dictionaries"] = word_lists.versions(words or word_lists.Words(), limit if extended or reference else None, extended)
    report = seal(
        {
            "schema": SCHEMA,
            "source_sha256": checksum,
            "input": Path(path).name,
            "extended": extended,
            "reference_sha256": ref_hash,
            "dictionary_sha256": sha256(dictionary) if dictionary else None,
            "protected": rules["protect"],
            "lines": lines,
            "candidates": candidates,
            "quotes": _quotes(source, lines),
            "fonts": _fonts(fonts, lines, candidates),
            **versions,
        }
    )
    with new_directory(out) as folder:
        write_new(folder / "report.json", report)
        template = with_tools(Path(__file__).with_name("kanji.html").read_text("utf-8"))
        json_text = json.dumps(report, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        (folder / "index.html").write_text(template.replace("__KANJI_DATA__", json_text), "utf-8")
    return {
        "report": str(Path(out) / "report.json"),
        "review": str(Path(out) / "index.html"),
        "lines": len(lines),
        "suggestions": len(candidates),
        "affected_lines": len({c["line"] for c in candidates}),
        "fonts": [
            {
                "name": f["name"],
                "missing": len(f["missing"]),
                "spaces": len(f["transparent_em"]),
                "unsupported_choices": len(f["unsupported"]),
            }
            for f in report["fonts"]
        ],
        **versions,
        "applied": 0,
        "source_sha256": checksum,
    }


def _select(lines, review, decision):
    fields(decision, "report selected", "choices")
    require(decision.get("report") == review["digest"], "選択と提案の版が異なります")
    candidates = indexed(review["candidates"], "candidates")
    selected = indexed(decision.get("selected"), "selected")
    require(selected and selected.keys() <= candidates.keys(), "表示済みの候補を選んでください")
    by_key = {line["id"]: line for line in lines}
    replacements = {}
    for key, choice in selected.items():
        fields(choice, "id text", key)
        row = candidates[key]
        value = text(choice.get("text"), key)
        line = by_key[row["line"]]
        require(not line.get("blocked"), f"{line['id']}: 文字単位の区切りを含むため適用できません")
        lo, hi = row["start"], row["end"]
        require(
            value in row["options"]
            and not re.search(r"[\s\x00-\x1f]", value)
            and spelling.KANJI.search(value)
            and 0 <= lo < hi <= len(line["text"])
            and row["source"] == line["text"][lo:hi],
            f"{key}: 提案した文字・位置と一致しません",
        )
        replacements.setdefault(row["line"], []).append((lo, hi, value))
    result = []
    for line in lines:
        v = line["text"]
        stop = len(v)
        for lo, hi, value in sorted(replacements.get(line["id"], []), reverse=True):
            require(hi <= stop, "選択した範囲が重なっています")
            v = v[:lo] + value + v[hi:]
            stop = lo
        result.append({**line, "text": v})
    return result, replacements


def _encode(original, source, lines):
    if not source:
        rows = original.decode("utf-8-sig").splitlines(keepends=True)
        for line in lines:
            i = line["row"]
            rows[i] = line["text"] + rows[i][len(rows[i].rstrip("\r\n")) :]
        output = "".join(rows)
    else:
        data, key = source
        for line in lines:
            data[key][line["row"]]["text"] = line["text"]
        output = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        if original.endswith(b"\n"):
            output += "\n"
        if b"\r\n" in original:
            output = output.replace("\n", "\r\n")
    return (b"\xef\xbb\xbf" if original.startswith(b"\xef\xbb\xbf") else b"") + output.encode("utf-8")


def apply(path, report, choices, out, *, sync_quotes=False):
    lines, source, checksum, raw = _input(path)
    review = load(report)
    require(format_name(review) == SCHEMA and intact(review), "提案の形式か指紋を確認してください")
    require(
        review["source_sha256"] == checksum and review["lines"] == lines,
        "歌詞の原本が異なります。再度提案を作ってください",
    )
    decision = load(choices)
    result, replacements = _select(lines, review, decision)
    usable = []
    for font in review["fonts"]:
        # Coverage is recorded at review time so no font path from JSON is ever opened.
        bad = {chr(int(m["code"][2:], 16)) for m in font["missing"]}
        blocked = set(font["unsupported"])
        if not any(bad.intersection(r["text"].expandtabs(4)) for r in result) and not any(
            choice["text"] in blocked for choice in decision["selected"]
        ):
            usable.append(font["name"])
    require(
        not review["fonts"] or usable,
        "選択後の全文を表示できる書体がありません。--font を追加して再確認してください",
    )
    before = _quotes(source, lines)
    require(before == review["quotes"], "原稿と確認した演出文の引用が一致しません")
    after = _quotes(source, result)
    risks = [post for pre, post in zip(before, after, strict=True) if pre != post]
    updates, skipped = quote_sync.preview(before, after, lines, result, replacements)
    if sync_quotes and risks:
        require(
            not skipped and len(updates) == len(risks),
            "引用の対応が曖昧なため保存しません。演出文を確認してください",
        )
        quote_sync.amend(source, updates)
        restored = _quotes(source, result)
        require(
            [(row["panel"], row["lines"]) for row in restored] == [(row["panel"], row["lines"]) for row in before],
            "変更後に引用先が変わるため保存しません",
        )
        risks = []
    encoded = _encode(raw, source, result)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    require(checksum == sha256(path), "適用中に原文が変わりました")
    with out.open("xb") as stream:
        stream.write(encoded)
    return {
        "file": str(out),
        "sha256": sha256(out),
        "applied": len(decision["selected"]),
        "affected_lines": sum(a["text"] != b["text"] for a, b in zip(lines, result, strict=True)),
        "quotes_to_review": risks,
        "quote_updates": updates,
        "quote_conflicts": skipped,
        "quotes_applied": len(updates) if sync_quotes else 0,
        "compatible_fonts": usable,
    }
